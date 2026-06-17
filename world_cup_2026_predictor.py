"""
Small side project for predicting the 2026 World Cup winner with Monte Carlo simulations.
=======================================================================================

Trains match-level models on historical international results, then runs the
2026 tournament thousands of times to estimate each team's chance of advancing
and winning the World Cup.

Data comes from Mart Jurriaans' international football results dataset and the
current 2026 World Cup API feed.

The script does not train directly on "World Cup winner" as the label. There
are not enough completed World Cups for that to be a useful supervised-learning
problem. Instead, it predicts matches, simulates scores, builds the group tables,
handles third-place qualification, and plays out the knockout bracket.

HOW TO USE
----------
    python world_cup_2026_predictor.py --sims 5000 --seed 42 --as-of 2026-06-17
    python world_cup_2026_predictor.py --sims 20000 --output predictions.csv

Tips:
    - More simulations means smoother probabilities, but a slower run.
    - Use --as-of to freeze the prediction to a specific date.
    - Finished 2026 group matches are treated as real results.
    - Unplayed matches are simulated from the trained models.
    - Source data is cached in data/cache, so a temporary API failure should not
      break every run after the first successful download.
    - champion_prob is the share of simulations won by that team, not a promise.

Not considered:
    - Injuries, suspensions, squad announcements, tactics, lineups, betting odds,
      weather, referee assignments, travel fatigue, or player-level expected
      goals data.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


HISTORICAL_RESULTS_URL = (
    "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
)
WC_TEAMS_URL = "https://worldcup26.ir/get/teams"
WC_GAMES_URL = "https://worldcup26.ir/get/games"

CURRENT_WORLD_CUP_START = pd.Timestamp("2026-06-11")
HOST_TEAMS = {"Canada", "Mexico", "United States"}
HOME_ADVANTAGE_ELO = 75.0
DEFAULT_ELO = 1500.0
RECENT_WINDOW = 10

NAME_ALIASES = {
    "Bosnia-Herzegovina": "Bosnia and Herzegovina",
    "Congo DR": "DR Congo",
    "Congo-Kinshasa": "DR Congo",
    "Cote d'Ivoire": "Ivory Coast",
    "Czechia": "Czech Republic",
    "Democratic Republic of the Congo": "DR Congo",
    "IR Iran": "Iran",
    "Korea Republic": "South Korea",
    "Republic of Korea": "South Korea",
    "Turkiye": "Turkey",
    "Türkiye": "Turkey",
    "USA": "United States",
    "United States of America": "United States",
    "Cura\u00e7ao": "Cura\u00e7ao",
    "Curacao": "Cura\u00e7ao",
    "C\u00f4te d'Ivoire": "Ivory Coast",
}

FEATURE_COLUMNS = [
    "elo_diff",
    "raw_elo_diff",
    "abs_elo_diff",
    "home_elo",
    "away_elo",
    "neutral",
    "home_advantage",
    "home_recent_points",
    "away_recent_points",
    "recent_points_diff",
    "home_recent_gd",
    "away_recent_gd",
    "recent_gd_diff",
    "is_world_cup",
    "is_confederation_final",
    "is_qualifier",
    "is_friendly",
]

# Round-of-32 bracket slots from the published 2026 format. Third-place slots are
# resolved after the eight best third-place teams are known.
R32_MATCHES = {
    73: ("2A", "2B"),
    74: ("1E", "3ABCDF"),
    75: ("1F", "2C"),
    76: ("1C", "2F"),
    77: ("1I", "3CDFGH"),
    78: ("2E", "2I"),
    79: ("1A", "3CEFHI"),
    80: ("1L", "3EHIJK"),
    81: ("1D", "3BEFIJ"),
    82: ("1G", "3AEHIJ"),
    83: ("2K", "2L"),
    84: ("1H", "2J"),
    85: ("1B", "3EFGIJ"),
    86: ("1J", "2H"),
    87: ("1K", "3DEIJL"),
    88: ("2D", "2G"),
}

R16_MATCHES = {
    89: (74, 77),
    90: (73, 75),
    91: (76, 78),
    92: (79, 80),
    93: (83, 84),
    94: (81, 82),
    95: (86, 88),
    96: (85, 87),
}

QF_MATCHES = {97: (89, 90), 98: (93, 94), 99: (91, 92), 100: (95, 96)}
SF_MATCHES = {101: (97, 98), 102: (99, 100)}
FINAL_MATCH = (101, 102)


@dataclass
class TeamMemory:
    elo: defaultdict[str, float]
    recent_points: defaultdict[str, deque[float]]
    recent_gd: defaultdict[str, deque[float]]


@dataclass(frozen=True)
class MatchPrediction:
    home: str
    away: str
    home_win_prob: float
    draw_prob: float
    away_win_prob: float
    home_xg: float
    away_xg: float


@dataclass
class TrainedModel:
    classifier: Pipeline
    home_goal_model: Pipeline
    away_goal_model: Pipeline
    team_memory: TeamMemory
    prediction_cache: dict[tuple[str, str, bool, int, str], MatchPrediction]


@dataclass
class WorldCupData:
    teams: pd.DataFrame
    games: pd.DataFrame
    groups: dict[str, list[str]]


def normalize_team_name(team: Any) -> str:
    value = str(team).strip()
    return NAME_ALIASES.get(value, value)


def boolish(value: Any) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def get_with_retries(url: str, timeout: int = 30, attempts: int = 4) -> requests.Response:
    last_error: Exception | None = None
    headers = {"User-Agent": "world-cup-2026-predictor/1.0"}
    for attempt in range(1, attempts + 1):
        try:
            response = requests.get(url, timeout=timeout, headers=headers)
            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            last_error = exc
            if attempt < attempts:
                time.sleep(1.5 * attempt)
    if last_error is None:
        raise RuntimeError(f"Failed to fetch {url}")
    raise last_error


def read_json_cache(cache_path: Path) -> dict[str, Any]:
    return json.loads(cache_path.read_text(encoding="utf-8"))


def write_json_cache(cache_path: Path, payload: dict[str, Any]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def fetch_json(url: str, cache_path: Path | None = None, timeout: int = 30) -> dict[str, Any]:
    try:
        payload = get_with_retries(url, timeout=timeout).json()
        if cache_path is not None:
            write_json_cache(cache_path, payload)
        return payload
    except Exception:
        if cache_path is not None and cache_path.exists():
            print(f"Warning: live fetch failed for {url}; using cached {cache_path}")
            return read_json_cache(cache_path)
        raise


def fetch_historical_results(cache_dir: Path) -> pd.DataFrame:
    cache_path = cache_dir / "international_results.csv"
    try:
        response = get_with_retries(HISTORICAL_RESULTS_URL)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(response.text, encoding="utf-8")
        results = pd.read_csv(io.StringIO(response.text))
    except Exception:
        if not cache_path.exists():
            raise
        print(f"Warning: live fetch failed for historical results; using cached {cache_path}")
        results = pd.read_csv(cache_path)
    results["date"] = pd.to_datetime(results["date"], errors="coerce")
    results["home_team"] = results["home_team"].map(normalize_team_name)
    results["away_team"] = results["away_team"].map(normalize_team_name)
    results["home_score"] = pd.to_numeric(results["home_score"], errors="coerce")
    results["away_score"] = pd.to_numeric(results["away_score"], errors="coerce")
    results["neutral"] = results["neutral"].map(boolish)
    return results


def fetch_world_cup_data(cache_dir: Path) -> WorldCupData:
    teams_payload = fetch_json(WC_TEAMS_URL, cache_dir / "worldcup26_teams.json")
    games_payload = fetch_json(WC_GAMES_URL, cache_dir / "worldcup26_games.json")

    teams = pd.DataFrame(teams_payload["teams"]).copy()
    teams["team_id"] = teams["id"].astype(str)
    teams["team"] = teams["name_en"].map(normalize_team_name)
    teams["group"] = teams["groups"].astype(str)

    games = pd.DataFrame(games_payload["games"]).copy()
    games["id"] = games["id"].astype(int)
    games["home_team"] = games["home_team_name_en"].map(normalize_team_name)
    games["away_team"] = games["away_team_name_en"].map(normalize_team_name)
    games["home_score"] = pd.to_numeric(games["home_score"], errors="coerce")
    games["away_score"] = pd.to_numeric(games["away_score"], errors="coerce")
    games["finished"] = games["finished"].map(boolish)
    games["date"] = pd.to_datetime(games["local_date"], format="%m/%d/%Y %H:%M", errors="coerce")
    games["tournament"] = "FIFA World Cup"
    games["city"] = "2026 World Cup venue"
    games["country"] = "Canada/Mexico/United States"
    games["neutral"] = ~games["home_team"].isin(HOST_TEAMS)

    groups = {
        group: group_rows.sort_values("id")["team"].tolist()
        for group, group_rows in teams.groupby("group", sort=True)
    }
    return WorldCupData(teams=teams, games=games, groups=groups)


def combine_training_results(
    historical: pd.DataFrame, world_cup_games: pd.DataFrame, as_of: pd.Timestamp
) -> tuple[pd.DataFrame, int]:
    actual_history = historical.dropna(subset=["date", "home_score", "away_score"]).copy()
    actual_history = actual_history[actual_history["date"] <= as_of]

    # The GitHub CSV already contains the 2026 World Cup schedule. Remove the
    # current tournament from that source and use the live tournament API instead.
    current_wc_mask = (
        actual_history["tournament"].eq("FIFA World Cup")
        & (actual_history["date"] >= CURRENT_WORLD_CUP_START)
    )
    actual_history = actual_history[~current_wc_mask]

    api_finished = world_cup_games[
        world_cup_games["finished"]
        & world_cup_games["type"].eq("group")
        & world_cup_games["date"].le(as_of + pd.Timedelta(days=1))
    ].copy()
    api_finished = api_finished[
        [
            "date",
            "home_team",
            "away_team",
            "home_score",
            "away_score",
            "tournament",
            "city",
            "country",
            "neutral",
        ]
    ]

    combined = pd.concat([actual_history, api_finished], ignore_index=True)
    combined = combined.dropna(subset=["date", "home_score", "away_score"])
    combined = combined.sort_values("date").reset_index(drop=True)
    return combined, int(len(api_finished))


def tournament_weight(tournament: str) -> float:
    name = str(tournament).lower()
    if "friendly" in name:
        return 20.0
    if "qualification" in name or "qualifier" in name:
        return 40.0
    if name == "fifa world cup":
        return 60.0
    if any(token in name for token in ("uefa euro", "copa america", "africa cup", "asian cup", "gold cup")):
        return 50.0
    if "nations league" in name:
        return 30.0
    return 30.0


def tournament_flags(tournament: str) -> dict[str, int]:
    name = str(tournament).lower()
    return {
        "is_world_cup": int(name == "fifa world cup"),
        "is_confederation_final": int(
            any(token in name for token in ("uefa euro", "copa america", "africa cup", "asian cup", "gold cup"))
        ),
        "is_qualifier": int("qualification" in name or "qualifier" in name),
        "is_friendly": int("friendly" in name),
    }


def goal_multiplier(home_score: float, away_score: float) -> float:
    diff = abs(float(home_score) - float(away_score))
    if diff <= 1:
        return 1.0
    if diff == 2:
        return 1.5
    return (11.0 + diff) / 8.0


def result_value(home_score: float, away_score: float) -> float:
    if home_score > away_score:
        return 1.0
    if home_score < away_score:
        return 0.0
    return 0.5


def result_label(home_score: float, away_score: float) -> str:
    if home_score > away_score:
        return "H"
    if home_score < away_score:
        return "A"
    return "D"


def average_deque(values: deque[float], default: float) -> float:
    if not values:
        return default
    return float(sum(values) / len(values))


def make_features(
    memory: TeamMemory,
    home: str,
    away: str,
    neutral: bool,
    tournament: str,
    home_advantage: int | None = None,
) -> dict[str, float]:
    home = normalize_team_name(home)
    away = normalize_team_name(away)
    if home_advantage is None:
        home_advantage = int(not neutral)

    home_elo = float(memory.elo[home])
    away_elo = float(memory.elo[away])
    raw_diff = home_elo - away_elo
    effective_diff = raw_diff + (HOME_ADVANTAGE_ELO * home_advantage)
    home_recent_points = average_deque(memory.recent_points[home], 1.0)
    away_recent_points = average_deque(memory.recent_points[away], 1.0)
    home_recent_gd = average_deque(memory.recent_gd[home], 0.0)
    away_recent_gd = average_deque(memory.recent_gd[away], 0.0)

    features = {
        "elo_diff": effective_diff,
        "raw_elo_diff": raw_diff,
        "abs_elo_diff": abs(raw_diff),
        "home_elo": home_elo,
        "away_elo": away_elo,
        "neutral": int(neutral),
        "home_advantage": int(home_advantage),
        "home_recent_points": home_recent_points,
        "away_recent_points": away_recent_points,
        "recent_points_diff": home_recent_points - away_recent_points,
        "home_recent_gd": home_recent_gd,
        "away_recent_gd": away_recent_gd,
        "recent_gd_diff": home_recent_gd - away_recent_gd,
    }
    features.update(tournament_flags(tournament))
    return features


def update_memory(
    memory: TeamMemory,
    home: str,
    away: str,
    home_score: float,
    away_score: float,
    neutral: bool,
    tournament: str,
) -> None:
    home_elo = float(memory.elo[home])
    away_elo = float(memory.elo[away])
    home_advantage = 0.0 if neutral else HOME_ADVANTAGE_ELO
    expected_home = 1.0 / (1.0 + 10.0 ** (-((home_elo + home_advantage) - away_elo) / 400.0))
    actual_home = result_value(home_score, away_score)
    change = tournament_weight(tournament) * goal_multiplier(home_score, away_score) * (actual_home - expected_home)

    memory.elo[home] = home_elo + change
    memory.elo[away] = away_elo - change

    if home_score > away_score:
        home_points, away_points = 3.0, 0.0
    elif home_score < away_score:
        home_points, away_points = 0.0, 3.0
    else:
        home_points, away_points = 1.0, 1.0

    memory.recent_points[home].append(home_points)
    memory.recent_points[away].append(away_points)
    memory.recent_gd[home].append(float(home_score - away_score))
    memory.recent_gd[away].append(float(away_score - home_score))


def build_training_frame(
    results: pd.DataFrame, training_start: pd.Timestamp
) -> tuple[pd.DataFrame, TeamMemory]:
    memory = TeamMemory(
        elo=defaultdict(lambda: DEFAULT_ELO),
        recent_points=defaultdict(lambda: deque(maxlen=RECENT_WINDOW)),
        recent_gd=defaultdict(lambda: deque(maxlen=RECENT_WINDOW)),
    )

    rows: list[dict[str, Any]] = []
    for match in results.sort_values("date").itertuples(index=False):
        home = normalize_team_name(match.home_team)
        away = normalize_team_name(match.away_team)
        home_score = float(match.home_score)
        away_score = float(match.away_score)
        neutral = bool(match.neutral)
        tournament = str(match.tournament)

        if pd.Timestamp(match.date) >= training_start:
            row = make_features(memory, home, away, neutral, tournament)
            row.update(
                {
                    "date": pd.Timestamp(match.date),
                    "home_team": home,
                    "away_team": away,
                    "home_score": home_score,
                    "away_score": away_score,
                    "result": result_label(home_score, away_score),
                }
            )
            rows.append(row)

        update_memory(memory, home, away, home_score, away_score, neutral, tournament)

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError("No training rows were produced. Check the training date and data sources.")
    return frame.reset_index(drop=True), memory


def recency_weights(dates: pd.Series, as_of: pd.Timestamp, half_life_years: float = 6.0) -> np.ndarray:
    days = (as_of - pd.to_datetime(dates)).dt.days.clip(lower=0).to_numpy(dtype=float)
    half_life_days = 365.25 * half_life_years
    return 0.25 + np.exp(-days / half_life_days)


def fit_models(frame: pd.DataFrame, memory: TeamMemory, as_of: pd.Timestamp) -> TrainedModel:
    x = frame[FEATURE_COLUMNS]
    weights = recency_weights(frame["date"], as_of)

    classifier = Pipeline(
        [
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )
    classifier.fit(x, frame["result"], model__sample_weight=weights)

    home_goal_model = Pipeline(
        [
            ("scale", StandardScaler()),
            ("model", PoissonRegressor(alpha=0.001, max_iter=1000)),
        ]
    )
    away_goal_model = Pipeline(
        [
            ("scale", StandardScaler()),
            ("model", PoissonRegressor(alpha=0.001, max_iter=1000)),
        ]
    )
    home_goal_model.fit(x, frame["home_score"], model__sample_weight=weights)
    away_goal_model.fit(x, frame["away_score"], model__sample_weight=weights)

    return TrainedModel(
        classifier=classifier,
        home_goal_model=home_goal_model,
        away_goal_model=away_goal_model,
        team_memory=memory,
        prediction_cache={},
    )


def validate_classifier(frame: pd.DataFrame, as_of: pd.Timestamp) -> dict[str, float]:
    split = int(len(frame) * 0.8)
    if split < 100 or len(frame) - split < 100:
        return {"accuracy": float("nan"), "log_loss": float("nan")}

    train = frame.iloc[:split]
    test = frame.iloc[split:]
    weights = recency_weights(train["date"], as_of)
    classifier = Pipeline(
        [
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )
    classifier.fit(train[FEATURE_COLUMNS], train["result"], model__sample_weight=weights)
    predicted = classifier.predict(test[FEATURE_COLUMNS])
    probabilities = classifier.predict_proba(test[FEATURE_COLUMNS])
    return {
        "accuracy": float(accuracy_score(test["result"], predicted)),
        "log_loss": float(log_loss(test["result"], probabilities, labels=classifier.classes_)),
    }


def predict_match(
    model: TrainedModel,
    home: str,
    away: str,
    neutral: bool = True,
    tournament: str = "FIFA World Cup",
    home_advantage: int | None = None,
) -> MatchPrediction:
    home = normalize_team_name(home)
    away = normalize_team_name(away)
    if home_advantage is None:
        home_advantage = int(not neutral)
    cache_key = (home, away, bool(neutral), int(home_advantage), tournament)
    if cache_key in model.prediction_cache:
        return model.prediction_cache[cache_key]

    features = make_features(model.team_memory, home, away, neutral, tournament, home_advantage)
    x = pd.DataFrame([features], columns=FEATURE_COLUMNS)
    class_probs = dict(zip(model.classifier.classes_, model.classifier.predict_proba(x)[0]))
    home_xg = float(np.clip(model.home_goal_model.predict(x)[0], 0.05, 6.5))
    away_xg = float(np.clip(model.away_goal_model.predict(x)[0], 0.05, 6.5))
    prediction = MatchPrediction(
        home=home,
        away=away,
        home_win_prob=float(class_probs.get("H", 0.0)),
        draw_prob=float(class_probs.get("D", 0.0)),
        away_win_prob=float(class_probs.get("A", 0.0)),
        home_xg=home_xg,
        away_xg=away_xg,
    )
    model.prediction_cache[cache_key] = prediction
    return prediction


def sample_score(
    model: TrainedModel,
    rng: np.random.Generator,
    home: str,
    away: str,
    neutral: bool = True,
    home_advantage: int | None = None,
) -> tuple[int, int]:
    prediction = predict_match(model, home, away, neutral, "FIFA World Cup", home_advantage)
    home_goals = int(min(rng.poisson(prediction.home_xg), 10))
    away_goals = int(min(rng.poisson(prediction.away_xg), 10))
    return home_goals, away_goals


def knockout_winner(
    model: TrainedModel,
    rng: np.random.Generator,
    home: str,
    away: str,
) -> str:
    home_goals, away_goals = sample_score(model, rng, home, away, neutral=True, home_advantage=0)
    if home_goals > away_goals:
        return home
    if away_goals > home_goals:
        return away

    prediction = predict_match(model, home, away, neutral=True, tournament="FIFA World Cup", home_advantage=0)
    decisive_total = prediction.home_win_prob + prediction.away_win_prob
    model_prob = 0.5 if decisive_total == 0 else prediction.home_win_prob / decisive_total
    home_elo = model.team_memory.elo[home]
    away_elo = model.team_memory.elo[away]
    elo_prob = 1.0 / (1.0 + 10.0 ** (-(home_elo - away_elo) / 400.0))
    home_advances_prob = (0.7 * model_prob) + (0.3 * elo_prob)
    return home if rng.random() < home_advances_prob else away


def empty_group_stats(groups: dict[str, list[str]]) -> dict[str, dict[str, dict[str, float]]]:
    return {
        group: {
            team: {"mp": 0.0, "w": 0.0, "d": 0.0, "l": 0.0, "gf": 0.0, "ga": 0.0, "gd": 0.0, "pts": 0.0}
            for team in teams
        }
        for group, teams in groups.items()
    }


def apply_group_result(
    stats: dict[str, dict[str, dict[str, float]]],
    group: str,
    home: str,
    away: str,
    home_goals: int,
    away_goals: int,
) -> None:
    home_row = stats[group][home]
    away_row = stats[group][away]
    home_row["mp"] += 1
    away_row["mp"] += 1
    home_row["gf"] += home_goals
    home_row["ga"] += away_goals
    away_row["gf"] += away_goals
    away_row["ga"] += home_goals
    home_row["gd"] = home_row["gf"] - home_row["ga"]
    away_row["gd"] = away_row["gf"] - away_row["ga"]

    if home_goals > away_goals:
        home_row["w"] += 1
        away_row["l"] += 1
        home_row["pts"] += 3
    elif home_goals < away_goals:
        away_row["w"] += 1
        home_row["l"] += 1
        away_row["pts"] += 3
    else:
        home_row["d"] += 1
        away_row["d"] += 1
        home_row["pts"] += 1
        away_row["pts"] += 1


def rank_group(
    group_stats: dict[str, dict[str, float]],
    model: TrainedModel,
    rng: np.random.Generator,
) -> list[str]:
    return sorted(
        group_stats.keys(),
        key=lambda team: (
            group_stats[team]["pts"],
            group_stats[team]["gd"],
            group_stats[team]["gf"],
            group_stats[team]["w"],
            model.team_memory.elo[team],
            rng.random(),
        ),
        reverse=True,
    )


def rank_third_place_teams(
    rankings: dict[str, list[str]],
    stats: dict[str, dict[str, dict[str, float]]],
    model: TrainedModel,
    rng: np.random.Generator,
) -> list[tuple[str, str]]:
    thirds = [(group, ranking[2]) for group, ranking in rankings.items()]
    return sorted(
        thirds,
        key=lambda item: (
            stats[item[0]][item[1]]["pts"],
            stats[item[0]][item[1]]["gd"],
            stats[item[0]][item[1]]["gf"],
            stats[item[0]][item[1]]["w"],
            model.team_memory.elo[item[1]],
            rng.random(),
        ),
        reverse=True,
    )


def assign_third_place_slots(
    advancing_groups: set[str],
    rng: np.random.Generator,
) -> dict[int, str]:
    third_slots = {
        match_id: set(slot[1][1:])
        for match_id, slot in R32_MATCHES.items()
        if slot[1].startswith("3")
    }
    ordered_slots = sorted(third_slots, key=lambda match_id: len(third_slots[match_id] & advancing_groups))
    assignment: dict[int, str] = {}
    remaining = set(advancing_groups)

    def backtrack(index: int) -> bool:
        if index == len(ordered_slots):
            return True
        match_id = ordered_slots[index]
        options = list(third_slots[match_id] & remaining)
        rng.shuffle(options)
        for group in options:
            assignment[match_id] = group
            remaining.remove(group)
            if backtrack(index + 1):
                return True
            remaining.add(group)
            assignment.pop(match_id, None)
        return False

    if not backtrack(0):
        raise RuntimeError(f"Could not assign third-place slots for groups {sorted(advancing_groups)}")
    return assignment


def resolve_slot(
    slot: str,
    rankings: dict[str, list[str]],
    third_assignments: dict[int, str],
    match_id: int,
) -> str:
    if slot.startswith("3"):
        return rankings[third_assignments[match_id]][2]
    rank = int(slot[0]) - 1
    group = slot[1]
    return rankings[group][rank]


def simulate_once(
    model: TrainedModel,
    world_cup: WorldCupData,
    rng: np.random.Generator,
    as_of: pd.Timestamp,
) -> dict[str, Any]:
    stats = empty_group_stats(world_cup.groups)

    group_games = world_cup.games[world_cup.games["type"].eq("group")].sort_values("id")
    for game in group_games.itertuples(index=False):
        group = str(game.group)
        home = normalize_team_name(game.home_team)
        away = normalize_team_name(game.away_team)
        use_real_result = bool(game.finished) and pd.Timestamp(game.date) <= as_of + pd.Timedelta(days=1)
        if use_real_result:
            home_goals = int(game.home_score)
            away_goals = int(game.away_score)
        else:
            home_advantage = int(home in HOST_TEAMS)
            neutral = not bool(home_advantage)
            home_goals, away_goals = sample_score(model, rng, home, away, neutral=neutral, home_advantage=home_advantage)
        apply_group_result(stats, group, home, away, home_goals, away_goals)

    rankings = {group: rank_group(group_stats, model, rng) for group, group_stats in stats.items()}
    third_rankings = rank_third_place_teams(rankings, stats, model, rng)
    advancing_third_groups = {group for group, _team in third_rankings[:8]}
    third_assignments = assign_third_place_slots(advancing_third_groups, rng)

    winners: dict[int, str] = {}
    stage_teams: dict[str, set[str]] = {
        "round_of_32": set(),
        "round_of_16": set(),
        "quarterfinal": set(),
        "semifinal": set(),
        "final": set(),
    }

    for match_id, slots in R32_MATCHES.items():
        home = resolve_slot(slots[0], rankings, third_assignments, match_id)
        away = resolve_slot(slots[1], rankings, third_assignments, match_id)
        stage_teams["round_of_32"].update([home, away])
        winners[match_id] = knockout_winner(model, rng, home, away)

    for match_id, previous in R16_MATCHES.items():
        home, away = winners[previous[0]], winners[previous[1]]
        stage_teams["round_of_16"].update([home, away])
        winners[match_id] = knockout_winner(model, rng, home, away)

    for match_id, previous in QF_MATCHES.items():
        home, away = winners[previous[0]], winners[previous[1]]
        stage_teams["quarterfinal"].update([home, away])
        winners[match_id] = knockout_winner(model, rng, home, away)

    for match_id, previous in SF_MATCHES.items():
        home, away = winners[previous[0]], winners[previous[1]]
        stage_teams["semifinal"].update([home, away])
        winners[match_id] = knockout_winner(model, rng, home, away)

    home, away = winners[FINAL_MATCH[0]], winners[FINAL_MATCH[1]]
    stage_teams["final"].update([home, away])
    champion = knockout_winner(model, rng, home, away)
    runner_up = away if champion == home else home
    return {"champion": champion, "runner_up": runner_up, "stage_teams": stage_teams}


def simulate_tournament(
    model: TrainedModel,
    world_cup: WorldCupData,
    simulations: int,
    seed: int,
    as_of: pd.Timestamp,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    teams = sorted(world_cup.teams["team"].unique())
    counters = {
        "round_of_32": Counter(),
        "round_of_16": Counter(),
        "quarterfinal": Counter(),
        "semifinal": Counter(),
        "final": Counter(),
        "runner_up": Counter(),
        "champion": Counter(),
    }

    for _ in range(simulations):
        result = simulate_once(model, world_cup, rng, as_of)
        counters["champion"][result["champion"]] += 1
        counters["runner_up"][result["runner_up"]] += 1
        for stage, stage_teams in result["stage_teams"].items():
            for team in stage_teams:
                counters[stage][team] += 1

    rows = []
    for team in teams:
        rows.append(
            {
                "team": team,
                "group": world_cup.teams.loc[world_cup.teams["team"].eq(team), "group"].iloc[0],
                "round_of_32_prob": counters["round_of_32"][team] / simulations,
                "round_of_16_prob": counters["round_of_16"][team] / simulations,
                "quarterfinal_prob": counters["quarterfinal"][team] / simulations,
                "semifinal_prob": counters["semifinal"][team] / simulations,
                "final_prob": counters["final"][team] / simulations,
                "runner_up_prob": counters["runner_up"][team] / simulations,
                "champion_prob": counters["champion"][team] / simulations,
                "current_elo": model.team_memory.elo[team],
            }
        )
    return pd.DataFrame(rows).sort_values(["champion_prob", "final_prob"], ascending=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict the 2026 FIFA World Cup winner with historical match data, live tournament state, and Monte Carlo simulation."
    )
    parser.add_argument("--sims", type=int, default=5000, help="Number of Monte Carlo tournament simulations.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible simulations.")
    parser.add_argument(
        "--as-of",
        default=date.today().isoformat(),
        help="Use match results through this date. Default: today's local date.",
    )
    parser.add_argument(
        "--training-start",
        default="1994-01-01",
        help="Start date for supervised training rows. Earlier matches still warm up Elo.",
    )
    parser.add_argument(
        "--output",
        default="predictions_2026_world_cup.csv",
        help="CSV path for team-level tournament probabilities.",
    )
    parser.add_argument("--top", type=int, default=12, help="How many contenders to print.")
    parser.add_argument(
        "--cache-dir",
        default="data/cache",
        help="Directory for cached source data. Cached data is used if a live fetch fails.",
    )
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args()
    as_of = pd.Timestamp(datetime.strptime(args.as_of, "%Y-%m-%d").date())
    training_start = pd.Timestamp(datetime.strptime(args.training_start, "%Y-%m-%d").date())
    cache_dir = Path(args.cache_dir)
    if args.sims <= 0:
        raise ValueError("--sims must be positive.")

    print("Fetching historical results and current 2026 World Cup feed...")
    historical = fetch_historical_results(cache_dir)
    world_cup = fetch_world_cup_data(cache_dir)
    combined_results, api_finished_count = combine_training_results(historical, world_cup.games, as_of)

    print("Engineering features and fitting models...")
    frame, memory = build_training_frame(combined_results, training_start)
    validation = validate_classifier(frame, as_of)
    model = fit_models(frame, memory, as_of)

    print(f"Running {args.sims:,} Monte Carlo simulations...")
    probabilities = simulate_tournament(model, world_cup, args.sims, args.seed, as_of)
    output = Path(args.output)
    probabilities.to_csv(output, index=False)

    finished_feed_matches = int(world_cup.games[world_cup.games["finished"] & world_cup.games["type"].eq("group")].shape[0])
    print()
    print(f"Data as of: {as_of.date().isoformat()}")
    print(f"Training matches: {len(frame):,} since {training_start.date().isoformat()}")
    print(f"Current World Cup finished group matches from API: {api_finished_count} used for training")
    print(f"Current World Cup finished group matches visible in feed: {finished_feed_matches}")
    print(f"Temporal holdout classifier accuracy: {validation['accuracy']:.3f}")
    print(f"Temporal holdout classifier log loss: {validation['log_loss']:.3f}")
    print()
    print("Top projected champions:")
    display = probabilities.head(args.top).copy()
    for column in [
        "round_of_32_prob",
        "round_of_16_prob",
        "quarterfinal_prob",
        "semifinal_prob",
        "final_prob",
        "runner_up_prob",
        "champion_prob",
    ]:
        display[column] = (display[column] * 100).map(lambda value: f"{value:5.2f}%")
    display["current_elo"] = display["current_elo"].map(lambda value: f"{value:7.1f}")
    print(display.to_string(index=False))
    print()
    print(f"Saved full probabilities to {output.resolve()}")


if __name__ == "__main__":
    main()
