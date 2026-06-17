# 2026 World Cup Winner Predictor

Small Python project that estimates each team's chance of winning the 2026 World Cup.

It does not train directly on past World Cup winners because there are too few tournaments for that to be useful. Instead, it trains match-level models on historical international results, then simulates the full 2026 tournament many times.

Historical match data comes from Mart Jurriaans' [`international_results`](https://github.com/martj42/international_results) dataset. Current 2026 teams, fixtures, and finished scores come from the `worldcup26.ir` API feed.

## How It Works

- `LogisticRegression` predicts win / draw / loss.
- `PoissonRegressor` estimates goals for each team.
- Monte Carlo simulation plays out groups, third-place qualification, knockouts, and the final.
- Finished 2026 matches are treated as real results; unplayed matches are simulated.

## Run

```powershell
python world_cup_2026_predictor.py --sims 5000 --seed 42 --as-of 2026-06-17
```

Full output is saved to:

```text
predictions_2026_world_cup.csv
```

Run more simulations for smoother probabilities:

```powershell
python world_cup_2026_predictor.py --sims 20000
```

## Notes

Source data is cached in `data/cache`.

It does not consider injuries, squads, lineups, tactics, betting odds, weather, referees, travel fatigue, or player-level expected-goals data. Treat the output as a statistical estimate, not a certainty.
