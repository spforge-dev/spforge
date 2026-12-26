# Tuning a rating

You now have a rating with many settings. You should not pick them by hand, and you do
not have to.

## How tuning works

The tuner takes your rating, a **training** period and a later **validation** period. In
each trial it:

1. picks values for the behaviour settings (update speed, confidence, ...);
2. fits the [weights of the expectation](how-it-learns.md#two-kinds-of-numbers) on the
   training period;
3. runs the rating through the validation period match by match and scores how well each
   expectation predicted what happened. Every match is predicted before it is seen,
   as it would be live.

It keeps the trial with the lowest error. So the tuner judges the rating on exactly
what you will use it for: predicting the next match.

```python exec="true" session="tune"
import pandas as pd
import polars as pl
import optuna

from examples import get_sub_sample_nba_data
from spforge.data_structures import ColumnNames

optuna.logging.set_verbosity(optuna.logging.ERROR)

df = get_sub_sample_nba_data(as_polars=True, as_pandas=False)
df = df.sort("start_date", "game_id", "team_id", "player_id").with_columns(
    pl.col("minutes").shift(1).rolling_mean(10, min_samples=1)
    .over("player_id").fill_null(12).alias("expected_minutes")
).filter(pl.col("minutes") > 0).with_columns(
    (pl.col("minutes") / 48).clip(0, 1).alias("minutes_share"),
    (pl.col("expected_minutes") / 48).clip(0.02, 1).alias("expected_minutes_share"),
    (pl.col("points") / pl.col("minutes")).clip(0, 1.5).alias("points_per_minute"),
    (pl.col("location") == "home").cast(pl.Float64).alias("is_home"),
    pl.lit(1.0).alias("games"),
)
dates = df["start_date"].unique().sort()
early_df = df.filter(pl.col("start_date") < dates[len(dates) // 5])
history_df = df.filter((pl.col("start_date") >= dates[len(dates) // 5]) & (pl.col("start_date") < dates[-3]))
upcoming_df = df.filter(pl.col("start_date") >= dates[-3])
train_df = df.filter(pl.col("start_date") < dates[int(len(dates) * 0.7)])
validation_df = df.filter(pl.col("start_date") >= dates[int(len(dates) * 0.7)])
column_names = ColumnNames(
    team_id="team_id", match_id="game_id", start_date="start_date", player_id="player_id",
    participation_weight="minutes_share",
    projected_participation_weight="expected_minutes_share",
)
from spforge.ratings import (
    PlayerPerformanceRatingGenerator,
    RatingKnownFeatures,
    RatingUnknownFeatures,
)
```

```python exec="true" session="tune" source="above" result="text"
from spforge.hyperparameter_tuning import PerformanceRatingTuner

rating = PlayerPerformanceRatingGenerator(
    performance_column="points_per_minute",
    target_model="log1p",
    use_off_def_split=False,
    rating_change_multiplier_offense=0.05,   # a starting guess
    performance_coefficients={"player_rating": 1.0, "opponent_team_rating": 0.0},
    column_names=column_names,
)

result = PerformanceRatingTuner(
    rating,
    fit_features=["opponent_team_rating"],   # the weights to fit; the rating's own stays 1
    n_trials=15,
    show_progress_bar=False,
).optimize(train_df, validation_df)

print(result.best_rating_params)   # the behaviour it chose
print(result.best_coefficients)    # the weights it fitted
```

`result.best_rating_generator` is a rating with those settings, ready for
`fit_transform` on your full history.

## Which weights are fitted

`fit_features` lists the inputs whose weights the tuner fits, plus an intercept. Leave
`player_rating` out: its weight stays at 1, so the rating keeps the units of what you rate.
If you fit it too, the tuner can trade a tiny update speed against a huge weight, and the
rating stops meaning anything you can read.

## What to search

By default the tuner searches update speed, confidence, the least share of the update an
established player keeps (`min_rating_change_multiplier_ratio`) and how recently a player
must have played to count for a newcomer's start (`start_max_days_ago_league_entities`).
Add what your problem needs:

```python exec="true" session="tune" source="above"
from spforge.hyperparameter_tuning import ParamSpec

tuner = PerformanceRatingTuner(
    rating,
    param_search_space={
        "start_offense_league_quantile": ParamSpec("float", low=0.05, high=0.5),
        "start_newcomer_experience_games": ParamSpec("int", low=0, high=20),
    },
    fixed_params={"confidence_weight": 0.0},   # hold a setting
    exclude_params=["confidence_max_sum"],     # leave a setting out of the search
    fit_features=["opponent_team_rating"],
)
```

A good order to work in, from what matters most to least:

1. **What you rate.** Rate a rate and weight by participation ([What to rate](what-to-rate.md)).
2. **What the expectation knows.** Opponent, teammates, context ([Opponents](opponents-and-context.md)).
3. **Participation.** Actual for learning, expected for predicting ([Participation](before-the-match.md)).
4. **Speed and confidence.** In the default search.
5. **Newcomers and seasons.** Add them to the search when your errors are largest for
   new players or early in seasons.

## What "best" means

By default the tuner scores each player's expected performance against what they did.
You can change that:

| Option | Use it when |
|---|---|
| `validation_objective="team"` or `"game"` | You care about team totals, not individual players |
| `validation_loss="binomial"` | You rate a yes/no or a share |
| `validation_loss="poisson"` | You rate a count |
| `validation_scorer=...`, `validation_scorer_name=...` | You have your own measure |

## Common mistakes

- **Judging a rating only by the model on top.** First check the rating's own
  expectation against what happened. If that is off, fix the rating.
- **Building the expectation from actual participation.** It looks great in testing and
  fails live. Use projected participation.
- **Blaming new players first.** Check what you rate and what the expectation knows first.
  Only then look at [newcomer settings](new-players-and-seasons.md).

## Long searches

Pass `storage="sqlite:///study.db"` and a `study_name`. Run it again and it continues
where it stopped.
