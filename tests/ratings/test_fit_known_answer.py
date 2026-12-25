"""Known-answer fits through the public coefficient fit: a fit that silently stops computing fails here, in seconds.

Every fitted term of a rating is learned by ``PredictedPerformanceOptimizer.optimize`` (the replayed, compiled
search the orchestrator's tuner runs). Each case below generates a small synthetic league whose outcomes carry
known effects (an opposing defense, home court, playoffs, a league environment), fits the terms once from a
neutral seed of 0, and checks the three ways a fit breaks silently:

- a dead or frozen term: every free coefficient leaves its seed with the generating effect's sign (and its size
  where the rating dynamics leave it identified), and the replayed loss falls;
- a term dropped between the fit and the published rating: the fitted generator's own published predictions
  score the loss the search reported, so the compiled predictor that publishes reads every term the search did;
- fit vs predict parity on the published path as a whole, by the same comparison.

db5c5cd (0.13.35) failed both log-target cases: its first per-standard-deviation step left the feasible region,
L-BFGS-B could not backtrack from the infinite loss and returned its start, so every free term stayed exactly 0.0
(NBA 3PA per usage shipped with opponent_team_rating, is_home and is_playoffs dead). The previous release learned
them. The fix is the per-configuration switch backtrack_infeasible (default off reproduces db5c5cd's output), so
the log-target cases fit with it on, as a rating adopting it does; with it off, a search stuck at its start raises.
"""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import mean_poisson_deviance

from spforge.data_structures import ColumnNames
from spforge.ratings import PlayerPerformanceRatingGenerator, PredictedPerformanceOptimizer

N_TEAMS, PER_TEAM, N_DAYS, EVENTS = 8, 4, 64, 20
HOME, PLAYOFFS = math.log(1.08), math.log(0.9)
COLUMNS = ColumnNames(
    player_id="pid",
    team_id="tid",
    match_id="mid",
    start_date="dt",
    participation_weight="pw",
    projected_participation_weight="ppw",
    defense_participation_weight="dpw",
    projected_defense_participation_weight="pdpw",
)


def _league() -> pl.DataFrame:
    """A per-event rate: player skill x opposing defense x home x playoffs x league environment (log effects)."""
    rng = np.random.default_rng(7)
    skill = rng.normal(math.log(0.3), 0.25, (N_TEAMS, PER_TEAM))
    defense = rng.normal(0.0, 0.25, N_TEAMS)
    rows = []
    for day in range(N_DAYS):
        order = rng.permutation(N_TEAMS)
        for game, (a, b) in enumerate(zip(order[::2], order[1::2], strict=True)):
            # Drawn per game, so no term is confounded with the ratings' drift over the season.
            environment = float(rng.normal(0.0, 0.15))
            playoffs = float(rng.random() < 0.2)
            for team, opponent, home in ((a, b, 1.0), (b, a, 0.0)):
                for player in range(PER_TEAM):
                    log_rate = (
                        skill[team, player]
                        + defense[opponent]
                        + HOME * home
                        + PLAYOFFS * playoffs
                        + environment
                    )
                    value = max(rng.binomial(EVENTS, min(math.exp(log_rate), 0.95)) / EVENTS, 0.01)
                    rows.append(
                        {
                            "pid": f"T{team}P{player}",
                            "tid": f"T{team}",
                            "mid": f"M{day}_{game}",
                            "dt": (date(2024, 1, 1) + timedelta(days=day)).isoformat(),
                            "perf": value,
                            "perf_against": value,
                            "pw": float(EVENTS),
                            "ppw": float(EVENTS),
                            "dpw": 1.0,
                            "pdpw": 1.0,
                            "is_home": home,
                            "is_playoffs": playoffs,
                            "environment": environment,
                        }
                    )
    return pl.DataFrame(rows)


LEAGUE = _league()

# Each case is a production rating shape. A bound holds each generated effect (log scale: HOME, PLAYOFFS and the
# environment's 1.0; the linear target sees them times the ~0.3 rate) with room for sampling error. The opponent
# term shares its signal with the defense ratings, so only its sign is identified. 2048 rows: the rarest term
# (playoffs, a fifth of the games) is identified at that size, and each fit still takes well under a second.
CASES = {
    # NBA 3PA per usage: log target, split ratings, no intercept, precision update (the db5c5cd break).
    "log_split_precision": dict(
        generator=dict(
            target_model="log",
            use_off_def_split=True,
            defense_performance_column="perf_against",
            rating_change_multiplier_offense=0.19,
            rating_change_multiplier_defense=0.02,
            offense_update_prior_strength=20.0,
            confidence_weight=0.0,
            confidence_days_ago_multiplier=0.0,
            confidence_max_sum=2000.0,
            scale_participation_weights=False,
            auto_scale_participation_weights=False,
        ),
        fit=dict(loss="weighted_mse", fit_intercept=False, backtrack_infeasible=True),
        bounds={
            "opponent_team_rating": (-8.0, -0.5),
            "is_home": (0.04, 0.12),
            "is_playoffs": (-0.16, -0.05),
            "environment": (0.6, 1.3),
        },
    ),
    # Rate ratings fitted on the binomial loss (block, turnover rates): log target, split, no intercept.
    "log_split_binomial": dict(
        generator=dict(
            target_model="log",
            use_off_def_split=True,
            defense_performance_column="perf_against",
            rating_change_multiplier_offense=0.05,
            rating_change_multiplier_defense=0.02,
            scale_participation_weights=False,
            auto_scale_participation_weights=False,
        ),
        fit=dict(loss="binomial", fit_intercept=False, backtrack_infeasible=True),
        bounds={
            "opponent_team_rating": (-8.0, -0.5),
            "is_home": (0.04, 0.12),
            "is_playoffs": (-0.16, -0.05),
            "environment": (0.5, 1.3),
        },
    ),
    # Count rates per exposure fitted on the Poisson deviance: the binomial case's shape and bounds.
    "log_split_poisson": dict(
        generator=dict(
            target_model="log",
            use_off_def_split=True,
            defense_performance_column="perf_against",
            rating_change_multiplier_offense=0.05,
            rating_change_multiplier_defense=0.02,
            scale_participation_weights=False,
            auto_scale_participation_weights=False,
        ),
        fit=dict(loss="poisson", fit_intercept=False, backtrack_infeasible=True),
        bounds={
            "opponent_team_rating": (-8.0, -0.5),
            "is_home": (0.04, 0.12),
            "is_playoffs": (-0.16, -0.05),
            "environment": (0.5, 1.3),
        },
    ),
    # Shared-budget usage shape: log target, unsplit, structural team_rating=-1.0 centered via center_held_terms.
    "log_unsplit_team_budget_rate": dict(
        generator=dict(
            target_model="log",
            use_off_def_split=False,
            rating_change_multiplier_offense=0.05,
            scale_participation_weights=False,
            auto_scale_participation_weights=False,
            team_rate=True,
            team_budget_rate=True,
            arithmetic_log_step=True,
        ),
        fixed_coefficients={"team_rating": -1.0},
        fit=dict(
            loss="poisson",
            fit_intercept=False,
            center_column_terms=True,
            center_held_terms=["team_rating"],
            backtrack_infeasible=True,
        ),
        bounds={
            "is_home": (0.04, 0.12),
            "is_playoffs": (-0.16, -0.05),
            "environment": (0.5, 1.3),
        },
    ),
    # Shooting success shape: linear target, one rating per player, a fitted intercept.
    "linear_unsplit_intercept": dict(
        generator=dict(
            target_model="linear",
            use_off_def_split=False,
            rating_change_multiplier_offense=0.05,
            scale_participation_weights=True,
            auto_scale_participation_weights=False,
        ),
        fit=dict(loss="weighted_mse", fit_intercept=True),
        bounds={
            "opponent_team_rating": (-5.0, -0.3),
            "is_home": (0.01, 0.04),
            "is_playoffs": (-0.05, -0.01),
            "environment": (0.12, 0.4),
        },
    ),
}


def _published_loss(
    generator: PlayerPerformanceRatingGenerator, df: pl.DataFrame, loss: str
) -> float:
    """The fit's loss, scored on the predictions the fitted generator itself publishes for the same rows."""
    prediction = generator.fit_transform(df)["player_predicted_performance_perf"].to_numpy()
    target, weights = df["perf"].to_numpy(), df["pw"].to_numpy()
    if loss == "weighted_mse":
        return float(np.average((prediction - target) ** 2, weights=weights))
    if loss == "poisson":
        return float(mean_poisson_deviance(target, prediction, sample_weight=weights))
    prediction = np.clip(prediction, 1e-12, 1.0 - 1e-12)
    log_likelihood = target * np.log(prediction) + (1.0 - target) * np.log(1.0 - prediction)
    return float(-np.average(log_likelihood, weights=weights))


def _generator(spec: dict) -> PlayerPerformanceRatingGenerator:
    return PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=COLUMNS,
        performance_predictor="difference",
        performance_coefficients={
            "player_rating": 1.0,
            **spec.get("fixed_coefficients", {}),
            **dict.fromkeys(spec["bounds"], 0.0),
        },
        intercept=0.0,
        reference_rating=float("nan"),
        requires_centered_target_mean=False,
        non_predictor_features_out=["player_predicted_performance"],
        **spec["generator"],
    )


@pytest.mark.parametrize("case", sorted(CASES))
def test_fit_recovers_every_known_term_and_publishes_what_it_fit(case):
    spec = CASES[case]
    terms = list(spec["bounds"])

    result = PredictedPerformanceOptimizer(
        rating_generator=_generator(spec), fit_features=terms, replay_workers=1, **spec["fit"]
    ).optimize(LEAGUE)

    for term, (low, high) in spec["bounds"].items():
        assert low <= result.coefficients[term] <= high, (term, result.coefficients)
    assert result.loss_history[-1] < (1.0 - 1e-3) * result.loss_history[0], result.loss_history
    assert _published_loss(result.rating_generator, LEAGUE, spec["fit"]["loss"]) == pytest.approx(
        result.loss_history[-1], rel=1e-6
    )


def test_fit_refuses_a_search_stuck_at_its_start_without_backtracking():
    """db5c5cd's input with backtrack_infeasible at its default (off): the search meets an infeasible replay and
    cannot leave its start, so the fit raises instead of returning every term at its seed."""
    spec = CASES["log_split_precision"]
    fit = {key: value for key, value in spec["fit"].items() if key != "backtrack_infeasible"}

    with pytest.raises(ValueError, match="stopped at its start"):
        PredictedPerformanceOptimizer(
            rating_generator=_generator(spec),
            fit_features=list(spec["bounds"]),
            replay_workers=1,
            **fit,
        ).optimize(LEAGUE)
