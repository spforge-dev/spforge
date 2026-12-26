from __future__ import annotations

import copy
import math

import numpy as np
import polars as pl
import pytest

from spforge.data_structures import ColumnNames
from spforge.ratings import (
    PlayerPerformanceRatingGenerator,
    PredictedPerformanceOptimizer,
    RatingKnownFeatures,
)
from spforge.ratings._compiled_performance_predictor import CompiledPerformancePredictor
from spforge.ratings.player_performance_predictor import PerformancePredictor


def _compiled(
    coefficients: dict[str, float],
    *,
    target_model: str = "log",
    intercept: float = -1.5,
    reference_rating: float = float("nan"),
) -> CompiledPerformancePredictor:
    predictor = PerformancePredictor(
        coefficients=dict(coefficients),
        intercept=intercept,
        reference_rating=reference_rating,
        target_model=target_model,
    )
    return CompiledPerformancePredictor.from_predictor(predictor, extra_features=[])


@pytest.mark.parametrize("team_coef", [-2.0, -1.0, -0.9646, -0.5, 0.0, 0.5])
def test_player_readable_rating_invariant_to_team_coefficient(team_coef: float) -> None:
    """A player's readable offense rating varies with the player's own rating on an average team,
    regardless of the team_rating coefficient (including exact cancellation team_rating=-1.0)."""
    intercept = -1.508749
    own_rating = -1.508749
    compiled = _compiled(
        {"player_rating": 1.0, "team_rating": team_coef},
        target_model="log",
        intercept=intercept,
    )
    ratings = np.array([-2.2, -1.508749, -1.0, float("nan")])
    readable = compiled.readable_ratings(
        ratings,
        opponent_rating=0.0,
        as_defense=False,
        own_rating=own_rating,
    )
    expected_scores = intercept + ratings[:3] + team_coef * own_rating
    np.testing.assert_allclose(readable[:3], np.exp(expected_scores), rtol=1e-12)
    assert math.isnan(readable[3])
    # Log-scale slope with respect to player_rating is 1.0 for every team_coef.
    slopes = np.diff(np.log(readable[:3])) / np.diff(ratings[:3])
    np.testing.assert_allclose(slopes, 1.0, rtol=1e-12)


@pytest.mark.parametrize("team_diff_coef", [0.012983059347510232, 9.016805837030264])
def test_pure_team_predictor_readable_rating_unchanged(team_diff_coef: float) -> None:
    """A pure team-rating predictor (no player_rating term, e.g. closing_line) keeps team_rating=rating."""
    compiled = _compiled(
        {"team_rating_diff": team_diff_coef},
        target_model="logistic",
        intercept=0.0,
    )
    ratings = np.array([-0.4, 0.0, 0.4])
    expected = 1.0 / (1.0 + np.exp(-team_diff_coef * ratings))
    for as_team in (False, True):
        readable = compiled.readable_ratings(
            ratings,
            opponent_rating=0.0,
            as_defense=False,
            own_rating=0.0,
            as_team=as_team,
        )
        np.testing.assert_allclose(readable, expected, rtol=1e-12)


def test_mixed_player_and_team_predictors_separate_player_and_team_outputs() -> None:
    """Predictors with both player and team terms evaluate player outputs on an average team
    and team outputs with team_rating=rating (preserving team_rating_projected)."""
    # LoL game_winner shape
    gw = _compiled(
        {
            "rating_difference": 1.0,
            "rating_diff_team_from_entity": 0.9453266521796464,
            "team_rating_diff": -0.5557035734988561,
        },
        target_model="logistic",
        intercept=0.0,
    )
    ratings = np.array([-1.0, 0.0, 1.0])
    player_gw = gw.readable_ratings(
        ratings, opponent_rating=0.0, as_defense=False, own_rating=0.0, as_team=False
    )
    team_gw = gw.readable_ratings(
        ratings, opponent_rating=0.0, as_defense=False, own_rating=0.0, as_team=True
    )
    np.testing.assert_allclose(
        player_gw, 1.0 / (1.0 + np.exp(-(1.0 - 0.9453266521796464) * ratings)), rtol=1e-12
    )
    np.testing.assert_allclose(
        team_gw, 1.0 / (1.0 + np.exp(-(1.0 - 0.5557035734988561) * ratings)), rtol=1e-12
    )

    # LoL total_kills shape
    tk = _compiled(
        {
            "rating_mean": 0.16265762659016764,
            "team_rating": 0.38979192830170417,
            "opponent_team_rating": 0.2774617189893105,
        },
        target_model="log",
        intercept=0.5,
    )
    player_tk = tk.readable_ratings(
        ratings, opponent_rating=0.0, as_defense=False, own_rating=0.0, as_team=False
    )
    team_tk = tk.readable_ratings(
        ratings, opponent_rating=0.0, as_defense=False, own_rating=0.0, as_team=True
    )
    np.testing.assert_allclose(
        np.log(player_tk), 0.5 + 0.5 * 0.16265762659016764 * ratings, rtol=1e-12
    )
    np.testing.assert_allclose(
        np.log(team_tk),
        0.5 + (0.5 * 0.16265762659016764 + 0.38979192830170417) * ratings,
        rtol=1e-12,
    )


def test_shared_budget_generator_publishes_varying_readable_ratings_and_inverts() -> None:
    """End-to-end NBA usage_per_possession shape (team_rating=-1.0, team_budget_rate=True):
    player_off_rating varies across players, matches future_transform, and round-trips through internal_ratings."""
    rng = np.random.default_rng(19)
    skills = {
        "p0": 0.36,
        "p1": 0.26,
        "p2": 0.20,
        "p3": 0.18,
        "p4": 0.34,
        "p5": 0.24,
        "p6": 0.22,
        "p7": 0.20,
    }
    teams = {"p0": "A", "p1": "A", "p2": "A", "p3": "A", "p4": "B", "p5": "B", "p6": "B", "p7": "B"}
    rows = []
    for day in range(1, 25):
        for pid, base in skills.items():
            noise = float(rng.normal(0.0, 0.015))
            rows.append(
                {
                    "pid": pid,
                    "tid": teams[pid],
                    "mid": f"g{day:02d}",
                    "dt": f"2025-01-{day:02d}",
                    "perf": max(0.05, base + noise),
                    "pw": 60.0,
                    "ppw": 30.0,
                    "is_home": 1.0 if teams[pid] == "A" else 0.0,
                }
            )
    df = pl.DataFrame(rows)
    history = df.filter(pl.col("mid") != "g24")
    future = df.filter(pl.col("mid") == "g24").drop("perf")

    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=ColumnNames(
            player_id="pid",
            team_id="tid",
            match_id="mid",
            start_date="dt",
            participation_weight="pw",
            projected_participation_weight="ppw",
        ),
        performance_predictor="difference",
        performance_coefficients={"player_rating": 1.0, "team_rating": -1.0, "is_home": 0.0},
        intercept=0.0,
        reference_rating=float("nan"),
        target_model="log",
        requires_centered_target_mean=False,
        use_off_def_split=False,
        rating_change_multiplier_offense=0.1,
        scale_participation_weights=False,
        auto_scale_participation_weights=False,
        arithmetic_log_step=True,
        team_rate=True,
        team_budget_rate=True,
        features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
        non_predictor_features_out=["player_expected_performance"],
    )
    fitted = (
        PredictedPerformanceOptimizer(
            rating_generator=gen,
            fit_features=["is_home"],
            loss="poisson",
            fit_intercept=False,
            center_column_terms=True,
            center_held_terms=["team_rating"],
            replay_workers=1,
        )
        .optimize(history)
        .rating_generator
    )
    fitted_for_full = copy.deepcopy(fitted)
    hist_out = fitted.fit_transform(history)
    fut_out = fitted.future_transform(future)
    full_out = fitted_for_full.fit_transform(df).filter(pl.col("mid") == "g24")

    vals = fut_out["player_off_rating_perf"].to_numpy()
    assert np.std(vals) > 0.03, f"expected varying readable player ratings, got std={np.std(vals)}"
    # Higher-usage players (p0, p4) strictly exceed lower-usage players (p3, p7).
    by_pid = dict(zip(fut_out["pid"].to_list(), vals.tolist(), strict=True))
    assert by_pid["p0"] > by_pid["p3"] + 0.05
    assert by_pid["p4"] > by_pid["p7"] + 0.05
    # Future-history parity.
    np.testing.assert_allclose(vals, full_out["player_off_rating_perf"].to_numpy(), rtol=1e-12)
    # internal_ratings round-trip no longer raises ValueError("The rating does not enter its readable output").
    internal = fitted.internal_ratings(vals, defense=False)
    assert np.all(np.isfinite(internal))
    assert np.std(internal) > 0.1
    # Also verify history output varied, not constant.
    assert hist_out["player_off_rating_perf"].n_unique() > 20
