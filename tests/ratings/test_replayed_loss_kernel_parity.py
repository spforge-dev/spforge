"""Parity and telemetry tests for the fused scalar and lockstep K-lane vectorized loss kernels."""

from __future__ import annotations

import copy
import math
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from spforge.data_structures import ColumnNames
from spforge.ratings import PlayerPerformanceRatingGenerator, PredictedPerformanceOptimizer


def _synthetic_league(
    *, n_days: int = 12, n_teams: int = 4, players_per_team: int = 4
) -> pl.DataFrame:
    rng = np.random.default_rng(20261208)
    rows: list[dict] = []
    for day in range(n_days):
        season = 2024 if day < n_days // 2 else 2025
        for game in range(n_teams // 2):
            t1 = (game * 2 + day) % n_teams
            t2 = (game * 2 + 1 + day) % n_teams
            if t1 == t2:
                t2 = (t2 + 1) % n_teams
            for side_idx, (team, opp) in enumerate(((t1, t2), (t2, t1))):
                is_home = 1.0 if side_idx == 0 else 0.0
                for p in range(players_per_team):
                    base_rate = (
                        0.25 + 0.05 * (p + 1) + 0.04 * is_home + 0.02 * (team - opp) / n_teams
                    )
                    rate = float(np.clip(base_rate + rng.normal(0.0, 0.06), 0.03, 0.95))
                    pw = float(rng.integers(2, 12))
                    rows.append(
                        {
                            "pid": f"T{team}P{p}",
                            "tid": f"T{team}",
                            "mid": f"M{day:02d}_{game}",
                            "dt": (date(2024, 1, 1) + timedelta(days=day * 2)).isoformat(),
                            "season": season,
                            "perf": rate,
                            "perf_against": float(
                                np.clip(1.0 - rate + rng.normal(0.0, 0.02), 0.03, 0.95)
                            ),
                            "pw": pw,
                            "ppw": pw,
                            "dpw": pw,
                            "pdpw": pw,
                            "is_home": is_home,
                            "ctx": float((p - 1.5) / 10.0),
                            "env": float(rng.normal(0.0, 0.05)),
                        }
                    )
    return pl.DataFrame(rows)


def _moving_leagues() -> pl.DataFrame:
    """Four seasons of three leagues that also meet each other, with several games
    a day; every season some players change league and some are new."""
    rng = np.random.default_rng(7)
    n_leagues, teams_per_league, players_per_team = 3, 2, 4
    n_teams = n_leagues * teams_per_league
    rosters = [[f"T{t}P{p}" for p in range(players_per_team)] for t in range(n_teams)]
    rows: list[dict] = []
    for season in range(4):
        if season:
            for p in range(2):
                moved = [roster[p] for roster in rosters]
                for t in range(n_teams):
                    rosters[t][p] = moved[(t + teams_per_league) % n_teams]
            for t in range(n_teams):
                rosters[t][3] = f"T{t}S{season}"
        for day in range(8):
            order = rng.permutation(n_teams)
            for game in range(n_teams // 2):
                sides = order[2 * game], order[2 * game + 1]
                for side, team in enumerate(sides):
                    # The last player joins mid-season; nobody else misses a game.
                    for p in range(players_per_team if day >= 3 else players_per_team - 1):
                        weight = float(rng.integers(2, 12))
                        rows.append(
                            {
                                "pid": rosters[team][p],
                                "tid": f"T{team}",
                                "lg": f"L{team // teams_per_league}",
                                "mid": f"M{season}{day}{game}",
                                "dt": (date(2020 + season, 1, 1) + timedelta(days=day)).isoformat(),
                                "season": season,
                                "perf": float(np.clip(rng.normal(0.4 + 0.05 * p, 0.1), 0.03, 0.95)),
                                "perf_against": float(np.clip(rng.normal(0.6, 0.1), 0.03, 0.95)),
                                "pw": weight,
                                "ppw": weight,
                                "dpw": weight,
                                "pdpw": weight,
                                "is_home": 1.0 - side,
                                "env": float(rng.normal(0.0, 0.05)),
                            }
                        )
    return pl.DataFrame(rows)


def _column_names(league: str | None = None) -> ColumnNames:
    return ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
        projected_participation_weight="ppw",
        defense_participation_weight="dpw",
        projected_defense_participation_weight="pdpw",
        league=league,
    )


@pytest.mark.parametrize(
    ("loss_name", "gen_kwargs", "terms", "expect_vectorized"),
    [
        (
            "weighted_mse",
            dict(
                target_model="linear",
                use_off_def_split=False,
                rating_change_multiplier_offense=0.05,
                scale_participation_weights=False,
                auto_scale_participation_weights=False,
            ),
            ["opponent_team_rating", "is_home", "env"],
            True,
        ),
        (
            "binomial",
            dict(
                target_model="linear",
                use_off_def_split=True,
                shared_defense_credit=True,
                defense_context_side="opponent",
                defense_prediction_uses_observed_team_mixture=True,
                defense_performance_column="perf_against",
                team_entity_prior_strength=20.0,
                team_entity_max_weight=100.0,
                team_entity_reversion_retention=0.85,
                rating_reversion_period_column="season",
                rating_reversion_count_column="pw",
                rating_reversion_retention=0.85,
                rating_reversion_defense_retention=0.85,
                rating_reversion_anchor="population",
                start_offense_use_league_quantile=True,
                start_offense_league_quantile=0.25,
                start_defense_use_league_quantile=True,
                start_defense_league_quantile=0.25,
                offense_update_prior_strength=15.0,
                rating_change_multiplier_offense=0.08,
                rating_change_multiplier_defense=0.04,
                scale_participation_weights=False,
                auto_scale_participation_weights=False,
            ),
            ["opponent_team_rating", "teammates_rating", "is_home", "env"],
            True,
        ),
        (
            "poisson",
            dict(
                target_model="log",
                use_off_def_split=True,
                defense_performance_column="perf_against",
                arithmetic_log_step=True,
                rating_change_multiplier_offense=0.05,
                rating_change_multiplier_defense=0.03,
                scale_participation_weights=False,
                auto_scale_participation_weights=False,
            ),
            ["opponent_team_rating", "is_home", "env"],
            True,
        ),
        (
            "binomial",
            dict(
                target_model="logistic",
                use_off_def_split=True,
                shared_defense_credit=True,
                defense_performance_column="perf_against",
                rating_reversion_period_column="season",
                rating_reversion_count_column="pw",
                rating_reversion_retention=0.8,
                rating_reversion_anchor="history",
                rating_change_multiplier_offense=0.06,
                rating_change_multiplier_defense=0.03,
                scale_participation_weights=False,
                auto_scale_participation_weights=False,
            ),
            ["opponent_team_rating", "is_home", "ctx"],
            True,
        ),
        (
            "weighted_mse",
            dict(
                target_model="log",
                use_off_def_split=True,
                defense_performance_column="perf_against",
                opponent_context_entity="ctx",
                opponent_context_entity_prior_strength=5.0,
                rating_change_multiplier_offense=0.06,
                rating_change_multiplier_defense=0.03,
                scale_participation_weights=False,
                auto_scale_participation_weights=False,
            ),
            ["opponent_team_rating", "opponent_context_state", "is_home", "env"],
            False,
        ),
    ],
)
def test_fused_and_vectorized_loss_parity_with_legacy(
    loss_name: str,
    gen_kwargs: dict,
    terms: list[str],
    expect_vectorized: bool,
) -> None:
    _assert_parity_with_legacy(
        _synthetic_league(), _column_names(), loss_name, gen_kwargs, terms, expect_vectorized
    )


@pytest.mark.parametrize("propagation", [0.0, 0.3])
@pytest.mark.parametrize("anchor", ["history", "population"])
@pytest.mark.parametrize("follows_current_league", [False, True])
def test_loss_parity_with_legacy_when_players_change_league(
    follows_current_league: bool, anchor: str, propagation: float
) -> None:
    league_shift = (
        {
            "rating_update_relation_mode": "league",
            "rating_update_propagation_strength": propagation,
        }
        if propagation
        else {}
    )
    _assert_parity_with_legacy(
        _moving_leagues(),
        _column_names(league="lg"),
        "weighted_mse",
        dict(
            target_model="linear",
            use_off_def_split=True,
            defense_performance_column="perf_against",
            rating_reversion_period_column="season",
            rating_reversion_count_column="pw",
            rating_reversion_retention=0.6,
            rating_reversion_min_periods=1,
            rating_reversion_anchor=anchor,
            start_max_days_ago_league_entities=400,
            start_offense_use_league_quantile=True,
            start_offense_league_quantile=0.3,
            start_defense_use_league_quantile=True,
            start_defense_league_quantile=0.7,
            rating_change_multiplier_offense=0.08,
            rating_change_multiplier_defense=0.04,
            scale_participation_weights=False,
            auto_scale_participation_weights=False,
            start_population_follows_current_league=follows_current_league,
            **league_shift,
        ),
        ["opponent_team_rating", "is_home", "env"],
        expect_vectorized=not propagation,
    )


def _assert_parity_with_legacy(
    df: pl.DataFrame,
    column_names: ColumnNames,
    loss_name: str,
    gen_kwargs: dict,
    terms: list[str],
    expect_vectorized: bool,
) -> None:
    coeffs_init = {"player_rating": 1.0, **dict.fromkeys(terms, 0.0)}
    if "opponent_context_state" in terms:
        coeffs_init["opponent_context_state"] = 1.0
        coeffs_init["ctx"] = 0.0
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=column_names,
        performance_predictor="difference",
        performance_coefficients=coeffs_init,
        intercept=0.0,
        reference_rating=float("nan"),
        requires_centered_target_mean=False,
        non_predictor_features_out=["player_predicted_performance"],
        **gen_kwargs,
    )
    opt = PredictedPerformanceOptimizer(
        rating_generator=gen,
        loss=loss_name,
        fit_features=[t for t in terms if t != "opponent_context_state"],
        fit_intercept=(gen_kwargs["target_model"] == "linear"),
        replay_workers=1,
    )
    wg = copy.deepcopy(gen)
    wg.fit_calibration(df)
    pred = opt._ensure_performance_predictor(wg)
    prep = wg._prepare_prediction_sample_batch_input(df)
    ctx = wg._build_replayed_loss_context(prep, loss_name)
    assert ctx is not None
    assert ctx.supports_vectorized is expect_vectorized

    names = list(pred.coefficients.keys())
    base_c = np.asarray([pred.coefficients[n] for n in names], dtype=np.float64)
    base_b = float(pred.intercept)
    rng = np.random.default_rng(42)
    batch_items: list[tuple[np.ndarray, float]] = [(base_c, base_b)]
    for _ in range(5):
        c_try = base_c.copy()
        c_try[1:] += rng.normal(0.0, 0.05, size=len(names) - 1)
        b_try = base_b + float(rng.normal(0.0, 0.03))
        batch_items.append((c_try, b_try))

    scalar_scratch = ctx.create_scratch()
    legacy_losses = [
        opt._replayed_loss(
            working_generator=copy.deepcopy(wg),
            prepared_sample_input=copy.deepcopy(prep),
            feature_names=names,
            coefficient_values=c_i,
            intercept=b_i,
        )
        for c_i, b_i in batch_items
    ]
    scalar_losses = [
        ctx.evaluate(coefficients=c_i, intercept=b_i, scratch=scalar_scratch)
        for c_i, b_i in batch_items
    ]
    for leg, sca in zip(legacy_losses, scalar_losses, strict=True):
        assert math.isclose(sca, leg, rel_tol=1e-12, abs_tol=1e-12), f"scalar {sca} != legacy {leg}"

    if expect_vectorized:
        vec_scratch = ctx.create_vectorized_scratch(len(batch_items))
        vec_losses = ctx.evaluate_batch(batch_items, vec_scratch)
        for leg, vec in zip(legacy_losses, vec_losses, strict=True):
            assert math.isclose(vec, leg, rel_tol=1e-12, abs_tol=1e-12), (
                f"vec {vec} != legacy {leg}"
            )


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"team_entity_prior_strength": 20.0, "team_entity_max_weight": 100.0},
        {"arithmetic_log_step": True},
    ],
)
@pytest.mark.parametrize("bad_intercept", [-1000.0, 1000.0])
def test_vectorized_batch_isolates_infeasible_lane(options: dict, bad_intercept: float) -> None:
    """A lane whose prediction underflows to zero, or overflows and turns its ratings NaN, is only its own loss."""
    df = _synthetic_league()
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=_column_names(),
        performance_predictor="difference",
        performance_coefficients={
            "player_rating": 1.0,
            "opponent_team_rating": 0.0,
            "is_home": 0.0,
        },
        intercept=0.0,
        reference_rating=float("nan"),
        requires_centered_target_mean=False,
        target_model="log",
        use_off_def_split=True,
        defense_performance_column="perf_against",
        rating_change_multiplier_offense=0.08,
        rating_change_multiplier_defense=0.04,
        scale_participation_weights=False,
        auto_scale_participation_weights=False,
        **options,
    )
    opt = PredictedPerformanceOptimizer(
        rating_generator=gen, loss="weighted_mse", fit_features=["opponent_team_rating", "is_home"]
    )
    wg = copy.deepcopy(gen)
    wg.fit_calibration(df)
    opt._ensure_performance_predictor(wg)
    prep = wg._prepare_prediction_sample_batch_input(df)
    ctx = wg._build_replayed_loss_context(prep, "weighted_mse")
    assert ctx is not None and ctx.supports_vectorized

    c_good = np.asarray([1.0, 0.0, 0.05], dtype=np.float64)
    c_bad = np.asarray([1.0, math.copysign(500.0, bad_intercept), 0.0], dtype=np.float64)
    items = [(c_good, 0.0), (c_bad, bad_intercept), (c_good, 0.02)]
    vec_losses = ctx.evaluate_batch(items, ctx.create_vectorized_scratch(len(items)))
    sc = ctx.create_scratch()
    expected_0 = ctx.evaluate(coefficients=c_good, intercept=0.0, scratch=sc)
    expected_2 = ctx.evaluate(coefficients=c_good, intercept=0.02, scratch=sc)
    assert math.isclose(vec_losses[0], expected_0, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isinf(vec_losses[1])
    assert math.isclose(vec_losses[2], expected_2, rel_tol=1e-12, abs_tol=1e-12)


def test_vectorized_unsplit_share_steps_past_float_precision() -> None:
    """A probe whose shares round to 0 and 1 scores as the scalar kernel scores it."""
    df = _synthetic_league()
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=_column_names(),
        performance_predictor="difference",
        performance_coefficients={"player_rating": 1.0, "is_home": 0.0},
        intercept=0.0,
        reference_rating=float("nan"),
        requires_centered_target_mean=False,
        target_model="logistic",
        arithmetic_log_step=True,
        use_off_def_split=False,
        rating_change_multiplier_offense=0.05,
        offense_update_prior_strength=15.0,
        scale_participation_weights=False,
        auto_scale_participation_weights=False,
    )
    opt = PredictedPerformanceOptimizer(
        rating_generator=gen, loss="binomial", fit_features=["is_home"], fit_intercept=True
    )
    wg = copy.deepcopy(gen)
    wg.fit_calibration(df)
    opt._ensure_performance_predictor(wg)
    ctx = wg._build_replayed_loss_context(wg._prepare_prediction_sample_batch_input(df), "binomial")
    assert ctx is not None and ctx.supports_vectorized
    items = [
        (np.asarray([1.0, home], dtype=np.float64), intercept)
        for home, intercept in ((0.1, 0.0), (0.0, 60.0), (0.0, -800.0))
    ]
    scratch = ctx.create_scratch()
    expected = [ctx.evaluate(coefficients=c, intercept=b, scratch=scratch) for c, b in items]
    losses = ctx.evaluate_batch(items, ctx.create_vectorized_scratch(len(items)))
    assert np.isfinite(expected).all()
    np.testing.assert_allclose(losses, expected, rtol=1e-12, atol=1e-12)


def test_optimizer_worker_invariance_and_telemetry() -> None:
    df = _synthetic_league()
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=_column_names(),
        performance_predictor="difference",
        performance_coefficients={
            "player_rating": 1.0,
            "opponent_team_rating": 0.0,
            "teammates_rating": 0.0,
            "is_home": 0.0,
            "env": 0.0,
        },
        intercept=0.0,
        reference_rating=float("nan"),
        requires_centered_target_mean=False,
        target_model="linear",
        use_off_def_split=True,
        shared_defense_credit=True,
        defense_context_side="opponent",
        defense_prediction_uses_observed_team_mixture=True,
        defense_performance_column="perf_against",
        rating_change_multiplier_offense=0.06,
        rating_change_multiplier_defense=0.03,
        scale_participation_weights=False,
        auto_scale_participation_weights=False,
    )
    results = []
    for workers in (1, 2, 4):
        opt = PredictedPerformanceOptimizer(
            rating_generator=copy.deepcopy(gen),
            loss="binomial",
            fit_features=["opponent_team_rating", "teammates_rating", "is_home", "env"],
            fit_intercept=True,
            replay_workers=workers,
        )
        res = opt.optimize(df)
        results.append(res)
        tel = res.telemetry
        assert tel["used_fused_loss_kernel"] is True
        assert tel["used_vectorized_loss_kernel"] is True
        assert tel["replay_count"] > 0
        assert tel["ms_per_replay"] >= 0.0
        assert tel["n_free_parameters"] == 5
        assert tel["n_context_features"] == 2
        assert tel["n_rows"] == df.height
        assert tel["loss"] == "binomial"

    ref = results[0]
    for other in results[1:]:
        assert math.isclose(other.intercept, ref.intercept, rel_tol=1e-12, abs_tol=1e-12)
        for k, v in ref.coefficients.items():
            assert math.isclose(other.coefficients[k], v, rel_tol=1e-12, abs_tol=1e-12)
