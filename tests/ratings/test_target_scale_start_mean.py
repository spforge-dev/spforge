"""Opt-in target-scale population mean for log-target offense starts."""

import math
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from spforge.data_structures import ColumnNames
from spforge.ratings import PlayerPerformanceRatingGenerator, RatingKnownFeatures
from spforge.ratings._compiled_performance_predictor import _league_start_rating_numba
from spforge.ratings.player_performance_predictor import PerformancePredictor


def _start(ratings, scale, *, earned_starts=None, quantile=False, first_day=-1):
    n = len(ratings)
    return _league_start_rating_numba(
        1000,
        -1,
        (np.zeros(1, dtype=np.int64), np.full(1, n), np.arange(n)),
        np.asarray(ratings, dtype=np.float64),
        np.full(n, 999, dtype=np.int64),
        0.0,
        quantile,
        0.5,
        scale,
        np.asarray([first_day], dtype=np.int64),
        600,
        np.asarray(earned_starts if earned_starts is not None else [], dtype=np.float64),
    )


def test_target_scale_mean_is_the_log_of_the_mean_expectation():
    ratings = np.log([0.02, 0.04, 0.08, 0.16])
    assert _start(ratings, 0.0) == pytest.approx(ratings.mean())
    assert _start(ratings, 1.0) == pytest.approx(math.log(np.exp(ratings).mean()))
    assert _start(ratings, 2.0) == pytest.approx(math.log(np.exp(2.0 * ratings).mean()) / 2.0)


def test_earned_start_is_placed_around_the_target_scale_mean():
    ratings = np.log([0.02, 0.04, 0.08, 0.16])
    starts = ratings - np.asarray([0.1, -0.2, 0.3, 0.0])
    earned = np.sort(ratings - starts)
    quantile = 0.5 * (earned[1] + earned[2])
    off = _start(ratings, 0.0, earned_starts=starts, quantile=True, first_day=0)
    on = _start(ratings, 1.0, earned_starts=starts, quantile=True, first_day=0)
    assert off == pytest.approx(ratings.mean() + quantile - earned.mean())
    assert on == pytest.approx(math.log(np.exp(ratings).mean()) + quantile - earned.mean())


def test_a_plain_quantile_start_ignores_the_option():
    ratings = np.log([0.02, 0.04, 0.08, 0.16])
    assert _start(ratings, 1.0, quantile=True, first_day=0) == pytest.approx(
        _start(ratings, 0.0, quantile=True, first_day=0)
    )


def _generator(target_scale_mean: bool, target_model: str = "log"):
    return PlayerPerformanceRatingGenerator(
        performance_column="rate",
        column_names=ColumnNames(
            player_id="player",
            team_id="team",
            match_id="game",
            start_date="date",
            participation_weight="chances",
        ),
        use_off_def_split=False,
        scale_participation_weights=False,
        auto_scale_participation_weights=False,
        rating_change_multiplier_offense=0.005,
        start_offense_use_league_quantile=False,
        performance_predictor=PerformancePredictor(
            coefficients={"player_rating": 1.0},
            target_model=target_model,
            intercept=math.log(0.06),
            fit_intercept=False,
            requires_centered_target_mean=False,
        ),
        performance_coefficients=None,
        features_out=[RatingKnownFeatures.PLAYER_EXPECTED_PERFORMANCE],
        start_offense_target_scale_mean=target_scale_mean,
    )


def _dispersed_history() -> pl.DataFrame:
    """Veterans at widely spread rates; one newcomer on the last day."""
    rng = np.random.default_rng(5)
    start = datetime(2020, 1, 1)
    rates = {f"{team}{i}": rate for team in "AB" for i, rate in enumerate((0.01, 0.03, 0.09, 0.2))}
    rows = []
    for day in range(300):
        for player, rate in rates.items():
            rows.append(
                dict(
                    player=player,
                    team=player[0],
                    game=f"g{day}",
                    date=start + timedelta(days=day),
                    chances=20.0,
                    rate=rng.poisson(rate * 20.0) / 20.0,
                )
            )
    rows.append(
        dict(
            player="Anew",
            team="A",
            game="g300",
            date=start + timedelta(days=300),
            chances=20.0,
            rate=0.1,
        )
    )
    rows.extend(
        dict(
            player=p,
            team=p[0],
            game="g300",
            date=start + timedelta(days=300),
            chances=20.0,
            rate=0.1,
        )
        for p in ("A0", "B0")
    )
    return pl.DataFrame(rows)


def _newcomer_and_pool_expectations(target_scale_mean: bool) -> tuple[float, float, float]:
    history = _dispersed_history()
    generator = _generator(target_scale_mean)
    generator.fit_calibration(history.filter(pl.col("date") < datetime(2020, 2, 1)))
    out = generator.fit_transform(history)
    expected = next(c for c in out.columns if c.startswith("player_expected_performance"))
    newcomer = float(out.filter(pl.col("player") == "Anew")[expected][0])
    day_before = out.filter(pl.col("game") == "g299")[expected]
    return newcomer, float(day_before.mean()), float(np.exp(np.log(day_before).mean()))


def test_newcomer_starts_at_the_mean_expectation_with_the_option_and_the_geometric_mean_without():
    off, mean_expectation, geometric = _newcomer_and_pool_expectations(False)
    on, _, _ = _newcomer_and_pool_expectations(True)
    assert off < 0.85 * mean_expectation
    assert off == pytest.approx(geometric, rel=0.1)
    assert on == pytest.approx(mean_expectation, rel=0.1)


def test_option_requires_the_log_target():
    generator = _generator(True, target_model="linear")
    history = _dispersed_history()
    with pytest.raises(ValueError, match="requires the log target"):
        generator.fit_calibration(history.filter(pl.col("date") < datetime(2020, 2, 1)))
        generator.fit_transform(history)
