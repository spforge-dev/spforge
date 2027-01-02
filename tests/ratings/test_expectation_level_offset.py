"""Opt-in chronologically learned level offset of the emitted expectation."""

import math
import pickle
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from spforge.data_structures import ColumnNames
from spforge.ratings import PlayerPerformanceRatingGenerator, RatingKnownFeatures
from spforge.ratings.player_performance_predictor import PerformancePredictor


def _generator(rate: float = 0.0, target_model: str = "log", **extra):
    generator = PlayerPerformanceRatingGenerator(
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
        rating_change_multiplier_offense=0.001,
        start_offense_use_league_quantile=False,
        performance_predictor=PerformancePredictor(
            coefficients={"player_rating": 1.0},
            target_model=target_model,
            intercept=math.log(0.1),
            fit_intercept=False,
            requires_centered_target_mean=False,
        ),
        performance_coefficients=None,
        features_out=[RatingKnownFeatures.PLAYER_EXPECTED_PERFORMANCE],
        expectation_level_offset_rate=rate,
        expectation_level_offset_bins=2,
        **extra,
    )
    generator.fit_calibration(_history(days=60, start=datetime(2019, 1, 1), seed=11, drift=False))
    return generator


def _history(
    days: int = 500, *, start: datetime = datetime(2020, 1, 1), seed: int = 7, drift: bool = True
) -> pl.DataFrame:
    """Low-rate players whose true rate rises over time; high-rate players stay put."""
    rng = np.random.default_rng(seed)
    rows = []
    for day in range(days):
        for team in "AB":
            for i in range(4):
                player = f"{team}{i}"
                low = i < 2
                true_rate = (0.05 + (0.1 * day / days if drift else 0.0)) if low else 0.2
                count = rng.poisson(true_rate * 10.0)
                rows.append(
                    dict(
                        player=player,
                        team=team,
                        game=f"g{seed}-{day}",
                        date=start + timedelta(days=day),
                        chances=10.0,
                        rate=count / 10.0,
                        true_rate=true_rate,
                        low=low,
                    )
                )
    return pl.DataFrame(rows)


def _expected(frame: pl.DataFrame) -> str:
    return next(c for c in frame.columns if c.startswith("player_expected_performance"))


def _late_low_expected_over_true(out: pl.DataFrame) -> float:
    late = out.filter(
        pl.col("low") & (pl.col("date") >= datetime(2020, 1, 1) + timedelta(days=400))
    )
    return float(late[_expected(out)].sum() / late["true_rate"].sum())


def test_learned_level_offset_tracks_a_level_drift_the_slow_rating_lags():
    off = _late_low_expected_over_true(_generator().fit_transform(_history()))
    on = _late_low_expected_over_true(_generator(rate=0.01).fit_transform(_history()))
    # The slow rating trails the rising low-rate players by about 12%; their
    # level's learned offset leaves well under half of that.
    assert off < 0.9
    assert abs(on - 1.0) < abs(off - 1.0) / 2


def test_an_expectation_uses_only_earlier_dates_and_future_rows_never_learn():
    history = _history(days=200)
    generator = _generator(rate=0.01)
    out = generator.fit_transform(history)
    first_day = out.filter(pl.col("date") == pl.col("date").min())
    unadjusted = _generator().fit_transform(history).filter(pl.col("date") == pl.col("date").min())
    # Day one has no earlier outcomes: its expectations are the rating's own.
    np.testing.assert_allclose(first_day[_expected(out)], unadjusted[_expected(out)])
    offsets = generator._expectation_level_offsets.copy()
    future = (
        history.filter(pl.col("date") == pl.col("date").max())
        .with_columns(
            (pl.col("date") + timedelta(days=1)).alias("date"), pl.lit("future").alias("game")
        )
        .drop("rate")
    )
    generator.future_transform(future)
    np.testing.assert_array_equal(generator._expectation_level_offsets, offsets)


def test_learned_level_offset_on_a_logistic_target_tracks_a_share_drift():
    def late_low(rate: float) -> float:
        generator = _generator(rate, target_model="logistic")
        out = generator.fit_transform(_history())
        return _late_low_expected_over_true(out)

    off, on = late_low(0.0), late_low(0.01)
    # The offset moves the expected share on the log-odds; it stays a share.
    assert off < 0.9
    assert abs(on - 1.0) < abs(off - 1.0) / 2


def test_a_logistic_level_whose_outcomes_are_all_one_keeps_every_share_inside_zero_one():
    # Players at a share of 1 every game drive their level's offset without bound;
    # each expectation stays a finite share strictly below 1 (never rounded onto 1).
    history = _history(days=300).with_columns(
        pl.when(pl.col("low")).then(pl.col("rate")).otherwise(1.0).alias("rate")
    )
    out = _generator(rate=0.5, target_model="logistic").fit_transform(history)
    expected = out[_expected(out)].to_numpy()
    assert np.isfinite(expected).all()
    assert ((expected > 0.0) & (expected < 1.0)).all()


def test_learned_level_offset_on_a_linear_target_tracks_a_level_drift():
    def late_low(rate: float) -> float:
        return _late_low_expected_over_true(
            _generator(rate, target_model="linear").fit_transform(_history())
        )

    off, on = late_low(0.0), late_low(0.01)
    # The offset is added in target units and learns the level the rating misses.
    assert abs(on - 1.0) < abs(off - 1.0) / 2


def test_the_offset_requires_valid_settings():
    with pytest.raises(ValueError, match="below 1 on a logistic target"):
        _generator(rate=1.0, target_model="logistic").fit_transform(_history(days=5))
    with pytest.raises(ValueError, match="nonnegative"):
        _generator(rate=-0.1)
    with pytest.raises(ValueError, match="at least 1"):
        PlayerPerformanceRatingGenerator(
            performance_column="rate",
            rating_change_multiplier_offense=0.01,
            rating_change_multiplier_defense=0.01,
            expectation_level_offset_bins=0,
        )


def test_saved_state_without_the_option_loads_with_it_off():
    generator = _generator()
    generator.fit_transform(_history(days=5))
    state = (
        generator.__getstate__() if hasattr(generator, "__getstate__") else dict(generator.__dict__)
    )
    state = dict(state)
    for key in (
        "expectation_level_offset_rate",
        "expectation_level_offset_bins",
        "_expectation_level_edges",
        "_expectation_level_offsets",
    ):
        state.pop(key, None)
    restored = PlayerPerformanceRatingGenerator.__new__(PlayerPerformanceRatingGenerator)
    restored.__setstate__(state)
    assert restored.expectation_level_offset_rate == 0.0
    assert restored.expectation_level_offset_unclipped_weight is False
    assert pickle.loads(pickle.dumps(restored)).expectation_level_offset_bins == 10


def test_unclipped_pooled_weight_tracks_exposure_weighted_mean_when_outcome_correlates_with_weight():
    # Outcomes correlate with exposure count (e.g. 1-and-1 free throws: 0/1 vs 2/2).
    # Clipped [0, 1] weights track the unweighted row mean (0.50); unclipped pooled
    # weights track the exposure-weighted mean ((0*1 + 1*3) / (1 + 3) = 0.75).
    rows = []
    start = datetime(2020, 1, 1)
    for day in range(250):
        for idx, (chances, rate) in enumerate(((1.0, 0.0), (3.0, 1.0))):
            rows.append(
                dict(
                    player=f"p{idx}",
                    team="A" if idx == 0 else "B",
                    game=f"g-{day}",
                    date=start + timedelta(days=day),
                    chances=chances,
                    rate=rate,
                )
            )
    history = pl.DataFrame(rows)
    cal = history.filter(pl.col("date") < start + timedelta(days=20))

    def _fit_late_mean(unclipped: bool) -> float:
        gen = PlayerPerformanceRatingGenerator(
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
            rating_change_multiplier_offense=1e-6,
            start_offense_use_league_quantile=False,
            performance_predictor=PerformancePredictor(
                coefficients={"player_rating": 1.0},
                target_model="logistic",
                intercept=0.0,
                fit_intercept=False,
                requires_centered_target_mean=False,
            ),
            performance_coefficients=None,
            features_out=[RatingKnownFeatures.PLAYER_EXPECTED_PERFORMANCE],
            expectation_level_offset_rate=0.05,
            expectation_level_offset_bins=1,
            expectation_level_offset_pooled=True,
            expectation_level_offset_earlier_levels=True,
            expectation_level_offset_unclipped_weight=unclipped,
        )
        gen.fit_calibration(cal)
        out = gen.fit_transform(history)
        late = out.filter(pl.col("date") >= start + timedelta(days=200))
        pred = late[_expected(out)].to_numpy()
        w = late["chances"].to_numpy()
        return float(np.sum(w * pred) / np.sum(w))

    clipped_mean = _fit_late_mean(unclipped=False)
    unclipped_mean = _fit_late_mean(unclipped=True)
    assert abs(clipped_mean - 0.5) < 0.05
    assert abs(unclipped_mean - 0.75) < 0.03


def test_unclipped_weight_requires_pooled_offset():
    with pytest.raises(ValueError, match="expectation_level_offset_pooled=True"):
        _generator(
            rate=0.01,
            target_model="logistic",
            expectation_level_offset_pooled=False,
            expectation_level_offset_unclipped_weight=True,
        )
