"""Tests for opt-in current-league start pool and population reversion."""

from __future__ import annotations

import copy
import inspect
import math
import pickle
from datetime import date, timedelta
from functools import partial

import numpy as np
import polars as pl
import pytest

from spforge.data_structures import ColumnNames
from spforge.ratings import (
    LeagueStartRatingOptimizer,
    PlayerPerformanceRatingGenerator,
    RatingKnownFeatures,
    StagedPlayerPerformanceRatingGenerator,
    TeamPerformanceRatingGenerator,
)
from spforge.ratings.performance_calibration import calibration_source_recipe
from tests.ratings.calibration_support import calibrate_on_earlier_evidence
from tests.test_saved_state_compatibility import _state_differences


def _assert_same_state(left: object, right: object) -> None:
    states = [vars(pickle.loads(pickle.dumps(obj))) for obj in (left, right)]
    for state in states:
        state.pop("_feature_fit_receipt", None)
    assert not _state_differences(*states)


def _cols(*, with_group: bool = False, with_weights: bool = False) -> ColumnNames:
    kwargs: dict[str, str] = dict(
        player_id="pid", team_id="tid", match_id="mid", start_date="dt", league="conf"
    )
    if with_group:
        kwargs["position"] = "pos"
    if with_weights:
        kwargs.update(
            participation_weight="pw",
            projected_participation_weight="ppw",
            defense_participation_weight="dpw",
            projected_defense_participation_weight="pdpw",
        )
    return ColumnNames(**kwargs)


def _row(
    pid: str,
    tid: str,
    mid: str,
    dt: str,
    season: int,
    conf: str | None,
    perf: float,
    *,
    pos: str = "G",
    perf_def: float | None = None,
    pw: float = 1.0,
    dpw: float = 1.0,
) -> dict:
    return {
        "pid": pid,
        "tid": tid,
        "mid": mid,
        "dt": dt,
        "season": season,
        "conf": conf,
        "pos": pos,
        "perf": perf,
        "perf_def": (1.0 - perf) if perf_def is None else perf_def,
        "pw": pw,
        "ppw": pw,
        "dpw": dpw,
        "pdpw": dpw,
    }


def _frame(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema_overrides={"conf": pl.String})


def _make_gen(
    *, follow: bool, with_group: bool = False, with_weights: bool = False, **extra
) -> PlayerPerformanceRatingGenerator:
    opts = dict(
        performance_column="perf",
        column_names=_cols(with_group=with_group, with_weights=with_weights),
        use_off_def_split=False,
        rating_change_multiplier_offense=0.25,
        performance_coefficients={"player_rating": 1.0},
        scale_participation_weights=False,
        auto_scale_participation_weights=False,
        start_offense_use_league_quantile=False,
        start_max_days_ago_league_entities=600,
        rating_reversion_period_column="season",
        rating_reversion_count_column="pw",
        rating_reversion_retention=0.5,
        rating_reversion_lookback_periods=3,
        rating_reversion_min_periods=1,
        rating_reversion_min_count=0.0,
        rating_reversion_anchor="population",
        start_population_follows_current_league=follow,
        features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
    )
    opts.update(extra)
    return PlayerPerformanceRatingGenerator(**opts)


def _calibrated_gen(
    cal_df: pl.DataFrame,
    *,
    follow: bool = True,
    with_group: bool = False,
    with_weights: bool = False,
    default_start: float = 0.5,
    league_ratings: dict[str, float] | None = None,
    default_def_start: float = 0.5,
    defense_league_ratings: dict[str, float] | None = None,
    **extra,
) -> PlayerPerformanceRatingGenerator:
    """Build and calibrate a generator, then pin linear intercept=0 and known seeds for exact oracles."""
    gen = _make_gen(follow=follow, with_group=with_group, with_weights=with_weights, **extra)
    calibrate_on_earlier_evidence(gen, cal_df)
    gen._performance_predictor.intercept = 0.0
    gen._performance_predictor.coefficients = {
        k: 1.0 if k == "player_rating" else 0.0 for k in gen._performance_predictor.coefficients
    }
    gen.start_rating_generator.default_start_rating = default_start
    if league_ratings is not None:
        gen.start_rating_generator.league_ratings = dict(league_ratings)
    gen.defense_start_rating_generator.default_start_rating = default_def_start
    if defense_league_ratings is not None:
        gen.defense_start_rating_generator.league_ratings = dict(defense_league_ratings)
    state = copy.copy(gen._calibration_state)
    assert state is not None
    for attr, val in (
        ("default_start_rating", gen.start_rating_generator.default_start_rating),
        ("default_defense_start_rating", gen.defense_start_rating_generator.default_start_rating),
        ("league_ratings", tuple(sorted(gen.start_rating_generator.league_ratings.items()))),
        (
            "defense_league_ratings",
            tuple(sorted(gen.defense_start_rating_generator.league_ratings.items())),
        ),
    ):
        object.__setattr__(state, attr, val)
    gen._calibration_state = state
    gen._refresh_compiled_performance_predictor()
    return gen


def _val(out: pl.DataFrame, col: str, mid: str, pid: str) -> float:
    return float(out.filter((pl.col("mid") == mid) & (pl.col("pid") == pid))[col][0])


def test_default_off_invariance_signature_and_calibration_recipe() -> None:
    params = list(inspect.signature(PlayerPerformanceRatingGenerator.__init__).parameters.values())
    flag = params[-2]
    assert flag.name == "start_population_follows_current_league"
    assert flag.kind is inspect.Parameter.KEYWORD_ONLY
    assert flag.default is False

    df = _frame(
        [
            _row("p1", "TA1", "g1", "2024-01-02T12:00:00", 2024, "A", 0.8),
            _row("p2", "TA2", "g1", "2024-01-02T12:00:00", 2024, "A", 0.8),
            _row("p3", "TB1", "g2", "2024-01-02T12:00:00", 2024, "B", 0.2),
            _row("p4", "TB2", "g2", "2024-01-02T12:00:00", 2024, "B", 0.2),
            _row("p1", "TB1", "g3", "2024-11-10T12:00:00", 2025, "B", 0.6),
            _row("p4", "TB2", "g3", "2024-11-10T12:00:00", 2025, "B", 0.2),
        ]
    )
    cal = df.filter(pl.col("season") == 2024)

    g_omitted = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=_cols(),
        use_off_def_split=False,
        rating_change_multiplier_offense=0.25,
        performance_coefficients={"player_rating": 1.0},
        scale_participation_weights=False,
        auto_scale_participation_weights=False,
        rating_reversion_period_column="season",
        rating_reversion_count_column="pw",
        rating_reversion_retention=0.5,
        rating_reversion_min_periods=1,
        rating_reversion_anchor="population",
        features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
    )
    g_false, g_on = _make_gen(follow=False), _make_gen(follow=True)

    assert "start_population_follows_current_league" not in dict(calibration_source_recipe(g_false))
    assert dict(calibration_source_recipe(g_on))["start_population_follows_current_league"] is True

    for gen in (g_omitted, g_false, g_on):
        calibrate_on_earlier_evidence(gen, cal)

    with pytest.raises(ValueError, match="source transformation recipe"):
        _make_gen(follow=True).install_calibration_state(g_false._calibration_state)
    with pytest.raises(ValueError, match="source transformation recipe"):
        _make_gen(follow=False).install_calibration_state(g_on._calibration_state)

    assert g_on.history_validation_contract is not None
    assert "conf" in g_on.history_validation_contract.future_required_columns

    out_omitted, out_false = g_omitted.fit_transform(df), g_false.fit_transform(df)
    assert out_omitted.equals(out_false)
    _assert_same_state(g_omitted, g_false)
    assert g_false._start_pool_snapshot is not None
    assert g_false._start_pool_snapshot.leagues is None
    assert (
        g_false._array_player_state.leagues[g_false._array_player_state.player_index("p1")] == "A"
    )


@pytest.mark.parametrize("with_noon_debutant", [True, False])
def test_hand_computed_day_start_freeze_midday_split_and_pools(with_noon_debutant: bool) -> None:
    """Exact hand example across all 4 kernels and midday split (Finding 1)."""
    df = _frame(
        [
            _row("mover", "TA", "s1_g1", "2024-01-02T12:00:00", 2024, "A", 0.8),
            _row("inc_b", "TB", "s1_g1", "2024-01-02T12:00:00", 2024, "B", 0.2),
            _row("mover", "TB", "s2_g1_noon", "2024-11-10T12:00:00", 2025, "B", 0.9),
            _row(
                "a_r1" if with_noon_debutant else "inc_b",
                "TA" if with_noon_debutant else "TB2",
                "s2_g1_noon",
                "2024-11-10T12:00:00",
                2025,
                "A" if with_noon_debutant else "B",
                0.4 if with_noon_debutant else 0.2,
            ),
            _row("a_r2", "TA", "s2_g2_eve", "2024-11-10T18:00:00", 2025, "A", 0.8),
            _row("inc_b", "TB", "s2_g2_eve", "2024-11-10T18:00:00", 2025, "B", 0.2),
            _row("b_r1", "TB", "s2_g3_next", "2024-11-11T12:00:00", 2025, "B", 0.4),
            _row("a_r3", "TA", "s2_g3_next", "2024-11-11T12:00:00", 2025, "A", 0.75),
        ]
    )
    cal = df.filter(pl.col("season") == 2024)
    build = partial(
        _calibrated_gen,
        cal,
        with_weights=True,
        default_start=0.5,
        league_ratings={"A": 0.8, "B": 0.2},
    )

    whole = build()
    out = whole.fit_transform(df)
    col = whole.PLAYER_OFF_RATING_COL
    expected_a_next = 0.75 if with_noon_debutant else 0.8

    assert _val(out, col, "s2_g1_noon", "mover") == pytest.approx(0.5, abs=1e-12)
    if with_noon_debutant:
        assert _val(out, col, "s2_g1_noon", "a_r1") == pytest.approx(0.8, abs=1e-12)
    assert _val(out, col, "s2_g2_eve", "a_r2") == pytest.approx(0.8, abs=1e-12)
    assert _val(out, col, "s2_g3_next", "b_r1") == pytest.approx(0.4, abs=1e-12)
    assert _val(out, col, "s2_g3_next", "a_r3") == pytest.approx(expected_a_next, abs=1e-12)

    part1 = df.filter(pl.col("mid").is_in(["s1_g1", "s2_g1_noon"]))
    part2 = df.filter(pl.col("mid") == "s2_g2_eve")
    part3 = df.filter(pl.col("mid") == "s2_g3_next")

    parted = build()
    p1_out = parted.fit_transform(part1)
    snap_before = copy.deepcopy(parted)
    fut_eve = parted.future_transform(part2.drop("perf"))
    _assert_same_state(snap_before, parted)
    assert _val(fut_eve, col, "s2_g2_eve", "a_r2") == pytest.approx(0.8, abs=1e-12)

    p2_out, p3_out = parted.fit_transform(part2), parted.fit_transform(part3)
    assert _val(p2_out, col, "s2_g2_eve", "a_r2") == pytest.approx(0.8, abs=1e-12)
    assert _val(p3_out, col, "s2_g3_next", "b_r1") == pytest.approx(0.4, abs=1e-12)
    assert _val(p3_out, col, "s2_g3_next", "a_r3") == pytest.approx(expected_a_next, abs=1e-12)
    combined = pl.concat([p1_out, p2_out, p3_out]).sort(["mid", "tid", "pid"])
    np.testing.assert_allclose(
        combined[col].to_numpy(), out.sort(["mid", "tid", "pid"])[col].to_numpy(), atol=1e-12
    )
    _assert_same_state(whole, parted)

    replay = build()
    prep = replay._prepare_prediction_sample_batch_input(df, replay.column_names)
    ctx = replay._build_replayed_loss_context(prep, "weighted_mse")
    assert ctx is not None and ctx.supports_vectorized
    expected_mse = (
        0.16 + (0.16 if with_noon_debutant else 0.0) + (0.75 - expected_a_next) ** 2
    ) / 8.0
    coeffs = np.array([1.0], dtype=np.float64)
    assert replay._evaluate_weighted_mse_loss_with_fixed_performance_predictor(
        prep, coeffs, 0.0
    ) == pytest.approx(expected_mse, abs=1e-12)
    assert ctx.evaluate(
        coefficients=coeffs, intercept=0.0, scratch=ctx.create_scratch()
    ) == pytest.approx(expected_mse, abs=1e-12)
    vec = ctx.evaluate_batch(
        [(coeffs, 0.0), (np.array([0.8]), 0.05)], ctx.create_vectorized_scratch(2)
    )
    assert vec[0] == pytest.approx(expected_mse, abs=1e-12)


@pytest.mark.parametrize("newcomer_games", [0, 1])
def test_vacated_group_survives_resumed_empty_day_and_same_day_return(newcomer_games: int) -> None:
    """A group vacated by transfer survives resumed fits across an empty day and same-day return.

    With newcomer_games=1: day 1 establishes a1 (A, 0.5) and b1 (B, 0.5); day 2 debutant a2 in A
    scores 0.9 against established a1 (0.5) at step 0.25 -> offset[A, 0] learns exact +0.10.
    Day 3 moves a1 and a2 to B (vacating A). Day 4 is an empty day for A (both live and day-4
    opening memberships are entirely B). Resuming on day 5 noon (B only) must retain A's saved
    evidence so a_new debuting in A at day 5 18:00 gets exact 0.60 (not 0.50), matching one
    uninterrupted fit in values and saved state (and retaining key A even when newcomer_games=0).
    """
    df = _frame(
        [
            # Day 1: establish a1 in A and b1 in B (both stay 0.50, games=1 -> established).
            _row("a1", "TA1", "d1_g1", "2024-01-01T12:00:00", 2024, "A", 0.5),
            _row("b1", "TB1", "d1_g1", "2024-01-01T12:00:00", 2024, "B", 0.5),
            # Day 2: a2 debuts in A with perf=0.9 against established a1 -> offset[A, 0] = +0.10.
            _row("a2", "TA2", "d2_g1", "2024-01-02T12:00:00", 2024, "A", 0.9),
            _row("a1", "TA1", "d2_g1", "2024-01-02T12:00:00", 2024, "A", 0.5),
            # Day 3: a1 and a2 both transfer to B (A is now vacated).
            _row("a1", "TB2", "d3_g1", "2024-01-03T12:00:00", 2024, "B", 0.5),
            _row("a2", "TB1", "d3_g1", "2024-01-03T12:00:00", 2024, "B", 0.5),
            _row("b1", "TB2", "d3_g1", "2024-01-03T12:00:00", 2024, "B", 0.5),
            # Day 4: empty day for A (live and day-4 opening snapshot memberships are 100% B).
            _row("a1", "TB2", "d4_g1", "2024-01-04T12:00:00", 2024, "B", 0.5),
            _row("b1", "TB1", "d4_g1", "2024-01-04T12:00:00", 2024, "B", 0.5),
            # Day 5 noon: resumed fit sees zero A rows and zero A members in state/snapshot.
            _row("a1", "TB2", "d5_g1_noon", "2024-01-05T12:00:00", 2024, "B", 0.5),
            _row("b1", "TB1", "d5_g1_noon", "2024-01-05T12:00:00", 2024, "B", 0.5),
            # Day 5 evening: a_new returns to A on the same day -> exact 0.60 (or 0.50 at width 0).
            _row("a_new", "TA1", "d5_g2_eve", "2024-01-05T18:00:00", 2024, "A", 0.6),
            _row("b1", "TB1", "d5_g2_eve", "2024-01-05T18:00:00", 2024, "B", 0.5),
        ]
    )
    cal = df.filter(pl.col("mid") == "d1_g1")
    build = partial(
        _calibrated_gen,
        cal,
        with_weights=True,
        rating_reversion_retention=1.0,
        start_newcomer_experience_games=newcomer_games,
        default_start=0.5,
        league_ratings={"A": 0.5, "B": 0.5},
    )

    thru_noon = df.filter(pl.col("mid") != "d5_g2_eve")
    part_d1_4 = df.filter(pl.col("mid").is_in(["d1_g1", "d2_g1", "d3_g1", "d4_g1"]))
    part_d5_noon = df.filter(pl.col("mid") == "d5_g1_noon")
    part_d5_eve = df.filter(pl.col("mid") == "d5_g2_eve")
    expected_return = 0.6 if newcomer_games == 1 else 0.5

    # 1. Exact state parity through day 5 noon (vacated A key preserved even at width 0).
    whole_noon = build()
    whole_noon.fit_transform(thru_noon)

    parted = build()
    p1 = parted.fit_transform(part_d1_4)
    assert set(parted._array_player_state.leagues) == {"B"}
    assert parted._start_pool_snapshot is not None
    assert parted._start_pool_snapshot.leagues is not None
    assert set(parted._start_pool_snapshot.leagues) == {"B"}

    p2 = parted.fit_transform(part_d5_noon)
    assert "A" in parted._start_pool_snapshot.experience_offsets
    if newcomer_games == 1:
        assert parted._start_pool_snapshot.experience_offsets["A"] == pytest.approx(
            [0.1], abs=1e-12
        )
    _assert_same_state(whole_noon, parted)

    # 2. Same-day evening return: uninterrupted fit, future_transform, and continued fit all match.
    whole = build()
    out_whole = whole.fit_transform(df)
    col = whole.PLAYER_OFF_RATING_COL
    assert _val(out_whole, col, "d5_g2_eve", "a_new") == pytest.approx(expected_return, abs=1e-12)

    snap_before = copy.deepcopy(parted)
    fut_eve = parted.future_transform(part_d5_eve.drop("perf"))
    _assert_same_state(snap_before, parted)
    assert _val(fut_eve, col, "d5_g2_eve", "a_new") == pytest.approx(expected_return, abs=1e-12)

    p3 = parted.fit_transform(part_d5_eve)
    assert _val(p3, col, "d5_g2_eve", "a_new") == pytest.approx(expected_return, abs=1e-12)
    combined = pl.concat([p1, p2, p3]).sort(["mid", "tid", "pid"])
    np.testing.assert_allclose(
        combined[col].to_numpy(), out_whole.sort(["mid", "tid", "pid"])[col].to_numpy(), atol=1e-12
    )
    _assert_same_state(whole, parted)


def test_hand_computed_team_shrink_uses_destination_population() -> None:
    """Finding 2: team shrink measures each entrant against its own destination, never unrelated leagues."""

    def run(c_level: float) -> tuple[float, float, float]:
        df = _frame(
            [
                _row("p1", "TA1", "s1_a", "2024-01-02T12:00:00", 2024, "A", 0.8),
                _row("p2", "TA2", "s1_a", "2024-01-02T12:00:00", 2024, "A", 0.6),
                _row("b1", "TB1", "s1_b", "2024-01-02T12:00:00", 2024, "B", 0.2),
                _row("b2", "TB2", "s1_b", "2024-01-02T12:00:00", 2024, "B", 0.2),
                _row("c1", "TC1", "s1_c", "2024-01-02T12:00:00", 2024, "C", c_level),
                _row("c2", "TC2", "s1_c", "2024-01-02T12:00:00", 2024, "C", c_level),
                _row("p1", "TB1", "s2_g", "2024-11-10T12:00:00", 2025, "B", 0.55),
                _row("p2", "TB1", "s2_g", "2024-11-10T12:00:00", 2025, "B", 0.35),
                _row("b1", "TB2", "s2_g", "2024-11-10T12:00:00", 2025, "B", 0.2),
                _row("b2", "TB2", "s2_g", "2024-11-10T12:00:00", 2025, "B", 0.2),
            ]
        )
        cal = df.filter(pl.col("season") == 2024)
        build = partial(
            _calibrated_gen,
            cal,
            with_weights=True,
            rating_change_multiplier_offense=1.0,
            rating_reversion_retention=1.0,
            rating_reversion_team_shrink=0.5,
            league_ratings={"A": 0.7, "B": 0.2, "C": c_level},
        )
        gen = build()
        out = gen.fit_transform(df)
        rep = build()
        prep = rep._prepare_prediction_sample_batch_input(df, rep.column_names)
        ctx = rep._build_replayed_loss_context(prep, "weighted_mse")
        assert ctx is not None
        scalar = ctx.evaluate(
            coefficients=np.array([1.0]), intercept=0.0, scratch=ctx.create_scratch()
        )
        col = gen.PLAYER_OFF_RATING_COL
        return _val(out, col, "s2_g", "p1"), _val(out, col, "s2_g", "p2"), scalar

    p1_hi, p2_hi, loss_hi = run(0.95)
    p1_lo, p2_lo, loss_lo = run(0.05)
    assert (p1_hi, p2_hi) == pytest.approx((0.55, 0.35), abs=1e-12)
    assert (p1_lo, p2_lo) == pytest.approx((0.55, 0.35), abs=1e-12)
    assert loss_hi == pytest.approx(loss_lo, abs=1e-12)


def test_veteran_only_group_starts_quantile_clock() -> None:
    """Finding 2: a group populated solely by transferring veterans starts its quantile clock on arrival."""
    df = _frame(
        [
            _row("v1", "TA", "g1", "2024-01-01T12:00:00", 2024, "A", 0.8),
            _row("v2", "TB", "g1", "2024-01-01T12:00:00", 2024, "B", 0.2),
            _row("v1", "TV1", "g2", "2024-01-11T12:00:00", 2024, "VET_ONLY", 0.8),
            _row("v2", "TV2", "g2", "2024-01-11T12:00:00", 2024, "VET_ONLY", 0.2),
            _row("v1", "TV1", "g3", "2024-04-10T12:00:00", 2024, "VET_ONLY", 0.8),
            _row("v2", "TV2", "g3", "2024-04-10T12:00:00", 2024, "VET_ONLY", 0.2),
            _row("rookie", "TV1", "g4", "2024-04-30T12:00:00", 2024, "VET_ONLY", 0.35),
            _row("v2", "TV2", "g4", "2024-04-30T12:00:00", 2024, "VET_ONLY", 0.2),
        ]
    )
    cal = df.filter(pl.col("mid") == "g1")
    build = partial(
        _calibrated_gen,
        cal,
        with_weights=True,
        rating_change_multiplier_offense=0.0,
        rating_reversion_retention=1.0,
        start_offense_use_league_quantile=True,
        start_offense_league_quantile=0.25,
        start_max_days_ago_league_entities=100,
        league_ratings={"A": 0.8, "B": 0.2},
    )

    gen = build()
    out = gen.fit_transform(df)
    assert _val(out, gen.PLAYER_OFF_RATING_COL, "g4", "rookie") == pytest.approx(0.35, abs=1e-12)

    rep = build()
    prep = rep._prepare_prediction_sample_batch_input(df, rep.column_names)
    ctx = rep._build_replayed_loss_context(prep, "weighted_mse")
    assert ctx is not None and ctx.supports_vectorized
    c = np.array([1.0], dtype=np.float64)
    assert ctx.evaluate(
        coefficients=c, intercept=0.0, scratch=ctx.create_scratch()
    ) == pytest.approx(0.0, abs=1e-12)
    assert ctx.evaluate_batch([(c, 0.0)], ctx.create_vectorized_scratch(1))[0] == pytest.approx(
        0.0, abs=1e-12
    )


@pytest.mark.parametrize("experience_split", [False, True])
def test_newcomer_experience_offset_transfer_and_one_sided_debut(experience_split: bool) -> None:
    """Finding 3: transferring while carrying a newcomer offset leaves zero old-conference residue."""
    rows: list[dict] = []
    for d in range(1, 4):
        dt = f"{(date(2024, 1, 1) + timedelta(days=d)).isoformat()}T12:00:00"
        rows.extend(
            [
                _row("va1", "TA1", f"va_{d}", dt, 2024, "A", 0.5, perf_def=0.5),
                _row("va2", "TA2", f"va_{d}", dt, 2024, "A", 0.5, perf_def=0.5),
                _row("vb1", "TB1", f"vb_{d}", dt, 2024, "B", 0.5, perf_def=0.5),
                _row("vb2", "TB2", f"vb_{d}", dt, 2024, "B", 0.5, perf_def=0.5),
            ]
        )
    rows.extend(
        [
            _row("ra1", "TA1", "seed_a0", "2024-01-10T12:00:00", 2024, "A", 0.5, perf_def=0.5),
            _row("va2", "TA2", "seed_a0", "2024-01-10T12:00:00", 2024, "A", 0.5, perf_def=0.5),
            _row("ra1", "TA1", "seed_a1", "2024-01-11T12:00:00", 2024, "A", 0.9, perf_def=0.1),
            _row("va2", "TA2", "seed_a1", "2024-01-11T12:00:00", 2024, "A", 0.5, perf_def=0.5),
            _row("rb1", "TB1", "seed_b0", "2024-01-10T12:00:00", 2024, "B", 0.5, perf_def=0.5),
            _row("vb2", "TB2", "seed_b0", "2024-01-10T12:00:00", 2024, "B", 0.5, perf_def=0.5),
            _row("rb1", "TB1", "seed_b1", "2024-01-11T12:00:00", 2024, "B", 0.1, perf_def=0.9),
            _row("vb2", "TB2", "seed_b1", "2024-01-11T12:00:00", 2024, "B", 0.5, perf_def=0.5),
            _row("t_both", "TA1", "tb_g0", "2024-01-15T12:00:00", 2024, "A", 0.5, perf_def=0.5),
            _row("va2", "TA2", "tb_g0", "2024-01-15T12:00:00", 2024, "A", 0.5, perf_def=0.5),
            _row("t_both", "TB1", "tb_g1", "2024-01-16T12:00:00", 2024, "B", 0.5, perf_def=0.5),
            _row("vb2", "TB2", "tb_g1", "2024-01-16T12:00:00", 2024, "B", 0.5, perf_def=0.5),
            _row("t_both", "TB1", "tb_g2", "2024-01-17T12:00:00", 2024, "B", 0.5, perf_def=0.5),
            _row("vb2", "TB2", "tb_g2", "2024-01-17T12:00:00", 2024, "B", 0.5, perf_def=0.5),
            _row(
                "t_asym",
                "TA1",
                "ta_g0",
                "2024-01-20T12:00:00",
                2024,
                "A",
                0.5,
                perf_def=0.5,
                pw=1.0,
                dpw=0.0,
            ),
            _row("va2", "TA2", "ta_g0", "2024-01-20T12:00:00", 2024, "A", 0.5, perf_def=0.5),
            _row(
                "t_asym",
                "TB1",
                "ta_g1",
                "2024-01-21T12:00:00",
                2024,
                "B",
                0.5,
                perf_def=0.5,
                pw=0.0,
                dpw=1.0,
            ),
            _row("vb2", "TB2", "ta_g1", "2024-01-21T12:00:00", 2024, "B", 0.5, perf_def=0.5),
            _row(
                "t_asym",
                "TB1",
                "ta_g2",
                "2024-01-22T12:00:00",
                2024,
                "B",
                0.5,
                perf_def=0.5,
                pw=1.0,
                dpw=1.0,
            ),
            _row("vb2", "TB2", "ta_g2", "2024-01-22T12:00:00", 2024, "B", 0.5, perf_def=0.5),
        ]
    )
    df = _frame(rows)
    gen = _calibrated_gen(
        df.filter(pl.col("mid") == "va_1"),
        with_weights=True,
        use_off_def_split=True,
        defense_performance_column="perf_def",
        rating_change_multiplier_offense=0.25,
        rating_change_multiplier_defense=0.25,
        rating_reversion_retention=1.0,
        rating_reversion_defense_retention=1.0,
        start_newcomer_experience_games=2,
        start_defense_newcomer_experience_games=2,
        start_newcomer_experience_split=experience_split,
        features_out=[RatingKnownFeatures.PLAYER_OFF_RATING, RatingKnownFeatures.PLAYER_DEF_RATING],
        league_ratings={"A": 0.5, "B": 0.5},
        defense_league_ratings={"A": 0.5, "B": 0.5},
    )
    out = gen.fit_transform(df)
    off_col, def_col = gen.PLAYER_OFF_RATING_COL, gen.PLAYER_DEF_RATING_COL

    assert gen.start_rating_generator.experience_offsets["A"][1] > 0.05
    assert gen.start_rating_generator.experience_offsets["B"][1] < -0.05

    for col, exact in (
        (off_col, 0.5 if experience_split else 0.49375),
        (def_col, 0.5 if experience_split else 0.50625),
    ):
        g0, g1, g2 = (
            _val(out, col, "tb_g0", "t_both"),
            _val(out, col, "tb_g1", "t_both"),
            _val(out, col, "tb_g2", "t_both"),
        )
        assert g2 == pytest.approx(g0 + 0.25 * (0.5 - g0) + 0.25 * (0.5 - g1), abs=1e-12)
        assert g2 == pytest.approx(exact, abs=1e-12)

    off_a0_before_asym = -0.00625 if experience_split else -1.0 / 120.0
    asym_g0 = _val(out, off_col, "ta_g0", "t_asym")
    assert _val(out, off_col, "ta_g2", "t_asym") == pytest.approx(
        (asym_g0 - off_a0_before_asym) + 0.25 * (0.5 - asym_g0), abs=1e-12
    )
    assert gen._array_player_state.leagues[gen._array_player_state.player_index("t_asym")] == "B"


def test_league_x_position_and_missing_league_as_own_group() -> None:
    """Position part stays intact; missing league is its own isolated group (never -1)."""
    df = _frame(
        [
            _row("mover", "TA", "g1", "2024-01-02T12:00:00", 2024, "A", 0.8, pos="G"),
            _row("ag2", "TA2", "g1", "2024-01-02T12:00:00", 2024, "A", 0.6, pos="G"),
            _row("bg1", "TB", "g2", "2024-01-02T12:00:00", 2024, "B", 0.2, pos="G"),
            _row("bf1", "TB2", "g2", "2024-01-02T12:00:00", 2024, "B", 0.4, pos="F"),
            _row("m1", "TM1", "g3", "2024-01-02T12:00:00", 2024, None, 0.1, pos="G"),
            _row("m2", "TM2", "g3", "2024-01-02T12:00:00", 2024, None, 0.1, pos="G"),
            _row("mover", "TB", "g4", "2024-11-10T12:00:00", 2025, "B", 0.8, pos="G"),
            _row("bg1", "TB2", "g4", "2024-11-10T12:00:00", 2025, "B", 0.2, pos="G"),
            _row("new_bg", "TB", "g5", "2024-11-11T12:00:00", 2025, "B", 0.5, pos="G"),
            _row("new_bf", "TB2", "g5", "2024-11-11T12:00:00", 2025, "B", 0.4, pos="F"),
            _row("new_ag", "TA", "g6", "2024-11-11T12:00:00", 2025, "A", 0.6, pos="G"),
            _row("new_mg", "TM1", "g6", "2024-11-11T12:00:00", 2025, None, 0.1, pos="G"),
        ]
    )
    gen = _calibrated_gen(
        df.filter(pl.col("season") == 2024),
        with_group=True,
        rating_change_multiplier_offense=1.0,
        rating_reversion_retention=1.0,
        league_ratings={"A|G": 0.7, "B|G": 0.2, "B|F": 0.4, "__spforge_missing__|G": 0.1},
    )
    out = gen.fit_transform(df)
    col = gen.PLAYER_OFF_RATING_COL

    for mid, pid, expected in (
        ("g5", "new_bg", 0.5),
        ("g5", "new_bf", 0.4),
        ("g6", "new_ag", 0.6),
        ("g6", "new_mg", 0.1),
    ):
        assert _val(out, col, mid, pid) == pytest.approx(expected, abs=1e-12)
    assert gen._array_player_state.leagues[gen._array_player_state.player_index("mover")] == "B|G"
    assert (
        gen._array_player_state.leagues[gen._array_player_state.player_index("m1")]
        == "__spforge_missing__|G"
    )


def test_team_conference_realignment_exact() -> None:
    df = pl.DataFrame(
        [
            {
                "tid": "TEX",
                "mid": "g1",
                "dt": "2024-01-02",
                "season": 2024,
                "conf": "B12",
                "perf": 0.8,
                "pw": 1.0,
            },
            {
                "tid": "SEC1",
                "mid": "g1",
                "dt": "2024-01-02",
                "season": 2024,
                "conf": "SEC",
                "perf": 0.2,
                "pw": 1.0,
            },
            {
                "tid": "TEX",
                "mid": "g2",
                "dt": "2024-11-10",
                "season": 2025,
                "conf": "SEC",
                "perf": 0.9,
                "pw": 1.0,
            },
            {
                "tid": "SEC1",
                "mid": "g2",
                "dt": "2024-11-10",
                "season": 2025,
                "conf": "SEC",
                "perf": 0.2,
                "pw": 1.0,
            },
            {
                "tid": "SEC_NEW",
                "mid": "g3",
                "dt": "2024-11-11",
                "season": 2025,
                "conf": "SEC",
                "perf": 0.4,
                "pw": 1.0,
            },
            {
                "tid": "SEC1",
                "mid": "g3",
                "dt": "2024-11-11",
                "season": 2025,
                "conf": "SEC",
                "perf": 0.2,
                "pw": 1.0,
            },
        ]
    )
    gen = TeamPerformanceRatingGenerator(
        performance_column="perf",
        column_names=ColumnNames(team_id="tid", match_id="mid", start_date="dt", league="conf"),
        use_off_def_split=False,
        rating_change_multiplier_offense=0.25,
        performance_coefficients={"team_rating": 1.0},
        scale_participation_weights=False,
        auto_scale_participation_weights=False,
        rating_reversion_period_column="season",
        rating_reversion_count_column="pw",
        rating_reversion_retention=0.5,
        rating_reversion_min_periods=1,
        rating_reversion_anchor="population",
        start_population_follows_current_league=True,
        features_out=[RatingKnownFeatures.TEAM_OFF_RATING],
    )
    calibrate_on_earlier_evidence(gen, df.filter(pl.col("season") == 2024))
    gen._performance_predictor.intercept = 0.0
    gen._performance_predictor.coefficients = {"team_rating": 1.0}
    gen.start_rating_generator.league_ratings = {"B12": 0.8, "SEC": 0.2}
    object.__setattr__(gen._calibration_state, "league_ratings", (("B12", 0.8), ("SEC", 0.2)))
    gen._refresh_compiled_performance_predictor()

    out = gen.fit_transform(df)
    col = gen.features_out[0]
    assert float(
        out.filter((pl.col("mid") == "g2") & (pl.col("tid") == "TEX"))[col][0]
    ) == pytest.approx(0.5, abs=1e-12)
    assert float(
        out.filter((pl.col("mid") == "g3") & (pl.col("tid") == "SEC_NEW"))[col][0]
    ) == pytest.approx(0.4, abs=1e-12)


def test_game_retention_memo_exact_and_replay_parity() -> None:
    """Finding 5: offense_population_game_retention < 1 uses active-rate memo with exact post-transfer math."""
    g = 0.8
    df = _frame(
        [
            _row("mover", "TA", "g1", "2024-01-02T12:00:00", 2024, "A", 0.8),
            _row("b1", "TB", "g1", "2024-01-02T12:00:00", 2024, "B", 0.2),
            _row("mover", "TB", "g2", "2024-01-10T12:00:00", 2024, "B", 0.68),
            _row("b1", "TB2", "g2", "2024-01-10T12:00:00", 2024, "B", 0.2),
            _row("mover", "TB", "g3", "2024-01-11T12:00:00", 2024, "B", 0.5),
            _row("b1", "TB2", "g3", "2024-01-11T12:00:00", 2024, "B", 0.2),
        ]
    )
    build = partial(
        _calibrated_gen,
        df.filter(pl.col("mid") == "g1"),
        with_weights=True,
        rating_change_multiplier_offense=0.0,
        rating_reversion_retention=1.0,
        offense_population_game_retention=g,
        league_ratings={"A": 0.8, "B": 0.2},
    )

    gen = build()
    out = gen.fit_transform(df)
    col = gen.PLAYER_OFF_RATING_COL
    expected_g2_mover = g * 0.8 + 0.2 - g * 0.2
    mean_log_rate = math.log(0.5 * (math.exp(expected_g2_mover) + math.exp(0.2)))
    shrunk_log_rate = math.log(0.5 * (math.exp(g * expected_g2_mover) + math.exp(g * 0.2)))
    expected_g3_mover = g * expected_g2_mover + mean_log_rate - shrunk_log_rate
    expected_g3_b1 = g * 0.2 + mean_log_rate - shrunk_log_rate

    assert _val(out, col, "g2", "mover") == pytest.approx(expected_g2_mover, abs=1e-12)
    assert _val(out, col, "g3", "mover") == pytest.approx(expected_g3_mover, abs=1e-12)
    assert _val(out, col, "g3", "b1") == pytest.approx(expected_g3_b1, abs=1e-12)

    rep = build()
    prep = rep._prepare_prediction_sample_batch_input(df, rep.column_names)
    ctx = rep._build_replayed_loss_context(prep, "weighted_mse")
    assert ctx is not None and not ctx.supports_vectorized
    expected_mse = ((0.5 - expected_g3_mover) ** 2 + (0.2 - expected_g3_b1) ** 2) / 6.0
    c = np.array([1.0], dtype=np.float64)
    assert rep._evaluate_weighted_mse_loss_with_fixed_performance_predictor(
        prep, c, 0.0
    ) == pytest.approx(expected_mse, abs=1e-12)
    assert ctx.evaluate(
        coefficients=c, intercept=0.0, scratch=ctx.create_scratch()
    ) == pytest.approx(expected_mse, abs=1e-12)


def test_activity_window_excludes_inactive_player_before_new_conference_debut() -> None:
    df = _frame(
        [
            _row("mover", "TA1", "g1", "2024-01-02T12:00:00", 2024, "A", 0.9),
            _row("stay", "TA2", "g1", "2024-01-02T12:00:00", 2024, "A", 0.5),
            _row("stay", "TA2", "g2", "2024-05-31T12:00:00", 2024, "A", 0.5),
            _row("stay2", "TA1", "g2", "2024-05-31T12:00:00", 2024, "A", 0.5),
            _row("rookie", "TA1", "g3", "2024-06-01T12:00:00", 2024, "A", 0.5),
            _row("stay", "TA2", "g3", "2024-06-01T12:00:00", 2024, "A", 0.5),
        ]
    )
    cal = df.filter(pl.col("mid") == "g1")
    for max_days, expected in ((600, (0.9 + 0.5 + 0.5) / 3.0), (100, 0.5)):
        gen = _calibrated_gen(
            cal,
            rating_change_multiplier_offense=1.0,
            rating_reversion_retention=1.0,
            start_max_days_ago_league_entities=max_days,
            league_ratings={"A": 0.7},
        )
        out = gen.fit_transform(df)
        assert _val(out, gen.PLAYER_OFF_RATING_COL, "g3", "rookie") == pytest.approx(
            expected, abs=1e-12
        )


def test_validation_refusals() -> None:
    df = _frame(
        [
            _row("p1", "T1", "g1", "2024-01-02T12:00:00", 2024, "A", 0.8),
            _row("p2", "T2", "g1", "2024-01-02T12:00:00", 2024, "B", 0.2),
        ]
    )
    gen_no_league = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=ColumnNames(player_id="pid", team_id="tid", match_id="mid", start_date="dt"),
        use_off_def_split=False,
        rating_change_multiplier_offense=0.25,
        performance_coefficients={"player_rating": 1.0},
        start_population_follows_current_league=True,
    )
    with pytest.raises(ValueError, match="declared league column"):
        calibrate_on_earlier_evidence(gen_no_league, df)

    with pytest.raises(ValueError, match="staged rating kernel"):
        StagedPlayerPerformanceRatingGenerator(
            performance_column="perf",
            anchor_performance_column="perf",
            anchor_update_weight_column="pw",
            anchor_probability_tolerance=0.01,
            post_match_performance_column="perf",
            post_match_participation_weight_column="pw",
            rating_change_multiplier_offense=0.25,
            start_population_follows_current_league=True,
        )

    with pytest.raises(ValueError, match="LeagueStartRatingOptimizer does not support"):
        LeagueStartRatingOptimizer(_make_gen(follow=True))
