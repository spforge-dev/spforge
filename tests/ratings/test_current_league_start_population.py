"""Tests for opt-in current-league start pool and population reversion."""

from __future__ import annotations

import copy
import inspect
import math
import pickle
from datetime import date, timedelta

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
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        league="conf",
    )
    if with_group:
        kwargs["position"] = "pos"
    if with_weights:
        kwargs["participation_weight"] = "pw"
        kwargs["projected_participation_weight"] = "ppw"
        kwargs["defense_participation_weight"] = "dpw"
        kwargs["projected_defense_participation_weight"] = "pdpw"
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


def _set_fixed_linear_calibration(
    gen: PlayerPerformanceRatingGenerator,
    cal_df: pl.DataFrame,
    *,
    default_start: float = 0.5,
    league_ratings: dict[str, float] | None = None,
    default_def_start: float = 0.5,
    defense_league_ratings: dict[str, float] | None = None,
) -> None:
    """Calibrate normally then pin predictor intercept=0 and known league seeds for hand oracles."""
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
    state = gen._calibration_state
    assert state is not None
    gen._calibration_state = copy.copy(state)
    object.__setattr__(
        gen._calibration_state,
        "default_start_rating",
        gen.start_rating_generator.default_start_rating,
    )
    object.__setattr__(
        gen._calibration_state,
        "default_defense_start_rating",
        gen.defense_start_rating_generator.default_start_rating,
    )
    object.__setattr__(
        gen._calibration_state,
        "league_ratings",
        tuple(sorted(gen.start_rating_generator.league_ratings.items())),
    )
    object.__setattr__(
        gen._calibration_state,
        "defense_league_ratings",
        tuple(sorted(gen.defense_start_rating_generator.league_ratings.items())),
    )
    gen._refresh_compiled_performance_predictor()


def _make_gen(
    *,
    follow: bool,
    with_group: bool = False,
    with_weights: bool = False,
    **extra,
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


def _val(out: pl.DataFrame, col: str, mid: str, pid: str) -> float:
    return float(out.filter((pl.col("mid") == mid) & (pl.col("pid") == pid))[col][0])


def test_default_off_invariance_signature_and_calibration_recipe() -> None:
    # Constructor signature: new flag must be keyword-only and appended after existing params,
    # never shifting positional arguments like column_names.
    params = list(inspect.signature(PlayerPerformanceRatingGenerator.__init__).parameters.values())
    flag_param = inspect.signature(PlayerPerformanceRatingGenerator.__init__).parameters[
        "start_population_follows_current_league"
    ]
    assert flag_param.kind is inspect.Parameter.KEYWORD_ONLY
    assert flag_param.default is False
    assert params[-2].name == "start_population_follows_current_league"

    df = pl.DataFrame(
        [
            _row("p1", "TA1", "g1", "2024-01-02T12:00:00", 2024, "A", 0.8),
            _row("p2", "TA2", "g1", "2024-01-02T12:00:00", 2024, "A", 0.8),
            _row("p3", "TB1", "g2", "2024-01-02T12:00:00", 2024, "B", 0.2),
            _row("p4", "TB2", "g2", "2024-01-02T12:00:00", 2024, "B", 0.2),
            _row("p1", "TB1", "g3", "2024-11-10T12:00:00", 2025, "B", 0.6),
            _row("p4", "TB2", "g3", "2024-11-10T12:00:00", 2025, "B", 0.2),
        ],
        schema_overrides={"conf": pl.String},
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
    g_false = _make_gen(follow=False)
    g_on = _make_gen(follow=True)

    # Off recipe omits the flag (old artifacts stay valid); on recipe records it.
    assert "start_population_follows_current_league" not in dict(calibration_source_recipe(g_false))
    assert dict(calibration_source_recipe(g_on))["start_population_follows_current_league"] is True

    calibrate_on_earlier_evidence(g_omitted, cal)
    calibrate_on_earlier_evidence(g_false, cal)
    calibrate_on_earlier_evidence(g_on, cal)

    # Installing an off calibration into an on generator (and vice versa) must be refused.
    g_mismatch = _make_gen(follow=True)
    with pytest.raises(ValueError, match="source transformation recipe"):
        g_mismatch.install_calibration_state(g_false._calibration_state)
    g_mismatch_off = _make_gen(follow=False)
    with pytest.raises(ValueError, match="source transformation recipe"):
        g_mismatch_off.install_calibration_state(g_on._calibration_state)

    # History validation contract requires league when enabled.
    contract_on = g_on.history_validation_contract
    assert contract_on is not None
    assert "conf" in contract_on.future_required_columns

    out_omitted = g_omitted.fit_transform(df)
    out_false = g_false.fit_transform(df)
    assert out_omitted.equals(out_false)
    _assert_same_state(g_omitted, g_false)
    assert g_false._start_pool_snapshot is not None
    assert g_false._start_pool_snapshot.leagues is None
    assert (
        g_false._array_player_state.leagues[g_false._array_player_state.player_index("p1")] == "A"
    )


@pytest.mark.parametrize("with_noon_debutant", [True, False])
def test_hand_computed_day_start_freeze_midday_split_and_pools(with_noon_debutant: bool) -> None:
    """Exact hand example from review Finding 1 across all 4 paths and midday split.

    Day 1 (S1): mover is A's sole active player at 0.8; inc_b is B's sole active player at 0.2.
    Day 10 noon (S2): mover transfers to B. Pre-match reversion pulls mover from 0.8 toward B (0.2)
        with retention 0.5 -> 0.5. Update with perf=0.9, step=0.25 -> 0.5 + 0.25*(0.9 - 0.5) = 0.6.
        Opponent is either debutant a_r1 in A (starts at 0.8, perf=0.4 -> 0.7) or inc_b in B
        (no debutant in A at noon, testing lazy first read of A in the evening!).
    Day 10 evening (S2): a_r2 debuts in A -> MUST start at exact 0.8 in uninterrupted history,
        midday-split future_transform, midday-split continued fit, and all 3 replay kernels.
    Day 11 (S2): b_r1 debuts in B (mover=0.6, inc_b=0.2) -> exact 0.4;
        a_r3 debuts in A -> exact 0.75 (if a_r1 at 0.7 and a_r2 at 0.8) or 0.8 (only a_r2 at 0.8).
    """
    rows = [
        # Day 1: establish A={mover: 0.8} and B={inc_b: 0.2} (zero residual so ratings stay exact).
        _row("mover", "TA", "s1_g1", "2024-01-02T12:00:00", 2024, "A", 0.8),
        _row("inc_b", "TB", "s1_g1", "2024-01-02T12:00:00", 2024, "B", 0.2),
        # Day 10 noon: mover transfers to B and reverts 0.8 -> 0.5, then updates to 0.6.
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
        # Day 10 evening: a_r2 debuts in A; must read day-start frozen pool (0.8), not reverted 0.5.
        _row("a_r2", "TA", "s2_g2_eve", "2024-11-10T18:00:00", 2025, "A", 0.8),
        _row("inc_b", "TB", "s2_g2_eve", "2024-11-10T18:00:00", 2025, "B", 0.2),
        # Day 11: next-day newcomers in B (mover=0.6 + inc_b=0.2 -> 0.4) and A (mover gone!).
        _row("b_r1", "TB", "s2_g3_next", "2024-11-11T12:00:00", 2025, "B", 0.4),
        _row("a_r3", "TA", "s2_g3_next", "2024-11-11T12:00:00", 2025, "A", 0.75),
    ]
    df = pl.DataFrame(rows, schema_overrides={"conf": pl.String})
    cal = df.filter(pl.col("season") == 2024)

    def make_calibrated() -> PlayerPerformanceRatingGenerator:
        gen = _make_gen(follow=True, with_weights=True)
        _set_fixed_linear_calibration(
            gen, cal, default_start=0.5, league_ratings={"A": 0.8, "B": 0.2}
        )
        return gen

    whole = make_calibrated()
    out = whole.fit_transform(df)
    col = whole.PLAYER_OFF_RATING_COL

    assert _val(out, col, "s2_g1_noon", "mover") == pytest.approx(0.5, abs=1e-12)
    if with_noon_debutant:
        assert _val(out, col, "s2_g1_noon", "a_r1") == pytest.approx(0.8, abs=1e-12)
    # Evening debutant in A MUST start at exact day-start 0.8 (never 0.5).
    assert _val(out, col, "s2_g2_eve", "a_r2") == pytest.approx(0.8, abs=1e-12)
    # Next-day B newcomer sees mover (0.6) and inc_b (0.2) -> exact 0.4.
    assert _val(out, col, "s2_g3_next", "b_r1") == pytest.approx(0.4, abs=1e-12)
    # Next-day A newcomer sees A without mover: mean(0.7, 0.8) = 0.75 or mean(0.8) = 0.8.
    expected_a_next = 0.75 if with_noon_debutant else 0.8
    assert _val(out, col, "s2_g3_next", "a_r3") == pytest.approx(expected_a_next, abs=1e-12)

    # Midday split after s2_g1_noon: future_transform AND continued fit must both start a_r2 at 0.8.
    part1 = df.filter(pl.col("mid").is_in(["s1_g1", "s2_g1_noon"]))
    part2 = df.filter(pl.col("mid") == "s2_g2_eve")
    part3 = df.filter(pl.col("mid") == "s2_g3_next")

    parted = make_calibrated()
    p1_out = parted.fit_transform(part1)
    snap_before = copy.deepcopy(parted)
    fut_eve = parted.future_transform(part2.drop("perf"))
    _assert_same_state(snap_before, parted)
    assert _val(fut_eve, col, "s2_g2_eve", "a_r2") == pytest.approx(0.8, abs=1e-12)

    p2_out = parted.fit_transform(part2)
    p3_out = parted.fit_transform(part3)
    assert _val(p2_out, col, "s2_g2_eve", "a_r2") == pytest.approx(0.8, abs=1e-12)
    assert _val(p3_out, col, "s2_g3_next", "b_r1") == pytest.approx(0.4, abs=1e-12)
    assert _val(p3_out, col, "s2_g3_next", "a_r3") == pytest.approx(expected_a_next, abs=1e-12)
    combined = pl.concat([p1_out, p2_out, p3_out]).sort(["mid", "tid", "pid"])
    np.testing.assert_allclose(
        combined[col].to_numpy(), out.sort(["mid", "tid", "pid"])[col].to_numpy(), atol=1e-12
    )
    _assert_same_state(whole, parted)

    # Exact hand-computed weighted MSE must match direct, scalar replay, AND vectorized replay.
    replay_gen = make_calibrated()
    prep = replay_gen._prepare_prediction_sample_batch_input(df, replay_gen.column_names)
    ctx = replay_gen._build_replayed_loss_context(prep, "weighted_mse")
    assert ctx is not None and ctx.supports_vectorized

    # Squared errors across all 8 rows (weight 1.0 each):
    # s1_g1: (0.8-0.8)^2 + (0.2-0.2)^2 = 0
    # s2_noon: mover (0.9-0.5)^2 = 0.16; opp: (0.4-0.8)^2 = 0.16 if debutant else 0
    # s2_eve: (0.8-0.8)^2 + (0.2-0.2)^2 = 0
    # s2_next: b_r1 (0.4-0.4)^2 = 0; a_r3 (0.75 - expected_a_next)^2
    expected_mse = (
        0.16 + (0.16 if with_noon_debutant else 0.0) + (0.75 - expected_a_next) ** 2
    ) / 8.0
    coeffs = np.array([1.0], dtype=np.float64)
    direct = replay_gen._evaluate_weighted_mse_loss_with_fixed_performance_predictor(
        prep, coeffs, 0.0
    )
    scalar = ctx.evaluate(coefficients=coeffs, intercept=0.0, scratch=ctx.create_scratch())
    vec = ctx.evaluate_batch(
        [(coeffs, 0.0), (np.array([0.8]), 0.05)], ctx.create_vectorized_scratch(2)
    )
    assert direct == pytest.approx(expected_mse, abs=1e-12)
    assert scalar == pytest.approx(expected_mse, abs=1e-12)
    assert vec[0] == pytest.approx(expected_mse, abs=1e-12)


def test_hand_computed_team_shrink_uses_destination_population() -> None:
    """Finding 2: team shrink measures each entrant against its own destination, never unrelated leagues."""

    def run_with_unrelated_conf_level(c_level: float) -> tuple[float, float, float]:
        rows = [
            _row("p1", "TA1", "s1_a", "2024-01-02T12:00:00", 2024, "A", 0.8),
            _row("p2", "TA2", "s1_a", "2024-01-02T12:00:00", 2024, "A", 0.6),
            _row("b1", "TB1", "s1_b", "2024-01-02T12:00:00", 2024, "B", 0.2),
            _row("b2", "TB2", "s1_b", "2024-01-02T12:00:00", 2024, "B", 0.2),
            _row("c1", "TC1", "s1_c", "2024-01-02T12:00:00", 2024, "C", c_level),
            _row("c2", "TC2", "s1_c", "2024-01-02T12:00:00", 2024, "C", c_level),
            # Season 2: p1 (0.8) and p2 (0.6) enter B (active mean 0.2) together on TB1.
            _row("p1", "TB1", "s2_g", "2024-11-10T12:00:00", 2025, "B", 0.55),
            _row("p2", "TB1", "s2_g", "2024-11-10T12:00:00", 2025, "B", 0.35),
            _row("b1", "TB2", "s2_g", "2024-11-10T12:00:00", 2025, "B", 0.2),
            _row("b2", "TB2", "s2_g", "2024-11-10T12:00:00", 2025, "B", 0.2),
        ]
        df = pl.DataFrame(rows, schema_overrides={"conf": pl.String})
        cal = df.filter(pl.col("season") == 2024)
        # retention=1.0 isolates team shrink: shared = ((0.8-0.2)+(0.6-0.2))/2 = 0.5,
        # shrink=0.5 -> change = -0.25 -> p1=0.55, p2=0.35!
        gen = _make_gen(
            follow=True,
            with_weights=True,
            rating_change_multiplier_offense=1.0,
            rating_reversion_retention=1.0,
            rating_reversion_team_shrink=0.5,
        )
        _set_fixed_linear_calibration(
            gen,
            cal,
            default_start=0.5,
            league_ratings={"A": 0.7, "B": 0.2, "C": c_level},
        )
        out = gen.fit_transform(df)
        col = gen.PLAYER_OFF_RATING_COL

        # Also check replay parity.
        gen2 = _make_gen(
            follow=True,
            with_weights=True,
            rating_change_multiplier_offense=1.0,
            rating_reversion_retention=1.0,
            rating_reversion_team_shrink=0.5,
        )
        _set_fixed_linear_calibration(
            gen2,
            cal,
            default_start=0.5,
            league_ratings={"A": 0.7, "B": 0.2, "C": c_level},
        )
        prep = gen2._prepare_prediction_sample_batch_input(df, gen2.column_names)
        ctx = gen2._build_replayed_loss_context(prep, "weighted_mse")
        assert ctx is not None
        scalar = ctx.evaluate(
            coefficients=np.array([1.0]), intercept=0.0, scratch=ctx.create_scratch()
        )
        return _val(out, col, "s2_g", "p1"), _val(out, col, "s2_g", "p2"), scalar

    p1_hi, p2_hi, loss_hi = run_with_unrelated_conf_level(0.95)
    p1_lo, p2_lo, loss_lo = run_with_unrelated_conf_level(0.05)

    assert p1_hi == pytest.approx(0.55, abs=1e-12)
    assert p2_hi == pytest.approx(0.35, abs=1e-12)
    assert p1_lo == pytest.approx(0.55, abs=1e-12)
    assert p2_lo == pytest.approx(0.35, abs=1e-12)
    assert loss_hi == pytest.approx(loss_lo, abs=1e-12)


def test_veteran_only_group_starts_quantile_clock() -> None:
    """Finding 2: a group populated solely by transferring veterans starts its quantile clock on arrival."""
    rows = [
        # Day 1: v1 finishes at 0.8 in A, v2 finishes at 0.2 in B.
        _row("v1", "TA", "g1", "2024-01-01T12:00:00", 2024, "A", 0.8),
        _row("v2", "TB", "g1", "2024-01-01T12:00:00", 2024, "B", 0.2),
        # Day 10: both veterans transfer into brand-new VET_ONLY (zero rookies yet!).
        # retention=1.0, multiplier=0.0 -> ratings stay exact 0.8 and 0.2.
        _row("v1", "TV1", "g2", "2024-01-11T12:00:00", 2024, "VET_ONLY", 0.8),
        _row("v2", "TV2", "g2", "2024-01-11T12:00:00", 2024, "VET_ONLY", 0.2),
        # Day 100: refresh activity inside 100-day window.
        _row("v1", "TV1", "g3", "2024-04-10T12:00:00", 2024, "VET_ONLY", 0.8),
        _row("v2", "TV2", "g3", "2024-04-10T12:00:00", 2024, "VET_ONLY", 0.2),
        # Day 120 (110 days after Day 10 arrival >= max_days_ago=100): first rookie in VET_ONLY!
        # Active pool is [0.2, 0.8]; 25th percentile is 0.2 + 0.25*(0.8-0.2) = 0.35 (NOT mean 0.5).
        _row("rookie", "TV1", "g4", "2024-04-30T12:00:00", 2024, "VET_ONLY", 0.35),
        _row("v2", "TV2", "g4", "2024-04-30T12:00:00", 2024, "VET_ONLY", 0.2),
    ]
    df = pl.DataFrame(rows, schema_overrides={"conf": pl.String})
    cal = df.filter(pl.col("mid") == "g1")

    def build() -> PlayerPerformanceRatingGenerator:
        gen = _make_gen(
            follow=True,
            with_weights=True,
            rating_change_multiplier_offense=0.0,
            rating_reversion_retention=1.0,
            start_offense_use_league_quantile=True,
            start_offense_league_quantile=0.25,
            start_max_days_ago_league_entities=100,
        )
        _set_fixed_linear_calibration(
            gen, cal, default_start=0.5, league_ratings={"A": 0.8, "B": 0.2}
        )
        return gen

    gen = build()
    out = gen.fit_transform(df)
    assert _val(out, gen.PLAYER_OFF_RATING_COL, "g4", "rookie") == pytest.approx(0.35, abs=1e-12)

    # Scalar & vectorized replay must also hit exact 0.35 (total MSE == 0.0 across all 8 rows!).
    rep = build()
    prep = rep._prepare_prediction_sample_batch_input(df, rep.column_names)
    ctx = rep._build_replayed_loss_context(prep, "weighted_mse")
    assert ctx is not None and ctx.supports_vectorized
    c = np.array([1.0], dtype=np.float64)
    assert ctx.evaluate(
        coefficients=c, intercept=0.0, scratch=ctx.create_scratch()
    ) == pytest.approx(0.0, abs=1e-12)
    vec = ctx.evaluate_batch([(c, 0.0)], ctx.create_vectorized_scratch(1))
    assert vec[0] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("experience_split", [False, True])
def test_newcomer_experience_offset_transfer_and_one_sided_debut(experience_split: bool) -> None:
    """Finding 3: transferring while carrying a newcomer offset leaves zero old-conference residue."""
    rows: list[dict] = []
    # Establish two veterans in A (0.5) and B (0.5) so established_count > 0 in both conferences.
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

    # Seed non-zero, distinct newcomer experience offsets at experience=1 in A vs B:
    # ra1 plays games 0 and 1 in A (big positive residual at game 1 -> offset[A, 1] > 0).
    # rb1 plays games 0 and 1 in B (big negative residual at game 1 -> offset[B, 1] < 0).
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
            # Mover `t_both`: game 0 in A (both sides exposed, perf=0.5), then transfers to B
            # for game 1 (perf=0.5) and graduates on game 2 in B!
            _row("t_both", "TA1", "tb_g0", "2024-01-15T12:00:00", 2024, "A", 0.5, perf_def=0.5),
            _row("va2", "TA2", "tb_g0", "2024-01-15T12:00:00", 2024, "A", 0.5, perf_def=0.5),
            _row("t_both", "TB1", "tb_g1", "2024-01-16T12:00:00", 2024, "B", 0.5, perf_def=0.5),
            _row("vb2", "TB2", "tb_g1", "2024-01-16T12:00:00", 2024, "B", 0.5, perf_def=0.5),
            _row("t_both", "TB1", "tb_g2", "2024-01-17T12:00:00", 2024, "B", 0.5, perf_def=0.5),
            _row("vb2", "TB2", "tb_g2", "2024-01-17T12:00:00", 2024, "B", 0.5, perf_def=0.5),
            # Asymmetric mover `t_asym`: game 0 in A with offense-only (pw=1, dpw=0),
            # then game 1 in B with defense-only (pw=0, dpw=1) -> first-ever defense in B!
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
    df = pl.DataFrame(rows, schema_overrides={"conf": pl.String})
    cal = df.filter(pl.col("mid") == "va_1")

    gen = _make_gen(
        follow=True,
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
    )
    _set_fixed_linear_calibration(
        gen,
        cal,
        default_start=0.5,
        league_ratings={"A": 0.5, "B": 0.5},
        default_def_start=0.5,
        defense_league_ratings={"A": 0.5, "B": 0.5},
    )
    out = gen.fit_transform(df)
    off_col = gen.PLAYER_OFF_RATING_COL
    def_col = gen.PLAYER_DEF_RATING_COL

    # Confirm the fixture actually created distinct non-zero offsets at experience=1 in A vs B.
    off_a = gen.start_rating_generator.experience_offsets["A"]
    off_b = gen.start_rating_generator.experience_offsets["B"]
    assert off_a[1] > 0.05 and off_b[1] < -0.05

    # Exact hand-computed check for t_both:
    # - Before tb_g0, offset[A, 0] == 0.0 (ra1 had perf=0.5 on seed_a0), and A's pool mean is 16/30.
    # - On tb_g0 in A, skill becomes pre_g0 + 0.25*(0.5 - pre_g0), then carries offset[A, 1].
    # - On tb_g1 in B, update adds 0.25*(0.5 - pre_g1), then the move swaps offset[A, 1] -> offset[B, 1]
    #   and graduates offset[B, 1] -> 0.0! Zero old-conference residue in graduated skill at tb_g2!
    pre_g0_off = _val(out, off_col, "tb_g0", "t_both")
    pre_g1_off = _val(out, off_col, "tb_g1", "t_both")
    pre_g2_off = _val(out, off_col, "tb_g2", "t_both")
    expected_g2_off = pre_g0_off + 0.25 * (0.5 - pre_g0_off) + 0.25 * (0.5 - pre_g1_off)
    assert pre_g2_off == pytest.approx(expected_g2_off, abs=1e-12)
    assert pre_g2_off == pytest.approx(0.5 if experience_split else 0.49375, abs=1e-12)

    pre_g0_def = _val(out, def_col, "tb_g0", "t_both")
    pre_g1_def = _val(out, def_col, "tb_g1", "t_both")
    pre_g2_def = _val(out, def_col, "tb_g2", "t_both")
    expected_g2_def = pre_g0_def + 0.25 * (0.5 - pre_g0_def) + 0.25 * (0.5 - pre_g1_def)
    assert pre_g2_def == pytest.approx(expected_g2_def, abs=1e-12)
    assert pre_g2_def == pytest.approx(0.5 if experience_split else 0.50625, abs=1e-12)

    # Asymmetric mover `t_asym`:
    # - Offense exposed on ta_g0 in A (carrying offset[A, 0] learned from tb_g0 = -1/120 ordinary or
    #   -1/160 split), zero offense weight on ta_g1 in B (change=0), moves to B via defense exposure
    #   on ta_g1, and graduates to 0.0 offset by ta_g2 with zero A/B offset leak!
    off_a0_before_asym = -0.00625 if experience_split else -1.0 / 120.0
    asym_g0_off = _val(out, off_col, "ta_g0", "t_asym")
    asym_g2_off = _val(out, off_col, "ta_g2", "t_asym")
    expected_asym_g2_off = (asym_g0_off - off_a0_before_asym) + 0.25 * (0.5 - asym_g0_off)
    assert asym_g2_off == pytest.approx(expected_asym_g2_off, abs=1e-12)
    assert gen._array_player_state.leagues[gen._array_player_state.player_index("t_asym")] == "B"


def test_league_x_position_and_missing_league_as_own_group() -> None:
    """Position part stays intact; missing league is its own isolated group (never -1)."""
    rows = [
        _row("mover", "TA", "g1", "2024-01-02T12:00:00", 2024, "A", 0.8, pos="G"),
        _row("ag2", "TA2", "g1", "2024-01-02T12:00:00", 2024, "A", 0.6, pos="G"),
        _row("bg1", "TB", "g2", "2024-01-02T12:00:00", 2024, "B", 0.2, pos="G"),
        _row("bf1", "TB2", "g2", "2024-01-02T12:00:00", 2024, "B", 0.4, pos="F"),
        # Missing-league player in its own isolated group __spforge_missing__|G (not pooled with A/B).
        _row("m1", "TM1", "g3", "2024-01-02T12:00:00", 2024, None, 0.1, pos="G"),
        _row("m2", "TM2", "g3", "2024-01-02T12:00:00", 2024, None, 0.1, pos="G"),
        # mover (G, 0.8) moves A -> B with retention=1.0, step=0.0 -> stays 0.8, joins B|G.
        _row("mover", "TB", "g4", "2024-11-10T12:00:00", 2025, "B", 0.8, pos="G"),
        _row("bg1", "TB2", "g4", "2024-11-10T12:00:00", 2025, "B", 0.2, pos="G"),
        # Next day newcomers:
        # - new_bg in B|G sees mean(mover=0.8, bg1=0.2) = 0.5
        # - new_bf in B|F sees only bf1=0.4 -> exact 0.4 (untouched by guard mover)
        # - new_ag in A|G sees only ag2=0.6 -> exact 0.6 (mover left A|G)
        # - new_mg in None|G sees only m1,m2=0.1 -> exact 0.1 (isolated missing group)
        _row("new_bg", "TB", "g5", "2024-11-11T12:00:00", 2025, "B", 0.5, pos="G"),
        _row("new_bf", "TB2", "g5", "2024-11-11T12:00:00", 2025, "B", 0.4, pos="F"),
        _row("new_ag", "TA", "g6", "2024-11-11T12:00:00", 2025, "A", 0.6, pos="G"),
        _row("new_mg", "TM1", "g6", "2024-11-11T12:00:00", 2025, None, 0.1, pos="G"),
    ]
    df = pl.DataFrame(rows, schema_overrides={"conf": pl.String})
    cal = df.filter(pl.col("season") == 2024)

    gen = _make_gen(
        follow=True,
        with_group=True,
        rating_change_multiplier_offense=1.0,
        rating_reversion_retention=1.0,
    )
    _set_fixed_linear_calibration(
        gen,
        cal,
        default_start=0.5,
        league_ratings={
            "A|G": 0.7,
            "B|G": 0.2,
            "B|F": 0.4,
            "__spforge_missing__|G": 0.1,
        },
    )
    out = gen.fit_transform(df)
    col = gen.PLAYER_OFF_RATING_COL

    assert _val(out, col, "g5", "new_bg") == pytest.approx(0.5, abs=1e-12)
    assert _val(out, col, "g5", "new_bf") == pytest.approx(0.4, abs=1e-12)
    assert _val(out, col, "g6", "new_ag") == pytest.approx(0.6, abs=1e-12)
    assert _val(out, col, "g6", "new_mg") == pytest.approx(0.1, abs=1e-12)
    assert gen._array_player_state.leagues[gen._array_player_state.player_index("mover")] == "B|G"
    assert (
        gen._array_player_state.leagues[gen._array_player_state.player_index("m1")]
        == "__spforge_missing__|G"
    )


def test_team_conference_realignment_exact() -> None:
    rows = [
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
        # Realignment: TEX enters SEC -> reverts 0.8 -> 0.5, updates with perf=0.9, step=0.25 -> 0.6.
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
        # Next day SEC_NEW starts at mean(TEX=0.6, SEC1=0.2) = 0.4.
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
    df = pl.DataFrame(rows)
    cal = df.filter(pl.col("season") == 2024)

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
    calibrate_on_earlier_evidence(gen, cal)
    gen._performance_predictor.intercept = 0.0
    gen._performance_predictor.coefficients = {"team_rating": 1.0}
    gen.start_rating_generator.league_ratings = {"B12": 0.8, "SEC": 0.2}
    object.__setattr__(
        gen._calibration_state,
        "league_ratings",
        (("B12", 0.8), ("SEC", 0.2)),
    )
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
    rows = [
        _row("mover", "TA", "g1", "2024-01-02T12:00:00", 2024, "A", 0.8),
        _row("b1", "TB", "g1", "2024-01-02T12:00:00", 2024, "B", 0.2),
        # Day 10: mover transfers to B with retention=1.0, multiplier=0.0 -> game pull alone acts!
        # B's day-start pool is {b1: 0.2}, so log(mean(exp(r))) = 0.2 and log(mean(exp(g*r))) = g*0.2.
        # mover: r' = g*0.8 + 0.2 - g*0.2 = 0.2 + 0.8*(0.8 - 0.2) = 0.68!
        _row("mover", "TB", "g2", "2024-01-10T12:00:00", 2024, "B", 0.68),
        _row("b1", "TB2", "g2", "2024-01-10T12:00:00", 2024, "B", 0.2),
        # Day 11: B's day-start pool is now {mover: 0.68, b1: 0.2}!
        _row("mover", "TB", "g3", "2024-01-11T12:00:00", 2024, "B", 0.5),
        _row("b1", "TB2", "g3", "2024-01-11T12:00:00", 2024, "B", 0.2),
    ]
    df = pl.DataFrame(rows, schema_overrides={"conf": pl.String})
    cal = df.filter(pl.col("mid") == "g1")

    def build() -> PlayerPerformanceRatingGenerator:
        gen = _make_gen(
            follow=True,
            with_weights=True,
            rating_change_multiplier_offense=0.0,
            rating_reversion_retention=1.0,
            offense_population_game_retention=g,
        )
        _set_fixed_linear_calibration(
            gen, cal, default_start=0.5, league_ratings={"A": 0.8, "B": 0.2}
        )
        return gen

    gen = build()
    out = gen.fit_transform(df)
    col = gen.PLAYER_OFF_RATING_COL

    # Day 10: exact 0.68
    expected_g2_mover = g * 0.8 + 0.2 - g * 0.2
    assert _val(out, col, "g2", "mover") == pytest.approx(expected_g2_mover, abs=1e-12)

    # Day 11: B's active pool is {0.68, 0.2}
    mean_log_rate = math.log(0.5 * (math.exp(expected_g2_mover) + math.exp(0.2)))
    shrunk_log_rate = math.log(0.5 * (math.exp(g * expected_g2_mover) + math.exp(g * 0.2)))
    expected_g3_mover = g * expected_g2_mover + mean_log_rate - shrunk_log_rate
    expected_g3_b1 = g * 0.2 + mean_log_rate - shrunk_log_rate
    assert _val(out, col, "g3", "mover") == pytest.approx(expected_g3_mover, abs=1e-12)
    assert _val(out, col, "g3", "b1") == pytest.approx(expected_g3_b1, abs=1e-12)

    # Direct MSE and scalar replay must match exact hand-computed MSE!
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
    rows = [
        _row("mover", "TA1", "g1", "2024-01-02T12:00:00", 2024, "A", 0.9),
        _row("stay", "TA2", "g1", "2024-01-02T12:00:00", 2024, "A", 0.5),
        # 150 days later: `stay` plays in A, `mover` has not played in 150 days.
        _row("stay", "TA2", "g2", "2024-05-31T12:00:00", 2024, "A", 0.5),
        _row("stay2", "TA1", "g2", "2024-05-31T12:00:00", 2024, "A", 0.5),
        # Next day: rookie debuts in A.
        # With multiplier=1.0, g1 sets mover=0.9, stay=0.5; g2 sets stay2=0.5.
        # - 600-day window: pool is {mover: 0.9, stay: 0.5, stay2: 0.5} -> 1.9 / 3.
        # - 100-day window: mover expired -> pool is {stay: 0.5, stay2: 0.5} -> 0.5.
        _row("rookie", "TA1", "g3", "2024-06-01T12:00:00", 2024, "A", 0.5),
        _row("stay", "TA2", "g3", "2024-06-01T12:00:00", 2024, "A", 0.5),
    ]
    df = pl.DataFrame(rows, schema_overrides={"conf": pl.String})
    cal = df.filter(pl.col("mid") == "g1")

    for max_days, expected in ((600, (0.9 + 0.5 + 0.5) / 3.0), (100, 0.5)):
        gen = _make_gen(
            follow=True,
            rating_change_multiplier_offense=1.0,
            rating_reversion_retention=1.0,
            start_max_days_ago_league_entities=max_days,
        )
        _set_fixed_linear_calibration(gen, cal, default_start=0.5, league_ratings={"A": 0.7})
        out = gen.fit_transform(df)
        assert _val(out, gen.PLAYER_OFF_RATING_COL, "g3", "rookie") == pytest.approx(
            expected, abs=1e-12
        )


def test_validation_refusals() -> None:
    df = pl.DataFrame(
        [
            _row("p1", "T1", "g1", "2024-01-02T12:00:00", 2024, "A", 0.8),
            _row("p2", "T2", "g1", "2024-01-02T12:00:00", 2024, "B", 0.2),
        ],
        schema_overrides={"conf": pl.String},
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

    gen_on = _make_gen(follow=True)
    with pytest.raises(ValueError, match="LeagueStartRatingOptimizer does not support"):
        LeagueStartRatingOptimizer(gen_on)
