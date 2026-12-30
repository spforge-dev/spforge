"""Tests for opt-in current-league start pool and population reversion."""

from __future__ import annotations

import copy
import pickle
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from spforge.data_structures import ColumnNames
from spforge.ratings import (
    PlayerPerformanceRatingGenerator,
    RatingKnownFeatures,
    StagedPlayerPerformanceRatingGenerator,
    TeamPerformanceRatingGenerator,
)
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


def _transfer_frame() -> pl.DataFrame:
    """Two-conference history with a star transfer, newcomers, unseen conf, and 3 seasons."""
    rows: list[dict] = []

    def add_game(
        mid: str,
        dt: str,
        season: int,
        conf: str | None,
        team1: str,
        players1: list[tuple[str, str, float]],
        team2: str,
        players2: list[tuple[str, str, float]],
    ) -> None:
        for tid, plist in ((team1, players1), (team2, players2)):
            for pid, pos, perf in plist:
                rows.append(
                    {
                        "pid": pid,
                        "tid": tid,
                        "mid": mid,
                        "dt": dt,
                        "season": season,
                        "conf": conf,
                        "pos": pos,
                        "perf": perf,
                        "perf_def": 1.0 - perf,
                        "pw": 1.0,
                        "ppw": 1.0,
                        "dpw": 1.0,
                        "pdpw": 1.0,
                    }
                )

    # Season 1: establish HIGH (~0.80) and LOW (~0.20) pools.
    for d in range(1, 7):
        dt = f"{(date(2024, 1, 1) + timedelta(days=d)).isoformat()}T12:00:00"
        add_game(
            f"h{d}",
            dt,
            2024,
            "HIGH",
            "TH1",
            [("mover", "G", 0.90), ("h1", "F", 0.78)],
            "TH2",
            [("h2", "G", 0.76), ("h3", "F", 0.74)],
        )
        add_game(
            f"l{d}",
            dt,
            2024,
            "LOW",
            "TL1",
            [("l1", "G", 0.22), ("l2", "F", 0.18)],
            "TL2",
            [("l3", "G", 0.20), ("l4", "F", 0.20)],
        )

    # Season 2 day 10: mover transfers HIGH -> LOW and plays noon opener in LOW.
    # Same calendar date also has an evening LOW game with newcomer `same_day_rookie`.
    add_game(
        "s2_l1",
        "2024-11-10T12:00:00",
        2025,
        "LOW",
        "TL1",
        [("mover", "G", 0.85), ("l2", "F", 0.20)],
        "TL2",
        [("l3", "G", 0.20), ("l4", "F", 0.20)],
    )
    add_game(
        "s2_l2",
        "2024-11-10T18:00:00",
        2025,
        "LOW",
        "TL3",
        [("same_day_rookie", "G", 0.25), ("l1", "G", 0.22)],
        "TL4",
        [("l5", "F", 0.20), ("l6", "F", 0.20)],
    )

    # Season 2 day 12: newcomers debut in LOW and HIGH AFTER mover moved into LOW.
    add_game(
        "s2_l3",
        "2024-11-12T12:00:00",
        2025,
        "LOW",
        "TL1",
        [("next_day_low_g", "G", 0.25), ("next_day_low_f", "F", 0.20)],
        "TL2",
        [("l3", "G", 0.20), ("l4", "F", 0.20)],
    )
    add_game(
        "s2_h1",
        "2024-11-12T12:00:00",
        2025,
        "HIGH",
        "TH1",
        [("next_day_high_g", "G", 0.75), ("h1", "F", 0.78)],
        "TH2",
        [("h2", "G", 0.76), ("h3", "F", 0.74)],
    )

    # Season 3: later season boundary after mover's transfer (still in LOW).
    add_game(
        "s3_l1",
        "2025-11-10T12:00:00",
        2026,
        "LOW",
        "TL1",
        [("mover", "G", 0.80), ("l2", "F", 0.20)],
        "TL2",
        [("l3", "G", 0.20), ("l4", "F", 0.20)],
    )

    return pl.DataFrame(rows, schema_overrides={"conf": pl.String})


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
        rating_change_multiplier_offense=0.3,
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


def test_default_off_invariance() -> None:
    df = _transfer_frame()
    cal = df.filter(pl.col("season") == 2024)

    g_omitted = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=_cols(),
        use_off_def_split=False,
        rating_change_multiplier_offense=0.3,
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
    calibrate_on_earlier_evidence(g_omitted, cal)
    calibrate_on_earlier_evidence(g_false, cal)

    out_omitted = g_omitted.fit_transform(df)
    out_false = g_false.fit_transform(df)

    assert out_omitted.equals(out_false)
    _assert_same_state(g_omitted, g_false)
    assert g_false._start_pool_snapshot is not None
    assert g_false._start_pool_snapshot.leagues is None
    # With option off, mover stays in their first league ("HIGH") forever.
    mover_idx = g_false._array_player_state.player_index("mover")
    assert mover_idx is not None
    assert g_false._array_player_state.leagues[mover_idx] == "HIGH"


def test_transfer_moves_start_pool_and_reversion_keeps_earned_skill() -> None:
    df = _transfer_frame()
    cal = df.filter(pl.col("season") == 2024)

    g_off = _make_gen(follow=False)
    g_on = _make_gen(follow=True)
    calibrate_on_earlier_evidence(g_off, cal)
    calibrate_on_earlier_evidence(g_on, cal)

    out_off = g_off.fit_transform(df)
    out_on = g_on.fit_transform(df)
    col = g_on.PLAYER_OFF_RATING_COL

    def val(out: pl.DataFrame, mid: str, pid: str) -> float:
        return float(out.filter((pl.col("mid") == mid) & (pl.col("pid") == pid))[col][0])

    # Season 1: identical before any transfer happens.
    s1_off = out_off.filter(pl.col("season") == 2024)[col].to_numpy()
    s1_on = out_on.filter(pl.col("season") == 2024)[col].to_numpy()
    np.testing.assert_allclose(s1_on, s1_off, rtol=0.0, atol=1e-15)

    # Season 2 opener in LOW: mover reverts toward LOW (not HIGH), so rating is lower than off,
    # while keeping earned skill well above LOW's pool (~0.20).
    mover_s2_off = val(out_off, "s2_l1", "mover")
    mover_s2_on = val(out_on, "s2_l1", "mover")
    low_rookie_s2_off = val(out_off, "s2_l2", "same_day_rookie")
    assert low_rookie_s2_off + 0.15 < mover_s2_on < mover_s2_off - 0.15

    # Same-day newcomer in LOW (`s2_l2`) uses day-start frozen pool (before mover's s2_l1 update).
    assert val(out_on, "s2_l2", "same_day_rookie") == pytest.approx(low_rookie_s2_off, abs=1e-12)

    # Next-day newcomers: mover is now in LOW's active pool and gone from HIGH's active pool.
    assert val(out_on, "s2_l3", "next_day_low_g") > val(out_off, "s2_l3", "next_day_low_g") + 0.05
    assert val(out_on, "s2_h1", "next_day_high_g") < val(out_off, "s2_h1", "next_day_high_g") - 0.01

    # Season 3 boundary after transfer: mover continues reverting toward LOW, not HIGH.
    assert val(out_on, "s3_l1", "mover") < val(out_off, "s3_l1", "mover") - 0.15

    # Persisted state records mover's current league ("LOW").
    mover_idx = g_on._array_player_state.player_index("mover")
    assert mover_idx is not None
    assert g_on._array_player_state.leagues[mover_idx] == "LOW"


def test_league_x_position_keeps_position_part() -> None:
    df = _transfer_frame()
    cal = df.filter(pl.col("season") == 2024)

    g_off = _make_gen(follow=False, with_group=True)
    g_on = _make_gen(follow=True, with_group=True)
    calibrate_on_earlier_evidence(g_off, cal)
    calibrate_on_earlier_evidence(g_on, cal)

    out_off = g_off.fit_transform(df)
    out_on = g_on.fit_transform(df)
    col = g_on.PLAYER_OFF_RATING_COL

    def val(out: pl.DataFrame, mid: str, pid: str) -> float:
        return float(out.filter((pl.col("mid") == mid) & (pl.col("pid") == pid))[col][0])

    # mover is a guard ("G"): LOW|G rises and HIGH|G falls, while LOW|F is completely untouched.
    assert val(out_on, "s2_l3", "next_day_low_g") > val(out_off, "s2_l3", "next_day_low_g") + 0.05
    assert val(out_on, "s2_h1", "next_day_high_g") < val(out_off, "s2_h1", "next_day_high_g") - 0.02
    assert val(out_on, "s2_l3", "next_day_low_f") == pytest.approx(
        val(out_off, "s2_l3", "next_day_low_f"), abs=1e-12
    )
    mover_idx = g_on._array_player_state.player_index("mover")
    assert mover_idx is not None
    assert g_on._array_player_state.leagues[mover_idx] == "LOW|G"


def test_team_conference_realignment() -> None:
    rows: list[dict] = []
    for d in range(1, 7):
        dt = (date(2024, 1, 1) + timedelta(days=d)).isoformat()
        rows.extend(
            [
                {
                    "tid": "TEX",
                    "mid": f"b12_{d}",
                    "dt": dt,
                    "season": 2024,
                    "conf": "B12",
                    "perf": 0.9,
                    "pw": 1.0,
                },
                {
                    "tid": "B12_O",
                    "mid": f"b12_{d}",
                    "dt": dt,
                    "season": 2024,
                    "conf": "B12",
                    "perf": 0.8,
                    "pw": 1.0,
                },
                {
                    "tid": "SEC_1",
                    "mid": f"sec_{d}",
                    "dt": dt,
                    "season": 2024,
                    "conf": "SEC",
                    "perf": 0.2,
                    "pw": 1.0,
                },
                {
                    "tid": "SEC_2",
                    "mid": f"sec_{d}",
                    "dt": dt,
                    "season": 2024,
                    "conf": "SEC",
                    "perf": 0.2,
                    "pw": 1.0,
                },
            ]
        )
    # Realignment: TEX moves B12 -> SEC in 2025, followed by a newcomer in SEC.
    rows.extend(
        [
            {
                "tid": "TEX",
                "mid": "s2_1",
                "dt": "2024-11-10",
                "season": 2025,
                "conf": "SEC",
                "perf": 0.85,
                "pw": 1.0,
            },
            {
                "tid": "SEC_1",
                "mid": "s2_1",
                "dt": "2024-11-10",
                "season": 2025,
                "conf": "SEC",
                "perf": 0.2,
                "pw": 1.0,
            },
            {
                "tid": "SEC_NEW",
                "mid": "s2_2",
                "dt": "2024-11-12",
                "season": 2025,
                "conf": "SEC",
                "perf": 0.3,
                "pw": 1.0,
            },
            {
                "tid": "SEC_2",
                "mid": "s2_2",
                "dt": "2024-11-12",
                "season": 2025,
                "conf": "SEC",
                "perf": 0.2,
                "pw": 1.0,
            },
        ]
    )
    df = pl.DataFrame(rows)
    cal = df.filter(pl.col("season") == 2024)

    def build(follow: bool) -> TeamPerformanceRatingGenerator:
        return TeamPerformanceRatingGenerator(
            performance_column="perf",
            column_names=ColumnNames(team_id="tid", match_id="mid", start_date="dt", league="conf"),
            use_off_def_split=False,
            rating_change_multiplier_offense=0.3,
            performance_coefficients={"team_rating": 1.0},
            rating_reversion_period_column="season",
            rating_reversion_count_column="pw",
            rating_reversion_retention=0.5,
            rating_reversion_min_periods=1,
            rating_reversion_anchor="population",
            start_population_follows_current_league=follow,
            features_out=[RatingKnownFeatures.TEAM_OFF_RATING],
        )

    t_off, t_on = build(False), build(True)
    calibrate_on_earlier_evidence(t_off, cal)
    calibrate_on_earlier_evidence(t_on, cal)
    out_off, out_on = t_off.fit_transform(df), t_on.fit_transform(df)
    col = t_on.features_out[0]

    tex_off = float(out_off.filter((pl.col("mid") == "s2_1") & (pl.col("tid") == "TEX"))[col][0])
    tex_on = float(out_on.filter((pl.col("mid") == "s2_1") & (pl.col("tid") == "TEX"))[col][0])
    new_off = float(
        out_off.filter((pl.col("mid") == "s2_2") & (pl.col("tid") == "SEC_NEW"))[col][0]
    )
    new_on = float(out_on.filter((pl.col("mid") == "s2_2") & (pl.col("tid") == "SEC_NEW"))[col][0])

    assert tex_on < tex_off - 0.15  # reverted toward SEC instead of B12
    assert new_on > new_off + 0.08  # TEX now sits in SEC's active start pool


def test_unseen_conference_and_missing_league_semantics() -> None:
    df = _transfer_frame()
    # Add:
    # 1. A row where established HIGH player `h1` has conf=None in season 2 -> must keep HIGH!
    # 2. A never-seen player `mystery1` with conf=None -> isolated missing pool (not HIGH/LOW).
    # 3. A second never-seen player `mystery2` with conf=None next day -> joins mystery1's pool.
    # 4. A brand-new unseen conference "NEW_CONF" with two players across two days.
    extra = pl.DataFrame(
        [
            {
                "pid": "h1",
                "tid": "TH1",
                "mid": "miss1",
                "dt": "2024-11-15T12:00:00",
                "season": 2025,
                "conf": None,
                "pos": "F",
                "perf": 0.78,
                "perf_def": 0.22,
                "pw": 1.0,
                "ppw": 1.0,
                "dpw": 1.0,
                "pdpw": 1.0,
            },
            {
                "pid": "mystery1",
                "tid": "TM1",
                "mid": "miss1",
                "dt": "2024-11-15T12:00:00",
                "season": 2025,
                "conf": None,
                "pos": "F",
                "perf": 0.05,
                "perf_def": 0.95,
                "pw": 1.0,
                "ppw": 1.0,
                "dpw": 1.0,
                "pdpw": 1.0,
            },
            {
                "pid": "mystery2",
                "tid": "TM1",
                "mid": "miss2",
                "dt": "2024-11-16T12:00:00",
                "season": 2025,
                "conf": None,
                "pos": "F",
                "perf": 0.05,
                "perf_def": 0.95,
                "pw": 1.0,
                "ppw": 1.0,
                "dpw": 1.0,
                "pdpw": 1.0,
            },
            {
                "pid": "h2",
                "tid": "TH2",
                "mid": "miss2",
                "dt": "2024-11-16T12:00:00",
                "season": 2025,
                "conf": "HIGH",
                "pos": "G",
                "perf": 0.76,
                "perf_def": 0.24,
                "pw": 1.0,
                "ppw": 1.0,
                "dpw": 1.0,
                "pdpw": 1.0,
            },
            {
                "pid": "unseen1",
                "tid": "TN1",
                "mid": "nc1",
                "dt": "2024-11-17T12:00:00",
                "season": 2025,
                "conf": "NEW_CONF",
                "pos": "G",
                "perf": 0.95,
                "perf_def": 0.05,
                "pw": 1.0,
                "ppw": 1.0,
                "dpw": 1.0,
                "pdpw": 1.0,
            },
            {
                "pid": "unseen2",
                "tid": "TN2",
                "mid": "nc1",
                "dt": "2024-11-17T12:00:00",
                "season": 2025,
                "conf": "NEW_CONF",
                "pos": "G",
                "perf": 0.95,
                "perf_def": 0.05,
                "pw": 1.0,
                "ppw": 1.0,
                "dpw": 1.0,
                "pdpw": 1.0,
            },
            {
                "pid": "unseen3",
                "tid": "TN1",
                "mid": "nc2",
                "dt": "2024-11-18T12:00:00",
                "season": 2025,
                "conf": "NEW_CONF",
                "pos": "G",
                "perf": 0.90,
                "perf_def": 0.10,
                "pw": 1.0,
                "ppw": 1.0,
                "dpw": 1.0,
                "pdpw": 1.0,
            },
            {
                "pid": "mystery1",
                "tid": "TL1",
                "mid": "nc2",
                "dt": "2024-11-18T12:00:00",
                "season": 2025,
                "conf": "LOW",
                "pos": "F",
                "perf": 0.20,
                "perf_def": 0.80,
                "pw": 1.0,
                "ppw": 1.0,
                "dpw": 1.0,
                "pdpw": 1.0,
            },
        ],
        schema=df.schema,
    )
    full = pl.concat([df, extra])
    cal = df.filter(pl.col("season") == 2024)

    for with_group in (False, True):
        gen = _make_gen(follow=True, with_group=with_group)
        calibrate_on_earlier_evidence(gen, cal)
        out = gen.fit_transform(full)
        col = gen.PLAYER_OFF_RATING_COL

        def val(mid: str, pid: str, frame: pl.DataFrame = out, column: str = col) -> float:
            return float(frame.filter((pl.col("mid") == mid) & (pl.col("pid") == pid))[column][0])

        # h1 had conf=None on miss1 -> kept HIGH (or HIGH|F), did NOT join missing pool!
        h1_idx = gen._array_player_state.player_index("h1")
        assert h1_idx is not None
        assert gen._array_player_state.leagues[h1_idx] == ("HIGH|F" if with_group else "HIGH")

        # mystery1 debuted with conf=None -> default_start_rating (never pooled with HIGH/LOW).
        default_start = float(gen.start_rating_generator.default_start_rating)
        assert val("miss1", "mystery1") == pytest.approx(default_start, abs=1e-12)

        # mystery2 debuted with conf=None next day -> starts from mystery1's updated rating ONLY
        # (well below default_start and NOT contaminated by h1!).
        assert val("miss2", "mystery2") < default_start - 0.05

        # mystery1 later played in LOW -> graduated out of missing pool into LOW (or LOW|F).
        m1_idx = gen._array_player_state.player_index("mystery1")
        assert m1_idx is not None
        assert gen._array_player_state.leagues[m1_idx] == ("LOW|F" if with_group else "LOW")

        # unseen1 debuted in unseen NEW_CONF -> default_start_rating; unseen3 next day uses
        # NEW_CONF's active pool (higher than default_start).
        assert val("nc1", "unseen1") == pytest.approx(default_start, abs=1e-12)
        assert val("nc2", "unseen3") > default_start + 0.05


def test_mid_day_split_and_future_immutability() -> None:
    df = _transfer_frame()
    cal = df.filter(pl.col("season") == 2024)

    whole = _make_gen(follow=True, with_group=True)
    calibrate_on_earlier_evidence(whole, cal)
    whole_out = whole.fit_transform(df)

    # Split RIGHT IN THE MIDDLE OF 2024-11-10 (between noon s2_l1 and evening s2_l2)!
    part1 = df.filter((pl.col("season") == 2024) | (pl.col("mid") == "s2_l1"))
    part2 = df.filter(pl.col("mid") == "s2_l2")
    part3 = df.filter(pl.col("dt") >= "2024-11-12T00:00:00")

    parted = _make_gen(follow=True, with_group=True)
    calibrate_on_earlier_evidence(parted, cal)
    p1_out = parted.fit_transform(part1)

    # Future transform on same-day s2_l2 must match whole fit AND not mutate `parted`!
    snap_before = copy.deepcopy(parted)
    fut_s2_l2 = parted.future_transform(part2.drop("perf"))
    _assert_same_state(snap_before, parted)

    col = whole.PLAYER_OFF_RATING_COL
    expected_s2_l2 = whole_out.filter(pl.col("mid") == "s2_l2").sort(["mid", "tid", "pid"])
    actual_fut = fut_s2_l2.sort(["mid", "tid", "pid"])
    np.testing.assert_allclose(
        actual_fut[col].to_numpy(), expected_s2_l2[col].to_numpy(), rtol=0.0, atol=1e-12
    )

    # Now continue fitting part2 and part3 -> must match whole fit bit-for-bit in output & state.
    p2_out = parted.fit_transform(part2)
    p3_out = parted.fit_transform(part3)
    combined = pl.concat([p1_out, p2_out, p3_out]).sort(["mid", "tid", "pid"])
    expected = whole_out.sort(["mid", "tid", "pid"])
    np.testing.assert_allclose(
        combined[col].to_numpy(), expected[col].to_numpy(), rtol=0.0, atol=1e-12
    )
    _assert_same_state(whole, parted)


@pytest.mark.parametrize(
    ("extra_kwargs", "with_group", "expect_vectorized"),
    [
        (
            dict(
                use_off_def_split=True,
                defense_performance_column="perf_def",
                rating_change_multiplier_defense=0.2,
                start_offense_use_league_quantile=True,
                start_offense_league_quantile=0.25,
                start_defense_use_league_quantile=True,
                start_defense_league_quantile=0.25,
                rating_reversion_defense_retention=0.5,
            ),
            False,
            True,
        ),
        (
            dict(
                use_off_def_split=True,
                defense_performance_column="perf_def",
                rating_change_multiplier_defense=0.2,
                start_offense_use_league_quantile=False,
                rating_reversion_defense_retention=0.6,
            ),
            True,
            True,
        ),
        (
            dict(
                use_off_def_split=False,
                offense_population_game_retention=0.8,
                offense_anchor_game_retention=0.9,
            ),
            False,
            False,
        ),
        (
            dict(
                use_off_def_split=False,
                rating_update_propagation_strength=0.1,
                rating_update_relation_mode="league",
            ),
            False,
            False,
        ),
    ],
)
def test_replay_scalar_vectorized_and_direct_mse_parity(
    extra_kwargs: dict,
    with_group: bool,
    expect_vectorized: bool,
) -> None:
    df = _transfer_frame()
    # Add a missing-league row too so replay covers missing-league semantics.
    missing_row = pl.DataFrame(
        [
            {
                "pid": "h1",
                "tid": "TH1",
                "mid": "m_null",
                "dt": "2024-11-15T12:00:00",
                "season": 2025,
                "conf": None,
                "pos": "F",
                "perf": 0.77,
                "perf_def": 0.23,
                "pw": 1.0,
                "ppw": 1.0,
                "dpw": 1.0,
                "pdpw": 1.0,
            },
            {
                "pid": "unseen_null",
                "tid": "TN9",
                "mid": "m_null",
                "dt": "2024-11-15T12:00:00",
                "season": 2025,
                "conf": None,
                "pos": "F",
                "perf": 0.15,
                "perf_def": 0.85,
                "pw": 1.0,
                "ppw": 1.0,
                "dpw": 1.0,
                "pdpw": 1.0,
            },
        ],
        schema=df.schema,
    )
    full = pl.concat([df, missing_row])
    cal = df.filter(pl.col("season") == 2024)

    gen = _make_gen(follow=True, with_group=with_group, with_weights=True, **extra_kwargs)
    calibrate_on_earlier_evidence(gen, cal)

    prepared = gen._prepare_prediction_sample_batch_input(full, gen.column_names)
    ctx = gen._build_replayed_loss_context(prepared, "weighted_mse")
    assert ctx is not None
    assert ctx.supports_vectorized is expect_vectorized

    coeffs = np.array([1.0], dtype=np.float64)
    intercept = float(gen._performance_predictor.intercept)

    direct = gen._evaluate_weighted_mse_loss_with_fixed_performance_predictor(
        prepared, coeffs, intercept
    )
    scratch = ctx.create_scratch()
    scalar = ctx.evaluate(coefficients=coeffs, intercept=intercept, scratch=scratch)
    assert scalar == pytest.approx(direct, rel=0.0, abs=1e-12)

    # Also verify prepared_input was NOT mutated by direct evaluation (repeat gives same result).
    direct_repeat = gen._evaluate_weighted_mse_loss_with_fixed_performance_predictor(
        prepared, coeffs, intercept
    )
    assert direct_repeat == pytest.approx(direct, rel=0.0, abs=1e-15)

    if expect_vectorized:
        items = [
            (np.array([1.0], dtype=np.float64), intercept),
            (np.array([0.8], dtype=np.float64), intercept + 0.02),
            (np.array([1.2], dtype=np.float64), intercept - 0.02),
        ]
        vec_losses = ctx.evaluate_batch(items, ctx.create_vectorized_scratch(len(items)))
        for lane, (c_lane, b_lane) in enumerate(items):
            lane_scalar = ctx.evaluate(coefficients=c_lane, intercept=b_lane, scratch=scratch)
            assert vec_losses[lane] == pytest.approx(lane_scalar, rel=0.0, abs=1e-12)


def test_activity_window_excludes_inactive_player_before_new_conference_debut() -> None:
    df = _transfer_frame().filter(pl.col("season") == 2024)
    # Add a game 400 days later in HIGH without mover (mover hasn't debuted in LOW yet).
    # With start_max_days_ago_league_entities=100, mover is already excluded from HIGH's pool.
    later = pl.DataFrame(
        [
            {
                "pid": "h1",
                "tid": "TH1",
                "mid": "g_keep",
                "dt": "2025-02-01T12:00:00",
                "season": 2025,
                "conf": "HIGH",
                "pos": "F",
                "perf": 0.70,
                "perf_def": 0.30,
                "pw": 1.0,
                "ppw": 1.0,
                "dpw": 1.0,
                "pdpw": 1.0,
            },
            {
                "pid": "h2",
                "tid": "TH2",
                "mid": "g_keep",
                "dt": "2025-02-01T12:00:00",
                "season": 2025,
                "conf": "HIGH",
                "pos": "G",
                "perf": 0.70,
                "perf_def": 0.30,
                "pw": 1.0,
                "ppw": 1.0,
                "dpw": 1.0,
                "pdpw": 1.0,
            },
            {
                "pid": "rookie_late",
                "tid": "TH1",
                "mid": "g_rookie",
                "dt": "2025-02-05T12:00:00",
                "season": 2025,
                "conf": "HIGH",
                "pos": "G",
                "perf": 0.70,
                "perf_def": 0.30,
                "pw": 1.0,
                "ppw": 1.0,
                "dpw": 1.0,
                "pdpw": 1.0,
            },
            {
                "pid": "h2",
                "tid": "TH2",
                "mid": "g_rookie",
                "dt": "2025-02-05T12:00:00",
                "season": 2025,
                "conf": "HIGH",
                "pos": "G",
                "perf": 0.70,
                "perf_def": 0.30,
                "pw": 1.0,
                "ppw": 1.0,
                "dpw": 1.0,
                "pdpw": 1.0,
            },
        ],
        schema=df.schema,
    )
    full = pl.concat([df, later])

    g_long = _make_gen(follow=True, start_max_days_ago_league_entities=600)
    g_short = _make_gen(follow=True, start_max_days_ago_league_entities=100)
    calibrate_on_earlier_evidence(g_long, df)
    calibrate_on_earlier_evidence(g_short, df)
    out_long = g_long.fit_transform(full)
    out_short = g_short.fit_transform(full)

    col = g_long.PLAYER_OFF_RATING_COL
    r_long = float(
        out_long.filter((pl.col("mid") == "g_rookie") & (pl.col("pid") == "rookie_late"))[col][0]
    )
    r_short = float(
        out_short.filter((pl.col("mid") == "g_rookie") & (pl.col("pid") == "rookie_late"))[col][0]
    )
    # With 100-day window, inactive mover (rating ~0.90, >390 days ago) is excluded, so rookie starts lower.
    assert r_short < r_long - 0.02


def test_validation_refusals() -> None:
    df = _transfer_frame().filter(pl.col("season") == 2024)
    gen_no_league = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=ColumnNames(player_id="pid", team_id="tid", match_id="mid", start_date="dt"),
        use_off_def_split=False,
        rating_change_multiplier_offense=0.3,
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
            rating_change_multiplier_offense=0.3,
            start_population_follows_current_league=True,
        )
