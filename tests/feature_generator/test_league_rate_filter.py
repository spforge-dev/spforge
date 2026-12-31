"""Focused regression tests for LeagueRateLevelFilter."""

from __future__ import annotations

import datetime as dt
import math

import polars as pl
import pytest

from spforge.feature_generator._league_rate_filter import (
    BINOMIAL_LOGIT,
    GAUSSIAN_IDENTITY,
    LeagueRateLevelFilter,
    _expit,
    _LevelState,
    _Observation,
    fit_shared_variances,
)


@pytest.mark.parametrize(
    ("mean", "variance", "made", "events"),
    [
        # Real NCAAMB block2 cases where undamped Newton diverged to -133..-1770:
        (-5.03, 2.84, 6.0, 52.0),
        (-5.15, 2.90, 11.0, 52.0),
        (-5.62, 12.10, 7.0, 38.0),
        (-5.55, 5.94, 3.0, 43.0),
        # Extreme tail start with large prior variance:
        (-20.0, 50.0, 10.0, 50.0),
        # Boundary counts (all misses / all makes):
        (-2.0, 10.0, 0.0, 50.0),
        (-5.0, 10.0, 50.0, 50.0),
        # Far-tail prior with all events made (reviewer stress case):
        (-5.35, 3.8, 3.0, 3.0),
    ],
)
def test_observe_binomial_converges_to_posterior_mode(
    mean: float, variance: float, made: float, events: float
) -> None:
    state = _LevelState(initial_rate=0.08, family=BINOMIAL_LOGIT)
    state.level = mean
    state.p_ll = variance

    state.observe_binomial(made=made, events=events, playoff=False, playoff_offset=0.0)

    eta = state.level
    p = _expit(eta)
    gradient = made - events * p - (eta - mean) / variance
    assert math.isfinite(eta)
    assert abs(gradient) < 1e-10
    assert 0.0 < p < 1.0
    assert 0.0 < state.p_ll < variance


def test_league_rate_filter_zero_block_opener_stays_finite() -> None:
    """An opening zero-block game followed by normal games must stay well-behaved."""
    rows: list[dict[str, object]] = []
    start = dt.date(2019, 11, 5)
    game_counts = [
        (0, 45),
        (6, 52),
        (4, 38),
        (5, 40),
        (3, 35),
        (7, 44),
        (0, 36),
        (8, 46),
    ]
    for idx, (made, events) in enumerate(game_counts):
        game_date = start + dt.timedelta(days=idx * 4)
        for ev in range(events):
            rows.append(
                {
                    "game_id": f"g{idx}",
                    "game_date": game_date,
                    "season": 2019 if idx < 5 else 2020,
                    "entity_id": 16,
                    "is_playoffs": False,
                    "action_number": ev,
                    "blocked": 1.0 if ev < made else 0.0,
                }
            )
    events = pl.DataFrame(rows)
    requests = events.select("game_id", "game_date", "season", "entity_id").unique(
        maintain_order=True
    )
    flt = LeagueRateLevelFilter(
        output="opp_block_rate",
        label_column="blocked",
        initial_rate=0.08,
        entity_column="entity_id",
        family=BINOMIAL_LOGIT,
        selection_metric="one_step_binomial_deviance",
    )
    out = flt.fit_transform(requests, events=events)
    rates = out["opp_block_rate"].to_list()
    assert all(math.isfinite(r) and 1e-4 < r < 0.99 for r in rates)



def _synthetic_multi_entity_events(*, family: str = BINOMIAL_LOGIT) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Three-season multi-entity synthetic events (plus a debut entity entering in season 2021)."""
    rows: list[dict[str, object]] = []
    # Seasons 2020, 2021, 2022; entities 1, 2, 3 play all 3 seasons, entity 4 debuts in 2021.
    season_starts = {2020: dt.date(2020, 1, 1), 2021: dt.date(2021, 1, 1), 2022: dt.date(2022, 1, 1)}
    entity_levels = {
        1: {2020: 0.08, 2021: 0.12, 2022: 0.10},
        2: {2020: 0.11, 2021: 0.07, 2022: 0.09},
        3: {2020: 0.06, 2021: 0.10, 2022: 0.13},
        4: {2021: 0.09, 2022: 0.11},
    }
    for season, start in season_starts.items():
        for ent, by_season in entity_levels.items():
            if season not in by_season:
                continue
            base_rate = by_season[season]
            for g_idx in range(8):
                game_date = start + dt.timedelta(days=g_idx * 5)
                is_po = g_idx >= 6
                rate = min(0.9, max(0.02, base_rate + 0.004 * g_idx + (0.02 if is_po else 0.0)))
                n_ev = 25
                made = round(rate * n_ev)
                gid = f"s{season}_e{ent}_g{g_idx}"
                for ev in range(n_ev):
                    val = (1.0 if ev < made else 0.0) if family == BINOMIAL_LOGIT else (rate + (0.01 if ev % 2 else -0.01))
                    rows.append(
                        {
                            "game_id": gid,
                            "game_date": game_date,
                            "season": season,
                            "entity_id": ent,
                            "is_playoffs": is_po,
                            "action_number": ev,
                            "label": val,
                        }
                    )
    events = pl.DataFrame(rows)
    requests = events.select("game_id", "game_date", "season", "entity_id").unique(maintain_order=True)
    return events, requests


@pytest.mark.parametrize("family", [BINOMIAL_LOGIT, GAUSSIAN_IDENTITY])
def test_shared_variances_prefix_consistency_and_new_entity(family: str) -> None:
    """shared_variances=True must be strictly prefix-consistent, handle debut/unseen entities, and log shared records."""
    events, requests = _synthetic_multi_entity_events(family=family)
    metric = (
        "one_step_binomial_deviance" if family == BINOMIAL_LOGIT else "one_step_gaussian_deviance"
    )
    init_rate = 0.09 if family == BINOMIAL_LOGIT else 0.0

    full = LeagueRateLevelFilter(
        output="env_rate",
        label_column="label",
        initial_rate=init_rate,
        entity_column="entity_id",
        family=family,
        selection_metric=metric,
        shared_variances=True,
    )
    full_out = full.fit_transform(requests, events=events)

    # Exactly one shared record per season (3 seasons).
    assert len(full.fitted_variances) == 3
    assert all(rec["shared"] is True and rec["entity"] is None for rec in full.fitted_variances)
    assert full.fitted_variances[0]["entities"] == 0
    assert full.fitted_variances[1]["entities"] == 3
    assert full.fitted_variances[2]["entities"] == 4
    if family == GAUSSIAN_IDENTITY:
        assert full.fitted_variances[2]["observation_variance"] is not None
        assert math.isfinite(float(full.fitted_variances[2]["observation_variance"]))

    # Strict prefix consistency at mid-2021 and mid-2022 cutoffs (no leakage across or within seasons).
    for cutoff in (dt.date(2021, 1, 20), dt.date(2022, 1, 15)):
        ev_cut = events.filter(pl.col("game_date") <= cutoff)
        req_cut = requests.filter(pl.col("game_date") <= cutoff)
        partial = LeagueRateLevelFilter(
            output="env_rate",
            label_column="label",
            initial_rate=init_rate,
            entity_column="entity_id",
            family=family,
            selection_metric=metric,
            shared_variances=True,
        )
        partial_out = partial.fit_transform(req_cut, events=ev_cut)
        joined = full_out.filter(pl.col("game_date") <= cutoff).join(
            partial_out.rename({"env_rate": "partial_rate"}),
            on=["game_id", "entity_id"],
            how="inner",
        )
        assert joined.height == req_cut.height
        diffs = (joined["env_rate"] - joined["partial_rate"]).abs()
        assert diffs.max() == 0.0

    # Debut entity (entity 4 in 2021) updates normally and unseen entity in future_transform gets initial_rate.
    future_df = pl.DataFrame(
        {
            "game_id": ["f1", "f2"],
            "game_date": [dt.date(2023, 1, 1), dt.date(2023, 1, 1)],
            "season": [2023, 2023],
            "entity_id": [4, 999],
        }
    )
    fut_out = full.future_transform(future_df)
    vals = dict(zip(fut_out["entity_id"].to_list(), fut_out["env_rate"].to_list(), strict=True))
    assert math.isfinite(vals[4])
    assert vals[999] == pytest.approx(init_rate, abs=1e-12)


def test_shared_variances_reaches_exact_zero_without_bound_flag() -> None:
    """Stationary noisy series around a constant rate must search all dims and reach exact 0.0 without bound flag."""
    prefixes: list[list[_Observation]] = []
    for ent in range(10):
        obs: list[_Observation] = []
        idx = 0
        for season in (2020, 2021, 2022):
            for g in range(6):
                # Alternating i.i.d.-like noise around 0.10 so any positive drift/jump hurts one-step deviance.
                made = 4.0 if (idx + ent) % 2 == 0 else 6.0
                obs.append(_Observation(index=idx, season=season, playoff=g >= 4, total=made, weight=50.0))
                idx += 1
        prefixes.append(obs)
    variances, deviance, searched, at_bound, sigma2 = fit_shared_variances(
        prefixes, initial_rate=0.10, family=BINOMIAL_LOGIT
    )
    assert searched == (True, True, True)
    assert variances == (0.0, 0.0, 0.0)
    assert at_bound is False
    assert math.isfinite(deviance)
    assert sigma2 is None


def test_shared_variances_single_entity_league_mode() -> None:
    """shared_variances=True works cleanly on a single-entity league filter."""
    events, requests = _synthetic_multi_entity_events(family=BINOMIAL_LOGIT)
    events_lg = events.with_columns(pl.lit("ncaamb").alias("league"))
    requests_lg = (
        requests.select("game_id", "game_date", "season")
        .unique(maintain_order=True)
        .with_columns(pl.lit("ncaamb").alias("league"))
    )
    flt = LeagueRateLevelFilter(
        output="league_rate",
        label_column="label",
        initial_rate=0.09,
        entity_column="league",
        family=BINOMIAL_LOGIT,
        selection_metric="one_step_binomial_deviance",
        shared_variances=True,
    )
    out = flt.fit_transform(requests_lg, events=events_lg)
    assert out["league_rate"].null_count() == 0
    assert all(math.isfinite(v) for v in out["league_rate"].to_list())
    assert len(flt.fitted_variances) == 3
    assert flt.fitted_variances[1]["entities"] == 1
    assert flt.fitted_variances[2]["entities"] == 1


def test_shared_variances_default_off_matches_explicit_false() -> None:
    """Default shared_variances=False matches explicit False identically (and preserves per-entity records)."""
    events, requests = _synthetic_multi_entity_events(family=BINOMIAL_LOGIT)
    f_def = LeagueRateLevelFilter(
        output="env_rate",
        label_column="label",
        initial_rate=0.09,
        entity_column="entity_id",
        family=BINOMIAL_LOGIT,
        selection_metric="one_step_binomial_deviance",
    )
    f_off = LeagueRateLevelFilter(
        output="env_rate",
        label_column="label",
        initial_rate=0.09,
        entity_column="entity_id",
        family=BINOMIAL_LOGIT,
        selection_metric="one_step_binomial_deviance",
        shared_variances=False,
    )
    out_def = f_def.fit_transform(requests, events=events)
    out_off = f_off.fit_transform(requests, events=events)
    assert out_def.equals(out_off)
    assert f_def.fitted_variances == f_off.fitted_variances
    assert all("shared" not in rec for rec in f_def.fitted_variances)
