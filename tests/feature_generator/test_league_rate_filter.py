"""Focused regression tests for LeagueRateLevelFilter."""

from __future__ import annotations

import datetime as dt
import math

import polars as pl
import pytest

from spforge.feature_generator._league_rate_filter import (
    BINOMIAL_LOGIT,
    LeagueRateLevelFilter,
    _expit,
    _LevelState,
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
