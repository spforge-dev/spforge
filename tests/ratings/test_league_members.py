"""The per-league entity lists hold exactly what a scan of every entity finds."""

import numpy as np

from spforge.ratings._compiled_performance_predictor import (
    _RATING_UPDATE_RELATION_MODE_LEAGUE,
    _active_population_entities,
    _apply_league_rating_update_propagation,
    _new_league_members,
    _sorted_pair,
    _sync_league_members,
)

N_PLAYERS, N_LEAGUES, SIDE = 60, 4, 3
NONE = np.empty(0, dtype=np.int64)


def _history(seed, n_matches=80):
    """Sides of one league each, whose players keep changing leagues."""
    rng = np.random.default_rng(seed)
    n_sides = 2 * n_matches
    starts = np.arange(n_sides, dtype=np.int64) * SIDE
    lengths = np.full(n_sides, SIDE, dtype=np.int64)
    side_leagues = rng.integers(-1, N_LEAGUES, n_sides)
    players = np.concatenate(
        [rng.choice(N_PLAYERS, 2 * SIDE, replace=False) for _ in range(n_matches)]
    ).astype(np.int64)
    current = rng.integers(-1, N_LEAGUES, N_PLAYERS)
    return rng, starts, lengths, side_leagues, players, current


def _assert_members(members, leagues):
    starts, counts, entities = members
    for league in range(starts.shape[0]):
        start = starts[league]
        listed = entities[start : start + counts[league]]
        assert listed.tolist() == np.flatnonzero(leagues == league).tolist()


def test_synced_members_equal_a_scan_of_every_entity():
    for seed in range(5):
        rng, starts, lengths, side_leagues, players, live = _history(seed)
        row_leagues = np.repeat(side_leagues, SIDE)
        # A resumed pool: some entities moved after its day started.
        held = np.where(rng.random(N_PLAYERS) < 0.3, rng.integers(-1, N_LEAGUES, N_PLAYERS), live)
        members = _new_league_members(held, live, starts, lengths, players, NONE, row_leagues)
        _assert_members(members, held)
        synced = -1
        for row in range(0, players.shape[0], 4 * SIDE):
            _sync_league_members(members, held, live, players, synced, row)
            assert held.tolist() == live.tolist()
            _assert_members(members, live)
            last_days = rng.integers(-1, 20, N_PLAYERS)
            for league in range(-1, N_LEAGUES):
                in_league = (live == league) if league >= 0 else np.ones(N_PLAYERS, dtype=bool)
                expected = np.flatnonzero(in_league & (last_days >= 0) & (20 - last_days <= 9))
                active = _active_population_entities(20, league, members, last_days, 9)
                assert active.tolist() == expected.tolist()
            synced = row
            for index in range(row, row + 4 * SIDE):
                if index < players.shape[0] and row_leagues[index] >= 0:
                    live[players[index]] = row_leagues[index]


def test_league_propagation_equals_a_scan_of_every_entity():
    strength = 0.3
    for seed in range(5):
        rng, starts, lengths, side_leagues, players, current = _history(seed)
        members = _new_league_members(
            current, current, starts, lengths, players, side_leagues, NONE
        )
        off, defense = rng.normal(size=N_PLAYERS), rng.normal(size=N_PLAYERS)
        expected_off, expected_def, expected_current = off.copy(), defense.copy(), current.copy()
        for match in range(starts.shape[0] // 2):
            rows = slice(2 * SIDE * match, 2 * SIDE * (match + 1))
            sides = np.repeat([2 * match, 2 * match + 1], SIDE)
            off_changes, def_changes = rng.normal(size=2 * SIDE), rng.normal(size=2 * SIDE)
            _apply_league_rating_update_propagation(
                off,
                defense,
                players[rows],
                sides,
                off_changes,
                def_changes,
                side_leagues,
                current,
                members,
                strength,
                _RATING_UPDATE_RELATION_MODE_LEAGUE,
                True,
            )
            first, second = side_leagues[2 * match], side_leagues[2 * match + 1]
            for player, side in zip(players[rows], sides, strict=True):
                if side_leagues[side] >= 0:
                    expected_current[player] = side_leagues[side]
            if first >= 0 and second >= 0 and first != second:
                for league, side_rows in ((first, slice(0, SIDE)), (second, slice(SIDE, None))):
                    for player in range(N_PLAYERS):
                        if expected_current[player] == league and player not in players[rows]:
                            expected_off[player] += (
                                strength * off_changes[side_rows].cumsum()[-1] / SIDE
                            )
                            expected_def[player] += (
                                strength * def_changes[side_rows].cumsum()[-1] / SIDE
                            )
            assert current.tolist() == expected_current.tolist()
            _assert_members(members, current)
            assert off.tolist() == expected_off.tolist()
            assert defense.tolist() == expected_def.tolist()


def test_sorted_pair_equals_the_sorted_values():
    rng = np.random.default_rng(0)
    for size in (1, 2, 3, 50, 501):
        values = rng.integers(0, size, size) * 0.1
        ordered = np.sort(values)
        for lower in range(size):
            for upper in (lower, min(lower + 1, size - 1)):
                assert _sorted_pair(values, lower, upper) == (ordered[lower], ordered[upper])
