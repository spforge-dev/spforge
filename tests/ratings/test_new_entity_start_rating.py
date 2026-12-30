import numpy as np
import polars as pl
import pytest

from spforge.data_structures import ColumnNames
from spforge.ratings import (
    PlayerPerformanceRatingGenerator,
    RatingKnownFeatures,
    _compiled_performance_predictor as kernel,
)
from spforge.ratings.start_rating_generator import StartRatingGenerator
from tests.ratings.calibration_support import calibrate_on_earlier_evidence


def _generator() -> PlayerPerformanceRatingGenerator:
    return PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=ColumnNames(
            player_id="player",
            team_id="team",
            match_id="game",
            start_date="date",
        ),
        use_off_def_split=False,
        rating_change_multiplier_offense=0.5,
        start_offense_use_league_quantile=False,
        performance_coefficients={"player_rating": 1.0},
        features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
    )


def test_a_new_entity_starts_at_the_current_league_not_the_calibrated_level():
    # The league performs at 0.2 while the rating is calibrated, then moves to
    # 0.8. A newcomer must start where the active entities are now.
    rows = []
    for week in range(1, 21):
        perf = 0.2 if week <= 4 else 0.8
        for player, team in (("a", "A"), ("b", "B")):
            rows.append(
                {
                    "player": player,
                    "team": team,
                    "game": f"g{week}",
                    "date": f"2021-01-{week:02d}",
                    "perf": perf,
                }
            )
    rows.append({"player": "rookie", "team": "A", "game": "g21", "date": "2021-01-21", "perf": 0.8})
    rows.append({"player": "a", "team": "A", "game": "g21", "date": "2021-01-21", "perf": 0.8})
    rows.append({"player": "b", "team": "B", "game": "g21", "date": "2021-01-21", "perf": 0.8})
    history = pl.DataFrame(rows)

    generator = _generator()
    calibrate_on_earlier_evidence(generator, history.filter(pl.col("perf") == 0.2))
    calibrated_start = generator.start_rating_generator.default_start_rating
    last = generator.fit_transform(history).filter(pl.col("game") == "g21")
    ratings = dict(zip(last["player"], last["player_off_rating_perf"], strict=True))

    assert ratings["rookie"] == pytest.approx((ratings["a"] + ratings["b"]) / 2)
    assert ratings["rookie"] > calibrated_start + 0.1


def test_a_newcomer_starts_from_the_day_start_state_when_updates_run_per_game():
    # Updates run per game, so the day's first game moves "a" and "b" before
    # the rookie's game. The rookie's start must not see that: every newcomer
    # of a day starts where a prediction made before the day would.
    rows = []
    for day in range(1, 8):
        perf = 1.0 if day == 7 else 0.5
        for game, players in (("1", ("a", "b")), ("2", ("c", "d"))):
            for player, team in zip(players, ("A", "B"), strict=True):
                rows.append(
                    {
                        "player": player,
                        "team": team,
                        "game": f"g{day}_{game}",
                        "date": f"2021-01-{day:02d}",
                        "perf": perf if game == "1" else 0.4 + 0.1 * (player == "c"),
                    }
                )
    rows.append(
        {"player": "rookie", "team": "A", "game": "g7_2", "date": "2021-01-07", "perf": 0.5}
    )
    history = pl.DataFrame(rows).with_columns(pl.col("game").alias("update_id"))

    def generator() -> PlayerPerformanceRatingGenerator:
        rating = _generator()
        rating.column_names = ColumnNames(
            player_id="player",
            team_id="team",
            match_id="game",
            start_date="date",
            update_match_id="update_id",
        )
        calibrate_on_earlier_evidence(rating, history.filter(pl.col("date") == "2021-01-01"))
        return rating

    full = generator().fit_transform(history).filter(pl.col("player") == "rookie")
    prefix = generator()
    prefix.fit_transform(history.filter(pl.col("date") < "2021-01-07"))
    future = prefix.future_transform(
        history.filter(pl.col("date") == "2021-01-07").drop("perf")
    ).filter(pl.col("player") == "rookie")

    assert full["player_off_rating_perf"][0] == pytest.approx(
        future["player_off_rating_perf"][0], abs=1e-12
    )


def _percentile_generator(**column_names: str) -> PlayerPerformanceRatingGenerator:
    return PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=ColumnNames(
            player_id="player",
            team_id="team",
            match_id="game",
            start_date="date",
            **column_names,
        ),
        use_off_def_split=False,
        rating_change_multiplier_offense=0.5,
        start_offense_use_league_quantile=True,
        start_offense_league_quantile=0.0,
        start_max_days_ago_league_entities=3,
        performance_coefficients={"player_rating": 1.0},
        features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
    )


def _daily_rows(day: int, players: list[tuple[str, str, str, float]]) -> list[dict]:
    return [
        {
            "player": player,
            "team": team,
            "pos": pos,
            "game": f"g{day}",
            "date": f"2021-01-{day:02d}",
            "perf": perf,
        }
        for player, team, pos, perf in players
    ]


def _pre_match_ratings(generator, history: pl.DataFrame, day: int) -> dict[str, float]:
    calibrate_on_earlier_evidence(generator, history.filter(pl.col("game") == "g1"))
    rows = generator.fit_transform(history).filter(pl.col("game") == f"g{day}")
    return dict(zip(rows["player"], rows["player_off_rating_perf"], strict=True))


def test_percentile_start_waits_until_the_population_was_observed_one_window():
    regulars = [("a", "A", "x", 0.9), ("b", "B", "x", 0.1)]
    rows = []
    for day in range(1, 9):
        joining = [("early", "A", "x", 0.5)] if day == 2 else []
        joining += [("late", "B", "x", 0.5)] if day == 8 else []
        rows += _daily_rows(day, regulars + joining)
    history = pl.DataFrame(rows)

    early = _pre_match_ratings(_percentile_generator(), history, 2)
    late = _pre_match_ratings(_percentile_generator(), history, 8)

    # Day 2: the population is one day old, so "early" enters with the
    # existing players at their mean. Day 8: "late" is a genuine newcomer and
    # starts at the population's lowest active rating (quantile 0).
    assert early["early"] == pytest.approx((early["a"] + early["b"]) / 2)
    assert late["late"] == pytest.approx(min(late["a"], late["b"]))
    assert late["late"] < (late["a"] + late["b"]) / 2 - 0.05


def test_start_populations_never_pool_positions():
    regulars = [
        ("x_strong", "A", "x", 0.9),
        ("x_weak", "B", "x", 0.7),
        ("y_strong", "A", "y", 0.3),
        ("y_weak", "B", "y", 0.1),
    ]
    rows = []
    for day in range(1, 9):
        rows += _daily_rows(day, regulars + ([("x_new", "A", "x", 0.8)] if day == 8 else []))
    ratings = _pre_match_ratings(_percentile_generator(position="pos"), pl.DataFrame(rows), 8)

    assert ratings["x_new"] == pytest.approx(ratings["x_weak"])
    assert ratings["x_new"] > max(ratings["y_strong"], ratings["y_weak"])


@pytest.mark.parametrize("min_count, uses_percentile", [(3, True), (4, False)])
def test_saved_count_gated_start_loads_with_its_saved_decision(min_count, uses_percentile):
    generator = StartRatingGenerator(max_days_ago_league_entities=10)
    for player, rating in (("p1", 0.2), ("p2", 0.5), ("p3", 0.8)):
        generator.update_player_rating(player, "L", 100, rating, 0.0)
    state = dict(generator.__dict__)
    del state["population_first_days"]
    state.update(use_league_quantile=True, league_quantile=0.0, min_count_for_percentiles=min_count)

    saved = StartRatingGenerator.__new__(StartRatingGenerator)
    saved.__setstate__(state)

    expected = 0.2 if uses_percentile else 0.5
    assert saved._calculate_start_rating_value(101, "L") == pytest.approx(expected)


def test_newcomer_experience_curve_learns_early_games_and_leaves_skill_clean():
    # Every newcomer performs 0.2 below the regulars in its first game and
    # 0.1 below in its second, then like them.
    rows = []
    regulars = [("a", "A", "x", 0.5), ("b", "B", "x", 0.5)]
    for day in range(1, 29):
        playing = list(regulars)
        for joined in range(1, day + 1, 2):
            experience = (day - joined) // 2
            if experience < 4 and (day - joined) % 2 == 0:
                perf = (0.3, 0.4, 0.5, 0.5)[experience]
                playing.append((f"n{joined}", "AB"[joined % 4 // 2], "x", perf))
        rows += _daily_rows(day, playing)
    history = pl.DataFrame(rows)

    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=ColumnNames(
            player_id="player", team_id="team", match_id="game", start_date="date"
        ),
        use_off_def_split=False,
        rating_change_multiplier_offense=0.5,
        start_max_days_ago_league_entities=3,
        start_newcomer_experience_games=2,
        performance_coefficients={"player_rating": 1.0},
        features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
    )
    calibrate_on_earlier_evidence(generator, history.filter(pl.col("game") == "g1"))
    generator.fit_transform(history)

    first_game, second_game = generator.start_rating_generator.experience_offsets[None]
    assert first_game < second_game < 0.0
    assert first_game == pytest.approx(-0.2, abs=0.07)
    assert second_game == pytest.approx(-0.1, abs=0.07)


def _prior_generator() -> PlayerPerformanceRatingGenerator:
    return PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=ColumnNames(
            player_id="player", team_id="team", match_id="game", start_date="date"
        ),
        use_off_def_split=False,
        rating_change_multiplier_offense=0.5,
        start_prior_column="prior",
        performance_coefficients={"player_rating": 1.0},
        features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
    )


def _prior_history(last_day: int = 30, probe_day: int = 30) -> pl.DataFrame:
    # Regulars perform 0.5. A newcomer with prior x joins every third day and
    # then performs 0.2 + x every day; "probe" (prior 0.5) joins on the last day.
    rows = []
    newcomers = {day: (f"n{day}", 0.1 * (day % 4)) for day in range(3, last_day - 2, 3)}
    for day in range(1, last_day + 1):
        playing = [("a", "A", None, 0.5), ("b", "B", None, 0.5)]
        for joined, (player, prior) in newcomers.items():
            if joined <= day:
                playing.append((player, "AB"[joined % 2], prior, 0.2 + prior))
        if day >= probe_day:
            playing.append(("probe", "A", 0.5, 0.7))
        rows += [
            {
                "player": player,
                "team": team,
                "prior": prior,
                "game": f"g{day}",
                "date": f"2021-01-{day:02d}",
                "perf": perf,
            }
            for player, team, prior, perf in playing
        ]
    return pl.DataFrame(rows, schema_overrides={"prior": pl.Float64})


def test_prior_started_newcomers_start_where_earlier_ones_settled():
    history = _prior_history()
    generator = _prior_generator()
    calibrate_on_earlier_evidence(generator, history.filter(pl.col("game") == "g1"))
    rows = generator.fit_transform(history)
    probe = rows.filter(pl.col("player") == "probe")["player_off_rating_perf"][0]

    # Settled newcomers sit near 0.2 + prior, so a 0.5 prior starts near 0.7.
    assert probe == pytest.approx(0.7, abs=0.05)
    assert generator.start_rating_generator.prior_stats[None][0] >= 3


def test_future_prior_start_matches_history_and_is_read_only():
    history = _prior_history()
    historical = _prior_generator()
    calibrate_on_earlier_evidence(historical, history.filter(pl.col("game") == "g1"))
    expected = historical.fit_transform(history).filter(pl.col("player") == "probe")[
        "player_off_rating_perf"
    ][0]

    generator = _prior_generator()
    calibrate_on_earlier_evidence(generator, history.filter(pl.col("game") == "g1"))
    generator.fit_transform(history.filter(pl.col("game") != "g30"))
    stats = [list(v) for v in generator.start_rating_generator.prior_stats.values()]
    future = history.filter(pl.col("game") == "g30").drop("perf")
    first = generator.future_transform(future)
    second = generator.future_transform(future)

    assert first.equals(second)
    assert first.filter(pl.col("player") == "probe")["player_off_rating_perf"][0] == pytest.approx(
        expected
    )
    assert [list(v) for v in generator.start_rating_generator.prior_stats.values()] == stats


def test_a_strong_prior_slows_a_newcomers_first_updates():
    def probe_moves(prior_games: float) -> float:
        history = _prior_history(31, probe_day=30).with_columns(
            pl.when(pl.col("player") == "probe").then(1.0).otherwise(pl.col("perf")).alias("perf")
        )
        generator = _prior_generator()
        generator.start_prior_games = prior_games
        calibrate_on_earlier_evidence(generator, history.filter(pl.col("game") == "g1"))
        out = generator.fit_transform(history).filter(pl.col("player") == "probe")
        ratings = out.sort("date")["player_off_rating_perf"].to_list()
        return ratings[1] - ratings[0]

    assert 0.0 < probe_moves(20.0) < probe_moves(0.0)


def test_prior_gain_rises_to_the_steady_speed():
    generator = _prior_generator()
    generator.start_prior_games = 20.0
    ratios = generator._start_prior_gain_ratios()

    assert ratios[0] < 1.0
    assert np.all(np.diff(ratios) > 0.0)
    assert ratios[-1] == pytest.approx(1.0, abs=1e-3)


def test_an_early_label_lets_a_slow_rating_learn_its_prior_start():
    def probe_start(label_games: int | None) -> tuple[float, float]:
        history = _prior_history()
        generator = _prior_generator()
        generator.rating_change_multiplier_offense = 0.02
        generator.start_prior_games = 1.0
        generator.start_prior_label_games = label_games
        calibrate_on_earlier_evidence(generator, history.filter(pl.col("game") == "g1"))
        rows = generator.fit_transform(history)
        stats = generator.start_rating_generator.prior_stats.get(None, [0.0])
        return rows.filter(pl.col("player") == "probe")["player_off_rating_perf"][0], stats[0]

    # At the steady speed newcomers settle after 100 games, beyond this history.
    _, settled = probe_start(None)
    probe, labelled = probe_start(4)

    assert settled == 0.0
    assert labelled >= 3
    assert probe == pytest.approx(0.7, abs=0.07)


def _start(ratings, starts, quantile):
    n = len(ratings)
    return kernel._league_start_rating_numba.py_func(
        10,
        -1,
        (np.zeros(1, dtype=np.int64), np.full(1, n), np.arange(n)),
        np.asarray(ratings, dtype=np.float64),
        np.full(n, 9, dtype=np.int64),
        0.0,
        True,
        quantile,
        0.0,
        np.array([0, -1], dtype=np.int64),
        5,
        np.asarray(starts, dtype=np.float64),
    )


def test_earned_quantile_start_is_the_active_mean_when_nothing_was_earned():
    # Entities that never moved from their starts carry no evidence of spread:
    # a quantile of their ratings is a quantile of earlier starts, and a newcomer
    # placed there makes every class enter below the last.
    ratings = [0.0, 0.2, 0.4]
    assert _start(ratings, [], 0.0) == pytest.approx(0.0)
    assert _start(ratings, ratings, 0.0) == pytest.approx(0.2)


def test_earned_quantile_start_offsets_the_active_mean_by_the_earned_spread():
    ratings = [0.0, 0.2, 0.4]
    starts = [0.1, 0.1, 0.1]
    # Earned -0.1, 0.1, 0.3 (mean 0.1): the lowest earned sits 0.2 below.
    assert _start(ratings, starts, 0.0) == pytest.approx(0.2 - 0.2)
    assert _start(ratings, starts, 1.0) == pytest.approx(0.2 + 0.2)


def test_earned_quantile_start_refuses_an_active_entity_without_a_start():
    with pytest.raises(ValueError, match="no recorded start"):
        _start([0.0, 0.2], [0.0, np.nan], 0.5)


def _earned_rows() -> pl.DataFrame:
    rows = []
    for day in range(1, 16):
        players = [("a", "A", "x", 0.9), ("b", "B", "x", 0.1)]
        if day >= 6:
            players.append((f"rookie{day}", "A" if day % 2 else "B", "x", 0.5))
        rows += _daily_rows(day, players)
    return pl.DataFrame(rows).with_columns(
        pl.format("2021-01-{}", pl.col("date").str.slice(8, 2)).alias("date")
    )


def _earned_generator() -> PlayerPerformanceRatingGenerator:
    generator = _percentile_generator()
    generator.start_offense_earned_quantile = True
    return generator


def test_earned_quantile_start_future_matches_history():
    history = _earned_rows()
    last_day = history.filter(pl.col("game") == "g15")

    full = _earned_generator()
    calibrate_on_earlier_evidence(full, history.filter(pl.col("game") == "g1"))
    full_rows = full.fit_transform(history).filter(pl.col("game") == "g15")

    prefix = _earned_generator()
    calibrate_on_earlier_evidence(prefix, history.filter(pl.col("game") == "g1"))
    prefix.fit_transform(history.filter(pl.col("game") != "g15"))
    future = prefix.future_transform(last_day.drop("perf"))

    expected = dict(zip(full_rows["player"], full_rows["player_off_rating_perf"], strict=True))
    served = dict(zip(future["player"], future["player_off_rating_perf"], strict=True))
    assert served == pytest.approx(expected, abs=1e-12)
    default = _percentile_generator()
    calibrate_on_earlier_evidence(default, history.filter(pl.col("game") == "g1"))
    default_rows = default.fit_transform(history).filter(pl.col("game") == "g15")
    lowest = dict(zip(default_rows["player"], default_rows["player_off_rating_perf"], strict=True))
    # The default starts the rookie at the lowest active rating; the earned
    # start places the lowest earned change around the active mean instead.
    assert abs(expected["rookie15"] - lowest["rookie15"]) > 0.01
