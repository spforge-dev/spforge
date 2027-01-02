"""Future inference equals history.

For every rating and feature generator, and every option that changes its
state: fit over history, then ``future_transform`` over the held-out last date,
must equal ``fit_transform`` over the whole history on that date's rows. This
is the orchestrator's clean-future-replay check, run on small synthetic data
holding the hard cases:

- start populations ("core", "rare") and leagues ("hi", "lo");
- "rare" has no active member on the held-out date (its only rated member
  stopped playing long before);
- "ghost" is a stored entity that was never updated (its only history row has
  no performance) and plays on the held-out date;
- "rookie" and "fresh" first appear on the held-out date.

A rating also reaches the same end however its history is divided: fitted date after date it
holds what one fit of all the rows holds, so whoever keeps its states over time may give it each
date's new rows alone.

A new state-changing option is covered by adding a case to ``CASES``.
"""

from __future__ import annotations

import pickle
from collections.abc import Callable

import polars as pl
import pytest

from spforge.data_structures import ColumnNames
from spforge.feature_generator import (
    ConditionalObservationHistoryGenerator,
    FirstKnownContextGenerator,
    LagTransformer,
    LeagueRateLevelFilter,
    PreviousObservedMarketFeatureGenerator,
    RollingMeanDaysTransformer,
    RollingWindowTransformer,
    SeasonTeamGameMeanGenerator,
)
from spforge.ratings import (
    PlayerPerformanceRatingGenerator,
    RatingKnownFeatures,
    TeamPerformanceRatingGenerator,
)
from tests.ratings.calibration_support import calibrate_on_earlier_evidence
from tests.test_saved_state_compatibility import _state_differences

LAST_GAME = "g20"
KEYS = ["game", "team", "player"]


def _history() -> pl.DataFrame:
    rows = []
    regulars = (
        ("a1", "A", "core", "hi", 0.6),
        ("a2", "A", "core", "hi", 0.5),
        ("b1", "B", "core", "lo", 0.4),
        ("b2", "B", "core", "lo", 0.45),
    )
    for day in range(1, 21):
        base = {"game": f"g{day}", "date": f"2021-01-{day:02d}"}
        for player, team, group, league, perf in regulars:
            rows.append(
                base
                | dict(player=player, team=team, group=group, league=league)
                | {"perf": perf + 0.01 * (day % 3)}
            )
        if day <= 3:
            rows.append(base | dict(player="r_old", team="A", group="rare", league="hi", perf=0.95))
        if day == 2:
            rows.append(base | dict(player="ghost", team="B", group="rare", league="lo", perf=None))
        if day == 20:
            for player, team, group, league in (
                ("ghost", "A", "rare", "hi"),
                ("rookie", "B", "rare", "lo"),
                ("fresh", "B", "core", "lo"),
            ):
                rows.append(
                    base | dict(player=player, team=team, group=group, league=league, perf=0.5)
                )
    return pl.DataFrame(rows, schema_overrides={"perf": pl.Float64})


def _player_rating(column_names: dict | None = None, **kwargs) -> Callable[[], object]:
    def build():
        options = dict(
            use_off_def_split=False,
            rating_change_multiplier_offense=0.5,
            start_offense_use_league_quantile=False,
            start_max_days_ago_league_entities=2,
            performance_coefficients={"player_rating": 1.0},
            features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
        )
        options.update(kwargs)
        return PlayerPerformanceRatingGenerator(
            performance_column="perf",
            column_names=ColumnNames(
                player_id="player",
                team_id="team",
                match_id="game",
                start_date="date",
                **(column_names or {}),
            ),
            **options,
        )

    return build


def _team_rating() -> TeamPerformanceRatingGenerator:
    return TeamPerformanceRatingGenerator(
        performance_column="perf",
        column_names=ColumnNames(team_id="team", match_id="game", start_date="date"),
        use_off_def_split=False,
        rating_change_multiplier_offense=0.5,
        performance_coefficients={"team_rating": 1.0},
        features_out=[RatingKnownFeatures.TEAM_OFF_RATING],
    )


def _team_rows(frame: pl.DataFrame) -> pl.DataFrame:
    return (
        frame.group_by("game", "date", "team", maintain_order=True)
        .agg(pl.col("perf").mean())
        .with_columns(pl.lit("team").alias("player"))
    )


FEATURE_COLUMN_NAMES = ColumnNames(
    player_id="player", team_id="team", match_id="game", start_date="date"
)

# name -> (build, rows the generator reads, whether it is a rating)
CASES: dict[str, tuple[Callable[[], object], Callable[[pl.DataFrame], pl.DataFrame], bool]] = {
    "player_mean_start": (_player_rating(), lambda f: f, True),
    "player_start_groups": (_player_rating({"start_rating_group": "group"}), lambda f: f, True),
    "player_league_populations": (_player_rating({"league": "league"}), lambda f: f, True),
    "player_current_league_populations": (
        _player_rating(
            {"league": "league"},
            start_population_follows_current_league=True,
        ),
        lambda f: f,
        True,
    ),
    "player_league_and_start_groups": (
        _player_rating({"league": "league", "start_rating_group": "group"}),
        lambda f: f,
        True,
    ),
    "player_current_league_and_start_groups": (
        _player_rating(
            {"league": "league", "start_rating_group": "group"},
            start_population_follows_current_league=True,
        ),
        lambda f: f,
        True,
    ),
    "player_quantile_start": (
        _player_rating(
            {"start_rating_group": "group"},
            start_offense_use_league_quantile=True,
            start_offense_league_quantile=0.5,
        ),
        lambda f: f,
        True,
    ),
    "player_off_def_split": (
        _player_rating(
            {"start_rating_group": "group"},
            use_off_def_split=True,
            rating_change_multiplier_defense=0.3,
            features_out=[
                RatingKnownFeatures.PLAYER_OFF_RATING,
                RatingKnownFeatures.PLAYER_DEF_RATING,
            ],
        ),
        lambda f: f,
        True,
    ),
    "player_confidence": (
        _player_rating(
            {"start_rating_group": "group"},
            confidence_weight=0.5,
            confidence_value_denom=5.0,
            confidence_max_sum=20.0,
        ),
        lambda f: f,
        True,
    ),
    # A retention moves a precision rating's confidence before each game.
    "player_precision_update_retention": (
        _player_rating(
            {"participation_weight": "opportunities"},
            offense_update_prior_strength=20.0,
            confidence_weight=0.0,
            confidence_days_ago_multiplier=0.0,
            confidence_max_sum=2000.0,
            scale_participation_weights=False,
            auto_scale_participation_weights=False,
            rating_reversion_period_start_month=1,
            rating_reversion_count_column="opportunities",
            rating_reversion_lookback_periods=1,
            rating_reversion_min_periods=1,
            rating_reversion_min_count=0.0,
            rating_reversion_anchor="zero",
            offense_anchor_game_retention=0.7,
            features_out=[
                RatingKnownFeatures.PLAYER_OFF_RATING,
                RatingKnownFeatures.PLAYER_OFF_CONFIDENCE,
            ],
        ),
        lambda f: f.with_columns(pl.lit(1.0).alias("opportunities")),
        True,
    ),
    "player_team_entity": (
        _player_rating(
            {"start_rating_group": "group"},
            team_entity_prior_strength=2.0,
            team_entity_max_weight=10.0,
        ),
        lambda f: f,
        True,
    ),
    "player_opponent_context_entity_2": (
        _player_rating(
            {"projected_participation_weight": "pw"},
            performance_coefficients={
                "player_rating": 1.0,
                "ctx": 0.0,
                "opponent_context_state_2": 1.0,
            },
            opponent_context_entity_2="ctx",
            opponent_context_entity_2_prior_strength=2.0,
        ),
        lambda f: f.with_columns(
            pl.lit(1.0).alias("pw"),
            pl.when(pl.col("player").str.ends_with("1")).then(0.1).otherwise(-0.1).alias("ctx"),
        ),
        True,
    ),
    "player_team_budget_rate": (
        _player_rating(
            {"projected_participation_weight": "pw"},
            target_model="log",
            requires_centered_target_mean=False,
            fit_intercept=False,
            intercept=-0.7,
            team_rate=True,
            team_budget_rate=True,
            arithmetic_log_step=True,
            performance_coefficients={"player_rating": 1.0, "team_rating": -1.0, "ctx": 0.4},
            features_out=[
                RatingKnownFeatures.PLAYER_OFF_RATING,
                RatingKnownFeatures.PLAYER_EXPECTED_PERFORMANCE,
            ],
        ),
        lambda f: f.with_columns(
            pl.lit(1.0).alias("pw"),
            pl.when(pl.col("player").str.ends_with("1")).then(0.1).otherwise(-0.1).alias("ctx"),
        ),
        True,
    ),
    "player_pooled_level_offset": (
        _player_rating(
            {"start_rating_group": "group"},
            expectation_level_offset_rate=0.2,
            expectation_level_offset_bins=2,
            expectation_level_offset_pooled=True,
            features_out=[
                RatingKnownFeatures.PLAYER_OFF_RATING,
                RatingKnownFeatures.PLAYER_EXPECTED_PERFORMANCE,
            ],
        ),
        lambda f: f,
        True,
    ),
    "player_earlier_level_offset": (
        _player_rating(
            {"start_rating_group": "group"},
            expectation_level_offset_rate=0.2,
            expectation_level_offset_bins=2,
            expectation_level_offset_earlier_levels=True,
            features_out=[
                RatingKnownFeatures.PLAYER_OFF_RATING,
                RatingKnownFeatures.PLAYER_EXPECTED_PERFORMANCE,
            ],
        ),
        lambda f: f,
        True,
    ),
    "player_unclipped_pooled_level_offset": (
        _player_rating(
            {"start_rating_group": "group", "participation_weight": "pw"},
            scale_participation_weights=False,
            auto_scale_participation_weights=False,
            expectation_level_offset_rate=0.05,
            expectation_level_offset_bins=2,
            expectation_level_offset_pooled=True,
            expectation_level_offset_earlier_levels=True,
            expectation_level_offset_unclipped_weight=True,
            features_out=[
                RatingKnownFeatures.PLAYER_OFF_RATING,
                RatingKnownFeatures.PLAYER_EXPECTED_PERFORMANCE,
            ],
        ),
        lambda f: f.with_columns(
            pl.when(pl.col("player").str.ends_with("1")).then(3.0).otherwise(1.0).alias("pw")
        ),
        True,
    ),
    "player_flag_fitted_mapping": (
        _player_rating(
            {"participation_weight": "pw"},
            target_model="log",
            requires_centered_target_mean=False,
            fit_intercept=False,
            intercept=-0.7,
            scale_participation_weights=True,
            auto_scale_participation_weights=False,
            offense_update_flag_column="pre",
            offense_update_flag_multiplier=1.5,
            offense_update_flag_fit_performance_mapping=True,
            features_out=[
                RatingKnownFeatures.PLAYER_OFF_RATING,
                RatingKnownFeatures.PLAYER_EXPECTED_PERFORMANCE,
            ],
        ),
        lambda f: f.with_columns(
            pl.lit(1.0).alias("pw"),
            pl.col("game").is_in(["g1", "g7", "g13"]).alias("pre"),
        ).with_columns(
            pl.when(pl.col("pre"))
            .then(pl.col("perf") * 1.15)
            .otherwise(pl.col("perf"))
            .alias("perf")
        ),
        True,
    ),
    "player_start_prior_implied_label": (
        _player_rating(
            {"start_rating_group": "group"},
            start_prior_column="prior",
            start_prior_label_games=2,
            start_prior_implied_label=True,
        ),
        lambda f: f.with_columns(
            prior=pl.col("player").replace_strict(
                {"a1": 0.7, "a2": 0.4, "b1": 0.2, "b2": 0.5, "rookie": 0.9, "fresh": 0.1},
                default=None,
                return_dtype=pl.Float64,
            )
        ),
        True,
    ),
    "player_start_prior_keep_level": (
        _player_rating(
            {"start_rating_group": "group"},
            start_prior_column="prior",
            start_prior_label_games=2,
            start_prior_implied_label=True,
            start_prior_keep_level=True,
        ),
        lambda f: f.with_columns(
            prior=pl.col("player").replace_strict(
                {"a1": 0.7, "a2": 0.4, "b1": 0.2, "b2": 0.5, "rookie": 0.9, "fresh": 0.1},
                default=None,
                return_dtype=pl.Float64,
            )
        ),
        True,
    ),
    "player_start_prior_debut": (
        _player_rating(
            {"start_rating_group": "group"},
            start_prior_column="prior",
            start_prior_label_games=2,
            start_prior_implied_label=True,
            start_prior_debut_column="debut",
            start_prior_debut_start_month=1,
        ),
        lambda f: f.with_columns(
            prior=pl.col("player").replace_strict(
                {
                    "a1": 0.7,
                    "a2": 0.4,
                    "b1": 0.2,
                    "b2": 0.5,
                    "rookie": 0.9,
                    "fresh": 0.1,
                    "ghost": 0.8,
                },
                default=None,
                return_dtype=pl.Float64,
            ),
            debut=pl.col("player").replace_strict(
                {"a1": 2020, "b2": 2020}, default=2021, return_dtype=pl.Int64
            ),
            # Ids that are numbers, as a source often has them.
        ).with_columns(player=pl.col("player").rank("dense").cast(pl.Int64)),
        True,
    ),
    "team_rating": (_team_rating, _team_rows, True),
    "lag": (
        lambda: LagTransformer(features=["perf"], lag_length=2, granularity=["player"]),
        lambda f: f,
        False,
    ),
    "rolling_window": (
        lambda: RollingWindowTransformer(features=["perf"], window=3, granularity=["player"]),
        lambda f: f,
        False,
    ),
    "rolling_mean_days": (
        lambda: RollingMeanDaysTransformer(
            features=["perf"], days=5, granularity="player", add_count=True
        ),
        lambda f: f,
        False,
    ),
    "first_known_context": (
        lambda: FirstKnownContextGenerator(
            source_column="group",
            output_column="first_group",
            entity_columns=["player"],
            event_keys=["game", "player"],
            date_column="date",
            unavailable_value="unknown",
        ),
        lambda f: f,
        False,
    ),
    "season_team_game_mean": (
        lambda: SeasonTeamGameMeanGenerator(
            value_column="perf",
            output_column="perf_season_team",
            entity_column="player",
            team_column="team",
            match_column="game",
            date_column="date",
            year_start_month=10,
            games_output_column="team_games",
        ),
        lambda f: f.with_columns(pl.col("date").str.to_date()),
        False,
    ),
    "conditional_observation_history": (
        lambda: ConditionalObservationHistoryGenerator(
            target_column="perf",
            date_column="date",
            event_keys=("game", "player"),
            granularity=("player",),
            eligibility_column="eligible",
            day_means={"perf_days3": 3},
            observation_means={"perf_last2": 2},
            lags={"perf_lag1": 1},
            count_column="perf_count",
        ),
        lambda f: f.with_columns(
            pl.col("date").str.to_datetime().dt.replace_time_zone("UTC"),
            pl.col("perf").is_not_null().alias("eligible"),
        ),
        False,
    ),
    "previous_observed_market": (
        lambda: PreviousObservedMarketFeatureGenerator(
            match_id="game",
            entity_id="player",
            start_date="date",
            market_target="perf",
            exposure="exposure",
            output_prefix="prior",
            windows=(1, 3),
        ),
        lambda f: f.with_columns(
            pl.col("date").str.to_date(),
            (10.0 + pl.col("game").str.slice(1).cast(pl.Float64) % 4).alias("exposure"),
        ),
        False,
    ),
    "league_rate_filter": (
        lambda: LeagueRateLevelFilter(
            output="env_rate",
            label_column="label",
            initial_rate=0.5,
            entity_column="player",
        ),
        lambda f: f.with_columns(
            pl.col("game").alias("game_id"),
            pl.col("date").str.to_date().alias("game_date"),
            pl.when(pl.col("date") <= "2021-01-07")
            .then(2020)
            .when(pl.col("date") <= "2021-01-14")
            .then(2021)
            .otherwise(2022)
            .alias("season"),
            pl.col("date").is_in(["2021-01-07", "2021-01-14", "2021-01-20"]).alias("is_playoffs"),
            pl.int_range(0, pl.len()).over("game", "player").alias("action_number"),
            pl.when(pl.col("perf").is_not_null())
            .then((pl.col("perf") > 0.5).cast(pl.Float64))
            .otherwise(None)
            .alias("label"),
        ),
        False,
    ),
    "league_rate_filter_shared_variances": (
        lambda: LeagueRateLevelFilter(
            output="env_rate",
            label_column="label",
            initial_rate=0.5,
            entity_column="player",
            shared_variances=True,
        ),
        lambda f: f.with_columns(
            pl.col("game").alias("game_id"),
            pl.col("date").str.to_date().alias("game_date"),
            pl.when(pl.col("date") <= "2021-01-07")
            .then(2020)
            .when(pl.col("date") <= "2021-01-14")
            .then(2021)
            .otherwise(2022)
            .alias("season"),
            pl.col("date").is_in(["2021-01-07", "2021-01-14", "2021-01-20"]).alias("is_playoffs"),
            pl.int_range(0, pl.len()).over("game", "player").alias("action_number"),
            pl.when(pl.col("perf").is_not_null())
            .then((pl.col("perf") > 0.5).cast(pl.Float64))
            .otherwise(None)
            .alias("label"),
        ),
        False,
    ),
}


def _fit_transform(generator, frame: pl.DataFrame, is_rating: bool) -> pl.DataFrame:
    if is_rating:
        return generator.fit_transform(frame)
    if isinstance(generator, LeagueRateLevelFilter):
        return generator.fit_transform(frame, events=frame)
    return generator.fit_transform(frame, column_names=FEATURE_COLUMN_NAMES)


def _fitted(build, frame: pl.DataFrame, is_rating: bool, calibration: pl.DataFrame):
    generator = build()
    if is_rating:
        calibrate_on_earlier_evidence(generator, calibration)
    return generator, _fit_transform(generator, frame, is_rating)


@pytest.mark.parametrize("case", sorted(CASES))
def test_future_transform_equals_fit_transform_over_history(case):
    build, prepare, is_rating = CASES[case]
    history = prepare(_history())
    prior = history.filter(pl.col("game") != LAST_GAME)
    last = history.filter(pl.col("game") == LAST_GAME)

    _, full = _fitted(build, history, is_rating, prior)
    expected = full.filter(pl.col("game") == LAST_GAME)
    produced = [column for column in expected.columns if column not in history.columns]
    assert produced

    generator, _ = _fitted(build, prior, is_rating, prior)
    restored = pickle.loads(pickle.dumps(generator))
    drop_cols = [col for col in ("perf", "label") if col in last.columns]
    served = restored.future_transform(last.drop(drop_cols))

    keys = [key for key in KEYS if key in history.columns]
    actual = served.select(keys + produced).sort(keys)
    expected = expected.select(keys + produced).sort(keys)
    assert actual.height == expected.height
    for column in produced:
        assert actual[column].to_list() == pytest.approx(
            expected[column].to_list(), abs=1e-10, nan_ok=True
        ), (case, column)


# Legacy expectation_level_offset_earlier_levels=False computes bin edges from the
# first quarter of dates in the fit frame, so its edges move with the history end date.
_LEGACY_PREFIX_VARIANT_CASES = frozenset({"player_pooled_level_offset"})
PREFIX_CUTOFF_DATE = "2021-01-14"


@pytest.mark.parametrize("case", sorted(set(CASES) - _LEGACY_PREFIX_VARIANT_CASES))
def test_historical_rows_do_not_depend_on_later_dates(case):
    build, prepare, is_rating = CASES[case]
    history = prepare(_history())
    cutoff = (
        pl.col("date") <= pl.lit(PREFIX_CUTOFF_DATE).str.to_date()
        if history.schema["date"] == pl.Date
        else pl.col("date")
        <= pl.lit(PREFIX_CUTOFF_DATE).str.to_datetime().dt.replace_time_zone("UTC")
        if isinstance(history.schema["date"], pl.Datetime)
        else pl.col("date") <= PREFIX_CUTOFF_DATE
    )
    prefix = history.filter(cutoff)

    _, full = _fitted(build, history, is_rating, prefix)
    _, stopped = _fitted(build, prefix, is_rating, prefix)
    produced = [column for column in stopped.columns if column not in history.columns]
    assert produced

    keys = [key for key in KEYS if key in history.columns]
    expected = stopped.select(keys + produced).sort(keys)
    actual = full.filter(cutoff).select(keys + produced).sort(keys)
    assert actual.height == expected.height
    for column in produced:
        assert actual[column].to_list() == pytest.approx(
            expected[column].to_list(), abs=1e-10, nan_ok=True
        ), (case, column)


@pytest.mark.parametrize(
    "case", sorted(name for name in set(CASES) - _LEGACY_PREFIX_VARIANT_CASES if CASES[name][2])
)
def test_a_rating_fitted_in_parts_holds_what_one_whole_fit_holds(case):
    build, prepare, _ = CASES[case]
    history = prepare(_history())
    dates = history["date"].unique().sort()
    prior = history.filter(pl.col("date") <= dates[6])
    whole, expected = _fitted(build, history, True, prior)
    parted = build()
    calibrate_on_earlier_evidence(parted, prior)
    parts = [
        _fit_transform(parted, history.filter(pl.col("date").is_in(some.implode())), True)
        for some in (dates[:7], dates[7:8], dates[8:18], dates[18:19], dates[19:])
    ]

    produced = [column for column in expected.columns if column not in history.columns]
    keys = [key for key in KEYS if key in history.columns]
    expected = expected.select(keys + produced).sort(keys)
    actual = pl.concat(parts).select(keys + produced).sort(keys)
    for column in produced:
        assert actual[column].to_list() == pytest.approx(
            expected[column].to_list(), abs=1e-10, nan_ok=True
        ), (case, column)
    states = [vars(pickle.loads(pickle.dumps(rating))) for rating in (parted, whole)]
    for state in states:
        state.pop("_feature_fit_receipt")
    assert not _state_differences(*states)


# Without expectation_level_offset_pooled a level offset learns by whole days: a day's rows use
# no outcome of that day, in one fit, while a fit cut inside the day has learned the morning.
_WHOLE_DAY_CASES = frozenset(name for name in CASES if name.endswith("_earlier_level_offset"))


@pytest.mark.parametrize(
    "case",
    sorted(
        name
        for name in set(CASES) - _LEGACY_PREFIX_VARIANT_CASES - _WHOLE_DAY_CASES
        if CASES[name][2]
    ),
)
def test_a_rating_saved_inside_a_day_starts_the_rest_of_the_day_as_one_whole_fit(case):
    build, prepare, _ = CASES[case]
    history = _history()
    newcomers = pl.col("player").is_in(["ghost", "rookie", "fresh"])
    evening = history.filter(pl.col("game") == LAST_GAME).with_columns(
        game=pl.lit("g21"), perf=pl.col("perf") + 0.1
    )
    history = prepare(
        pl.concat([history.filter(~((pl.col("game") == LAST_GAME) & newcomers)), evening])
    ).with_columns(
        pl.col("date").str.to_datetime("%Y-%m-%d")
        + pl.when(pl.col("game") == "g21").then(pl.duration(hours=20)).otherwise(pl.duration())
    )
    morning = history.filter(pl.col("game") != "g21")
    rest = history.filter(pl.col("game") == "g21")
    prior = history.filter(~pl.col("game").is_in([LAST_GAME, "g21"]))

    _, whole = _fitted(build, history, True, prior)
    fitted, _ = _fitted(build, morning, True, prior)
    saved = pickle.dumps(fitted)
    served = pickle.loads(saved).future_transform(rest.drop("perf"))
    continued = _fit_transform(pickle.loads(saved), rest, True)

    produced = [column for column in whole.columns if column not in history.columns]
    keys = [key for key in KEYS if key in history.columns]
    expected = whole.filter(pl.col("game") == "g21").select(keys + produced).sort(keys)
    for path, rows in (("continued", continued), ("served", served)):
        actual = rows.select(keys + produced).sort(keys)
        for column in produced:
            assert actual[column].to_list() == pytest.approx(
                expected[column].to_list(), abs=1e-10, nan_ok=True
            ), (case, path, column)
