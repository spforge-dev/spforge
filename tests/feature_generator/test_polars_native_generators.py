"""Generators that compute on Polars: their contracts, and pandas input computing what Polars input does."""

from __future__ import annotations

import pickle

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from spforge.feature_generator import (
    FirstKnownContextGenerator,
    RosterWeightedMean,
    RowFunctionFeature,
    SeasonTeamGameMeanGenerator,
)
from spforge.release_record import GENERATOR_INPUTS
from spforge.serving_contract import exercise_persisted_future_contract


def availability(frame: pl.DataFrame, *, source: str, output: str) -> pl.DataFrame:
    return frame.with_columns(
        pl.col(source).is_not_null().and_(pl.col(source).is_not_nan()).alias(output)
    )


def _row_function() -> RowFunctionFeature:
    return RowFunctionFeature(
        function=f"{__name__}:availability",
        input_columns=["share"],
        produced_columns=["share_available"],
        kwargs={"source": "share", "output": "share_available"},
    )


def test_row_function_future_rows_run_the_historical_function_and_ignore_caller_outputs():
    historical = pl.DataFrame({"player": ["a", "b", "c"], "share": [0.4, None, float("nan")]})
    assert _row_function().fit_transform(historical)["share_available"].to_list() == [
        True,
        False,
        False,
    ]

    # A caller cannot supply the step's output: it is recomputed from the inputs.
    future = pl.DataFrame(
        {"player": ["a", "b"], "share": [None, 0.2], "share_available": [True, False]}
    )
    output = exercise_persisted_future_contract(
        _row_function(), historical=historical, future=future
    )
    assert output["share_available"].to_list() == [False, True]
    # A supplied output keeps its place in the frame, as the function writes it in place.
    assert output.columns.index("share_available") == future.columns.index("share_available")


def test_row_function_refuses_an_undeclared_column():
    step = RowFunctionFeature(
        function=f"{__name__}:availability",
        input_columns=["share"],
        produced_columns=["other"],
        kwargs={"source": "share", "output": "share_available"},
    )
    with pytest.raises(ValueError, match="did not produce declared columns"):
        step.fit_transform(pl.DataFrame({"share": [0.1]}))


def scenario_share(frame: pl.DataFrame) -> pl.DataFrame:
    keys = ["scenario", "team"] if "scenario" in frame.columns else ["team"]
    return frame.with_columns(pl.col("share").sum().over(keys).alias("team_share"))


def test_row_function_serves_a_declared_optional_input_and_refuses_a_null_declared_non_null():
    step = RowFunctionFeature(
        function=f"{__name__}:scenario_share",
        input_columns=["team", "share"],
        produced_columns=["team_share"],
        optional_input_columns=["scenario"],
        non_null_produced_columns=["team_share"],
    )
    assert step.serving_contract.optional_future_columns == frozenset({"scenario"})
    historical = pl.DataFrame({"team": ["A", "A"], "share": [0.25, 0.5]})
    future = pl.DataFrame({"scenario": [0, 1], "team": ["A", "A"], "share": [0.25, 0.5]})
    output = exercise_persisted_future_contract(step, historical=historical, future=future)
    # The scenario key reaches the function: each scenario sums only its own rows.
    assert output["team_share"].to_list() == [0.25, 0.5]
    with pytest.raises(ValueError):
        step.serving_contract.validate_future_output(
            future,
            future.with_columns(pl.lit(None, dtype=pl.Float64).alias("team_share")),
            owner="step",
        )


def test_row_function_exposes_only_its_declared_features():
    step = RowFunctionFeature(
        function=f"{__name__}:availability",
        input_columns=["share"],
        produced_columns=["share_available"],
        kwargs={"source": "share", "output": "share_available"},
        features_out=[],
    )
    assert step.features_out == []
    output = exercise_persisted_future_contract(
        step,
        historical=pl.DataFrame({"share": [0.4]}),
        future=pl.DataFrame({"share": [None]}, schema={"share": pl.Float64}),
    )
    assert output["share_available"].to_list() == [False]
    with pytest.raises(ValueError, match="are not produced columns"):
        RowFunctionFeature(
            function=f"{__name__}:availability",
            input_columns=["share"],
            produced_columns=["share_available"],
            features_out=["other"],
        )


def _rows() -> pl.DataFrame:
    rows = []
    for day in range(1, 7):
        for player, team, role, group in (
            ("a1", "A", "starter", "core"),
            ("a2", "A", "bench", None if day < 3 else "core"),
            ("b1", "B", "starter", "rare"),
            ("b2", "B", "bench", "core"),
        ):
            rows.append(
                {
                    "game": f"g{day}",
                    "date": f"2021-01-{day:02d}",
                    "player": player,
                    "team": team,
                    "role": role,
                    "group": group,
                    "minutes": 10.0 + day + len(player),
                    "perf": 0.1 * day + (0.3 if team == "A" else 0.0),
                }
            )
    return pl.DataFrame(rows).with_columns(pl.col("date").str.to_date())


GENERATORS = {
    "row_function": lambda: RowFunctionFeature(
        function=f"{__name__}:availability",
        input_columns=["perf"],
        produced_columns=["perf_available"],
        kwargs={"source": "perf", "output": "perf_available"},
    ),
    "roster_teammates": lambda: RosterWeightedMean(
        columns={"perf": "teammates_perf"},
        side="teammates",
        weight_column="minutes",
        match_column="game",
        team_column="team",
        player_column="player",
    ),
    "roster_opponent_role": lambda: RosterWeightedMean(
        columns={"perf": "opponent_role_perf"},
        side="opponent_role",
        weight_column="minutes",
        match_column="game",
        team_column="team",
        role_column="role",
    ),
    "first_known_context": lambda: FirstKnownContextGenerator(
        source_column="group",
        output_column="first_group",
        entity_columns=["player"],
        event_keys=["game", "player"],
        date_column="date",
        unavailable_value="unknown",
    ),
    "season_team_game_mean": lambda: SeasonTeamGameMeanGenerator(
        value_column="perf",
        output_column="perf_season_team",
        entity_column="player",
        team_column="team",
        match_column="game",
        date_column="date",
        year_start_month=10,
    ),
}


@pytest.mark.parametrize("name", sorted(GENERATORS))
def test_pandas_input_computes_what_polars_input_does(name):
    rows = _rows()
    history, future = (
        rows.filter(pl.col("game") != "g6"),
        rows.filter(pl.col("game") == "g6").drop("perf"),
    )
    if name in ("row_function", "roster_teammates", "roster_opponent_role"):
        future = rows.filter(pl.col("game") == "g6")

    on_polars = GENERATORS[name]()
    polars_fit = on_polars.fit_transform(history)
    polars_future = on_polars.future_transform(future)

    on_pandas = GENERATORS[name]()
    pandas_fit = on_pandas.fit_transform(history.to_pandas())
    pandas_future = on_pandas.future_transform(future.to_pandas())

    assert_frame_equal(pl.from_pandas(pandas_fit), polars_fit, check_dtypes=False)
    assert_frame_equal(pl.from_pandas(pandas_future), polars_future, check_dtypes=False)


def _pandas(value):
    return value.to_pandas() if isinstance(value, pl.DataFrame) else value


@pytest.mark.parametrize("name", sorted(GENERATOR_INPUTS))
def test_pandas_input_to_a_history_generator_computes_what_polars_input_does(name):
    build, history, future, fit_kwargs = GENERATOR_INPUTS[name]()

    on_polars = build()
    polars_fit = on_polars.fit_transform(history, **fit_kwargs)
    polars_future = on_polars.future_transform(future)

    on_pandas = build()
    pandas_fit = on_pandas.fit_transform(
        history.to_pandas(), **{key: _pandas(value) for key, value in fit_kwargs.items()}
    )
    pandas_future = on_pandas.future_transform(future.to_pandas())

    assert_frame_equal(pl.from_pandas(pandas_fit), polars_fit, check_dtypes=False)
    assert_frame_equal(pl.from_pandas(pandas_future), polars_future, check_dtypes=False)


@pytest.mark.parametrize(
    "name", ["candidate_history", "league_rate_filter", "league_rate_filter_shared_variances"]
)
def test_a_saved_event_history_serves_what_its_fit_gives_a_request_with_no_events_yet(name):
    """A request whose game has no events yet gets the same pre-game state from a fit that holds
    it as from the saved fit served after a pickle round trip."""
    build, history, future, fit_kwargs = GENERATOR_INPUTS[name]()
    keys = list(build().serving_contract.key_columns)
    produced = build().features_out

    fitted_with_request = build().fit_transform(
        pl.concat([history, future], how="diagonal"), **fit_kwargs
    )
    expected = fitted_with_request.join(future.select(keys).unique(), on=keys).select(
        keys + produced
    )

    saved = build()
    saved.fit_transform(history, **fit_kwargs)
    served = pickle.loads(pickle.dumps(saved)).future_transform(future).select(keys + produced)

    assert_frame_equal(served.unique().sort(keys), expected.unique().sort(keys), check_dtypes=False)
