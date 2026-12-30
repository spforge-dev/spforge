import copy
import math
import pickle

import numpy as np
import pandas as pd
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import spforge.ratings._compiled_performance_predictor as compiled_performance_predictor
from spforge import FeatureGeneratorPipeline
from spforge.data_structures import ColumnNames
from spforge.feature_generator import RollingWindowTransformer
from spforge.ratings import (
    PerformancePredictor,
    PlayerPerformanceRatingGenerator,
    PredictedPerformanceOptimizer,
    RatingKnownFeatures,
    RatingUnknownFeatures,
    TeamPerformanceRatingGenerator,
)
from spforge.ratings._compiled_performance_predictor import (
    CompiledPerformancePredictor,
    _diffuse_rating_update_messages,
    _new_rating_update_graph,
    _update_rating_relation_matrix,
)
from spforge.ratings.player_performance_predictor import (
    create_performance_predictor,
)
from tests.ratings.calibration_support import calibrate_on_earlier_evidence


def test_initialize_side_start_ratings_caches_each_side_quantile_once(monkeypatch):
    quantile_calls = 0

    def _fake_league_start_rating(*_args):
        nonlocal quantile_calls
        quantile_calls += 1
        return 0.25 if quantile_calls == 1 else 0.75

    monkeypatch.setattr(
        compiled_performance_predictor,
        "_league_start_rating_numba",
        _fake_league_start_rating,
    )
    off_ratings = np.zeros(4, dtype=np.float64)
    def_ratings = np.zeros(4, dtype=np.float64)
    last_day = np.full(4, -1, dtype=np.int64)

    compiled_performance_predictor._initialize_side_start_ratings.py_func(
        0,
        1,
        np.array([0], dtype=np.int64),
        np.array([4], dtype=np.int64),
        np.arange(4, dtype=np.int64),
        np.zeros(4, dtype=np.int64),
        np.full(4, np.nan, dtype=np.float64),
        np.full(4, np.nan, dtype=np.float64),
        np.full(4, np.nan, dtype=np.float64),
        np.zeros((5, 5), dtype=np.float64),
        off_ratings,
        def_ratings,
        last_day,
        last_day.copy(),
        off_ratings,
        def_ratings,
        last_day,
        last_day.copy(),
        0.0,
        True,
        0.25,
        0.0,
        np.full(5, -1, dtype=np.int64),
        np.zeros((5, 0), dtype=np.float64),
        365,
        0.0,
        True,
        0.75,
        0.0,
        np.full(5, -1, dtype=np.int64),
        np.zeros((5, 0), dtype=np.float64),
        365,
        np.full(5, np.nan, dtype=np.float64),
        np.full(5, np.nan, dtype=np.float64),
        True,
        np.empty(0, dtype=np.float64),
        np.empty(0, dtype=np.float64),
        (np.zeros(1, dtype=np.int64), np.full(1, 4), np.arange(4)),
    )

    assert quantile_calls == 2
    assert off_ratings.tolist() == [0.25] * 4
    assert def_ratings.tolist() == [0.75] * 4


def test_performance_predictor__uses_sigmoid_by_default():
    predictor = PerformancePredictor(coefficients={"rating_difference": 0.01})

    prediction = predictor.predict({"rating_difference": 0.0})

    assert prediction == pytest.approx(0.5)


def test_team_performance_rating_generator__matches_player_generator_with_team_entity():
    df = pl.DataFrame(
        {
            "match_id": ["m1", "m1", "m2", "m2", "m3", "m3"],
            "date": [
                "2024-01-01",
                "2024-01-01",
                "2024-01-08",
                "2024-01-08",
                "2024-01-15",
                "2024-01-15",
            ],
            "team_id": ["A", "B", "A", "C", "B", "C"],
            "perf": [0.70, 0.35, 0.52, 0.48, 0.44, 0.57],
            "def_perf": [0.65, 0.30, 0.48, 0.52, 0.43, 0.56],
        }
    )
    player_df = df.with_columns(pl.col("team_id").alias("player_id"))
    team_cn = ColumnNames(match_id="match_id", team_id="team_id", start_date="date")
    player_cn = ColumnNames(
        match_id="match_id",
        team_id="team_id",
        player_id="player_id",
        start_date="date",
    )
    common_kwargs = {
        "performance_column": "perf",
        "defense_performance_column": "def_perf",
        "performance_predictor": "difference",
        "performance_coefficients": {"team_rating": 1.0},
        "intercept": 0.0,
        "target_model": "linear",
        "reference_rating": np.nan,
        "requires_centered_target_mean": False,
        "fit_intercept": False,
        "use_off_def_split": True,
        "rating_change_multiplier_offense": 0.05,
        "rating_change_multiplier_defense": 0.05,
        "confidence_weight": 0.0,
    }
    team_generator = TeamPerformanceRatingGenerator(
        **common_kwargs,
        column_names=team_cn,
        features_out=[
            RatingKnownFeatures.TEAM_OFF_RATING,
            RatingKnownFeatures.TEAM_DEF_RATING,
            RatingKnownFeatures.TEAM_RATING_DIFFERENCE_PROJECTED,
        ],
        non_predictor_features_out=[
            RatingUnknownFeatures.TEAM_PREDICTED_OFF_PERFORMANCE,
            RatingUnknownFeatures.TEAM_PREDICTED_DEF_PERFORMANCE,
        ],
    )
    player_generator = PlayerPerformanceRatingGenerator(
        **common_kwargs,
        column_names=player_cn,
        features_out=[
            RatingKnownFeatures.PLAYER_OFF_RATING,
            RatingKnownFeatures.PLAYER_DEF_RATING,
            RatingKnownFeatures.TEAM_RATING_DIFFERENCE_PROJECTED,
        ],
        non_predictor_features_out=[
            RatingUnknownFeatures.PLAYER_PREDICTED_OFF_PERFORMANCE,
            RatingUnknownFeatures.PLAYER_PREDICTED_DEF_PERFORMANCE,
        ],
    )

    calibrate_on_earlier_evidence(team_generator, df)
    team_out = team_generator.fit_transform(df)
    calibrate_on_earlier_evidence(player_generator, player_df)
    player_out = player_generator.fit_transform(player_df)

    expected = player_out.select(
        "match_id",
        "team_id",
        pl.col("player_off_rating_perf").alias("team_off_rating_perf"),
        pl.col("player_def_rating_perf").alias("team_def_rating_perf"),
        "team_rating_difference_projected_perf",
        pl.col("player_predicted_off_performance_perf").alias(
            "team_predicted_off_performance_perf"
        ),
        pl.col("player_predicted_def_performance_perf").alias(
            "team_predicted_def_performance_perf"
        ),
    )
    actual = team_out.select(expected.columns)
    assert_frame_equal(actual, expected)
    assert set(team_generator.team_ratings) == {"A", "B", "C"}


def test_performance_predictor__can_return_unbounded_linear_prediction():
    predictor = PerformancePredictor(
        coefficients={"rating_difference": 0.0},
        intercept=2.0,
        sigmoid=False,
    )

    prediction = predictor.predict({"rating_difference": 10.0})

    assert prediction == pytest.approx(2.0)


def test_performance_predictor__can_predict_log_rate_from_log_rating():
    predictor = PerformancePredictor(
        coefficients={"log_player_rating": 1.0, "is_home": 0.05},
        intercept=0.0,
        target_model="log",
        requires_centered_target_mean=False,
    )

    prediction = predictor.predict({"log_player_rating": -4.6, "is_home": 1.0})

    assert prediction == pytest.approx(0.010567, rel=1e-4)


def test_performance_predictor__uses_injected_feature_coefficients():
    predictor = PerformancePredictor(
        coefficients={"rating_difference": 0.0, "is_playoffs": -0.1},
        intercept=0.5,
        sigmoid=False,
    )

    prediction = predictor.predict({"rating_difference": 0.0, "is_playoffs": 1.0})

    assert prediction == pytest.approx(0.4)


@pytest.mark.parametrize("target_model", ["linear", "logistic", "log", "log1p"])
def test_compiled_performance_predictor__matches_mapping_predictor(target_model):
    predictor = PerformancePredictor(
        coefficients={
            "player_rating": 0.2,
            "log_player_rating": 0.1,
            "team_rating_diff": -0.05,
            "is_home": 0.3,
        },
        intercept=0.4,
        min_prediction=0.01,
        max_prediction=100.0,
        target_model=target_model,
        requires_centered_target_mean=False,
    )
    compiled = CompiledPerformancePredictor.from_predictor(predictor, ["is_home"])
    player_rating = 1.2
    team_rating = 1.4
    opponent_rating = 1.1
    features = {
        "player_rating": player_rating,
        "log_player_rating": np.log(player_rating),
        "team_rating_diff": team_rating - opponent_rating,
        "is_home": 1.0,
    }

    prediction = compiled.predict(
        player_rating_value=player_rating,
        team_rating_value=team_rating,
        opponent_rating_value=opponent_rating,
        extra_values=np.asarray([1.0], dtype=np.float64),
    )

    assert prediction == pytest.approx(predictor.predict(features))


def test_compiled_performance_predictor__uses_fitted_auto_zero_inflation_probability():
    predictor = PerformancePredictor(
        coefficients={"player_rating": 1.0},
        intercept=float(np.log(4.0)),
        target_model="auto",
        fit_intercept=False,
        requires_centered_target_mean=False,
    )
    predictor.fit(pl.DataFrame({"outcome": [0.0, 0.0, 0.0, 3.0]}), "outcome")
    restored = pickle.loads(pickle.dumps(predictor))
    saved_bytes = pickle.dumps(restored)
    compiled = CompiledPerformancePredictor.from_predictor(restored, [])
    # One nonzero of four observations, times a conditional expectation of 3.
    assert restored.predict({"player_rating": 0.0}) == pytest.approx(0.75)
    assert compiled.predict(
        player_rating_value=0.0,
        team_rating_value=0.0,
        opponent_rating_value=0.0,
        extra_values=np.empty(0, dtype=np.float64),
    ) == pytest.approx(0.75)
    assert pickle.dumps(restored) == saved_bytes


def test_compiled_performance_predictor__positive_opponent_coefficient_increases_expectation():
    predictor = PerformancePredictor(
        coefficients={"opponent_team_rating": 0.75},
        intercept=0.2,
        target_model="linear",
        requires_centered_target_mean=False,
    )
    compiled = CompiledPerformancePredictor.from_predictor(predictor, [])

    lower = compiled.predict(
        player_rating_value=1.0,
        team_rating_value=1.0,
        opponent_rating_value=0.4,
        extra_values=np.empty(0, dtype=np.float64),
    )
    higher = compiled.predict(
        player_rating_value=1.0,
        team_rating_value=1.0,
        opponent_rating_value=0.8,
        extra_values=np.empty(0, dtype=np.float64),
    )

    assert higher - lower == pytest.approx(0.75 * (0.8 - 0.4))


@pytest.mark.parametrize(
    "removed",
    ["target_model", "selected_target_model", "coefficients", "target_diagnostics", "fit_features"],
)
def test_performance_predictor__current_fit_roundtrip_rejects_obsolete_saved_state(removed):
    predictor = PerformancePredictor(
        coefficients={"rating_difference": 0.01},
        intercept=0.4,
        target_model="linear",
        fit_intercept=False,
        requires_centered_target_mean=False,
    )
    predictor.fit(pl.DataFrame({"outcome": [0.2, 0.4, 0.6]}), "outcome")
    restored = pickle.loads(pickle.dumps(predictor))
    saved_bytes = pickle.dumps(restored)
    assert restored.predict({"rating_difference": 2.0}) == pytest.approx(0.42)
    assert restored.predict({"rating_difference": 2.0}) == pytest.approx(0.42)
    assert pickle.dumps(restored) == saved_bytes

    del predictor.__dict__[removed]
    with pytest.raises(ValueError, match="obsolete.*predictor state.*rebuild"):
        pickle.loads(pickle.dumps(predictor))


@pytest.mark.parametrize(
    "removed",
    [
        "defense_start_rating_generator",
        "_start_defense_use_league_quantile",
    ],
)
def test_player_rating__obsolete_pickle_cannot_reconstruct_start_state(removed):
    column_names = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
    )
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=column_names,
        use_off_def_split=True,
        start_offense_league_quantile=0.3,
        start_defense_league_quantile=0.3,
        performance_coefficients={"player_rating": 1.0},
        features_out=[
            RatingKnownFeatures.PLAYER_OFF_RATING,
            RatingKnownFeatures.PLAYER_DEF_RATING,
            RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE,
        ],
        rating_change_multiplier_offense=0.05,
        rating_change_multiplier_defense=0.05,
    )
    history = pl.DataFrame(
        {
            "pid": ["p1", "p2", "p1", "p2"],
            "tid": ["a", "b", "a", "b"],
            "mid": ["m1", "m1", "m2", "m2"],
            "dt": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"],
            "perf": [0.8, 0.2, 0.7, 0.3],
        }
    )
    future = pl.DataFrame(
        {
            "pid": ["p1", "p2"],
            "tid": ["a", "b"],
            "mid": ["m3", "m3"],
            "dt": ["2024-01-03", "2024-01-03"],
        }
    )
    calibrate_on_earlier_evidence(generator, history)
    generator.fit_transform(history)
    expected = generator.future_transform(future)
    assert_frame_equal(pickle.loads(pickle.dumps(generator)).future_transform(future), expected)

    del generator.__dict__[removed]
    with pytest.raises(RuntimeError, match="obsolete.*fitted.*rebuild"):
        pickle.loads(pickle.dumps(generator))


def test_player_rating__future_transform_uses_fitted_state_across_id_scalar_types():
    column_names = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
    )
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=column_names,
        use_off_def_split=False,
        rating_change_multiplier_offense=0.2,
        confidence_weight=0.0,
        features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
    )
    history = pl.DataFrame(
        {
            "pid": ["100", "200", "100", "200"],
            "tid": ["a", "b", "a", "b"],
            "mid": ["m1", "m1", "m2", "m2"],
            "dt": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"],
            "perf": [0.9, 0.1, 0.8, 0.2],
        }
    )
    future_strings = pl.DataFrame(
        {
            "pid": ["100", "200"],
            "tid": ["a", "b"],
            "mid": ["m3", "m3"],
            "dt": ["2024-01-03", "2024-01-03"],
        }
    )
    future_integers = future_strings.with_columns(pl.col("pid").cast(pl.Int64))
    calibrate_on_earlier_evidence(generator, history)
    generator.fit_transform(history)

    expected = generator.future_transform(future_strings).sort("tid")
    actual = generator.future_transform(future_integers).sort("tid")

    assert actual["player_off_rating_perf"].to_list() == pytest.approx(
        expected["player_off_rating_perf"].to_list()
    )


def test_player_rating__rejects_noncanonical_saved_array_state_without_repair():
    column_names = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
    )
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=column_names,
        use_off_def_split=False,
        rating_change_multiplier_offense=0.2,
        confidence_weight=0.0,
        features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
    )
    history = pl.DataFrame(
        {
            "pid": ["100", "200", "100", "200"],
            "tid": ["a", "b", "a", "b"],
            "mid": ["m1", "m1", "m2", "m2"],
            "dt": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"],
            "perf": [0.9, 0.1, 0.8, 0.2],
        }
    )
    future = pl.DataFrame(
        {
            "pid": ["100", "200"],
            "tid": ["a", "b"],
            "mid": ["m3", "m3"],
            "dt": ["2024-01-03", "2024-01-03"],
        }
    )
    calibrate_on_earlier_evidence(generator, history)
    generator.fit_transform(history)
    expected = generator.future_transform(future).sort("tid")

    legacy = copy.deepcopy(generator)
    legacy._array_player_state.ids = [
        int(player_id) for player_id in legacy._array_player_state.ids
    ]
    legacy._array_player_state.id_to_index = {
        player_id: index for index, player_id in enumerate(legacy._array_player_state.ids)
    }
    restored = pickle.loads(pickle.dumps(legacy))

    assert_frame_equal(
        pickle.loads(pickle.dumps(generator)).future_transform(future).sort("tid"), expected
    )
    saved_bytes = pickle.dumps(restored)
    with pytest.raises(ValueError, match="noncanonical player identifiers"):
        restored.future_transform(future)
    assert pickle.dumps(restored) == saved_bytes


def test_performance_predictor_fit__learns_linear_context_coefficient():
    predictor = PerformancePredictor(
        coefficients={"rating_difference": 0.0, "home": 0.0},
        sigmoid=False,
        fit_features=["home"],
    )
    df = pl.DataFrame({"home": [0, 0, 1, 1], "perf": [1.0, 1.0, 2.0, 2.0]})

    predictor.fit(df, "perf")

    # The fitted term is centered at its calibration mean; the intercept is
    # the prediction at that mean.
    assert predictor.feature_centers["home"] == pytest.approx(0.5)
    assert predictor.intercept == pytest.approx(1.5)
    assert predictor.uncentered_intercept == pytest.approx(1.0)
    assert predictor.coefficients["home"] == pytest.approx(1.0)
    assert predictor.coefficients["rating_difference"] == pytest.approx(0.0)
    assert predictor.target_mean == pytest.approx(1.5)
    assert predictor.target_zero_fraction == pytest.approx(0.0)


@pytest.mark.parametrize("keep_held", [False, True])
def test_performance_predictor_fit__subset_fit_keeps_held_centers_only_when_switched_on(keep_held):
    # A rating without an intercept (as on a log target): "home" was fitted
    # earlier (center 0.5); a later fit of only the new term "rest" holds it.
    predictor = PerformancePredictor(
        coefficients={"rating_difference": 0.0, "home": 0.0, "rest": 0.0},
        sigmoid=False,
        fit_features=["home"],
        fit_intercept=False,
    )
    df = pl.DataFrame({"home": [0, 0, 1, 1], "rest": [0, 1, 0, 1], "perf": [-0.5, -0.5, 0.5, 0.5]})
    predictor.fit(df, "perf")
    assert predictor.feature_centers["home"] == pytest.approx(0.5)
    assert predictor.coefficients["home"] == pytest.approx(1.0)
    at_mean = {"rating_difference": 0.0, "home": 0.5, "rest": 0.5}
    assert predictor.predict(at_mean) == pytest.approx(0.0)

    predictor.fit_features = ["rest"]
    predictor.keep_held_centers = keep_held
    predictor.fit(df, "perf")

    if keep_held:
        assert predictor.feature_centers == pytest.approx({"home": 0.5, "rest": 0.5})
        assert predictor.predict(at_mean) == pytest.approx(0.0)
    else:
        # Off reproduces the earlier fit: the held term loses its center and
        # its coefficient * center (1.0 * 0.5) moves the level.
        assert predictor.feature_centers == pytest.approx({"rest": 0.5})
        assert predictor.predict(at_mean) == pytest.approx(0.5)


def test_performance_predictor_fit__learns_sigmoid_context_coefficient():
    predictor = PerformancePredictor(
        coefficients={"home": 0.0},
        sigmoid=True,
        fit_features=["home"],
    )
    df = pl.DataFrame({"home": [0, 0, 1, 1], "perf": [0.3, 0.3, 0.7, 0.7]})

    predictor.fit(df, "perf")

    assert predictor.predict({"home": 1.0}) > predictor.predict({"home": 0.0})


def test_performance_predictor_fit__requires_fit_features_in_coefficients():
    with pytest.raises(ValueError, match="fit_features"):
        PerformancePredictor(coefficients={"rating_difference": 0.0}, fit_features=["home"])


def test_performance_predictor_fit__missing_or_non_numeric_columns_raise():
    predictor = PerformancePredictor(
        coefficients={"home": 0.0},
        sigmoid=False,
        fit_features=["home"],
    )

    with pytest.raises(ValueError, match="home"):
        predictor.fit(pl.DataFrame({"perf": [1.0]}), "perf")
    with pytest.raises(ValueError, match="numeric"):
        predictor.fit(pl.DataFrame({"home": ["yes"], "perf": [1.0]}), "perf")


def test_performance_predictor_fit__sigmoid_requires_unit_target():
    predictor = PerformancePredictor(
        coefficients={"home": 0.0},
        sigmoid=True,
        fit_features=["home"],
    )

    with pytest.raises(ValueError, match="between 0 and 1"):
        predictor.fit(pl.DataFrame({"home": [1], "perf": [2.0]}), "perf")


def test_performance_predictor_fit__log1p_learns_skewed_non_negative_target():
    predictor = PerformancePredictor(
        coefficients={"home": 0.0},
        target_model="log1p",
        fit_features=["home"],
    )
    df = pl.DataFrame({"home": [0, 0, 1, 1], "perf": [1.0, 1.0, 7.0, 7.0]})

    predictor.fit(df, "perf")

    assert predictor.selected_target_model == "log1p"
    assert predictor.predict({"home": 0.0}) == pytest.approx(1.0, abs=1e-5)
    assert predictor.predict({"home": 1.0}) == pytest.approx(7.0, abs=1e-5)


def test_performance_predictor_fit__auto_selects_zero_inflated_log1p_for_sparse_rates():
    predictor = PerformancePredictor(
        coefficients={"home": 0.0},
        target_model="auto",
        fit_features=["home"],
    )
    df = pl.DataFrame(
        {
            "home": [0, 0, 0, 1, 0, 1, 0, 1],
            "block_rate": [0.0, 0.0, 0.0, 0.04, 0.0, 0.05, 0.0, 0.06],
        }
    )

    predictor.fit(df, "block_rate")

    assert predictor.selected_target_model == "zero_inflated_log1p"
    assert predictor.predict({"home": 1.0}) > 0.0


def test_performance_predictor_fit__target_model_fits_without_fit_features():
    predictor = PerformancePredictor(
        coefficients={"rating_difference": 0.0},
        target_model="auto",
    )
    df = pl.DataFrame({"block_rate": [0.0, 0.0, 0.0, 0.04]})

    predictor.fit(df, "block_rate")

    assert predictor.selected_target_model == "zero_inflated_log1p"
    assert predictor.predict({"rating_difference": 0.0}) > 0.0


def test_create_performance_predictor__keeps_supported_presets():
    difference = create_performance_predictor("difference", sigmoid=False)
    mean = create_performance_predictor("mean", sigmoid=False)
    ignore_opponent = create_performance_predictor("ignore_opponent", sigmoid=False)
    linear_difference = create_performance_predictor("linear_difference")

    assert difference.coefficients == {"rating_difference": pytest.approx(0.005757)}
    assert mean.coefficients == {"rating_mean_over_reference": pytest.approx(0.005757)}
    assert ignore_opponent.coefficients == {"rating_over_reference": pytest.approx(0.0015)}
    assert linear_difference.coefficients == {"rating_difference": pytest.approx(0.005757)}
    assert linear_difference.sigmoid is False
    assert linear_difference.min_prediction == pytest.approx(0.0)
    assert linear_difference.max_prediction == pytest.approx(1.0)
    assert linear_difference.requires_centered_target_mean is False


@pytest.mark.parametrize("preset", ["performance", "learned_linear"])
def test_create_performance_predictor__rejects_removed_presets(preset):
    with pytest.raises(ValueError, match="not supported"):
        create_performance_predictor(preset)


def test_create_performance_predictor__rejects_removed_presets_even_with_coefficients():
    with pytest.raises(ValueError, match="not supported"):
        create_performance_predictor("performance", performance_coefficients={"is_playoffs": 0.0})


def test_create_performance_predictor__explicit_coefficients_override_predictor_coefficients():
    predictor = PerformancePredictor(
        coefficients={"rating_difference": 0.01},
        intercept=0.2,
        sigmoid=False,
        requires_centered_target_mean=False,
    )

    resolved = create_performance_predictor(
        predictor,
        performance_coefficients={"rating_difference": 0.0, "is_playoffs": -0.1},
    )

    assert resolved.coefficients == {"rating_difference": 0.0, "is_playoffs": -0.1}
    assert resolved.intercept == pytest.approx(0.2)
    assert resolved.sigmoid is False
    assert resolved.requires_centered_target_mean is False


def test_create_performance_predictor__max_predict_value_sets_symmetric_lower_clamp():
    predictor = create_performance_predictor("difference", max_predict_value=0.9)

    assert predictor.predict({"rating_difference": -1000.0}) == pytest.approx(0.1)


def test_performance_rating_generator__coefficients_override_preset_side_effects():
    cn = ColumnNames(player_id="pid", team_id="tid", match_id="mid", start_date="dt")
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2"],
            "tid": ["T1", "T2"],
            "mid": ["M1", "M1"],
            "dt": ["2024-05-01", "2024-05-01"],
            "perf": [0.4, 0.6],
            "is_playoffs": [1, 1],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor="ignore_opponent",
        performance_coefficients={"rating_difference": 0.0, "is_playoffs": 0.0},
        use_off_def_split=False,
        rating_change_multiplier_offense=0.05,
    )

    calibrate_on_earlier_evidence(gen, df)
    out = gen.fit_transform(df)

    assert out.height == 2


@pytest.mark.parametrize(
    "unsupported_kwargs",
    [
        {"auto_scale_performance": True},
        {"performance_weights": [{"col": "perf", "weight": 1.0}]},
        {"performance_manager": object()},
        {"auto_scale_defense_performance": True},
        {"defense_performance_weights": [{"col": "def_perf", "weight": 1.0}]},
        {"defense_performance_manager": object()},
        {"defense_lower_is_better": True},
    ],
)
def test_performance_rating_generator__rejects_performance_transform_options(
    unsupported_kwargs,
):
    cn = ColumnNames(player_id="pid", team_id="tid", match_id="mid", start_date="dt")

    with pytest.raises(TypeError, match="not supported"):
        PlayerPerformanceRatingGenerator(
            performance_column="perf",
            column_names=cn,
            **unsupported_kwargs,
        )


def test_performance_rating_generator__performance_features_affect_rating_delta():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2", "P3", "P4"],
            "tid": ["T1", "T1", "T2", "T2"],
            "mid": ["M1", "M1", "M1", "M1"],
            "dt": ["2024-05-01"] * 4,
            "perf": [0.4, 0.4, 0.4, 0.4],
            "pw": [1.0, 1.0, 1.0, 1.0],
            "is_playoffs": [1, 1, 1, 1],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            intercept=0.5,
            sigmoid=False,
            requires_centered_target_mean=False,
        ),
        performance_coefficients={"rating_difference": 0.0, "is_playoffs": -0.1},
        use_off_def_split=False,
        start_league_ratings={None: 1000.0},
        rating_change_multiplier_offense=100.0,
        features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE],
    )

    calibrate_on_earlier_evidence(gen, df)
    out = gen.fit_transform(df)

    assert out.filter(pl.col("pid") == "P1")["player_predicted_performance_perf"][0] == 0.4
    assert gen._player_off_ratings["P1"].rating_value == pytest.approx(1000.0)
    assert gen._player_def_ratings["P1"].rating_value == pytest.approx(1000.0)


def test_performance_rating_generator__prefits_context_coefficients_before_rating_updates():
    cn = ColumnNames(player_id="pid", team_id="tid", match_id="mid", start_date="dt")
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2", "P3", "P4"],
            "tid": ["T1", "T2", "T1", "T2"],
            "mid": ["M1", "M1", "M2", "M2"],
            "dt": ["2024-05-01", "2024-05-01", "2024-05-02", "2024-05-02"],
            "perf": [2.0, 1.0, 2.0, 1.0],
            "home": [1, 0, 1, 0],
        }
    )
    predictor = PerformancePredictor(
        coefficients={"rating_difference": 0.0, "home": 0.0},
        sigmoid=False,
        requires_centered_target_mean=False,
        fit_features=["home"],
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=predictor,
        use_off_def_split=False,
        rating_change_multiplier_offense=0.05,
    )

    calibrate_on_earlier_evidence(gen, df)
    gen.fit_transform(df)

    assert gen._performance_predictor.coefficients["home"] == pytest.approx(1.0)
    assert gen._performance_predictor.coefficients["rating_difference"] == pytest.approx(0.0)


def test_performance_features__missing_or_non_numeric_raises():
    cn = ColumnNames(player_id="pid", team_id="tid", match_id="mid", start_date="dt")
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_coefficients={"rating_difference": 0.0, "is_playoffs": 0.0},
        rating_change_multiplier_offense=0.05,
        rating_change_multiplier_defense=0.05,
    )
    missing_df = pl.DataFrame(
        {
            "pid": ["P1", "P2"],
            "tid": ["T1", "T2"],
            "mid": ["M1", "M1"],
            "dt": ["2024-05-01", "2024-05-01"],
            "perf": [0.4, 0.4],
        }
    )
    bad_df = missing_df.with_columns(pl.lit("yes").alias("is_playoffs"))

    # Performance features are consumed by both learning and factual history.
    with pytest.raises(ValueError, match="is_playoffs"):
        calibrate_on_earlier_evidence(gen, missing_df)
    with pytest.raises(ValueError, match="numeric"):
        calibrate_on_earlier_evidence(gen, bad_df)
    assert gen.calibration_state is None

    calibrate_on_earlier_evidence(gen, missing_df.with_columns(pl.lit(0.0).alias("is_playoffs")))
    with pytest.raises(ValueError, match="is_playoffs"):
        gen.fit_transform(missing_df)
    with pytest.raises(ValueError, match="numeric"):
        gen.fit_transform(bad_df)


def test_performance_coefficients__built_ins_do_not_require_dataframe_columns():
    cn = ColumnNames(player_id="pid", team_id="tid", match_id="mid", start_date="dt")
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_coefficients={"rating_difference": 0.0},
        rating_change_multiplier_offense=0.05,
        rating_change_multiplier_defense=0.05,
    )

    df = pl.DataFrame(
        {
            "pid": ["P1", "P2"],
            "tid": ["T1", "T2"],
            "mid": ["M1", "M1"],
            "dt": ["2024-05-01", "2024-05-01"],
            "perf": [0.4, 0.6],
        }
    )

    calibrate_on_earlier_evidence(gen, df)
    assert gen.fit_transform(df).height == 2


def test_performance_rating_generator__linear_predictor_accepts_unbounded_performance():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2"],
            "tid": ["T1", "T2"],
            "mid": ["M1", "M1"],
            "dt": ["2024-05-01", "2024-05-01"],
            "perf": [2.0, -1.0],
            "pw": [1.0, 1.0],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"rating_difference": 0.0},
            sigmoid=False,
            requires_centered_target_mean=False,
        ),
        use_off_def_split=False,
        rating_change_multiplier_offense=0.05,
    )

    calibrate_on_earlier_evidence(gen, df)
    out = gen.fit_transform(df)

    assert out.height == 2


def test_performance_rating_generator__sigmoid_predictor_rejects_unbounded_performance():
    cn = ColumnNames(player_id="pid", team_id="tid", match_id="mid", start_date="dt")
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2"],
            "tid": ["T1", "T2"],
            "mid": ["M1", "M1"],
            "dt": ["2024-05-01", "2024-05-01"],
            "perf": [2.0, -1.0],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(),
        rating_change_multiplier_offense=0.05,
        rating_change_multiplier_defense=0.05,
    )

    # The target is consumed by the predictor-learning stage, which owns its domain.
    with pytest.raises(ValueError, match="logistic performance target"):
        calibrate_on_earlier_evidence(gen, df)
    assert gen.calibration_state is None


def test_predicted_performance_optimizer__updates_intercept():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2"],
            "tid": ["T1", "T2"],
            "mid": ["M1", "M1"],
            "dt": ["2024-05-01", "2024-05-01"],
            "perf": [2.0, 2.0],
            "pw": [1.0, 1.0],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"rating_difference": 0.0},
            sigmoid=False,
            requires_centered_target_mean=False,
        ),
        use_off_def_split=False,
        rating_change_multiplier_offense=0.05,
    )
    optimizer = PredictedPerformanceOptimizer(
        rating_generator=gen,
        max_iterations=3,
    )

    result = optimizer.optimize(df)

    assert result.intercept > 0.0
    assert result.loss_history[-1] < result.loss_history[0]


def test_predicted_performance_optimizer__supports_performance_rating_generator():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2", "P1", "P2"],
            "tid": ["T1", "T2", "T1", "T2"],
            "mid": ["M1", "M1", "M2", "M2"],
            "dt": ["2024-05-01", "2024-05-01", "2024-05-02", "2024-05-02"],
            "perf": [0.0, 1.0, 0.2, 0.8],
            "pw": [1.0, 1.0, 1.0, 1.0],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        use_off_def_split=False,
        rating_change_multiplier_offense=0.05,
    )
    optimizer = PredictedPerformanceOptimizer(
        rating_generator=gen,
        max_iterations=1,
    )

    result = optimizer.optimize(df)

    assert isinstance(result.rating_generator, PlayerPerformanceRatingGenerator)
    assert result.loss_history
    assert result.coefficients["player_rating"] != 0.0


def test_predicted_performance_optimizer__binomial_uses_prepared_numba_path(
    monkeypatch,
):
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2", "P1", "P2"],
            "tid": ["T1", "T2", "T1", "T2"],
            "mid": ["M1", "M1", "M2", "M2"],
            "dt": ["2024-05-01", "2024-05-01", "2024-05-02", "2024-05-02"],
            "perf": [0.25, 0.75, 0.3, 0.7],
            "pw": [4.0, 4.0, 5.0, 5.0],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"rating_difference": 0.001},
            intercept=0.0,
            target_model="logistic",
            requires_centered_target_mean=False,
        ),
        use_off_def_split=False,
        rating_change_multiplier_offense=0.05,
    )

    def fail_slow_transform(*_args, **_kwargs):
        raise AssertionError("binomial optimization must use prepared samples")

    monkeypatch.setattr(
        gen,
        "fit_transform",
        fail_slow_transform,
    )

    result = PredictedPerformanceOptimizer(
        gen,
        loss="binomial",
        max_iterations=2,
    ).optimize(df)

    assert result.loss_history
    assert np.isfinite(result.loss_history[-1])


def _build_three_coefficient_optimizer():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2", "P3", "P4", "P1", "P2", "P3", "P4"],
            "tid": ["T1", "T1", "T2", "T2", "T1", "T1", "T2", "T2"],
            "mid": ["M1", "M1", "M1", "M1", "M2", "M2", "M2", "M2"],
            "dt": ["2024-05-01"] * 4 + ["2024-05-02"] * 4,
            "perf": [0.3, 0.4, 0.7, 0.8, 0.35, 0.45, 0.65, 0.75],
            "pw": [1.0, 0.8, 1.0, 0.9, 1.0, 0.8, 1.0, 0.9],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={
                "player_rating": 0.001,
                "team_rating": 0.001,
                "opponent_team_rating": -0.001,
            },
            intercept=0.0,
            target_model="linear",
            min_prediction=0.0,
            max_prediction=1.0,
        ),
        use_off_def_split=False,
        rating_change_multiplier_offense=0.05,
    )
    return gen, df


def test_predicted_performance_optimizer__fit_features_freezes_excluded_coefficients():
    gen, df = _build_three_coefficient_optimizer()
    initial_team = gen._performance_predictor.coefficients["team_rating"]
    initial_opponent = gen._performance_predictor.coefficients["opponent_team_rating"]
    initial_player = gen._performance_predictor.coefficients["player_rating"]

    optimizer = PredictedPerformanceOptimizer(
        rating_generator=gen,
        max_iterations=5,
        fit_features=["player_rating"],
    )
    result = optimizer.optimize(df)

    assert result.coefficients["team_rating"] == initial_team
    assert result.coefficients["opponent_team_rating"] == initial_opponent
    assert result.coefficients["player_rating"] != initial_player
    assert result.loss_history[-1] < result.loss_history[0]


def test_predicted_performance_optimizer__fit_intercept_false_keeps_intercept():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2"],
            "tid": ["T1", "T2"],
            "mid": ["M1", "M1"],
            "dt": ["2024-05-01", "2024-05-01"],
            "perf": [2.0, 2.0],
            "pw": [1.0, 1.0],
        }
    )
    initial_intercept = 0.25
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"rating_difference": 0.0},
            intercept=initial_intercept,
            sigmoid=False,
            requires_centered_target_mean=False,
        ),
        use_off_def_split=False,
        rating_change_multiplier_offense=0.05,
    )
    optimizer = PredictedPerformanceOptimizer(
        rating_generator=gen,
        max_iterations=3,
        fit_intercept=False,
    )

    result = optimizer.optimize(df)

    assert result.intercept == initial_intercept
    assert result.loss_history[-1] <= result.loss_history[0]


def test_predicted_performance_optimizer__fit_features_respected_in_prepared_path():
    gen, df = _build_three_coefficient_optimizer()
    initial_team = gen._performance_predictor.coefficients["team_rating"]
    initial_opponent = gen._performance_predictor.coefficients["opponent_team_rating"]
    initial_player = gen._performance_predictor.coefficients["player_rating"]

    optimizer = PredictedPerformanceOptimizer(
        rating_generator=gen,
        max_iterations=4,
        fit_features=["player_rating"],
        fit_intercept=False,
    )
    result = optimizer.optimize(df)

    assert result.coefficients["team_rating"] == initial_team
    assert result.coefficients["opponent_team_rating"] == initial_opponent
    assert result.coefficients["player_rating"] != initial_player
    assert result.intercept == 0.0
    assert result.loss_history[-1] <= result.loss_history[0]


def test_predicted_performance_optimizer__rejects_unknown_fit_feature():
    gen, df = _build_three_coefficient_optimizer()
    optimizer = PredictedPerformanceOptimizer(
        rating_generator=gen,
        max_iterations=1,
        fit_features=["does_not_exist"],
    )
    with pytest.raises(ValueError, match="fit_features"):
        optimizer.optimize(df)


def test_predicted_performance_optimizer__empty_fit_features_freezes_all_coefficients():
    gen, df = _build_three_coefficient_optimizer()
    initial_coefficients = dict(gen._performance_predictor.coefficients)
    initial_intercept = float(gen._performance_predictor.intercept)

    result = PredictedPerformanceOptimizer(
        rating_generator=gen,
        fit_features=[],
        fit_intercept=False,
        max_iterations=100,
    ).optimize(df)

    assert result.coefficients == initial_coefficients
    assert result.intercept == initial_intercept
    assert result.n_iterations == 1


def test_predicted_performance_optimizer__centered_rating_term_starts_at_given_model():
    gen, df = _build_three_coefficient_optimizer()
    held = PredictedPerformanceOptimizer(
        rating_generator=gen, fit_features=[], fit_intercept=False
    ).optimize(df)

    fitted = PredictedPerformanceOptimizer(
        rating_generator=gen,
        fit_features=["opponent_team_rating"],
        fit_intercept=False,
        max_iterations=10,
    ).optimize(df)

    # Centering the opponent term is a reparameterisation: at the given
    # coefficients the fitted path replays the held model, and a refit from
    # its own result starts where that fit ended.
    assert fitted.loss_history[0] == pytest.approx(held.loss_history[0], rel=1e-12)
    assert fitted.loss_history[-1] <= fitted.loss_history[0]

    refit = PredictedPerformanceOptimizer(
        rating_generator=fitted.rating_generator,
        fit_features=["opponent_team_rating"],
        fit_intercept=False,
        max_iterations=10,
    ).optimize(df)
    assert refit.loss_history[0] == pytest.approx(fitted.loss_history[-1], rel=1e-9)


def test_performance_rating_generator__prediction_samples_are_offense_only():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2", "P1", "P2"],
            "tid": ["T1", "T2", "T1", "T2"],
            "mid": ["M1", "M1", "M2", "M2"],
            "dt": ["2024-05-01", "2024-05-01", "2024-05-02", "2024-05-02"],
            "perf": [0.1, 0.2, 0.3, 0.4],
            "pw": [1.0, 1.0, 1.0, 1.0],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        rating_change_multiplier_offense=0.05,
        rating_change_multiplier_defense=0.05,
    )

    gen.enable_prediction_sample_collection(True)
    calibrate_on_earlier_evidence(gen, df)
    gen.fit_transform(df)

    assert len(gen.prediction_samples) == df.height
    assert sorted(sample.target for sample in gen.prediction_samples) == pytest.approx(
        sorted(df["perf"].to_list())
    )


def test_performance_rating_generator__uses_compiled_prediction_without_sample_collection(
    monkeypatch,
):
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2", "P1", "P2"],
            "tid": ["T1", "T2", "T1", "T2"],
            "mid": ["M1", "M1", "M2", "M2"],
            "dt": ["2024-05-01", "2024-05-01", "2024-05-02", "2024-05-02"],
            "perf": [0.1, 0.2, 0.3, 0.4],
            "pw": [1.0, 1.0, 1.0, 1.0],
            "is_home": [1, 0, 1, 0],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_coefficients={"log_player_rating": 1.0, "is_home": 0.0},
        sigmoid=False,
        requires_centered_target_mean=False,
        rating_change_multiplier_offense=0.05,
        rating_change_multiplier_defense=0.05,
    )

    def fail_build_features(*_args, **_kwargs):
        raise AssertionError("mapping feature path should not run without sample collection")

    calibrate_on_earlier_evidence(gen, df)
    monkeypatch.setattr(gen, "_build_performance_features", fail_build_features)

    out = gen.fit_transform(df)

    assert out.height == df.height


@pytest.mark.parametrize(
    "damage", ["missing", "mismatched", "compiled_coefficients", "nonfinite_reference"]
)
def test_performance_rating_generator__rejects_invalid_saved_compiled_predictor(damage):
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    train_df = pl.DataFrame(
        {
            "pid": ["P1", "P2"],
            "tid": ["T1", "T2"],
            "mid": ["M1", "M1"],
            "dt": ["2024-05-01", "2024-05-01"],
            "perf": [1.0, 0.0],
            "pw": [1.0, 1.0],
        }
    )
    future_df = pl.DataFrame(
        {
            "pid": ["P1", "P2"],
            "tid": ["T1", "T2"],
            "mid": ["M2", "M2"],
            "dt": ["2024-05-02", "2024-05-02"],
            "pw": [1.0, 1.0],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE],
        performance_predictor=PerformancePredictor(
            coefficients={"rating_difference": 0.0},
            intercept=0.0,
            target_model="linear",
            reference_rating=np.nan,
            requires_centered_target_mean=False,
        ),
        use_off_def_split=False,
        rating_change_multiplier_offense=0.05,
    )
    calibrate_on_earlier_evidence(gen, train_df)
    gen.fit_transform(train_df)
    assert gen.performance_predictor.reference_rating == pytest.approx(0.5)

    restored = pickle.loads(pickle.dumps(gen))
    saved_bytes = pickle.dumps(restored)
    before = restored.future_transform(future_df).sort("pid")
    pred_col = "player_predicted_performance_perf"
    assert before[pred_col].to_list() == pytest.approx([0.5, 0.5])
    assert_frame_equal(restored.future_transform(future_df.reverse()).sort("pid"), before)
    assert pickle.dumps(restored) == saved_bytes
    if damage == "missing":
        restored._compiled_performance_predictor = None
    elif damage == "mismatched":
        restored.performance_predictor.coefficients["rating_difference"] = 0.001
    elif damage == "compiled_coefficients":
        restored._compiled_performance_predictor.coefficients[0] = 0.001
    else:
        restored.performance_predictor.reference_rating = np.nan
    restored = pickle.loads(pickle.dumps(restored))
    damaged_bytes = pickle.dumps(restored)
    # Saved predictor parameters are learned calibration state; changing them is
    # rejected by the calibration owner before the compiled-kernel check.
    expected = {
        "missing": "compiled performance predictor",
        "mismatched": "Predictor parameters changed outside the owning calibration",
        "compiled_coefficients": "compiled performance predictor",
        "nonfinite_reference": "fitted finite reference rating",
    }[damage]
    with pytest.raises(ValueError, match=expected):
        restored.future_transform(future_df)
    assert pickle.dumps(restored) == damaged_bytes


def test_performance_rating_generator__uses_encoded_path_with_sample_collection(monkeypatch):
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        update_match_id="mid",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2", "P1", "P2"],
            "tid": ["T1", "T2", "T1", "T2"],
            "mid": ["M1", "M1", "M2", "M2"],
            "dt": ["2024-05-01", "2024-05-01", "2024-05-02", "2024-05-02"],
            "perf": [0.1, 0.2, 0.3, 0.4],
            "pw": [1.0, 1.0, 1.0, 1.0],
            "is_home": [1.0, 0.0, 1.0, 0.0],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_coefficients={"rating_difference": 1.0, "is_home": 0.0},
        sigmoid=False,
        requires_centered_target_mean=False,
        use_off_def_split=False,
        rating_change_multiplier_offense=0.05,
    )

    def fail_build_features(*_args, **_kwargs):
        raise AssertionError("mapping feature path should not run during sample collection")

    calibrate_on_earlier_evidence(gen, df)
    monkeypatch.setattr(gen, "_build_performance_features", fail_build_features)

    gen.enable_prediction_sample_collection(True)
    out = gen.fit_transform(df)

    assert out.height == df.height
    assert len(gen.prediction_samples) == df.height
    assert sorted(sample.target for sample in gen.prediction_samples) == pytest.approx(
        sorted(df["perf"].to_list())
    )
    assert set(gen.prediction_samples[0].features) == {"rating_difference", "is_home"}


def test_performance_rating_generator__encoded_path_supports_integer_ids():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        update_match_id="mid",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": [1, 2, 3, 4, 1, 2, 3, 4],
            "tid": [10, 10, 20, 20, 10, 10, 20, 20],
            "mid": [100, 100, 100, 100, 101, 101, 101, 101],
            "dt": ["2024-05-01"] * 4 + ["2024-05-02"] * 4,
            "perf": [0.55, 0.35, 0.62, 0.48, 0.60, 0.30, 0.50, 0.40],
            "pw": [1.0] * 8,
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"rating_difference": 0.0},
            requires_centered_target_mean=False,
        ),
        use_off_def_split=False,
        features_out=[RatingKnownFeatures.TEAM_RATING_DIFFERENCE_PROJECTED],
        rating_change_multiplier_offense=0.05,
    )

    calibrate_on_earlier_evidence(gen, df)
    out = gen.fit_transform(df)

    assert out.height == df.height
    assert out["pid"].to_list() == df["pid"].to_list()
    assert out["tid"].to_list() == df["tid"].to_list()
    assert RatingKnownFeatures.TEAM_RATING_DIFFERENCE_PROJECTED.value + "_perf" in out.columns


def test_predicted_performance_optimizer__uses_encoded_sample_path(monkeypatch):
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        update_match_id="mid",
        participation_weight="pw",
        league="position",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2", "P1", "P2"],
            "tid": ["T1", "T2", "T1", "T2"],
            "mid": ["M1", "M1", "M2", "M2"],
            "dt": ["2024-05-01", "2024-05-01", "2024-05-02", "2024-05-02"],
            "perf": [0.1, 0.2, 0.3, 0.4],
            "pw": [1.0, 1.0, 1.0, 1.0],
            "position": ["A", "B", "A", "B"],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"rating_difference": 0.0},
            requires_centered_target_mean=False,
        ),
        use_off_def_split=False,
        start_offense_use_league_quantile=True,
        start_offense_league_quantile=0.25,
        start_max_days_ago_league_entities=1,
        rating_change_multiplier_offense=0.05,
    )

    def fail_build_features(*_args, **_kwargs):
        raise AssertionError("optimizer should use encoded sample extraction")

    def fail_sample_dict_collection(*_args, **_kwargs):
        raise AssertionError("optimizer should use sample batches instead of sample dicts")

    monkeypatch.setattr(gen, "_build_performance_features", fail_build_features)
    monkeypatch.setattr(
        gen,
        "enable_prediction_sample_collection",
        fail_sample_dict_collection,
    )
    optimizer = PredictedPerformanceOptimizer(gen, max_iterations=1)

    result = optimizer.optimize(df)

    assert result.loss_history


def test_predicted_performance_optimizer__uses_target_model_derivative():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2"],
            "tid": ["T1", "T2"],
            "mid": ["M1", "M1"],
            "dt": ["2024-05-01", "2024-05-01"],
            "perf": [4.0, 8.0],
            "pw": [1.0, 1.0],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"rating_difference": 0.0},
            target_model="log1p",
            fit_intercept=False,
            requires_centered_target_mean=False,
        ),
        use_off_def_split=False,
        rating_change_multiplier_offense=0.05,
    )
    optimizer = PredictedPerformanceOptimizer(
        rating_generator=gen,
        max_iterations=4,
    )

    result = optimizer.optimize(df)

    # The score-scale fit matches the target mean (6), not the geometric mean
    # a least-squares fit on log1p(target) gives, so it starts at the optimum.
    assert result.loss_history[0] == pytest.approx(4.0)
    assert result.loss_history[-1] == pytest.approx(4.0)


def test_predicted_performance_optimizer__rejects_non_offense_sample_target():
    cn = ColumnNames(player_id="pid", team_id="tid", match_id="mid", start_date="dt")
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        rating_change_multiplier_offense=0.05,
        rating_change_multiplier_defense=0.05,
    )

    with pytest.raises(ValueError, match="Only offense"):
        PredictedPerformanceOptimizer(gen, sample_target="defense")


def test_predicted_performance_optimizer__uses_loss_specific_defaults():
    cn = ColumnNames(player_id="pid", team_id="tid", match_id="mid", start_date="dt")
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        rating_change_multiplier_offense=0.05,
        rating_change_multiplier_defense=0.05,
    )

    weighted_mse = PredictedPerformanceOptimizer(gen)
    binomial = PredictedPerformanceOptimizer(gen, loss="binomial")

    assert weighted_mse.max_iterations == 25
    assert binomial.max_iterations == 50


def test_predicted_performance_optimizer__keeps_best_loss_with_aggressive_step():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2", "P1", "P2"],
            "tid": ["T1", "T2", "T1", "T2"],
            "mid": ["M1", "M1", "M2", "M2"],
            "dt": ["2024-05-01", "2024-05-01", "2024-05-02", "2024-05-02"],
            "perf": [0.01, 0.02, 0.03, 0.04],
            "pw": [1.0, 1.0, 1.0, 1.0],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        rating_change_multiplier_offense=0.05,
        rating_change_multiplier_defense=0.05,
    )
    optimizer = PredictedPerformanceOptimizer(
        rating_generator=gen,
        max_iterations=5,
    )

    result = optimizer.optimize(df)

    assert result.loss_history
    assert result.loss_history[-1] == min(result.loss_history)


def test_predicted_performance_optimizer__returns_fitted_auto_target_model():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2", "P3", "P4"],
            "tid": ["T1", "T2", "T1", "T2"],
            "mid": ["M1", "M1", "M2", "M2"],
            "dt": ["2024-05-01", "2024-05-01", "2024-05-02", "2024-05-02"],
            "perf": [0.0, 0.0, 0.0, 0.04],
            "pw": [1.0, 1.0, 1.0, 1.0],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"rating_difference": 0.0},
            target_model="auto",
            requires_centered_target_mean=False,
        ),
        use_off_def_split=False,
        rating_change_multiplier_offense=0.05,
    )
    optimizer = PredictedPerformanceOptimizer(
        rating_generator=gen,
    )

    result = optimizer.optimize(df)
    predictor = result.rating_generator._performance_predictor

    assert predictor.selected_target_model == "zero_inflated_log1p"


def test_predicted_performance_optimizer__learns_context_feature_coefficient():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2", "P3", "P4"],
            "tid": ["T1", "T1", "T2", "T2"],
            "mid": ["M1", "M1", "M1", "M1"],
            "dt": ["2024-05-01"] * 4,
            "perf": [0.4, 0.4, 0.4, 0.4],
            "pw": [1.0, 1.0, 1.0, 1.0],
            "is_playoffs": [1, 1, 1, 1],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            requires_centered_target_mean=False,
        ),
        performance_coefficients={"rating_difference": 0.0, "is_playoffs": 0.0},
        use_off_def_split=False,
        rating_change_multiplier_offense=0.05,
    )
    optimizer = PredictedPerformanceOptimizer(
        rating_generator=gen,
        max_iterations=8,
    )

    result = optimizer.optimize(df)

    assert result.loss_history[-1] < result.loss_history[0]
    assert result.coefficients["is_playoffs"] < 0.0


def test_predicted_performance_optimizer__refines_prefit_context_coefficient():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    df = pl.DataFrame(
        {
            "pid": ["P1", "P2", "P3", "P4"],
            "tid": ["T1", "T2", "T1", "T2"],
            "mid": ["M1", "M1", "M2", "M2"],
            "dt": ["2024-05-01", "2024-05-01", "2024-05-02", "2024-05-02"],
            "perf": [2.0, 1.0, 2.0, 1.0],
            "pw": [1.0, 1.0, 1.0, 1.0],
            "home": [1, 0, 1, 0],
        }
    )
    predictor = PerformancePredictor(
        coefficients={"rating_difference": 0.0, "home": 0.0},
        sigmoid=False,
        requires_centered_target_mean=False,
        fit_features=["home"],
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=predictor,
        use_off_def_split=False,
        rating_change_multiplier_offense=0.05,
    )
    optimizer = PredictedPerformanceOptimizer(
        rating_generator=gen,
        max_iterations=2,
    )

    result = optimizer.optimize(df)

    assert result.coefficients["home"] == pytest.approx(1.0, abs=0.2)
    assert result.rating_generator._performance_predictor.fit_features == []


def test_predicted_performance_optimizer__binomial_loss_learns_relative_context_effect():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="exposure",
    )
    rows = []
    for game_index in range(30):
        match_id = f"M{game_index}"
        date = f"2024-05-{game_index + 1:02d}"
        for player_id, team_id, is_home, block_rate in [
            ("P1", "T1", 1, 0.02),
            ("P2", "T1", 1, 0.02),
            ("P3", "T2", 0, 0.01),
            ("P4", "T2", 0, 0.01),
        ]:
            rows.append(
                {
                    "pid": player_id,
                    "tid": team_id,
                    "mid": match_id,
                    "dt": date,
                    "perf": block_rate,
                    "exposure": 100.0,
                    "is_home": is_home,
                }
            )
    df = pl.DataFrame(rows)
    predictor = PerformancePredictor(
        coefficients={"log_player_rating": 1.0, "is_home": 0.0},
        target_model="log",
        fit_intercept=False,
        requires_centered_target_mean=False,
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor=predictor,
        use_off_def_split=False,
        rating_change_multiplier_offense=0.0,
        confidence_weight=0.0,
        scale_participation_weights=False,
        auto_scale_participation_weights=False,
    )
    optimizer = PredictedPerformanceOptimizer(
        rating_generator=gen,
        loss="binomial",
    )

    result = optimizer.optimize(df)

    assert result.coefficients["is_home"] > 0.0
    assert result.loss_history[-1] < result.loss_history[0]


def test_performance_rating_generator__off_def_split_uses_continuous_defense_target():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
    )
    df = pl.DataFrame(
        {
            "pid": ["A", "B", "A", "B"],
            "tid": ["A", "B", "A", "B"],
            "mid": ["M1", "M1", "M2", "M2"],
            "dt": ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"],
            "goals_for": [0.0, 3.0, 1.0, 1.0],
            "goals_against": [3.0, 0.0, 1.0, 1.0],
        }
    )
    gen = PlayerPerformanceRatingGenerator(
        performance_column="goals_for",
        defense_performance_column="goals_against",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"player_rating": 1.0},
            intercept=0.0,
            target_model="linear",
            requires_centered_target_mean=False,
        ),
        use_off_def_split=True,
        rating_change_multiplier_offense=0.0,
        rating_change_multiplier_defense=0.5,
        confidence_weight=0.0,
        features_out=[RatingKnownFeatures.PLAYER_DEF_RATING],
    )

    calibrate_on_earlier_evidence(gen, df)
    out = gen.fit_transform(df).sort(["mid", "tid"])

    a_pre_m2_def = out.filter((pl.col("mid") == "M2") & (pl.col("tid") == "A"))[
        "player_def_rating_goals_for"
    ][0]
    b_pre_m2_def = out.filter((pl.col("mid") == "M2") & (pl.col("tid") == "B"))[
        "player_def_rating_goals_for"
    ][0]
    assert a_pre_m2_def > 1.0
    assert b_pre_m2_def < 1.0
    assert a_pre_m2_def > b_pre_m2_def


@pytest.mark.parametrize("frame_type", ["pandas", "polars"])
def test_performance_rating_generator__retains_defense_only_state_between_matches(
    frame_type,
):
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        update_match_id="mid",
        start_date="dt",
        participation_weight="pw",
        projected_participation_weight="ppw",
        defense_participation_weight="dpw",
    )
    data = {
        "pid": ["qa", "da", "qb", "db"] * 2,
        "tid": ["A", "A", "B", "B"] * 2,
        "mid": ["M1"] * 4 + ["M2"] * 4,
        "dt": ["2024-01-01"] * 4 + ["2024-01-08"] * 4,
        "perf": [1.0, None, 0.0, None] * 2,
        "def_perf": [1.0, 1.0, 0.0, 0.0] * 2,
        "pw": [1.0, 0.0, 1.0, 0.0] * 2,
        "ppw": [0.0, 1.0, 0.0, 1.0] * 2,
        "dpw": [0.0, 1.0, 0.0, 1.0] * 2,
    }
    df = pd.DataFrame(data) if frame_type == "pandas" else pl.DataFrame(data)
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        defense_performance_column="def_perf",
        column_names=cn,
        performance_predictor="difference",
        performance_coefficients={
            "player_rating": 1.0,
            "opponent_team_rating": -1.0,
        },
        intercept=0.5,
        target_model="linear",
        requires_centered_target_mean=False,
        fit_intercept=False,
        use_off_def_split=True,
        rating_change_multiplier_offense=0.05,
        rating_change_multiplier_defense=0.05,
        confidence_weight=0.0,
        features_out=[RatingKnownFeatures.PLAYER_DEF_RATING],
    )

    calibrate_on_earlier_evidence(generator, df)
    transformed = generator.fit_transform(df)
    result = pl.from_pandas(transformed) if frame_type == "pandas" else transformed
    second_match_defense = result.filter((pl.col("mid") == "M2") & (pl.col("pid") == "da"))[
        "player_def_rating_perf"
    ][0]

    assert second_match_defense > 0.5


@pytest.mark.parametrize("frame_type", ["pandas", "polars"])
def test_performance_rating_generator__weights_defense_updates_by_position_group(
    frame_type,
):
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        update_match_id="mid",
        start_date="dt",
        participation_weight="pw",
        projected_participation_weight="ppw",
        defense_participation_weight="dpw",
    )
    data = {
        "pid": ["qa", "da", "qb", "db"] * 2,
        "tid": ["A", "A", "B", "B"] * 2,
        "mid": ["M1"] * 4 + ["M2"] * 4,
        "dt": ["2024-01-01"] * 4 + ["2024-01-08"] * 4,
        "perf": [1.0, None, 0.0, None] * 2,
        "def_perf": [1.0, 1.0, 0.0, 0.0] * 2,
        "pw": [1.0, 0.0, 1.0, 0.0] * 2,
        "ppw": [0.0, 1.0, 0.0, 1.0] * 2,
        "dpw": [0.0, 1.0, 0.0, 1.0] * 2,
        "defense_group": [None, "front", None, "back"] * 2,
    }
    frame = pd.DataFrame(data) if frame_type == "pandas" else pl.DataFrame(data)

    def second_match_back_rating(front_multiplier: float) -> float:
        generator = PlayerPerformanceRatingGenerator(
            performance_column="perf",
            defense_performance_column="def_perf",
            column_names=cn,
            performance_predictor="difference",
            performance_coefficients={
                "player_rating": 1.0,
                "opponent_team_rating": -1.0,
            },
            intercept=0.5,
            sigmoid=False,
            requires_centered_target_mean=False,
            fit_intercept=False,
            use_off_def_split=True,
            rating_change_multiplier_offense=0.05,
            rating_change_multiplier_defense=0.05,
            confidence_weight=0.0,
            scale_participation_weights=True,
            auto_scale_participation_weights=False,
            features_out=[RatingKnownFeatures.PLAYER_DEF_RATING],
            defense_position_group_column="defense_group",
            defense_participation_weight_multipliers={
                "front": front_multiplier,
                "back": 1.0,
            },
        )
        calibrate_on_earlier_evidence(generator, frame)
        transformed = generator.fit_transform(frame)
        result = pl.from_pandas(transformed) if frame_type == "pandas" else transformed
        return float(
            result.filter((pl.col("mid") == "M2") & (pl.col("pid") == "db"))[
                "player_def_rating_perf"
            ][0]
        )

    neutral_back_rating = second_match_back_rating(1.0)
    downweighted_back_rating = second_match_back_rating(2.0)

    assert neutral_back_rating == pytest.approx(0.475)
    assert downweighted_back_rating == pytest.approx(0.4875)


def test_performance_rating_generator__declared_defense_target_ignores_non_participants():
    """An inactive defender without a defense value must not switch the side to 1 - offense."""
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        update_match_id="mid",
        start_date="dt",
        participation_weight="pw",
        projected_participation_weight="ppw",
        defense_participation_weight="dpw",
    )
    frame = pl.DataFrame(
        {
            "pid": ["qa", "da", "ia", "qb", "db", "ib"] * 2,
            "tid": ["A", "A", "A", "B", "B", "B"] * 2,
            "mid": ["M1"] * 6 + ["M2"] * 6,
            "dt": ["2024-01-01"] * 6 + ["2024-01-08"] * 6,
            # Residual-scale targets around zero.
            "perf": [0.1, None, None, -0.1, None, None] * 2,
            # Defenders allowed -0.1 / +0.1; the inactive candidates have none.
            "def_perf": [-0.1, -0.1, None, 0.1, 0.1, None] * 2,
            "pw": [1.0, 0.0, 0.0, 1.0, 0.0, 0.0] * 2,
            "ppw": [0.0, 1.0, 0.0, 0.0, 1.0, 0.0] * 2,
            "dpw": [0.0, 1.0, 0.0, 0.0, 1.0, 0.0] * 2,
        }
    )
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        defense_performance_column="def_perf",
        column_names=cn,
        performance_predictor="difference",
        performance_coefficients={"player_rating": 1.0},
        intercept=0.0,
        sigmoid=False,
        requires_centered_target_mean=False,
        fit_intercept=False,
        use_off_def_split=True,
        rating_change_multiplier_offense=0.0,
        rating_change_multiplier_defense=0.5,
        confidence_weight=0.0,
        features_out=[RatingKnownFeatures.PLAYER_DEF_RATING],
    )
    calibrate_on_earlier_evidence(generator, frame)
    result = generator.fit_transform(frame).filter(pl.col("mid") == "M2")
    ratings = dict(
        zip(result["pid"].to_list(), result["player_def_rating_perf"].to_list(), strict=True)
    )

    # Updated toward the declared residual (-0.1 / +0.1), never toward 1 - offense (~0.9 / ~1.1).
    assert ratings["da"] < 0.0 < ratings["db"]
    assert abs(ratings["da"]) < 0.1 and abs(ratings["db"]) < 0.1


def test_performance_rating_generator__update_never_overshoots_observation():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        update_match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )
    frame = pl.DataFrame(
        {
            "pid": ["a", "b"] * 2,
            "tid": ["A", "B"] * 2,
            "mid": ["M1"] * 2 + ["M2"] * 2,
            "dt": ["2024-01-01"] * 2 + ["2024-01-08"] * 2,
            "perf": [0.3, -0.3] * 2,
            "pw": [1.0, 1.0] * 2,
        }
    )
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor="difference",
        performance_coefficients={"player_rating": 1.0},
        intercept=0.0,
        sigmoid=False,
        requires_centered_target_mean=False,
        fit_intercept=False,
        use_off_def_split=True,
        rating_change_multiplier_offense=5.0,
        rating_change_multiplier_defense=0.0,
        confidence_weight=0.0,
        features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
    )
    calibrate_on_earlier_evidence(generator, frame)
    result = generator.fit_transform(frame).filter(pl.col("mid") == "M2")
    ratings = dict(
        zip(result["pid"].to_list(), result["player_off_rating_perf"].to_list(), strict=True)
    )

    # A 5x step would land at 1.5 / -1.5; the update stops at the observation.
    assert ratings["a"] == pytest.approx(0.3)
    assert ratings["b"] == pytest.approx(-0.3)


def test_performance_rating_generator__precision_update_for_declared_position():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        update_match_id="mid",
        start_date="dt",
        position="pos",
        participation_weight="pw",
        projected_participation_weight="ppw",
    )
    frame = pl.DataFrame(
        {
            "pid": ["qa", "wa", "qb", "wb"] * 2,
            "tid": ["A", "A", "B", "B"] * 2,
            "mid": ["M1"] * 4 + ["M2"] * 4,
            "dt": ["2024-01-01"] * 4 + ["2024-01-08"] * 4,
            "pos": ["qb", "wr", "qb", "wr"] * 2,
            "perf": [1.0, 1.0, 0.0, 0.0] * 2,
            # Receivers: raw target counts; passers: attempts scaled to [0, 1].
            "pw": [40.0, 4.0, 40.0, 4.0] * 2,
            "ppw": [40.0, 4.0, 40.0, 4.0] * 2,
        }
    )

    def second_match_offense(prior: float | dict[str, float] | None) -> dict[str, float]:
        generator = PlayerPerformanceRatingGenerator(
            performance_column="perf",
            column_names=cn,
            performance_predictor="difference",
            performance_coefficients={"player_rating": 1.0},
            intercept=0.0,
            sigmoid=False,
            requires_centered_target_mean=False,
            fit_intercept=False,
            use_off_def_split=True,
            rating_change_multiplier_offense=0.05,
            rating_change_multiplier_defense=0.0,
            confidence_weight=0.0,
            scale_participation_weights=True,
            auto_scale_participation_weights=False,
            features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
            offense_update_prior_strength=prior,
        )
        calibrate_on_earlier_evidence(generator, frame)
        result = generator.fit_transform(frame).filter(pl.col("mid") == "M2")
        return dict(
            zip(result["pid"].to_list(), result["player_off_rating_perf"].to_list(), strict=True)
        )

    default = second_match_offense(None)
    precision = second_match_offense({"wr": 8.0})

    # The passer keeps the confidence-scheduled update.
    assert precision["qa"] == pytest.approx(default["qa"])
    # A new receiver's 4 targets move it 4 / (0 + 8) of its 0.5 residual.
    assert precision["wa"] == pytest.approx(0.5 + 4.0 / 8.0 * 0.5)
    assert precision["wb"] == pytest.approx(0.5 - 4.0 / 8.0 * 0.5)
    # One k for every row needs no position column and matches the per-position form.
    everyone = second_match_offense(8.0)
    assert everyone["wa"] == pytest.approx(precision["wa"])
    assert everyone["qa"] == pytest.approx(second_match_offense({"qb": 8.0, "wr": 8.0})["qa"])


def test_performance_rating_generator__arithmetic_precision_update_is_rate_shrunk_mean():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        update_match_id="mid",
        start_date="dt",
        participation_weight="pw",
        projected_participation_weight="ppw",
    )
    frame = pl.DataFrame(
        {
            "pid": ["a", "b"] * 3,
            "tid": ["A", "B"] * 3,
            "mid": ["M1"] * 2 + ["M2"] * 2 + ["M3"] * 2,
            "dt": ["2024-01-01"] * 2 + ["2024-01-08"] * 2 + ["2024-01-15"] * 2,
            # Player a never records the event: a zero rate.
            "perf": [0.0, 0.2] * 3,
            "pw": [20.0, 20.0] * 3,
            "ppw": [20.0, 20.0] * 3,
        }
    )
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=cn,
        performance_predictor="difference",
        performance_coefficients={"player_rating": 1.0},
        intercept=0.0,
        target_model="log",
        requires_centered_target_mean=False,
        fit_intercept=False,
        use_off_def_split=False,
        rating_change_multiplier_offense=0.05,
        confidence_weight=0.0,
        confidence_days_ago_multiplier=0.0,
        scale_participation_weights=False,
        auto_scale_participation_weights=False,
        non_predictor_features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE],
        offense_update_prior_strength=5.0,
        arithmetic_log_step=True,
    )
    calibrate_on_earlier_evidence(generator, frame)
    result = generator.fit_transform(frame).sort("mid", "pid")
    expected = result["player_predicted_performance_perf"].to_list()
    start = expected[0]
    assert expected[1] == pytest.approx(start)
    # Each game of 20 events moves the rate 20 / (accumulated + 5 + 20) of the way:
    # a zero rate shrinks the rate geometrically and never reaches zero.
    after_one_a = start * (1.0 - 20.0 / 25.0)
    after_one_b = start + 20.0 / 25.0 * (0.2 - start)
    assert expected[2] == pytest.approx(after_one_a)
    assert expected[3] == pytest.approx(after_one_b)
    assert expected[4] == pytest.approx(after_one_a * (1.0 - 20.0 / 45.0))
    assert expected[5] == pytest.approx(after_one_b + 20.0 / 45.0 * (0.2 - after_one_b))


def test_performance_rating_generator__rating_update_propagates_through_prior_graph():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        league="league",
    )
    df = pl.DataFrame(
        {
            "pid": ["A", "B", "A", "C", "B", "D"],
            "tid": ["A", "B", "A", "C", "B", "D"],
            "mid": ["M1", "M1", "M2", "M2", "M3", "M3"],
            "dt": [
                "2024-01-01",
                "2024-01-01",
                "2024-01-02",
                "2024-01-02",
                "2024-01-03",
                "2024-01-03",
            ],
            "perf": [0.5, 0.5, 0.0, 1.0, 0.5, 0.5],
            # D enters its own start population, so its start is not the
            # active mean of the players propagation moves.
            "league": ["x", "x", "x", "x", "x", "other"],
        }
    )
    generator_kwargs = dict(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"player_rating": 1.0},
            intercept=0.0,
            target_model="linear",
            min_prediction=0.0,
            max_prediction=1.0,
            requires_centered_target_mean=False,
        ),
        use_off_def_split=False,
        start_league_ratings={"x": 0.5, "other": 0.5},
        rating_change_multiplier_offense=0.5,
        confidence_weight=0.0,
        features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
    )

    baseline = PlayerPerformanceRatingGenerator(**copy.deepcopy(generator_kwargs))
    propagated = PlayerPerformanceRatingGenerator(
        **copy.deepcopy(generator_kwargs),
        rating_update_propagation_strength=0.5,
        rating_update_propagation_decay=0.0,
        rating_update_propagation_iterations=1,
        rating_update_relation_update_rate=0.5,
    )

    calibrate_on_earlier_evidence(baseline, df)
    baseline_out = baseline.fit_transform(df).sort(["mid", "pid"])
    calibrate_on_earlier_evidence(propagated, df)
    propagated_out = propagated.fit_transform(df).sort(["mid", "pid"])

    baseline_b_rating = baseline_out.filter((pl.col("mid") == "M3") & (pl.col("pid") == "B"))[
        "player_off_rating_perf"
    ][0]
    propagated_b_rating = propagated_out.filter((pl.col("mid") == "M3") & (pl.col("pid") == "B"))[
        "player_off_rating_perf"
    ][0]
    propagated_d_rating = propagated_out.filter((pl.col("mid") == "M3") & (pl.col("pid") == "D"))[
        "player_off_rating_perf"
    ][0]

    assert propagated_b_rating < baseline_b_rating
    assert propagated_b_rating < 0.5
    assert propagated_d_rating == pytest.approx(0.5)


def test_performance_rating_generator__relation_update_connects_opponents_of_opponents():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
    )
    df = pl.DataFrame(
        {
            "pid": ["A", "B", "B", "C", "C", "D", "A", "E"],
            "tid": ["A", "B", "B", "C", "C", "D", "A", "E"],
            "mid": ["M1", "M1", "M2", "M2", "M3", "M3", "M4", "M4"],
            "dt": [
                "2024-01-01",
                "2024-01-01",
                "2024-01-02",
                "2024-01-02",
                "2024-01-03",
                "2024-01-03",
                "2024-01-04",
                "2024-01-04",
            ],
            "perf": [0.5, 0.5, 0.5, 0.5, 0.0, 1.0, 0.5, 0.5],
        }
    )
    generator_kwargs = dict(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"player_rating": 1.0},
            intercept=0.0,
            target_model="linear",
            min_prediction=0.0,
            max_prediction=1.0,
            requires_centered_target_mean=False,
        ),
        use_off_def_split=False,
        rating_change_multiplier_offense=0.5,
        confidence_weight=0.0,
        features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
    )

    baseline = PlayerPerformanceRatingGenerator(**copy.deepcopy(generator_kwargs))
    propagated = PlayerPerformanceRatingGenerator(
        **copy.deepcopy(generator_kwargs),
        rating_update_propagation_strength=0.5,
        rating_update_propagation_decay=0.0,
        rating_update_propagation_iterations=1,
        rating_update_relation_update_rate=0.5,
    )

    calibrate_on_earlier_evidence(baseline, df)
    baseline_out = baseline.fit_transform(df).sort(["mid", "pid"])
    calibrate_on_earlier_evidence(propagated, df)
    propagated_out = propagated.fit_transform(df).sort(["mid", "pid"])

    baseline_a_rating = baseline_out.filter((pl.col("mid") == "M4") & (pl.col("pid") == "A"))[
        "player_off_rating_perf"
    ][0]
    propagated_a_rating = propagated_out.filter((pl.col("mid") == "M4") & (pl.col("pid") == "A"))[
        "player_off_rating_perf"
    ][0]

    assert propagated_a_rating < baseline_a_rating


def test_performance_rating_generator__schedule_overlap_propagates_external_shock():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
    )
    df = pl.DataFrame(
        {
            "pid": ["A", "B", "A", "C", "B", "D"],
            "tid": ["A", "B", "A", "C", "B", "D"],
            "mid": ["M1", "M1", "M2", "M2", "M3", "M3"],
            "dt": [
                "2024-01-01",
                "2024-01-01",
                "2024-01-02",
                "2024-01-02",
                "2024-01-03",
                "2024-01-03",
            ],
            "perf": [0.5, 0.5, 0.0, 1.0, 0.5, 0.5],
        }
    )
    generator_kwargs = dict(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"player_rating": 1.0},
            intercept=0.0,
            target_model="linear",
            min_prediction=0.0,
            max_prediction=1.0,
            requires_centered_target_mean=False,
        ),
        use_off_def_split=False,
        rating_change_multiplier_offense=0.5,
        confidence_weight=0.0,
        features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
    )

    baseline = PlayerPerformanceRatingGenerator(**copy.deepcopy(generator_kwargs))
    propagated = PlayerPerformanceRatingGenerator(
        **copy.deepcopy(generator_kwargs),
        rating_update_relation_mode="schedule_overlap",
        rating_update_propagation_strength=0.5,
        rating_update_propagation_decay=0.0,
        rating_update_propagation_iterations=1,
        rating_update_relation_update_rate=1.0,
        rating_update_propagation_cross_weight_power=1.0,
    )

    calibrate_on_earlier_evidence(baseline, df)
    baseline_out = baseline.fit_transform(df).sort(["mid", "pid"])
    calibrate_on_earlier_evidence(propagated, df)
    propagated_out = propagated.fit_transform(df).sort(["mid", "pid"])

    baseline_b_rating = baseline_out.filter((pl.col("mid") == "M3") & (pl.col("pid") == "B"))[
        "player_off_rating_perf"
    ][0]
    propagated_b_rating = propagated_out.filter((pl.col("mid") == "M3") & (pl.col("pid") == "B"))[
        "player_off_rating_perf"
    ][0]

    assert propagated_b_rating < baseline_b_rating


def test_performance_rating_generator__schedule_overlap_decay_reduces_stale_shock():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
    )
    df = pl.DataFrame(
        {
            "pid": ["A", "B", "A", "C", "B", "D"],
            "tid": ["A", "B", "A", "C", "B", "D"],
            "mid": ["M1", "M1", "M2", "M2", "M3", "M3"],
            "dt": [
                "2024-01-01",
                "2024-01-01",
                "2026-01-01",
                "2026-01-01",
                "2026-01-02",
                "2026-01-02",
            ],
            "perf": [0.5, 0.5, 0.0, 1.0, 0.5, 0.5],
        }
    )
    generator_kwargs = dict(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"player_rating": 1.0},
            intercept=0.0,
            target_model="linear",
            min_prediction=0.0,
            max_prediction=1.0,
            requires_centered_target_mean=False,
        ),
        use_off_def_split=False,
        rating_change_multiplier_offense=0.5,
        confidence_weight=0.0,
        features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
        rating_update_relation_mode="schedule_overlap",
        rating_update_propagation_strength=0.5,
        rating_update_propagation_decay=0.0,
        rating_update_propagation_iterations=1,
        rating_update_relation_update_rate=1.0,
        rating_update_propagation_cross_weight_power=1.0,
    )

    no_decay = PlayerPerformanceRatingGenerator(**copy.deepcopy(generator_kwargs))
    decayed = PlayerPerformanceRatingGenerator(
        **copy.deepcopy(generator_kwargs),
        rating_update_relation_decay_days=30.0,
    )

    calibrate_on_earlier_evidence(no_decay, df)
    no_decay_out = no_decay.fit_transform(df).sort(["mid", "pid"])
    calibrate_on_earlier_evidence(decayed, df)
    decayed_out = decayed.fit_transform(df).sort(["mid", "pid"])

    no_decay_b_rating = no_decay_out.filter((pl.col("mid") == "M3") & (pl.col("pid") == "B"))[
        "player_off_rating_perf"
    ][0]
    decayed_b_rating = decayed_out.filter((pl.col("mid") == "M3") & (pl.col("pid") == "B"))[
        "player_off_rating_perf"
    ][0]

    assert decayed_b_rating > no_decay_b_rating


def test_performance_rating_generator__schedule_overlap_gate_suppresses_local_rematch():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
    )
    df = pl.DataFrame(
        {
            "pid": ["A", "C", "A", "B", "A", "B", "C", "D"],
            "tid": ["A", "C", "A", "B", "A", "B", "C", "D"],
            "mid": ["M1", "M1", "M2", "M2", "M3", "M3", "M4", "M4"],
            "dt": [
                "2024-01-01",
                "2024-01-01",
                "2024-01-02",
                "2024-01-02",
                "2024-01-03",
                "2024-01-03",
                "2024-01-04",
                "2024-01-04",
            ],
            "perf": [0.5, 0.5, 0.5, 0.5, 0.0, 1.0, 0.5, 0.5],
        }
    )
    generator_kwargs = dict(
        performance_column="perf",
        column_names=cn,
        performance_predictor=PerformancePredictor(
            coefficients={"player_rating": 1.0},
            intercept=0.0,
            target_model="linear",
            min_prediction=0.0,
            max_prediction=1.0,
            requires_centered_target_mean=False,
        ),
        use_off_def_split=False,
        rating_change_multiplier_offense=0.5,
        confidence_weight=0.0,
        features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
        rating_update_relation_mode="schedule_overlap",
        rating_update_propagation_strength=0.5,
        rating_update_propagation_decay=0.0,
        rating_update_propagation_iterations=1,
        rating_update_relation_update_rate=1.0,
        rating_update_schedule_direct_weight=1.0,
        rating_update_schedule_common_weight=1.0,
        rating_update_schedule_score_scale=4.0,
    )

    ungated = PlayerPerformanceRatingGenerator(
        **copy.deepcopy(generator_kwargs),
        rating_update_propagation_cross_weight_power=0.0,
    )
    gated = PlayerPerformanceRatingGenerator(
        **copy.deepcopy(generator_kwargs),
        rating_update_propagation_cross_weight_power=1.0,
    )

    calibrate_on_earlier_evidence(ungated, df)
    ungated_out = ungated.fit_transform(df).sort(["mid", "pid"])
    calibrate_on_earlier_evidence(gated, df)
    gated_out = gated.fit_transform(df).sort(["mid", "pid"])

    ungated_c_rating = ungated_out.filter((pl.col("mid") == "M4") & (pl.col("pid") == "C"))[
        "player_off_rating_perf"
    ][0]
    gated_c_rating = gated_out.filter((pl.col("mid") == "M4") & (pl.col("pid") == "C"))[
        "player_off_rating_perf"
    ][0]

    assert gated_c_rating > ungated_c_rating


def test_rating_update_relation_matrix__tracks_schedule_provenance():
    relation_matrix = _new_rating_update_graph(5, 1.0)

    _update_rating_relation_matrix(
        relation_matrix,
        np.asarray([0, 1], dtype=np.int64),
        0.5,
    )
    _update_rating_relation_matrix(
        relation_matrix,
        np.asarray([1, 2], dtype=np.int64),
        0.5,
    )

    assert np.allclose(relation_matrix.sum(axis=1), 1.0)
    assert relation_matrix[0, 0] > relation_matrix[0, 1]
    assert relation_matrix[0, 0] > relation_matrix[0, 2]
    assert relation_matrix[0, 1] > 0.0
    assert relation_matrix[0, 2] > 0.0
    assert relation_matrix[0, 4] == pytest.approx(0.0)

    direct_changes = np.zeros(5, dtype=np.float64)
    direct_changes[2] = -0.4
    propagated = _diffuse_rating_update_messages(
        relation_matrix,
        direct_changes,
        np.asarray([2, 3], dtype=np.int64),
        0.5,
        0.0,
        1,
    )

    assert propagated[0] < 0.0
    assert propagated[1] < 0.0
    assert propagated[2] == pytest.approx(0.0)
    assert propagated[4] == pytest.approx(0.0)


def test_rating_update_diffusion__zero_decay_ignores_extra_iterations():
    relation_matrix = _new_rating_update_graph(5, 1.0)
    _update_rating_relation_matrix(
        relation_matrix,
        np.asarray([0, 1], dtype=np.int64),
        0.5,
    )
    _update_rating_relation_matrix(
        relation_matrix,
        np.asarray([1, 2], dtype=np.int64),
        0.5,
    )

    direct_changes = np.zeros(5, dtype=np.float64)
    direct_changes[2] = -0.4
    one_iteration = _diffuse_rating_update_messages(
        relation_matrix,
        direct_changes,
        np.asarray([2, 3], dtype=np.int64),
        0.5,
        0.0,
        1,
    )
    extra_iterations = _diffuse_rating_update_messages(
        relation_matrix,
        direct_changes,
        np.asarray([2, 3], dtype=np.int64),
        0.5,
        0.0,
        3,
    )

    assert np.allclose(extra_iterations, one_iteration)


def test_performance_rating_generator__uses_independent_offense_defense_start_quantiles():
    column_names = ColumnNames(
        player_id="player",
        team_id="team",
        match_id="match",
        start_date="date",
        league="league",
    )
    frame = pl.DataFrame(
        {
            "player": ["a", "b", "a", "b", "new", "b"],
            "team": ["x", "y", "x", "y", "x", "y"],
            "match": ["m1", "m1", "m2", "m2", "m3", "m3"],
            "date": ["2024-01-01"] * 2 + ["2024-01-02"] * 2 + ["2024-01-03"] * 2,
            "league": ["L"] * 6,
            "performance": [1.0, 0.0, 1.0, 0.0, 0.5, 0.0],
            "defense_performance": [1.0, 0.0, 1.0, 0.0, 0.5, 0.0],
        }
    )
    generator = PlayerPerformanceRatingGenerator(
        performance_column="performance",
        defense_performance_column="defense_performance",
        column_names=column_names,
        performance_coefficients={"player_rating": 0.0},
        intercept=0.5,
        sigmoid=False,
        requires_centered_target_mean=False,
        use_off_def_split=True,
        start_league_ratings={"L": 0.5},
        start_offense_use_league_quantile=True,
        start_offense_league_quantile=0.25,
        start_max_days_ago_league_entities=1,
        start_defense_use_league_quantile=True,
        start_defense_league_quantile=0.75,
        rating_change_multiplier_offense=0.2,
        rating_change_multiplier_defense=0.2,
        features_out=[
            RatingKnownFeatures.PLAYER_OFF_RATING,
            RatingKnownFeatures.PLAYER_DEF_RATING,
        ],
    )

    calibrate_on_earlier_evidence(generator, frame)
    result = generator.fit_transform(frame)

    new_player = result.filter(pl.col("player") == "new").row(0, named=True)
    assert new_player["player_off_rating_performance"] == pytest.approx(0.4)
    assert new_player["player_def_rating_performance"] == pytest.approx(0.6)


def test_performance_rating_generator__compiled_kernel_batches_shared_update_ids():
    column_names = ColumnNames(
        player_id="player",
        team_id="team",
        match_id="match",
        update_match_id="update",
        start_date="date",
    )
    frame = pl.DataFrame(
        {
            "player": ["a", "b", "a", "b", "a", "b"],
            "team": ["x", "y", "x", "y", "x", "y"],
            "match": ["m1", "m1", "m2", "m2", "m3", "m3"],
            "update": ["u1", "u1", "u1", "u1", "u2", "u2"],
            "date": ["2024-01-01"] * 2 + ["2024-01-02"] * 2 + ["2024-01-03"] * 2,
            "performance": [1.0, 0.0, 1.0, 0.0, 0.5, 0.5],
        }
    )
    generator = PlayerPerformanceRatingGenerator(
        performance_column="performance",
        column_names=column_names,
        performance_coefficients={"player_rating": 0.0},
        intercept=0.5,
        sigmoid=False,
        requires_centered_target_mean=False,
        use_off_def_split=False,
        start_league_ratings={None: 0.5},
        rating_change_multiplier_offense=0.2,
        non_predictor_features_out=[RatingKnownFeatures.PLAYER_RATING],
    )

    calibrate_on_earlier_evidence(generator, frame)
    result = generator.fit_transform(frame)

    player_a_ratings = result.filter(pl.col("player") == "a")["player_rating_performance"].to_list()
    assert player_a_ratings == pytest.approx([0.5, 0.5, 0.7])


def test_performance_rating_generator__offense_update_weight_multiplier_per_position():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        update_match_id="mid",
        start_date="dt",
        position="pos",
        participation_weight="pw",
        projected_participation_weight="ppw",
    )
    frame = pl.DataFrame(
        {
            "pid": ["qa", "wa", "qb", "wb"] * 2,
            "tid": ["A", "A", "B", "B"] * 2,
            "mid": ["M1"] * 4 + ["M2"] * 4,
            "dt": ["2024-01-01"] * 4 + ["2024-01-08"] * 4,
            "pos": ["qb", "wr", "qb", "wr"] * 2,
            "perf": [1.0, 1.0, 0.0, 0.0] * 2,
            "pw": [40.0, 4.0, 40.0, 4.0] * 2,
            "ppw": [40.0, 4.0, 40.0, 4.0] * 2,
        }
    )

    def second_match_offense(multipliers: dict[str, float] | None) -> dict[str, float]:
        generator = PlayerPerformanceRatingGenerator(
            performance_column="perf",
            column_names=cn,
            performance_predictor="difference",
            performance_coefficients={"player_rating": 1.0},
            intercept=0.0,
            sigmoid=False,
            requires_centered_target_mean=False,
            fit_intercept=False,
            use_off_def_split=True,
            rating_change_multiplier_offense=0.05,
            rating_change_multiplier_defense=0.0,
            confidence_weight=0.0,
            scale_participation_weights=True,
            auto_scale_participation_weights=False,
            features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
            offense_update_participation_weight_multipliers=multipliers,
        )
        calibrate_on_earlier_evidence(generator, frame)
        result = generator.fit_transform(frame).filter(pl.col("mid") == "M2")
        return dict(
            zip(result["pid"].to_list(), result["player_off_rating_perf"].to_list(), strict=True)
        )

    default = second_match_offense(None)
    faster = second_match_offense({"wr": 2.0})

    # Undeclared groups keep the shared step; a receiver's step doubles.
    assert faster["qa"] == pytest.approx(default["qa"])
    assert faster["wa"] - 0.5 == pytest.approx(2.0 * (default["wa"] - 0.5))
    assert faster["wb"] - 0.5 == pytest.approx(2.0 * (default["wb"] - 0.5))
    assert default["wa"] != pytest.approx(0.5)


def test_offense_update_flag_multiplier__scales_only_flagged_rows_and_default_is_unchanged():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        update_match_id="mid",
        start_date="dt",
        participation_weight="pw",
        projected_participation_weight="ppw",
    )
    frame = pl.DataFrame(
        {
            "pid": ["a", "b", "c", "d"] * 3,
            "tid": ["A", "A", "B", "B"] * 3,
            "mid": ["M1"] * 4 + ["M2"] * 4 + ["M3"] * 4,
            "dt": ["2024-01-01"] * 4 + ["2024-01-08"] * 4 + ["2024-01-15"] * 4,
            "perf": [1.0, 0.0, 0.0, 1.0] * 3,
            "pw": [40.0] * 12,
            "ppw": [40.0] * 12,
            "pre": [False] * 4 + [True] * 4 + [False] * 4,
        }
    )

    def ratings(**kwargs) -> pl.DataFrame:
        generator = PlayerPerformanceRatingGenerator(
            performance_column="perf",
            column_names=cn,
            performance_predictor="difference",
            performance_coefficients={"player_rating": 1.0},
            intercept=0.0,
            sigmoid=False,
            requires_centered_target_mean=False,
            fit_intercept=False,
            use_off_def_split=True,
            rating_change_multiplier_offense=0.05,
            rating_change_multiplier_defense=0.0,
            confidence_weight=0.0,
            scale_participation_weights=True,
            auto_scale_participation_weights=False,
            features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
            **kwargs,
        )
        calibrate_on_earlier_evidence(generator, calibration_rows)
        return generator.fit_transform(frame).select("mid", "pid", "player_off_rating_perf")

    calibration_rows = frame
    default = ratings()
    # Flagged rows are not calibration evidence: declaring the column calibrates as the
    # history without them, and multiplier 1 updates as an undeclared column does.
    calibration_rows = frame.filter(~pl.col("pre"))
    assert_frame_equal(ratings(offense_update_flag_column="pre"), ratings())
    calibration_rows = frame
    frozen = ratings(offense_update_flag_column="pre", offense_update_flag_multiplier=0.0)
    m2 = frozen.filter(pl.col("mid") == "M2")["player_off_rating_perf"].to_list()
    m3 = frozen.filter(pl.col("mid") == "M3")["player_off_rating_perf"].to_list()
    # A flagged match with a zero multiplier leaves every rating where it was.
    assert m3 == pytest.approx(m2)
    assert default.filter(pl.col("mid") == "M3")[
        "player_off_rating_perf"
    ].to_list() != pytest.approx(m2)


def test_offense_update_flag_performance_scale__updates_flagged_rows_with_scaled_performance():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        update_match_id="mid",
        start_date="dt",
        participation_weight="pw",
        projected_participation_weight="ppw",
    )
    frame = pl.DataFrame(
        {
            "pid": ["a", "b", "c", "d"] * 3,
            "tid": ["A", "A", "B", "B"] * 3,
            "mid": ["M1"] * 4 + ["M2"] * 4 + ["M3"] * 4,
            "dt": ["2024-01-01"] * 4 + ["2024-01-08"] * 4 + ["2024-01-15"] * 4,
            "perf": [0.3, 0.2, 0.25, 0.15] * 3,
            "pw": [40.0] * 12,
            "ppw": [40.0] * 12,
            "pre": [False] * 4 + [True] * 4 + [False] * 4,
        }
    )
    scaled_by_hand = frame.with_columns(
        pl.when(pl.col("pre")).then(pl.col("perf") * 0.8).otherwise(pl.col("perf")).alias("perf")
    )

    def ratings(source: pl.DataFrame, **kwargs) -> pl.DataFrame:
        generator = PlayerPerformanceRatingGenerator(
            performance_column="perf",
            column_names=cn,
            performance_predictor="difference",
            performance_coefficients={"player_rating": 1.0},
            intercept=0.0,
            sigmoid=False,
            requires_centered_target_mean=False,
            fit_intercept=False,
            use_off_def_split=True,
            rating_change_multiplier_offense=0.05,
            rating_change_multiplier_defense=0.0,
            confidence_weight=0.0,
            scale_participation_weights=True,
            auto_scale_participation_weights=False,
            features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
            offense_update_flag_column="pre",
            **kwargs,
        )
        calibrate_on_earlier_evidence(generator, frame)
        return generator.fit_transform(source).select("mid", "pid", "player_off_rating_perf")

    default = ratings(frame)
    assert_frame_equal(ratings(frame, offense_update_flag_performance_scale=1.0), default)
    scaled = ratings(frame, offense_update_flag_performance_scale=0.8)
    # The flagged rows update as if they had performed at 0.8 times their observed level.
    assert_frame_equal(scaled, ratings(scaled_by_hand))
    before_flagged = pl.col("mid") != "M3"
    assert_frame_equal(scaled.filter(before_flagged), default.filter(before_flagged))
    assert scaled.filter(~before_flagged)["player_off_rating_perf"].to_list() != pytest.approx(
        default.filter(~before_flagged)["player_off_rating_perf"].to_list()
    )
    with pytest.raises(ValueError, match="needs an offense_update_flag_column"):
        PlayerPerformanceRatingGenerator(
            performance_column="perf",
            column_names=cn,
            rating_change_multiplier_offense=0.05,
            rating_change_multiplier_defense=0.0,
            offense_update_flag_performance_scale=0.8,
        )


def test_pipeline_update_only_rows__reach_only_the_leading_rating():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        update_match_id="mid",
        start_date="dt",
        participation_weight="pw",
        projected_participation_weight="ppw",
    )
    frame = pl.DataFrame(
        {
            "pid": ["a", "b", "c", "d"] * 3,
            "tid": ["A", "A", "B", "B"] * 3,
            "mid": ["M1"] * 4 + ["M2"] * 4 + ["M3"] * 4,
            "dt": ["2024-01-01"] * 4 + ["2024-01-08"] * 4 + ["2024-01-15"] * 4,
            "perf": [1.0, 0.0, 0.0, 1.0] + [0.0, 1.0, 1.0, 0.0] + [1.0, 0.0, 0.0, 1.0],
            "pw": [40.0] * 12,
            "ppw": [40.0] * 12,
            "pre": [False] * 4 + [True] * 4 + [False] * 4,
        }
    )

    def run(update_only: str | None, rows: pl.DataFrame) -> pl.DataFrame:
        rating = PlayerPerformanceRatingGenerator(
            performance_column="perf",
            column_names=cn,
            performance_predictor="difference",
            performance_coefficients={"player_rating": 1.0},
            intercept=0.0,
            sigmoid=False,
            requires_centered_target_mean=False,
            fit_intercept=False,
            use_off_def_split=True,
            rating_change_multiplier_offense=0.05,
            rating_change_multiplier_defense=0.0,
            confidence_weight=0.0,
            scale_participation_weights=True,
            auto_scale_participation_weights=False,
            features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
        )
        calibrate_on_earlier_evidence(rating, rows)
        rolling = RollingWindowTransformer(features=["perf"], window=3, granularity=["pid"])
        pipeline = FeatureGeneratorPipeline(
            feature_generators=[rating, rolling], column_names=cn, update_only_column=update_only
        )
        return pipeline.fit_transform(rows)

    with_rows = run("pre", frame)
    without = run(None, frame.filter(~pl.col("pre")))
    assert with_rows["mid"].to_list() == ["M1"] * 4 + ["M3"] * 4
    rolling_column = next(c for c in with_rows.columns if c.startswith("rolling"))
    # Later steps never see the flagged rows; the rating learned from them.
    assert with_rows[rolling_column].to_list() == without[rolling_column].to_list()
    assert with_rows.filter(pl.col("mid") == "M3")[
        "player_off_rating_perf"
    ].to_list() != pytest.approx(
        without.filter(pl.col("mid") == "M3")["player_off_rating_perf"].to_list()
    )
    assert_frame_equal(run(None, frame.drop("pre")), run(None, frame).drop("pre"))


def test_pipeline_saved_before_update_only_rows__loads_to_a_fresh_fit_state():
    cn = ColumnNames(player_id="pid", team_id="tid", match_id="mid", start_date="dt")
    rolling = RollingWindowTransformer(features=["perf"], window=3, granularity=["pid"])
    fresh = FeatureGeneratorPipeline(feature_generators=[rolling], column_names=cn)
    saved = copy.copy(fresh)
    del saved.__dict__["update_only_column"]
    loaded = pickle.loads(pickle.dumps(saved))
    assert loaded.__dict__["update_only_column"] is None
    assert loaded.__dict__.keys() == fresh.__dict__.keys()


def test_predicted_performance_optimizer__parallel_replays_match_serial_and_keep_input(
    monkeypatch,
):
    rng = np.random.default_rng(7)
    n_matches, players = 60, [f"P{i}" for i in range(8)]
    rows = []
    for m in range(n_matches):
        picked = rng.choice(players, size=4, replace=False)
        for side, pid in enumerate(picked):
            rows.append(
                {
                    "pid": pid,
                    "tid": f"T{side % 2}",
                    "mid": f"M{m}",
                    "dt": f"2024-{1 + m // 28:02d}-{1 + m % 28:02d}",
                    "perf": float(rng.uniform()),
                    "pw": float(rng.uniform(0.5, 1.0)),
                }
            )
    df = pl.DataFrame(rows)
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="dt",
        participation_weight="pw",
    )

    prepared_copies = []
    original_prepare = PlayerPerformanceRatingGenerator._prepare_prediction_sample_batch_input

    def recording_prepare(self, *args, **kwargs):
        prepared = original_prepare(self, *args, **kwargs)
        prepared_copies.append((prepared, copy.deepcopy(prepared)))
        return prepared

    monkeypatch.setattr(
        PlayerPerformanceRatingGenerator,
        "_prepare_prediction_sample_batch_input",
        recording_prepare,
    )

    def fit(workers):
        gen = PlayerPerformanceRatingGenerator(
            performance_column="perf",
            column_names=cn,
            use_off_def_split=True,
            rating_change_multiplier_offense=0.05,
            rating_change_multiplier_defense=0.05,
        )
        return PredictedPerformanceOptimizer(
            rating_generator=gen, max_iterations=5, replay_workers=workers
        ).optimize(df)

    serial, parallel = fit(1), fit(4)

    assert parallel.coefficients == serial.coefficients
    assert parallel.intercept == serial.intercept
    assert parallel.loss_history == serial.loss_history
    for prepared, before in prepared_copies:
        for name in before.__slots__:
            value = getattr(before, name)
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(getattr(prepared, name), value)


def test_offense_update_flag_performance_exponent__flagged_rows_update_against_their_level():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        update_match_id="mid",
        start_date="dt",
        participation_weight="pw",
        projected_participation_weight="ppw",
    )
    frame = pl.DataFrame(
        {
            "pid": ["a", "b", "c", "d"] * 4,
            "tid": ["A", "A", "B", "B"] * 4,
            "mid": [m for m in ("M1", "M2", "M3", "M4") for _ in range(4)],
            "dt": [
                d
                for d in ("2024-01-01", "2024-01-08", "2024-01-15", "2024-01-22")
                for _ in range(4)
            ],
            "perf": [
                0.3,
                0.1,
                0.25,
                0.15,
                0.32,
                0.12,
                0.2,
                0.18,
                0.28,
                0.11,
                0.24,
                0.16,
                0.3,
                0.1,
                0.22,
                0.17,
            ],
            "pw": [40.0] * 16,
            "ppw": [40.0] * 16,
            "pre": [False] * 4 + [True] * 4 + [False] * 8,
        }
    )

    def generator(**kwargs) -> PlayerPerformanceRatingGenerator:
        return PlayerPerformanceRatingGenerator(
            performance_column="perf",
            column_names=cn,
            performance_predictor="difference",
            performance_coefficients={"player_rating": 1.0},
            intercept=0.0,
            sigmoid=False,
            requires_centered_target_mean=False,
            fit_intercept=False,
            use_off_def_split=False,
            target_model="log",
            rating_change_multiplier_offense=0.05,
            confidence_weight=0.0,
            scale_participation_weights=True,
            auto_scale_participation_weights=False,
            features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
            non_predictor_features_out=[RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE],
            offense_update_flag_column="pre",
            **kwargs,
        )

    def ratings(**kwargs) -> pl.DataFrame:
        rating = generator(**kwargs)
        calibrate_on_earlier_evidence(rating, frame)
        return rating.fit_transform(frame).select("mid", "pid", "player_off_rating_perf")

    default = ratings()
    assert_frame_equal(ratings(offense_update_flag_performance_exponent=0.0), default)
    mapped = ratings(offense_update_flag_performance_exponent=0.3)
    before = pl.col("mid").is_in(["M1", "M2"])
    assert_frame_equal(mapped.filter(before), default.filter(before))
    assert mapped.filter(~before)["player_off_rating_perf"].to_list() != pytest.approx(
        default.filter(~before)["player_off_rating_perf"].to_list()
    )
    # The update of flagged row M2 moves toward perf * (E / S)**k from E, S the calibrated
    # mean level: by hand, replace M2's performance with that target (E from the default run).
    predicted = generator()
    calibrate_on_earlier_evidence(predicted, frame)
    level = math.exp(predicted._performance_predictor.reference_rating)
    expected = predicted.fit_transform(frame).filter(pl.col("mid") == "M2")[
        "player_predicted_performance_perf"
    ]
    by_hand = frame.with_columns(
        pl.when(pl.col("pre"))
        .then(pl.col("perf") * (pl.Series([0.0] * 4 + list(expected) + [0.0] * 8) / level).pow(0.3))
        .otherwise(pl.col("perf"))
        .alias("perf")
    )
    rating = generator()
    calibrate_on_earlier_evidence(rating, frame)
    assert_frame_equal(
        mapped, rating.fit_transform(by_hand).select("mid", "pid", "player_off_rating_perf")
    )
    with pytest.raises(ValueError, match="needs an offense_update_flag_column"):
        PlayerPerformanceRatingGenerator(
            performance_column="perf",
            column_names=cn,
            rating_change_multiplier_offense=0.05,
            use_off_def_split=False,
            offense_update_flag_performance_exponent=0.3,
        )


def test_offense_update_flag_fit_performance_mapping__fits_the_flagged_rows_gap_to_the_following_unflagged_error():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        update_match_id="mid",
        start_date="dt",
        participation_weight="pw",
        projected_participation_weight="ppw",
    )
    rng = np.random.default_rng(3)
    players = [f"p{i}" for i in range(8)]
    level = dict(zip(players, np.linspace(0.12, 0.3, 8), strict=True))
    rows = []
    for m in range(24):
        flagged = m % 6 == 0
        for i, pid in enumerate(players):
            true = level[pid]
            # Flagged games compress the level toward 0.2 and lift it by 10%.
            mean = 1.1 * 0.2 * (true / 0.2) ** 0.6 if flagged else true
            rows.append(
                {
                    "pid": pid,
                    "tid": "A" if i < 4 else "B",
                    "mid": f"M{m:02d}",
                    "dt": f"2024-{1 + m // 4:02d}-{1 + 7 * (m % 4):02d}",
                    "perf": float(mean * math.exp(rng.normal(0.0, 0.05))),
                    "pw": 40.0,
                    "ppw": 40.0,
                    "pre": flagged,
                }
            )
    frame = pl.DataFrame(rows)

    def generator(**kwargs) -> PlayerPerformanceRatingGenerator:
        return PlayerPerformanceRatingGenerator(
            performance_column="perf",
            column_names=cn,
            performance_predictor="difference",
            performance_coefficients={"player_rating": 1.0},
            intercept=0.0,
            sigmoid=False,
            requires_centered_target_mean=False,
            fit_intercept=False,
            use_off_def_split=False,
            target_model="log",
            rating_change_multiplier_offense=0.1,
            confidence_weight=0.0,
            scale_participation_weights=True,
            auto_scale_participation_weights=False,
            features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
            offense_update_flag_column="pre",
            **kwargs,
        )

    fitted = generator(offense_update_flag_fit_performance_mapping=True)
    calibrate_on_earlier_evidence(fitted, frame)
    fitted_out = fitted.fit_transform(frame).select("mid", "pid", "player_off_rating_perf")
    # The flagged games' 10% lift over what the following unflagged games realize.
    assert 0.0 < fitted.offense_update_flag_fitted_log_shift < 2 * math.log(1.1)
    assert fitted.offense_update_flag_fitted_exponent > 0.0
    assert math.isfinite(fitted.offense_update_flag_fitted_newcomer_shift)
    plain_flagged = generator()
    calibrate_on_earlier_evidence(plain_flagged, frame)
    as_observed = plain_flagged.fit_transform(frame).select("mid", "pid", "player_off_rating_perf")
    first_flagged = pl.col("mid") <= "M00"
    assert_frame_equal(fitted_out.filter(first_flagged), as_observed.filter(first_flagged))
    assert not fitted_out.equals(as_observed)
    unflagged = generator(offense_update_flag_fit_performance_mapping=True)
    calibrate_on_earlier_evidence(unflagged, frame)
    unflagged_out = unflagged.fit_transform(frame.with_columns(pl.lit(False).alias("pre")))
    assert unflagged.offense_update_flag_fitted_exponent == 0.0
    plain = generator()
    calibrate_on_earlier_evidence(plain, frame)
    assert_frame_equal(
        unflagged_out.select("mid", "pid", "player_off_rating_perf"),
        plain.fit_transform(frame.with_columns(pl.lit(False).alias("pre"))).select(
            "mid", "pid", "player_off_rating_perf"
        ),
    )
    with pytest.raises(ValueError, match="replaces a declared performance scale"):
        generator(
            offense_update_flag_fit_performance_mapping=True,
            offense_update_flag_performance_exponent=0.2,
        )
    newcomer_only = generator(
        offense_update_flag_fit_performance_mapping=True, offense_update_flag_fit_newcomer_only=True
    )
    calibrate_on_earlier_evidence(newcomer_only, frame)
    newcomer_only.fit_transform(frame)
    # Only the newcomer term is fitted: an established entity's flagged rows update as observed.
    assert newcomer_only.offense_update_flag_fitted_log_shift == 0.0
    assert newcomer_only.offense_update_flag_fitted_exponent == 0.0
    assert newcomer_only.offense_update_flag_fitted_newcomer_shift != 0.0
    with pytest.raises(ValueError, match="needs offense_update_flag_fit_performance_mapping"):
        generator(offense_update_flag_fit_newcomer_only=True)

    # Prefix invariance: stopping at any match produces identical rows on <= cutoff,
    # and extending across a new flagged block matches a fresh full fit.
    cutoff = pl.col("mid") <= "M13"
    prefix_frame = frame.filter(cutoff)
    stopped = generator(offense_update_flag_fit_performance_mapping=True)
    calibrate_on_earlier_evidence(stopped, frame)
    stopped_out = stopped.fit_transform(prefix_frame).select("mid", "pid", "player_off_rating_perf")
    assert_frame_equal(fitted_out.filter(cutoff), stopped_out)

    before_last_block = pl.col("mid") < "M18"
    inc = generator(offense_update_flag_fit_performance_mapping=True)
    calibrate_on_earlier_evidence(inc, frame)
    inc_first = inc.fit_transform(frame.filter(before_last_block)).select(
        "mid", "pid", "player_off_rating_perf"
    )
    inc_rest = inc.fit_transform(frame.filter(~before_last_block)).select(
        "mid", "pid", "player_off_rating_perf"
    )
    assert_frame_equal(pl.concat([inc_first, inc_rest]), fitted_out)

    # A state saved before _flag_unflagged_games existed seeds its counts from
    # state.off_games on incremental fit rather than treating veterans as newcomers.
    legacy = generator(offense_update_flag_fit_performance_mapping=True)
    calibrate_on_earlier_evidence(legacy, frame)
    legacy.fit_transform(frame.filter(before_last_block))
    seeded_expected = {
        pid: float(legacy._array_player_state.off_games[idx])
        for pid, idx in legacy._array_player_state.id_to_index.items()
    }
    del legacy._flag_unflagged_games
    legacy.fit_transform(frame.filter(~before_last_block))
    assert any(count > 0.0 for count in seeded_expected.values())
    for pid, before_count in seeded_expected.items():
        assert legacy._flag_unflagged_games[pid] >= before_count


def test_offense_update_flag_column__update_only_rows_stay_out_of_the_teammate_population():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        update_match_id="mid",
        start_date="dt",
        participation_weight="pw",
        projected_participation_weight="ppw",
    )
    league = ["a", "b", "c", "d"]
    others = ["e", "f", "g", "h"]
    frame = pl.DataFrame(
        {
            "pid": others + league + others + league,
            "tid": ["C", "C", "D", "D", "A", "A", "B", "B"] * 2,
            "mid": ["M0"] * 4 + ["M1"] * 4 + ["M2"] * 4 + ["M3"] * 4,
            "dt": ["2024-01-01"] * 4 + ["2024-01-08"] * 4 + ["2024-01-15"] * 4 + ["2024-01-22"] * 4,
            "perf": [1.0, 1.0, 0.0, 0.0] + [1.0, 0.0, 0.0, 1.0] * 3,
            "pw": [40.0] * 8 + [40.0, 40.0, 4.0, 4.0] + [40.0] * 4,
            "ppw": [40.0] * 8 + [40.0, 40.0, 4.0, 4.0] + [40.0] * 4,
            "pre": [False] * 8 + [True] * 4 + [False] * 4,
        }
    )

    def m3_predictions(rows: pl.DataFrame, **kwargs) -> list[float]:
        generator = PlayerPerformanceRatingGenerator(
            performance_column="perf",
            column_names=cn,
            performance_predictor="difference",
            performance_coefficients={"player_rating": 1.0, "teammates_rating": -0.5},
            intercept=0.0,
            sigmoid=False,
            requires_centered_target_mean=False,
            fit_intercept=False,
            use_off_def_split=True,
            rating_change_multiplier_offense=0.05,
            rating_change_multiplier_defense=0.0,
            confidence_weight=0.0,
            scale_participation_weights=True,
            auto_scale_participation_weights=False,
            features_out=[RatingKnownFeatures.PLAYER_EXPECTED_PERFORMANCE],
            **kwargs,
        )
        calibrate_on_earlier_evidence(generator, league_games)
        result = generator.fit_transform(rows).filter(pl.col("mid") == "M3").sort("pid")
        return result["player_expected_performance_perf"].to_list()

    league_games = frame.filter(~pl.col("pre"))
    without_flagged_match = m3_predictions(league_games, offense_update_flag_column="pre")
    flagged = m3_predictions(frame, offense_update_flag_column="pre")
    as_league_game = m3_predictions(frame)
    # The flagged match moves e-h's ratings, but the level a-d's teammates are measured
    # against is the league games' level: as if the flagged match were not there.
    assert flagged == pytest.approx(without_flagged_match)
    assert as_league_game != pytest.approx(without_flagged_match)


def test_offense_update_flag_column__update_only_rows_fit_no_coefficient():
    cn = ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        update_match_id="mid",
        start_date="dt",
        participation_weight="pw",
        projected_participation_weight="ppw",
    )
    league = ["a", "b", "c", "d"]
    others = ["e", "f", "g", "h"]
    frame = pl.DataFrame(
        {
            "pid": others + league + others + league,
            "tid": ["C", "C", "D", "D", "A", "A", "B", "B"] * 2,
            "mid": ["M0"] * 4 + ["M1"] * 4 + ["M2"] * 4 + ["M3"] * 4,
            "dt": ["2024-01-01"] * 4 + ["2024-01-08"] * 4 + ["2024-01-15"] * 4 + ["2024-01-22"] * 4,
            "perf": [0.6, 0.6, 0.4, 0.4] + [0.6, 0.4, 0.4, 0.6] + [3.0] * 4 + [0.6, 0.4, 0.4, 0.6],
            "pw": [40.0] * 16,
            "ppw": [40.0] * 16,
            "pre": [False] * 8 + [True] * 4 + [False] * 4,
        }
    )

    def fitted(rows: pl.DataFrame) -> tuple[float, dict[str, float]]:
        generator = PlayerPerformanceRatingGenerator(
            performance_column="perf",
            column_names=cn,
            performance_predictor="difference",
            performance_coefficients={"player_rating": 1.0, "teammates_rating": -0.5},
            sigmoid=False,
            requires_centered_target_mean=False,
            use_off_def_split=True,
            rating_change_multiplier_offense=0.05,
            rating_change_multiplier_defense=0.0,
            confidence_weight=0.0,
            scale_participation_weights=True,
            auto_scale_participation_weights=False,
            features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
            offense_update_flag_column="pre",
        )
        result = PredictedPerformanceOptimizer(
            rating_generator=generator, fit_features=[], fit_intercept=True, replay_workers=1
        ).optimize(rows)
        return result.intercept, result.coefficients

    # The flagged match's outlying performances move e-h's ratings only; the intercept is
    # fitted on the league games as if the flagged match were not there.
    with_flagged = fitted(frame)
    league_only = fitted(frame.filter(~pl.col("pre")))
    assert with_flagged[0] == pytest.approx(league_only[0])
    assert with_flagged[1] == pytest.approx(league_only[1])


def test_teammate_rate__term_is_log_of_teammates_mean_rate_over_the_population_mean_rate():
    fill = compiled_performance_predictor._fill_teammate_feature
    starts, lengths, players = np.array([0]), np.array([3]), np.array([0, 1, 2])
    weight = np.array([30.0, 30.0, 20.0])
    ratings = np.log(np.array([0.05, 0.01, 0.02]))
    for rate in (False, True):
        population = compiled_performance_predictor.new_teammate_population(-4.0, log_form=False)
        values = np.zeros((3, 1))
        fill(
            0,
            0,
            starts,
            lengths,
            players,
            weight,
            weight,
            ratings,
            values,
            0,
            population,
            False,
            weight,
            rate,
        )
        assert values[:, 0] == pytest.approx([0.0, 0.0, 0.0])
        fill(
            0,
            1,
            starts,
            lengths,
            players,
            weight,
            weight,
            ratings,
            values,
            0,
            population,
            False,
            weight,
            rate,
        )
        if rate:
            level = (30 * 0.05 + 30 * 0.01 + 20 * 0.02) / 80
            teammates = [
                (30 * 0.01 + 20 * 0.02) / 50,
                (30 * 0.05 + 20 * 0.02) / 50,
                (30 * 0.05 + 30 * 0.01) / 60,
            ]
            assert values[:, 0] == pytest.approx(np.log(np.array(teammates) / level))
        else:
            level = float(np.average(ratings, weights=weight))
            teammates = [
                np.average(ratings[[1, 2]], weights=weight[[1, 2]]),
                np.average(ratings[[0, 2]], weights=weight[[0, 2]]),
                np.average(ratings[[0, 1]], weights=weight[[0, 1]]),
            ]
            assert values[:, 0] == pytest.approx(np.array(teammates) - level)
