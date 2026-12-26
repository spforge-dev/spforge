import numpy as np
import optuna
import pandas as pd
import polars as pl
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.metrics import log_loss

from spforge import (
    AutoPipeline,
    ColumnNames,
    ParamSpec,
)
from spforge.cross_validator import MatchKFoldCrossValidator
from spforge.hyperparameter_tuning._default_search_spaces import get_default_search_space
from spforge.ratings import (
    PlayerPerformanceRatingGenerator,
)
from spforge.scorer import SklearnScorer


@pytest.fixture
def player_column_names():
    return ColumnNames(
        player_id="pid",
        team_id="tid",
        match_id="mid",
        start_date="date",
        update_match_id="mid",
        participation_weight="pw",
    )


@pytest.fixture
def sample_player_df_pd(player_column_names):
    """Create sample player data for testing (pandas)."""
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    rows = []
    for i, date in enumerate(dates):
        mid = f"M{i}"
        for player_idx in range(4):
            pid = f"P{player_idx % 2}"
            tid = "T1" if player_idx < 2 else "T2"
            perf = 0.6 if player_idx < 2 else 0.4
            rows.append(
                {
                    "pid": pid,
                    "tid": tid,
                    "mid": mid,
                    "date": date,
                    "perf": (value := perf + np.random.normal(0, 0.1)),
                    "won": int(value > 0.5),
                    "pw": 1.0,
                    "minutes": 30.0,
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def sample_player_df_pl(sample_player_df_pd):
    """Create sample player data for testing (polars)."""
    return pl.from_pandas(sample_player_df_pd)


@pytest.fixture
def player_rating_generator(player_column_names, sample_player_df_pl):
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=player_column_names,
        rating_change_multiplier_offense=0.05,
        rating_change_multiplier_defense=0.05,
    )
    # Tuning varies history dynamics; initialization is learned beforehand on earlier evidence.
    generator.fit_calibration(sample_player_df_pl.filter(pl.col("mid").is_in(["M0", "M1"])))
    return generator


@pytest.fixture
def cross_validator(player_rating_generator):
    pipeline = AutoPipeline(
        estimator=DummyClassifier(strategy="prior"),
        estimator_features=player_rating_generator.features_out + ["minutes"],
    )

    return MatchKFoldCrossValidator(
        match_id_column_name="mid",
        date_column_name="date",
        target_column="won",
        estimator=pipeline,
        prediction_column_name="perf_pred",
        n_splits=2,
        features=pipeline.required_features,
    )


@pytest.fixture
def scorer():
    return SklearnScorer(
        scorer_function=log_loss,
        pred_column="perf_pred",
        target="won",
        validation_column="is_validation",
    )


def test_param_spec__suggests_float_correctly():
    """Test that ParamSpec suggests float parameters correctly."""
    spec = ParamSpec(param_type="float", low=1.0, high=10.0, log=False)

    study = optuna.create_study()
    trial = study.ask()
    value = spec.suggest(trial, "test_param")

    assert isinstance(value, float)
    assert 1.0 <= value <= 10.0


def test_param_spec__suggests_int_correctly():
    """Test that ParamSpec suggests int parameters correctly."""
    spec = ParamSpec(param_type="int", low=1, high=10, step=2)

    study = optuna.create_study()
    trial = study.ask()
    value = spec.suggest(trial, "test_param")

    assert isinstance(value, int)
    assert 1 <= value <= 10


def test_param_spec__suggests_categorical_correctly():
    """Test that ParamSpec suggests categorical parameters correctly."""
    choices = ["option_a", "option_b", "option_c"]
    spec = ParamSpec(param_type="categorical", choices=choices)

    study = optuna.create_study()
    trial = study.ask()
    value = spec.suggest(trial, "test_param")

    assert value in choices


def test_param_spec__suggests_bool_correctly():
    """Test that ParamSpec suggests bool parameters correctly."""
    spec = ParamSpec(param_type="bool")

    study = optuna.create_study()
    trial = study.ask()
    value = spec.suggest(trial, "test_param")

    assert isinstance(value, bool)


def test_param_spec__float_requires_bounds():
    """Test that float ParamSpec requires low and high bounds."""
    spec = ParamSpec(param_type="float", low=None, high=None)

    study = optuna.create_study()
    trial = study.ask()

    with pytest.raises(ValueError, match="requires low and high bounds"):
        spec.suggest(trial, "test_param")


def test_param_spec__categorical_requires_choices():
    """Test that categorical ParamSpec requires choices."""
    spec = ParamSpec(param_type="categorical", choices=None)

    study = optuna.create_study()
    trial = study.ask()

    with pytest.raises(ValueError, match="requires choices"):
        spec.suggest(trial, "test_param")


def test_default_search_space__excludes_performance_predictor_and_team_start(
    player_rating_generator,
):
    """Test that performance_predictor and team start params are not in default search space."""
    defaults = get_default_search_space(player_rating_generator)

    assert "performance_predictor" not in defaults
    assert "start_team_rating_subtract" not in defaults
    assert "start_team_weight" not in defaults
    assert "start_min_match_count_team_rating" not in defaults


def test_default_search_space__uses_performance_scale_ranges(player_column_names):
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=player_column_names,
        rating_change_multiplier_offense=0.05,
        rating_change_multiplier_defense=0.05,
    )

    defaults = get_default_search_space(generator)

    assert defaults["rating_change_multiplier_offense"].low == pytest.approx(0.0002)
    assert defaults["rating_change_multiplier_offense"].high == pytest.approx(0.5)
    assert defaults["rating_change_multiplier_defense"].low == pytest.approx(0.0002)
    assert defaults["rating_change_multiplier_defense"].high == pytest.approx(0.5)
    assert defaults["confidence_weight"].low == pytest.approx(0.0)
    assert defaults["confidence_weight"].high == pytest.approx(0.3)
    assert defaults["min_rating_change_multiplier_ratio"].low == pytest.approx(0.02)
    assert defaults["min_rating_change_multiplier_ratio"].high == pytest.approx(1.0)
    assert defaults["start_max_days_ago_league_entities"].low == 270
    assert "start_offense_league_quantile" not in defaults
    assert "start_min_count_for_percentiles" not in defaults
