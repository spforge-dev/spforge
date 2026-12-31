import numpy as np
import optuna
import pandas as pd
import pytest
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression

from spforge import BoostingStageConfig, EstimatorHyperparameterTuner, ParamSpec
from spforge.cross_validator import MatchKFoldCrossValidator
from spforge.estimator import SkLearnEnhancerEstimator
from spforge.hyperparameter_tuning import get_default_estimator_search_space
from spforge.scorer import MeanBiasScorer


class FakeLGBMClassifier(LGBMClassifier):
    """A LightGBM model by type, trained by nothing."""

    def fit(self, X, y):
        self.labels_ = np.unique(y)
        return self

    @property
    def classes_(self):
        return self.labels_

    def predict_proba(self, X):
        n = len(X)
        if len(self.classes_) < 2:
            return np.ones((n, 1))
        return np.tile([0.4, 0.6], (n, 1))

    def predict(self, X):
        n = len(X)
        if len(self.classes_) == 1:
            return np.full(n, self.classes_[0])
        proba = self.predict_proba(X)
        idx = np.argmax(proba, axis=1)
        return np.array(self.classes_)[idx]


class AtomicCompositeEstimator(BaseEstimator):
    _estimator_tuning_atomic = True

    def __init__(self, estimator, l2: float = 1.0):
        self.estimator = estimator
        self.l2 = l2

    def fit(self, X, y):
        self.estimator.fit(X, y)
        return self

    def predict(self, X):
        return self.estimator.predict(X)


@pytest.fixture
def sample_df():
    dates = pd.date_range("2024-01-01", periods=12, freq="D")
    rows = []
    for i, date in enumerate(dates):
        rows.append(
            {
                "mid": f"M{i // 2}",
                "date": date,
                "x1": float(i),
                "y": 1 if i % 2 == 0 else 0,
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def scorer():
    return MeanBiasScorer(
        pred_column="y_pred",
        target="y",
        validation_column="is_validation",
    )


def test_estimator_tuner_requires_search_space(sample_df, scorer):
    estimator = LogisticRegression()

    cv = MatchKFoldCrossValidator(
        match_id_column_name="mid",
        date_column_name="date",
        target_column="y",
        estimator=estimator,
        prediction_column_name="y_pred",
        n_splits=2,
        features=["x1"],
    )

    tuner = EstimatorHyperparameterTuner(
        estimator=estimator,
        cross_validator=cv,
        scorer=scorer,
        direction="minimize",
        n_trials=2,
        show_progress_bar=False,
    )

    with pytest.raises(ValueError, match="param_search_space is required"):
        tuner.optimize(sample_df)


def test_estimator_tuner_custom_search_space(sample_df, scorer):
    estimator = SkLearnEnhancerEstimator(estimator=LogisticRegression())

    cv = MatchKFoldCrossValidator(
        match_id_column_name="mid",
        date_column_name="date",
        target_column="y",
        estimator=estimator,
        prediction_column_name="y_pred",
        n_splits=2,
        features=["x1"],
    )

    tuner = EstimatorHyperparameterTuner(
        estimator=estimator,
        cross_validator=cv,
        scorer=scorer,
        direction="minimize",
        param_search_space={
            "C": ParamSpec(
                param_type="float",
                low=0.1,
                high=2.0,
                log=True,
            )
        },
        n_trials=2,
        show_progress_bar=False,
    )

    result = tuner.optimize(sample_df)

    assert "estimator__C" in result.best_params
    assert isinstance(result.best_value, float)


def test_estimator_tuner_targets_atomic_composite_instead_of_inner_estimator(sample_df, scorer):
    atomic_estimator = AtomicCompositeEstimator(estimator=LogisticRegression())
    estimator = SkLearnEnhancerEstimator(estimator=atomic_estimator)
    cv = MatchKFoldCrossValidator(
        match_id_column_name="mid",
        date_column_name="date",
        target_column="y",
        estimator=estimator,
        prediction_column_name="y_pred",
        n_splits=2,
        features=["x1"],
    )
    tuner = EstimatorHyperparameterTuner(
        estimator=estimator,
        cross_validator=cv,
        scorer=scorer,
        direction="minimize",
        param_targets={
            "estimator": {"l2": ParamSpec(param_type="categorical", choices=[0.3, 1.0])}
        },
        n_trials=2,
        show_progress_bar=False,
    )

    result = tuner.optimize(sample_df)

    assert result.best_params["estimator__l2"] in {0.3, 1.0}


def test_estimator_tuner_calls_callbacks_for_each_trial(sample_df, scorer):
    observed_trials = []
    estimator = SkLearnEnhancerEstimator(estimator=LogisticRegression())
    cv = MatchKFoldCrossValidator(
        match_id_column_name="mid",
        date_column_name="date",
        target_column="y",
        estimator=estimator,
        prediction_column_name="y_pred",
        n_splits=2,
        features=["x1"],
    )
    tuner = EstimatorHyperparameterTuner(
        estimator=estimator,
        cross_validator=cv,
        scorer=scorer,
        direction="minimize",
        param_search_space={"C": ParamSpec(param_type="float", low=0.1, high=2.0)},
        n_trials=2,
        show_progress_bar=False,
        callbacks=[lambda _study, trial: observed_trials.append(trial.number)],
    )

    tuner.optimize(sample_df)

    assert observed_trials == [0, 1]


def test_estimator_tuner_lgbm_defaults(sample_df, scorer):
    estimator = FakeLGBMClassifier()

    cv = MatchKFoldCrossValidator(
        match_id_column_name="mid",
        date_column_name="date",
        target_column="y",
        estimator=estimator,
        prediction_column_name="y_pred",
        n_splits=2,
        features=["x1"],
    )

    tuner = EstimatorHyperparameterTuner(
        estimator=estimator,
        cross_validator=cv,
        scorer=scorer,
        direction="minimize",
        n_trials=2,
        show_progress_bar=False,
    )

    result = tuner.optimize(sample_df)

    assert "n_estimators" in result.best_params
    assert isinstance(result.best_value, float)


def test_a_lightgbm_subclass_searches_the_lightgbm_space():
    class TreesOfAnotherName(LGBMRegressor):
        pass

    assert get_default_estimator_search_space(
        TreesOfAnotherName()
    ) == get_default_estimator_search_space(LGBMRegressor())


class IterationObjectiveTuner(EstimatorHyperparameterTuner):
    def _objective(
        self,
        trial,
        df,
        search_space,
        *,
        fixed_params=None,
        stage="joint",
    ):
        trial_params = self._suggest_params(trial, search_space)
        fixed_params = fixed_params or {}
        trial.set_user_attr("tuning_stage", stage)
        trial.set_user_attr("fixed_params", fixed_params)
        params = {**trial_params, **fixed_params}
        iteration_key = next(name for name in params if name.endswith("n_estimators"))
        return float((params[iteration_key] - 96) ** 2)


class MonotonicIterationObjectiveTuner(IterationObjectiveTuner):
    def _objective(self, *args, **kwargs):
        trial = args[0]
        search_space = args[2]
        fixed_params = kwargs.get("fixed_params") or {}
        trial_params = self._suggest_params(trial, search_space)
        trial.set_user_attr("tuning_stage", kwargs.get("stage", "joint"))
        trial.set_user_attr("fixed_params", fixed_params)
        params = {**trial_params, **fixed_params}
        iteration_key = next(name for name in params if name.endswith("n_estimators"))
        return float(-params[iteration_key])


def test_estimator_tuner__grows_fixed_learning_rate_until_plateau(sample_df, scorer):
    estimator = FakeLGBMClassifier(n_estimators=40, learning_rate=0.1, max_depth=4)
    cv = MatchKFoldCrossValidator(
        match_id_column_name="mid",
        date_column_name="date",
        target_column="y",
        estimator=estimator,
        prediction_column_name="y_pred",
        n_splits=2,
        features=["x1"],
    )
    tuner = IterationObjectiveTuner(
        estimator=estimator,
        cross_validator=cv,
        scorer=scorer,
        direction="minimize",
        param_search_space={
            "max_depth": ParamSpec(param_type="int", low=2, high=5),
        },
        n_trials=10,
        show_progress_bar=False,
        boosting_stage_config=BoostingStageConfig(
            learning_rate=0.05,
            iteration_growth_factor=1.5,
            min_iteration_increment=8,
            min_structural_trials=3,
            plateau_patience=2,
        ),
    )

    result = tuner.optimize(sample_df)

    assert len(result.study.trials) < 10
    assert abs(result.best_params["n_estimators"] - 96) <= 8
    assert result.best_params["learning_rate"] == 0.05
    assert {trial.user_attrs["tuning_stage"] for trial in result.study.trials} == {
        "structure",
        "boosting_iterations",
        "boosting_refinement",
    }


def test_estimator_tuner_calls_callbacks_across_staged_search(sample_df, scorer):
    observed_trials = []
    estimator = FakeLGBMClassifier(n_estimators=40, learning_rate=0.1, max_depth=4)
    cv = MatchKFoldCrossValidator(
        match_id_column_name="mid",
        date_column_name="date",
        target_column="y",
        estimator=estimator,
        prediction_column_name="y_pred",
        n_splits=2,
        features=["x1"],
    )
    tuner = IterationObjectiveTuner(
        estimator=estimator,
        cross_validator=cv,
        scorer=scorer,
        direction="minimize",
        param_search_space={"max_depth": ParamSpec(param_type="int", low=2, high=5)},
        n_trials=10,
        show_progress_bar=False,
        callbacks=[lambda _study, trial: observed_trials.append(trial.number)],
        boosting_stage_config=BoostingStageConfig(
            learning_rate=0.05,
            iteration_growth_factor=1.5,
            min_iteration_increment=8,
            min_structural_trials=3,
            plateau_patience=2,
        ),
    )

    result = tuner.optimize(sample_df)

    assert observed_trials == [trial.number for trial in result.study.trials]


def test_estimator_tuner__rejects_unfinished_iteration_search(sample_df, scorer):
    estimator = FakeLGBMClassifier(n_estimators=40, learning_rate=0.1, max_depth=4)
    cv = MatchKFoldCrossValidator(
        match_id_column_name="mid",
        date_column_name="date",
        target_column="y",
        estimator=estimator,
        prediction_column_name="y_pred",
        n_splits=2,
        features=["x1"],
    )
    tuner = MonotonicIterationObjectiveTuner(
        estimator=estimator,
        cross_validator=cv,
        scorer=scorer,
        direction="minimize",
        param_search_space={
            "max_depth": ParamSpec(param_type="int", low=2, high=5),
        },
        n_trials=5,
        show_progress_bar=False,
        boosting_stage_config=BoostingStageConfig(
            learning_rate=0.05,
            iteration_growth_factor=1.5,
            min_iteration_increment=8,
            min_structural_trials=3,
            plateau_patience=2,
        ),
    )

    with pytest.raises(RuntimeError, match="before reaching a completed-score plateau"):
        tuner.optimize(sample_df)


class BoostingIterationPruner(optuna.pruners.BasePruner):
    def prune(self, study, trial):
        fixed_params = trial.user_attrs.get("fixed_params", {})
        return trial.user_attrs.get("tuning_stage") == "boosting_iterations" and any(
            name.endswith("n_estimators") and value == 120 for name, value in fixed_params.items()
        )


class AllBoostingIterationsPruner(optuna.pruners.BasePruner):
    def prune(self, study, trial):
        return trial.user_attrs.get("tuning_stage") == "boosting_iterations"


def test_estimator_tuner__consecutive_prunes_stop_iteration_growth(sample_df, scorer):
    estimator = FakeLGBMClassifier(n_estimators=40, learning_rate=0.1, max_depth=4)
    cv = MatchKFoldCrossValidator(
        match_id_column_name="mid",
        date_column_name="date",
        target_column="y",
        estimator=estimator,
        prediction_column_name="y_pred",
        n_splits=2,
        features=["x1"],
    )
    tuner = EstimatorHyperparameterTuner(
        estimator=estimator,
        cross_validator=cv,
        scorer=scorer,
        direction="minimize",
        param_search_space={
            "max_depth": ParamSpec(param_type="int", low=2, high=5),
        },
        n_trials=10,
        show_progress_bar=False,
        pruner=AllBoostingIterationsPruner(),
        boosting_stage_config=BoostingStageConfig(
            learning_rate=0.05,
            iteration_growth_factor=1.5,
            min_iteration_increment=1,
            min_structural_trials=3,
            plateau_patience=2,
        ),
    )

    result = tuner.optimize(sample_df)

    ladder_trials = [
        trial
        for trial in result.study.trials
        if trial.user_attrs["tuning_stage"] == "boosting_iterations"
    ]
    assert len(ladder_trials) == 2
    assert all(trial.state is optuna.trial.TrialState.PRUNED for trial in ladder_trials)


def test_estimator_tuner__does_not_treat_pruned_fold_score_as_lane_plateau(sample_df, scorer):
    estimator = FakeLGBMClassifier(n_estimators=40, learning_rate=0.1, max_depth=4)
    cv = MatchKFoldCrossValidator(
        match_id_column_name="mid",
        date_column_name="date",
        target_column="y",
        estimator=estimator,
        prediction_column_name="y_pred",
        n_splits=2,
        features=["x1"],
    )
    tuner = EstimatorHyperparameterTuner(
        estimator=estimator,
        cross_validator=cv,
        scorer=scorer,
        direction="minimize",
        param_search_space={
            "max_depth": ParamSpec(param_type="int", low=2, high=5),
        },
        n_trials=10,
        show_progress_bar=False,
        pruner=BoostingIterationPruner(),
        boosting_stage_config=BoostingStageConfig(
            learning_rate=0.05,
            iteration_growth_factor=1.5,
            min_iteration_increment=1,
            min_structural_trials=3,
            plateau_patience=2,
        ),
    )

    result = tuner.optimize(sample_df)

    ladder_trials = [
        trial
        for trial in result.study.trials
        if trial.user_attrs["tuning_stage"] == "boosting_iterations"
    ]
    assert [trial.user_attrs["fixed_params"]["n_estimators"] for trial in ladder_trials] == [
        120,
        180,
    ]
    assert [trial.state for trial in ladder_trials] == [
        optuna.trial.TrialState.PRUNED,
        optuna.trial.TrialState.COMPLETE,
    ]
