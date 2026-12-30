import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from scipy.special import expit
from sklearn.base import clone

from spforge.estimator import DistillationLGBMClassifier


def _example(weight):
    day = np.tile([2, 0, 3, 1], 10)
    X = pd.DataFrame({"x": np.arange(40) % 7})
    y = (X["x"].to_numpy() > 3).astype(int)
    metadata = pd.DataFrame({"day": pd.to_datetime(day, unit="D")})
    model = DistillationLGBMClassifier(
        blocks=4,
        date_column="day",
        student_rounds=3,
        teacher_weight=weight,
        objective="binary",
        n_estimators=8,
        min_child_samples=2,
        n_jobs=1,
        random_state=0,
        verbose=-1,
    )
    return model, X, y, metadata


def test_strictly_prior_teachers_and_weighted_offset_targets(monkeypatch):
    model, X, y, metadata = _example(0.4)
    params = model.get_params()
    offset = np.linspace(-1, 1, len(X))
    weights = np.linspace(1, 2, len(X))
    fits = []
    fit = LGBMClassifier.fit

    def observe(est, features, labels, **kwargs):
        fits.append((features.index.to_numpy(), kwargs))
        return fit(est, features, labels, **kwargs)

    monkeypatch.setattr(LGBMClassifier, "fit", observe)
    model.fit(X, y, fit_metadata=metadata, init_score=offset, sample_weight=weights)
    assert len(fits) == 4
    expected = y.astype(float)
    for (past, kwargs), day in zip(fits[:-1], sorted(metadata.day.unique())[1:], strict=True):
        np.testing.assert_array_equal(past, np.flatnonzero(metadata.day < day))
        held = np.flatnonzero(metadata.day == day)
        teacher = LGBMClassifier(
            **{key: value for key, value in params.items() if key not in model._training_params}
        )
        fit(teacher, X.iloc[past], y[past], **kwargs)
        raw = teacher.predict_proba(X.iloc[held], raw_score=True)
        expected[held] = 0.4 * expit(offset[held] + raw) + 0.6 * y[held]
    pair, student = fits[-1]
    np.testing.assert_array_equal(pair, np.repeat(np.arange(len(X)), 2))
    np.testing.assert_array_equal(student["init_score"], offset[pair])
    paired = student["sample_weight"].reshape(-1, 2)
    np.testing.assert_allclose(paired.sum(axis=1), weights)
    np.testing.assert_allclose(paired[:, 1], expected * weights)
    assert model.booster_.num_trees() == 3
    assert model.get_params() == clone(model).get_params() == params
    assert not set(model._training_params).intersection(model.booster_.params)


def test_zero_weight_fits_the_same_short_booster_as_labels_alone():
    model, X, y, metadata = _example(0.0)
    model.fit(X, y, fit_metadata=metadata)
    plain = LGBMClassifier(
        objective="binary",
        n_estimators=3,
        learning_rate=0.1 * 8 / 3,
        min_child_samples=2,
        n_jobs=1,
        random_state=0,
        verbose=-1,
    ).fit(X, y)
    np.testing.assert_allclose(model.predict_proba(X), plain.predict_proba(X))


def test_dates_cannot_be_missing_or_served():
    model, X, y, metadata = _example(0.4)
    with pytest.raises(ValueError, match="metadata only"):
        model.fit(X.join(metadata), y, fit_metadata=metadata)
    metadata.loc[0, "day"] = pd.NaT
    with pytest.raises(ValueError, match="dated rows"):
        model.fit(X, y, fit_metadata=metadata)


@pytest.mark.parametrize("weight", [0.0, 0.5])
def test_no_offset_learns_rare_event_rate_without_splits(weight):
    # With no usable split, each teacher and the student should learn the intercept.
    model, _, _, _ = _example(weight)
    X = pd.DataFrame({"constant": np.ones(400)})
    y = (np.arange(400) % 100 == 0).astype(int)
    metadata = pd.DataFrame({"day": pd.to_datetime(np.arange(400) // 100, unit="D")})
    model.fit(X, y, fit_metadata=metadata)
    np.testing.assert_allclose(model.predict_proba(X)[:, 1], y.mean(), atol=1e-8)
