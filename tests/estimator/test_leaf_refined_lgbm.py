"""The jointly refitted leaves: the boosted model when off, the penalized optimum of the training loss when on."""

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from scipy.special import expit
from sklearn.base import clone

from spforge.estimator import LeafRefinedLGBMClassifier
from spforge.estimator._leaf_refined_lgbm import _leaf_of_each_row

PARAMS = {
    "n_estimators": 20,
    "num_leaves": 8,
    "learning_rate": 0.05,
    "n_jobs": 1,
    "random_state": 0,
    "deterministic": True,
    "verbose": -1,
}


def _rows(missing: bool, categories: bool = False):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4000, 4))
    kind = rng.integers(0, 12, 4000) if categories else 0
    y = (rng.random(4000) < expit(X[:, 0] - 3.0 + X[:, 1] * X[:, 2] + kind % 3)).astype(int)
    if missing:
        X[rng.random(X.shape) < 0.1] = np.nan
    if categories:
        labels = pd.Series(kind * 7.0).mask(rng.random(4000) < 0.1).astype("category")
        X = pd.DataFrame(X, columns=list("abcd")).assign(kind=labels)
    return X, y, rng.uniform(0.5, 2.0, 4000)


def test_unset_penalty_is_the_boosted_model():
    X, y, weight = _rows(missing=True)
    boosted = LGBMClassifier(**PARAMS).fit(X, y, sample_weight=weight)
    unset = LeafRefinedLGBMClassifier(**PARAMS).fit(X, y, sample_weight=weight)
    np.testing.assert_array_equal(unset.predict_proba(X), boosted.predict_proba(X))


@pytest.mark.parametrize(("missing", "categories"), [(False, False), (True, False), (True, True)])
def test_refined_leaves_are_the_penalized_optimum_and_keep_the_trees(missing, categories):
    X, y, weight = _rows(missing, categories)
    l2 = 5.0
    boosted = LGBMClassifier(**PARAMS).fit(X, y, sample_weight=weight)
    refined = clone(LeafRefinedLGBMClassifier(leaf_refinement_l2=l2, **PARAMS)).fit(
        X, y, sample_weight=weight
    )
    leaves = refined.booster_.predict(X, pred_leaf=True)
    np.testing.assert_array_equal(leaves, boosted.booster_.predict(X, pred_leaf=True))
    np.testing.assert_array_equal(_leaf_of_each_row(refined.booster_, X).T, leaves)
    splits = str(refined.booster_.dump_model())
    assert ("'decision_type': '=='" in splits) == categories

    residual = weight * (refined.predict_proba(X)[:, 1] - y)
    start = weight * (boosted.predict_proba(X)[:, 1] - y)
    gradient, before = [], []
    for tree in range(leaves.shape[1]):
        for leaf in range(int(leaves[:, tree].max()) + 1):
            change = refined.booster_.get_leaf_output(
                tree, leaf
            ) - boosted.booster_.get_leaf_output(tree, leaf)
            gradient.append(residual[leaves[:, tree] == leaf].sum() + l2 * change)
            before.append(start[leaves[:, tree] == leaf].sum())
    assert np.linalg.norm(gradient) < 0.02 * np.linalg.norm(before)
