"""A LightGBM classifier whose leaf values are fitted together once its trees are grown."""

from __future__ import annotations

from typing import Any

import numpy as np
from lightgbm import LGBMClassifier
from numba import njit, prange
from scipy.optimize import minimize
from scipy.special import expit


@njit(parallel=True, cache=True)
def _score(leaves: np.ndarray, starts: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Each row's sum of ``values`` over the leaves it falls in (``leaves``: trees x rows)."""
    trees, rows = leaves.shape
    out = np.zeros(rows)
    block = 8192
    for b in prange((rows + block - 1) // block):
        low, high = b * block, min(rows, (b + 1) * block)
        for tree in range(trees):
            start = starts[tree]
            for row in range(low, high):
                out[row] += values[start + leaves[tree, row]]
    return out


@njit(parallel=True, cache=True)
def _leaf_sums(leaves: np.ndarray, starts: np.ndarray, per_row: np.ndarray) -> np.ndarray:
    """Each leaf's sum of ``per_row`` over its rows; a tree owns its own stretch of the output."""
    trees, rows = leaves.shape
    out = np.zeros(starts[-1])
    for tree in prange(trees):
        start = starts[tree]
        for row in range(rows):
            out[start + leaves[tree, row]] += per_row[row]
    return out


@njit(parallel=True, cache=True)
def _walk(
    values: np.ndarray,
    roots: np.ndarray,
    feature: np.ndarray,
    threshold: np.ndarray,
    nan_left: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    category_start: np.ndarray,
    category_count: np.ndarray,
    category_left: np.ndarray,
    out: np.ndarray,
) -> None:
    """Each row's leaf in each tree (``out``: trees x rows). A child below zero is leaf ``-child - 1``.

    A node with a ``category_count`` splits on a category code: ``category_left`` holds, from its
    ``category_start``, whether each code goes left. A missing or higher code goes right, as in LightGBM.
    """
    rows = values.shape[0]
    block = 2048
    for b in prange((rows + block - 1) // block):
        low, high = b * block, min(rows, (b + 1) * block)
        for tree in range(len(roots)):
            for row in range(low, high):
                node = roots[tree]
                while node >= 0:
                    value = values[row, feature[node]]
                    if category_count[node] > 0:
                        goes_left = (
                            value >= 0
                            and value < category_count[node]
                            and category_left[category_start[node] + int(value)]
                        )
                    else:
                        goes_left = nan_left[node] if np.isnan(value) else value <= threshold[node]
                    node = left[node] if goes_left else right[node]
                out[tree, row] = -node - 1


def _leaf_of_each_row(booster: Any, X: Any) -> np.ndarray:
    """``pred_leaf`` as trees x rows in the smallest integer type, several times faster than LightGBM's own.

    ``X`` is the frame the booster was fitted on, so its category codes are the booster's. Categorical splits
    are read for pandas categories only; other ones, and zeros read as missing, go through LightGBM.
    """
    feature, threshold, nan_left, left, right, roots, leaves = [], [], [], [], [], [], []
    category_start, category_count, category_left = [], [], []
    plain = True
    for tree in booster.dump_model()["tree_info"]:
        leaves.append(tree["num_leaves"])
        if "split_index" not in tree["tree_structure"]:
            roots.append(-1)
            continue
        base = len(feature)
        roots.append(base)
        size = tree["num_leaves"] - 1
        for column in (
            feature,
            threshold,
            nan_left,
            left,
            right,
            category_start,
            category_count,
        ):
            column.extend([0] * size)
        pending = [tree["tree_structure"]]
        while pending:
            node = pending.pop()
            at = base + node["split_index"]
            categorical = node["decision_type"] == "==" and bool(booster.pandas_categorical)
            plain = categorical or (
                node["decision_type"] == "<=" and node["missing_type"] in ("None", "NaN")
            )
            if not plain:
                break
            feature[at] = node["split_feature"]
            if categorical:
                codes = {int(code) for code in node["threshold"].split("||")}
                category_start[at], category_count[at] = len(category_left), max(codes) + 1
                category_left.extend(code in codes for code in range(max(codes) + 1))
            else:
                threshold[at] = node["threshold"]
                # Without missing values in training LightGBM reads a missing value as zero.
                nan_left[at] = (
                    node["default_left"]
                    if node["missing_type"] == "NaN"
                    else node["threshold"] >= 0
                )
            for side, name in ((left, "left_child"), (right, "right_child")):
                child = node[name]
                if "split_index" in child:
                    side[at] = base + child["split_index"]
                    pending.append(child)
                else:
                    side[at] = -child["leaf_index"] - 1
        if not plain:
            break
    if not plain:
        found = np.asarray(booster.predict(X, pred_leaf=True)).reshape(len(X), -1)
        return np.ascontiguousarray(found.T.astype(np.min_scalar_type(int(found.max()))))
    if hasattr(X, "iloc"):
        X = X.assign(
            **{name: X[name].cat.codes for name in X.columns if hasattr(X[name], "cat")}
        ).to_numpy(dtype=np.float64, na_value=np.nan)
    values = np.ascontiguousarray(X, np.float64)
    out = np.empty((len(roots), len(values)), dtype=np.min_scalar_type(max(leaves) - 1))
    _walk(
        values,
        np.array(roots, dtype=np.int64),
        np.array(feature, dtype=np.int64),
        np.array(threshold, dtype=np.float64),
        np.array(nan_left, dtype=np.bool_),
        np.array(left, dtype=np.int64),
        np.array(right, dtype=np.int64),
        np.array(category_start, dtype=np.int64),
        np.array(category_count, dtype=np.int64),
        np.array(category_left, dtype=np.bool_),
        out,
    )
    return out


class LeafRefinedLGBMClassifier(LGBMClassifier):
    """Binary ``LGBMClassifier`` that refits all leaf values jointly after boosting.

    Boosting sets each tree's leaves once, against the score of the trees before it, and shrinks every
    step by the learning rate. A row whose outcome almost never happens gains at most about one learning
    rate of log-odds a tree, so an ensemble held to a tree budget stops before its rare rows (and any
    others still moving) reach their rate, and it is biased there on its own training rows.

    With ``leaf_refinement_l2`` set, the grown trees keep their splits and the leaf values become the
    minimum of the weighted training log loss plus ``leaf_refinement_l2 / 2`` times the squared change of
    each leaf from its boosted value (a convex problem, so there is one solution). A large penalty keeps the
    boosted model, a small one lets the leaves fit the training rows freely: tune it like any other
    parameter. The model has the same trees, inputs and serving cost either way.

    ``leaf_refinement_l2=None`` (default) is ``LGBMClassifier`` exactly.
    """

    # The trees split on categories themselves, as every LightGBM model's do. AutoPipeline's ``auto`` knows
    # LightGBM by class name and would hand this subclass recoded categories instead: pass it this value.
    pipeline_categorical_handling = "native"

    def __init__(self, *, leaf_refinement_l2: float | None = None, **kwargs: Any):
        super().__init__(**kwargs)
        self.leaf_refinement_l2 = leaf_refinement_l2

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        params = super().get_params(deep=deep)
        params["leaf_refinement_l2"] = self.leaf_refinement_l2
        return params

    def _process_params(self, stage: str) -> dict[str, Any]:
        # LightGBM's own parameters only: this one is not the booster's.
        params = super()._process_params(stage)
        params.pop("leaf_refinement_l2", None)
        return params

    def fit(self, X: Any, y: Any, sample_weight: Any = None, init_score: Any = None, **kwargs: Any):
        super().fit(X, y, sample_weight=sample_weight, init_score=init_score, **kwargs)
        if self.leaf_refinement_l2 is None:
            return self
        if not self.leaf_refinement_l2 > 0:
            raise ValueError("leaf_refinement_l2 must be positive")
        if self.n_classes_ != 2 or self.objective_ != "binary":
            raise ValueError("leaf_refinement_l2 refines a binary log-loss classifier only")
        if self.class_weight is not None or init_score is not None:
            raise ValueError("leaf_refinement_l2 takes neither class_weight nor init_score")
        target = (np.asarray(y).ravel() == self.classes_[1]).astype(np.float64)
        weight = (
            None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64).ravel()
        )
        self._refine_leaves(X, target, weight)
        return self

    def _refine_leaves(self, X: Any, target: np.ndarray, weight: np.ndarray | None) -> None:
        booster = self.booster_
        leaves = _leaf_of_each_row(booster, X)
        trees, rows = leaves.shape
        counts = leaves.max(axis=1).astype(np.int64) + 1
        starts = np.concatenate([[0], np.cumsum(counts)])
        boosted = np.array(
            [
                booster.get_leaf_output(tree, leaf)
                for tree in range(trees)
                for leaf in range(counts[tree])
            ]
        )
        score = _score(leaves, starts, boosted)
        weight = np.ones(rows) if weight is None else weight
        l2 = float(self.leaf_refinement_l2)
        probability = expit(score)
        # Each leaf's own curvature: steps on this scale are comparable between a leaf of a hundred rows and one of
        # a hundred thousand, which is what makes the solve short.
        scale = 1.0 / np.sqrt(
            _leaf_sums(leaves, starts, weight * probability * (1.0 - probability)) + l2
        )
        total = weight.sum()

        def loss(step: np.ndarray) -> tuple[float, np.ndarray]:
            change = step * scale
            z = score + _score(leaves, starts, change)
            value = (weight * (np.logaddexp(0.0, z) - target * z)).sum() + 0.5 * l2 * (
                change @ change
            )
            gradient = _leaf_sums(leaves, starts, weight * (expit(z) - target)) + l2 * change
            return value / total, gradient * scale / total

        solved = minimize(
            loss,
            np.zeros(len(boosted)),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 200, "ftol": 1e-7, "gtol": 1e-9},
        )
        refined = boosted + solved.x * scale
        for tree in range(trees):
            for leaf in range(counts[tree]):
                booster.set_leaf_output(tree, leaf, float(refined[starts[tree] + leaf]))
        self.leaf_refinement_iterations_ = int(solved.nit)
