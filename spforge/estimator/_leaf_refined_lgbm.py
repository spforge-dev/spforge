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
        weight = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64).ravel()
        self._refine_leaves(X, target, weight)
        return self

    def _refine_leaves(self, X: Any, target: np.ndarray, weight: np.ndarray | None) -> None:
        booster = self.booster_
        leaves = np.asarray(super().predict(X, pred_leaf=True)).reshape(len(target), -1).astype(np.int32)
        leaves = np.ascontiguousarray(leaves.T)
        trees, rows = leaves.shape
        counts = leaves.max(axis=1).astype(np.int64) + 1
        starts = np.concatenate([[0], np.cumsum(counts)])
        boosted = np.array(
            [booster.get_leaf_output(tree, leaf) for tree in range(trees) for leaf in range(counts[tree])]
        )
        score = _score(leaves, starts, boosted)
        weight = np.ones(rows) if weight is None else weight
        l2 = float(self.leaf_refinement_l2)
        probability = expit(score)
        # Each leaf's own curvature: steps on this scale are comparable between a leaf of a hundred rows and one of
        # a hundred thousand, which is what makes the solve short.
        scale = 1.0 / np.sqrt(_leaf_sums(leaves, starts, weight * probability * (1.0 - probability)) + l2)
        total = weight.sum()

        def loss(step: np.ndarray) -> tuple[float, np.ndarray]:
            change = step * scale
            z = score + _score(leaves, starts, change)
            value = (weight * (np.logaddexp(0.0, z) - target * z)).sum() + 0.5 * l2 * (change @ change)
            gradient = _leaf_sums(leaves, starts, weight * (expit(z) - target)) + l2 * change
            return value / total, gradient * scale / total

        solved = minimize(
            loss, np.zeros(len(boosted)), jac=True, method="L-BFGS-B", options={"maxiter": 200, "ftol": 1e-9, "gtol": 1e-9}
        )
        refined = boosted + solved.x * scale
        for tree in range(trees):
            for leaf in range(counts[tree]):
                booster.set_leaf_output(tree, leaf, float(refined[starts[tree] + leaf]))
        self.leaf_refinement_iterations_ = int(solved.nit)
