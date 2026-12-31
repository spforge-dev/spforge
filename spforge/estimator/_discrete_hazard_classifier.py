"""Ordered classes from one binary discrete hazard ``P(Y = c | Y >= c)``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMModel
from sklearn.base import BaseEstimator, ClassifierMixin, clone

from spforge.saved_state import RestoresInitParameters

# The class enters the binary estimator as one more input. It is not a runtime
# feature: a lookup export enumerates it into one output per class.
HAZARD_CLASS_FEATURE = "__hazard_class"
# With a declared ceiling, the classes left before the row's last class
# (min(ceiling, n - 1) - class) is a second expanded input: a hazard that rises
# as the ceiling nears is diagonal in (class, ceiling feature), which trees fit
# poorly on the two raw inputs.
HAZARD_CLASSES_LEFT_FEATURE = "__hazard_classes_left"


def upper_class_range(
    values: np.ndarray,
    *,
    offset: int,
    class_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Each row's class range when its highest class is ``ceil(value) + offset``."""
    upper = np.ceil(np.asarray(values, dtype=np.float64)).astype(np.int64) + int(offset)
    end = np.clip(upper + 1, 1, class_count)
    return np.zeros(len(end), dtype=np.int64), end


def hazard_range_log_probabilities(
    hazard_logits: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
) -> np.ndarray:
    """Log class probabilities on each row's ``[start, end)`` from hazard logits.

    ``hazard_logits[:, c]`` is the logit of ``P(Y = c | Y >= c)`` for every class
    but the last. A row stops at ``end - 1`` with the remaining mass, so its
    distribution is exact on its range; every class in range keeps positive mass.
    """
    rows, count = hazard_logits.shape[0], hazard_logits.shape[1] + 1
    log_hazard = -np.logaddexp(0.0, -hazard_logits)
    log_continue = -np.logaddexp(0.0, hazard_logits)
    classes = np.arange(count)[None, :]
    inside = (classes >= start[:, None]) & (classes < end[:, None])
    # Mass reaching class c: the continue terms of classes start..c-1.
    continuing = np.where(inside[:, :-1], log_continue, 0.0)
    reached = np.concatenate([np.zeros((rows, 1)), np.cumsum(continuing, axis=1)], axis=1)
    stops = np.concatenate([log_hazard, np.zeros((rows, 1))], axis=1)
    stops = np.where(classes == (end - 1)[:, None], 0.0, stops)
    return np.where(inside, reached + stops, -np.inf)


class DiscreteHazardClassifier(RestoresInitParameters, ClassifierMixin, BaseEstimator):
    """Ordered-class distribution from one binary estimator over (features, class c).

    Every training row is expanded over the classes of its range ``[start, end)``
    up to its own outcome (the last class needs no hazard): the binary label is
    ``Y == c``. ``P(c) = h(c) * prod_{j < c} (1 - h(j))`` is positive on the whole
    range and sums to one by construction. One estimator shares strength across
    neighbouring classes instead of fitting one score per class, and a per-row
    ceiling (``upper_class_feature``) truncates the range exactly: the last
    class takes the remaining mass.

    ``estimator`` is any sklearn binary classifier (default: LightGBM).
    ``monotone_constraints`` give the direction each input moves the
    distribution: +1 lowers every hazard, so every tail probability rises with
    it. They require an estimator with a ``monotone_constraints`` parameter.
    """

    def __init__(
        self,
        estimator: Any = None,
        class_values: Sequence[int] = (),
        *,
        upper_class_feature: str | None = None,
        upper_class_offset: int = 0,
        monotone_constraints: Sequence[int] | None = None,
        # Off by default: boosting starts from each class's own empirical hazard
        # logit, fitted from the expanded training rows (sample weighted), instead
        # of one global base, so the trees model departures from a per-class base
        # rather than spending splits on the class itself. The bases are refit on
        # every fit, stored as ``class_base_logits_`` and added to the estimator's
        # raw score in prediction. Requires a LightGBM estimator (``init_score``).
        class_base_hazard: bool = False,
        # Off by default (requires class_base_hazard): each value of this declared
        # input (a categorical state) gets its own per-class base hazard logits,
        # fitted from the training rows of that value, so the trees model
        # departures from the state's own class shape instead of learning every
        # state-by-class interaction. A value unseen in training, or a class no
        # row of the value reaches, keeps the pooled class base. Stored as
        # ``class_base_group_values_`` and ``class_base_group_shifts_`` (each
        # value's bases minus the pooled ones), refit on every fit.
        class_base_feature: str | None = None,
        # Off by default (requires class_base_hazard): after fitting the hazard
        # booster, adjusts ``class_base_logits_`` sequentially per class so
        # predicted unconditional stopping mass ``sum_i w_i * S_hat_i(c) *
        # h_hat_i(c)`` matches the observed stopping mass ``sum_i w_i *
        # I(y_i == c)`` on the training rows. Removes the downward survival bias
        # produced by ``Cov(S_hat(c) - I(Y >= c), h_hat(c)) > 0`` in binary-
        # expanded hazard fits, folded directly into ``class_base_logits_`` with
        # no extra trees or runtime cost, refit on every fit.
        calibrate_class_mass: bool = False,
    ) -> None:
        self.estimator = estimator
        self.class_values = class_values
        self.upper_class_feature = upper_class_feature
        self.upper_class_offset = upper_class_offset
        self.monotone_constraints = monotone_constraints
        self.class_base_hazard = class_base_hazard
        self.class_base_feature = class_base_feature
        self.calibrate_class_mass = calibrate_class_mass

    @property
    def booster_(self):
        """The fitted LightGBM booster, for lookup exports of the hazard."""
        return self.estimator_.booster_

    @property
    def hazard_class_feature(self) -> str:
        return HAZARD_CLASS_FEATURE

    @property
    def hazard_classes_left(self) -> tuple[str, str, int] | None:
        """(expanded input, ceiling feature, offset) when a ceiling is declared."""
        if self.upper_class_feature is None:
            return None
        return HAZARD_CLASSES_LEFT_FEATURE, self.upper_class_feature, int(self.upper_class_offset)

    def _expansion_count(self) -> int:
        return 2 if self.upper_class_feature is not None else 1

    def _ceilings(self, frame: pd.DataFrame) -> np.ndarray | None:
        if self.upper_class_feature is None:
            return None
        values = frame[self.upper_class_feature].to_numpy(dtype=np.float64)
        return np.ceil(values).astype(np.int64) + int(self.upper_class_offset)

    def _class_count(self) -> int:
        values = np.asarray(self.class_values, dtype=np.int64)
        if (
            values.ndim != 1
            or values.size < 2
            or not np.array_equal(values, np.arange(values.size))
        ):
            raise ValueError("DiscreteHazardClassifier class_values must be 0..n-1 with n >= 2")
        return int(values.size)

    def _frame(self, X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            frame = X
        elif hasattr(X, "to_pandas"):
            frame = X.to_pandas()
        else:
            raise TypeError("DiscreteHazardClassifier requires a named pandas/polars frame")
        if {HAZARD_CLASS_FEATURE, HAZARD_CLASSES_LEFT_FEATURE} & set(frame.columns):
            raise ValueError("Hazard expansion inputs are reserved names")
        return frame

    def _ranges(self, frame: pd.DataFrame, class_range) -> tuple[np.ndarray, np.ndarray]:
        count = self._class_count()
        rows = len(frame)
        if class_range is None and self.upper_class_feature is not None:
            return upper_class_range(
                frame[self.upper_class_feature].to_numpy(dtype=np.float64),
                offset=self.upper_class_offset,
                class_count=count,
            )
        if class_range is None:
            return np.zeros(rows, dtype=np.int64), np.full(rows, count, dtype=np.int64)
        if self.upper_class_feature is not None:
            raise ValueError(
                "A declared upper class feature and an explicit class_range cannot both apply"
            )
        start, end = (np.asarray(bound, dtype=np.int64) for bound in class_range)
        if start.shape != (rows,) or end.shape != (rows,):
            raise ValueError("class_range must hold one start and one end per row")
        if np.any((start < 0) | (end > count) | (start >= end)):
            raise ValueError("class_range must satisfy 0 <= start < end <= class count")
        return start, end

    def _expanded(self, frame: pd.DataFrame, start: np.ndarray, stop: np.ndarray):
        # Classes start..stop-1 of every row.
        widths = np.maximum(stop - start, 0)
        rows = np.repeat(np.arange(len(frame)), widths)
        offsets = np.arange(widths.sum()) - np.repeat(np.cumsum(widths) - widths, widths)
        classes = np.repeat(start, widths) + offsets
        expanded = frame.iloc[rows].reset_index(drop=True)
        expanded[HAZARD_CLASS_FEATURE] = classes.astype(np.float32)
        ceilings = self._ceilings(frame)
        if ceilings is not None:
            last = np.clip(ceilings, 0, self._class_count() - 1)
            expanded[HAZARD_CLASSES_LEFT_FEATURE] = (last[rows] - classes).astype(np.float32)
        return expanded, rows, classes

    def _binary_estimator(self, n_features: int):
        estimator = (
            clone(self.estimator) if self.estimator is not None else LGBMClassifier(verbosity=-1)
        )
        if isinstance(estimator, LGBMModel):
            estimator.set_params(objective="binary")
        if self.monotone_constraints is None:
            return estimator
        directions = list(self.monotone_constraints)
        if len(directions) != n_features or any(value not in (-1, 0, 1) for value in directions):
            raise ValueError("monotone_constraints must give -1, 0 or 1 for every input feature")
        # Raising the distribution lowers every hazard; the expansion inputs are free.
        constraints = [-value for value in directions] + [0] * self._expansion_count()
        if isinstance(estimator, LGBMModel):
            estimator.set_params(
                monotone_constraints=constraints, monotone_constraints_method="advanced"
            )
        elif "monotone_constraints" in estimator.get_params():
            estimator.set_params(monotone_constraints=constraints)
        else:
            raise ValueError(
                "monotone_constraints require an estimator with a monotone_constraints parameter"
            )
        return estimator

    def _class_base_logits(
        self, classes: np.ndarray, label: np.ndarray, weight: np.ndarray | None
    ) -> np.ndarray:
        """Each hazard class's weighted empirical hazard logit; 0 for a class no row reaches."""
        count = self._class_count() - 1
        weight = np.ones(len(label), dtype=np.float64) if weight is None else weight
        total = np.bincount(classes, weights=weight, minlength=count)[:count]
        stops = np.bincount(classes, weights=weight * label, minlength=count)[:count]
        rows = np.bincount(classes, minlength=count)[:count]
        logits = np.zeros(count, dtype=np.float64)
        seen = total > 0
        # Structural bound: a class whose rows all stop (or all continue) keeps a
        # finite logit, half a row's weight from the boundary.
        half_row = 0.5 * total[seen] / rows[seen]
        rate = np.clip(stops[seen], half_row, total[seen] - half_row) / total[seen]
        logits[seen] = np.log(rate) - np.log1p(-rate)
        return logits

    def _class_base_group_shift(self, frame: pd.DataFrame) -> np.ndarray:
        """Each row's per-class shift from the pooled class base to its state's base."""
        values = frame[getattr(self, "class_base_feature", None)].astype("float64").to_numpy()
        shifts = np.zeros((len(frame), self._class_count() - 1), dtype=np.float64)
        for value, shift in zip(
            self.class_base_group_values_, self.class_base_group_shifts_, strict=True
        ):
            shifts[values == value] = shift
        return shifts

    def _fit_class_base_groups(self, frame, classes, label, rows, weight) -> None:
        values = frame[getattr(self, "class_base_feature", None)].astype("float64").to_numpy()
        count = self._class_count() - 1
        groups = np.unique(values[np.isfinite(values)])
        shifts = np.zeros((len(groups), count), dtype=np.float64)
        for index, value in enumerate(groups):
            member = values[rows] == value
            reached = np.bincount(classes[member], minlength=count)[:count] > 0
            logits = self._class_base_logits(
                classes[member], label[member], None if weight is None else weight[member]
            )
            shifts[index] = np.where(reached, logits - self.class_base_logits_, 0.0)
        self.class_base_group_values_ = groups
        self.class_base_group_shifts_ = shifts

    def _calibrate_class_mass(
        self,
        frame: pd.DataFrame,
        target: np.ndarray,
        start: np.ndarray,
        end: np.ndarray,
        sample_weight: np.ndarray | None,
    ) -> None:
        """Shift ``class_base_logits_`` so predicted unconditional class masses match training."""
        n_rows = len(frame)
        n_haz = self._class_count() - 1
        row_weight = (
            np.ones(n_rows, dtype=np.float64)
            if sample_weight is None
            else np.asarray(sample_weight, dtype=np.float64)
        )
        logits = np.zeros((n_rows, n_haz), dtype=np.float64)
        chunk_size = 100_000
        has_group = bool(getattr(self, "class_base_feature", None))
        for offset in range(0, n_rows, chunk_size):
            stop_idx = min(offset + chunk_size, n_rows)
            chunk = frame.iloc[offset:stop_idx]
            st_c = start[offset:stop_idx]
            en_c = end[offset:stop_idx]
            expanded, rows, classes = self._expanded(chunk, st_c, en_c - 1)
            if not len(expanded):
                continue
            chunk_logits = self._hazard_logits(expanded) + self.class_base_logits_[classes]
            if has_group:
                chunk_logits = chunk_logits + self._class_base_group_shift(chunk)[rows, classes]
            logits[offset + rows, classes] = chunk_logits

        def _sigmoid(values: np.ndarray) -> np.ndarray:
            clipped = np.clip(values, -500.0, 500.0)
            positive = clipped >= 0.0
            out = np.empty_like(clipped, dtype=np.float64)
            out[positive] = 1.0 / (1.0 + np.exp(-clipped[positive]))
            exp_x = np.exp(clipped[~positive])
            out[~positive] = exp_x / (1.0 + exp_x)
            return out

        survival = np.ones(n_rows, dtype=np.float64)
        deltas = np.zeros(n_haz, dtype=np.float64)
        for c in range(n_haz):
            active = (c >= start) & (c < end - 1)
            if not np.any(active):
                survival[c >= end - 1] = 0.0
                continue
            s_c = survival[active]
            w_c = row_weight[active]
            ws_c = w_c * s_c
            max_mass = float(np.sum(ws_c))
            if max_mass <= 1e-12:
                survival[c >= end - 1] = 0.0
                continue
            observed = float(np.sum(w_c[target[active] == c]))
            if observed <= 0.0 or observed >= max_mass:
                half_row = min(0.5 * float(np.mean(w_c)), 0.25 * max_mass)
                target_stops = float(np.clip(observed, half_row, max_mass - half_row))
            else:
                target_stops = observed
            r_c = logits[active, c]
            delta = 0.0
            for _ in range(15):
                p = _sigmoid(r_c + delta)
                residual = float(np.sum(ws_c * p)) - target_stops
                grad = float(np.sum(ws_c * p * (1.0 - p)))
                if grad < 1e-12:
                    break
                step = float(np.clip(residual / grad, -5.0, 5.0))
                delta -= step
                if abs(step) < 1e-10:
                    break
            deltas[c] = delta
            survival[active] = s_c * (1.0 - _sigmoid(r_c + delta))
            survival[c >= end - 1] = 0.0
        self.class_base_logits_ = self.class_base_logits_ + deltas

    def _fit_from_class_base(self, frame, expanded, label, classes, rows, sample_weight):
        if not isinstance(self.estimator_, LGBMModel):
            raise ValueError("class_base_hazard requires a LightGBM estimator (init_score)")
        weight = (
            None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)[rows]
        )
        self.class_base_logits_ = self._class_base_logits(classes, label, weight)
        fit_params = {"init_score": self.class_base_logits_[classes]}
        if getattr(self, "class_base_feature", None):
            self._fit_class_base_groups(frame, classes, label, rows, weight)
            fit_params["init_score"] = (
                fit_params["init_score"] + self._class_base_group_shift(frame)[rows, classes]
            )
        if weight is not None:
            fit_params["sample_weight"] = weight
        self.estimator_.fit(expanded, label, **fit_params)
        self.classes_ = np.arange(self._class_count(), dtype=np.int64)
        self.n_features_in_ = frame.shape[1]
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        return self

    def fit(self, X, y, sample_weight=None, class_range=None):
        if getattr(self, "class_base_feature", None) and not getattr(
            self, "class_base_hazard", False
        ):
            raise ValueError("class_base_feature requires class_base_hazard")
        if getattr(self, "calibrate_class_mass", False) and not getattr(
            self, "class_base_hazard", False
        ):
            raise ValueError("calibrate_class_mass requires class_base_hazard")
        frame = self._frame(X)
        target = np.asarray(y, dtype=np.int64)
        if target.shape != (len(frame),):
            raise ValueError("DiscreteHazardClassifier target must contain one class per row")
        start, end = self._ranges(frame, class_range)
        if np.any((target < start) | (target >= end)):
            raise ValueError("DiscreteHazardClassifier target lies outside its row's class range")
        # Hazards of the classes before the outcome and of the outcome itself,
        # except a range's last class, which ends every row that reaches it.
        expanded, rows, classes = self._expanded(frame, start, np.minimum(target + 1, end - 1))
        label = (classes == target[rows]).astype(np.int8)
        if np.unique(label).size != 2:
            raise ValueError("DiscreteHazardClassifier needs both stopping and continuing classes")
        self.estimator_ = self._binary_estimator(frame.shape[1])
        if getattr(self, "class_base_hazard", False):
            if getattr(self, "calibrate_class_mass", False):
                fitted = self._fit_from_class_base(
                    frame, expanded, label, classes, rows, sample_weight
                )
                fitted._calibrate_class_mass(frame, target, start, end, sample_weight)
                return fitted
            return self._fit_from_class_base(frame, expanded, label, classes, rows, sample_weight)
        if sample_weight is None:
            self.estimator_.fit(expanded, label)
        else:
            self.estimator_.fit(
                expanded, label, sample_weight=np.asarray(sample_weight, dtype=np.float64)[rows]
            )
        self.classes_ = np.arange(self._class_count(), dtype=np.int64)
        self.n_features_in_ = frame.shape[1]
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        return self

    def _hazard_logits(self, expanded: pd.DataFrame) -> np.ndarray:
        if isinstance(self.estimator_, LGBMModel):
            return np.asarray(self.estimator_.predict(expanded, raw_score=True), dtype=np.float64)
        if hasattr(self.estimator_, "decision_function"):
            return np.asarray(self.estimator_.decision_function(expanded), dtype=np.float64)
        positive = list(self.estimator_.classes_).index(1)
        probability = np.clip(
            self.estimator_.predict_proba(expanded)[:, positive], 1e-15, 1 - 1e-15
        )
        return np.log(probability) - np.log1p(-probability)

    def predict_range_log_proba(self, X, class_range=None) -> np.ndarray:
        """Natural-log class probabilities on each row's range, ``-inf`` elsewhere."""
        frame = self._frame(X)
        start, end = self._ranges(frame, class_range)
        count = self._class_count()
        logits = np.zeros((len(frame), count - 1), dtype=np.float64)
        expanded, rows, classes = self._expanded(frame, start, end - 1)
        if len(expanded):
            logits[rows, classes] = self._hazard_logits(expanded)
            if getattr(self, "class_base_hazard", False):
                # The booster's raw score starts from its class's base logit.
                logits[rows, classes] += self.class_base_logits_[classes]
            if getattr(self, "class_base_feature", None):
                # Each row's state shifts its class bases (fitted with class_base_hazard).
                logits[rows, classes] += self._class_base_group_shift(frame)[rows, classes]
        return hazard_range_log_probabilities(logits, start, end)

    def predict_log_proba(self, X) -> np.ndarray:
        return self.predict_range_log_proba(X)

    def predict_proba(self, X) -> np.ndarray:
        return np.exp(self.predict_log_proba(X))

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
