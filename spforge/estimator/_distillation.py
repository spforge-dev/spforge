"""Chronological distillation of binary LightGBM models."""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.special import expit


class DistillationLGBMClassifier(LGBMClassifier):
    """Distill expanding-history predictions into a short binary booster.

    Each fit starts from scratch. Teachers see only strictly earlier days of
    this fit's training sample. The first block supplies outcomes alone, later
    blocks mix outcomes and teacher probabilities in the tuned proportion.
    The student learns the same logit offset correction as its teachers.
    Only the student is retained, so prediction requires no dates or teachers.
    LightGBM's path_smooth counts the paired rows individually. The search
    tunes it on the resulting student loss.
    """

    # The date is fit metadata, never prediction context.
    context_features = ()
    pipeline_categorical_handling = "native"
    _training_params = ("teacher_weight", "date_column", "blocks", "student_rounds")

    def __init__(
        self,
        *,
        date_column: str,
        blocks: int,
        student_rounds: int,
        teacher_weight: float = 0.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.date_column = date_column
        self.blocks = blocks
        self.student_rounds = student_rounds
        self.teacher_weight = teacher_weight

    def _process_params(self, stage):
        params = super()._process_params(stage)
        for key in self._training_params:
            params.pop(key, None)
        return params

    def fit(self, X, y, *, fit_metadata, init_score=None, sample_weight=None):
        params = self.get_params()
        if self.objective != "binary" or self.boosting_type != "gbdt":
            raise ValueError("Distillation requires binary gradient boosting")
        if self.class_weight is not None or any(
            key in params
            for key in (
                "is_unbalance",
                "scale_pos_weight",
                "sigmoid",
                "bagging_freq",
                "num_iterations",
                "pos_bagging_fraction",
                "neg_bagging_fraction",
            )
        ):
            raise ValueError("Distillation requires standard binary logits and paired row weights")
        if not 0 < self.student_rounds < self.n_estimators or not 0 <= self.teacher_weight <= 1:
            raise ValueError("Expected a smaller student and teacher_weight in [0, 1]")
        if self.date_column in X.columns:
            raise ValueError("The distillation date must be fit metadata only")
        days = pd.to_datetime(fit_metadata[self.date_column], utc=True).dt.normalize()
        if (
            days.isna().any()
            or len(days) != len(X)
            or self.blocks < 2
            or days.nunique() < self.blocks
        ):
            raise ValueError("Distillation needs dated rows in every chronological block")
        y = np.asarray(y, dtype=float)
        # A supplied zero vector disables LightGBM's fitted intercept. Without an
        # external logit, keep its own fitted base rate in each booster.
        offset = None if init_score is None else np.asarray(init_score, dtype=float)
        weights = (
            np.ones(len(X)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        )
        if any(
            a.shape != (len(X),) or not np.isfinite(a).all()
            for a in (y, offset, weights)
            if a is not None
        ):
            raise ValueError("Expected aligned, finite labels, offsets and weights")
        if not np.isin(y, [0, 1]).all() or (weights < 0).any():
            raise ValueError("Expected binary labels and nonnegative sample weights")

        if self.teacher_weight:
            targets = self._soft_targets(X, y, offset, weights, days, params)
            # Opposite labels weighted by p and 1-p give the Bernoulli cross-entropy.
            # Keep each pair together and count both records toward minimum leaf size.
            pair = np.repeat(np.arange(len(X)), 2)
            X = X.iloc[pair]
            y = np.tile([0, 1], len(targets))
            if offset is not None:
                offset = offset[pair]
            weights = (np.column_stack((1 - targets, targets)) * weights[:, None]).ravel()
        student = dict(
            n_estimators=self.student_rounds,
            # Preserve the tuned cumulative shrinkage on the shorter path.
            learning_rate=self.learning_rate * self.n_estimators / self.student_rounds,
            subsample_freq=0,
            min_child_samples=(2 if self.teacher_weight else 1) * self.min_child_samples,
        )
        try:
            self.set_params(**student)
            super().fit(X, y, init_score=offset, sample_weight=weights)
        finally:
            # Clones and subsequent fits must start with the teacher settings.
            self.set_params(**{key: params[key] for key in student})
        return self

    def _soft_targets(self, X, y, offset, weights, days, params):
        day = pd.factorize(days, sort=True)[0]
        block = day * self.blocks // days.nunique()
        teacher_params = {k: v for k, v in params.items() if k not in self._training_params}
        targets = y.copy()
        for k in range(1, self.blocks):
            past = np.flatnonzero(block < k)
            held = np.flatnonzero(block == k)
            if np.unique(y[past][weights[past] > 0]).size != 2:
                raise ValueError("Both classes required in each teacher fit")
            teacher = LGBMClassifier(**teacher_params).fit(
                X.iloc[past],
                y[past],
                init_score=None if offset is None else offset[past],
                sample_weight=weights[past],
            )
            raw = teacher.predict_proba(X.iloc[held], raw_score=True)
            p = expit(raw if offset is None else offset[held] + raw)
            targets[held] = self.teacher_weight * p + (1 - self.teacher_weight) * y[held]
        if not np.isfinite(targets).all():
            raise ValueError("Non-finite soft labels")

        return targets
