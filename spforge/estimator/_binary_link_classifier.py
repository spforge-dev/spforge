"""Binary linear classifier supporting logit and probit links."""

from __future__ import annotations

import math
import warnings
from typing import Any, Literal

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr, ndtr, ndtri
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import (
    _check_sample_weight,
    check_is_fitted,
    validate_data,
)

from spforge.saved_state import RestoresInitParameters

_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
_VALID_LINKS = ("logit", "probit")


def _inverse_mills_ratio(z: np.ndarray) -> np.ndarray:
    """Compute ``phi(z) / Phi(z)`` stably across the full float64 range."""
    out = np.empty_like(z, dtype=np.float64)
    tail = z < -30.0
    if np.any(~tail):
        z_hi = z[~tail]
        log_phi = -0.5 * z_hi * z_hi - _HALF_LOG_2PI
        out[~tail] = np.exp(log_phi - log_ndtr(z_hi))
    if np.any(tail):
        z_lo = z[tail]
        inv_z = 1.0 / z_lo
        inv_z2 = inv_z * inv_z
        out[tail] = -z_lo - inv_z + 2.0 * inv_z * inv_z2 - 10.0 * inv_z * inv_z2 * inv_z2
    return out


class BinaryLinkClassifier(RestoresInitParameters, ClassifierMixin, BaseEstimator):
    """Binary L2-regularized GLM classifier with ``logit`` (default) or ``probit`` link.

    When ``link="logit"``, fitting and prediction delegate directly to
    ``sklearn.linear_model.LogisticRegression`` with identical defaults so existing
    logistic models produce bit-identical outputs.

    When ``link="probit"``, coefficients are fitted by L-BFGS-B minimizing the
    strictly convex negative probit log-likelihood with sklearn's ``C`` L2
    regularization convention (intercept unpenalized):

        (1 / sum(w_i)) * sum_i w_i * (-log Phi(y_sign_i * eta_i))
        + (1 / (2 * C * sum(w_i))) * ||coef||_2^2

    where ``eta = X @ coef + intercept`` and ``y_sign in {-1, +1}``.
    """

    def __init__(
        self,
        link: Literal["logit", "probit"] = "logit",
        C: float = 1.0,
        fit_intercept: bool = True,
        class_weight: dict[Any, float] | Literal["balanced"] | None = None,
        tol: float = 1e-4,
        max_iter: int = 100,
        solver: str = "lbfgs",
        random_state: int | None = None,
    ) -> None:
        self.link = link
        self.C = C
        self.fit_intercept = fit_intercept
        self.class_weight = class_weight
        self.tol = tol
        self.max_iter = max_iter
        self.solver = solver
        self.random_state = random_state

    def _validate_hyperparameters(self) -> tuple[str, float, float, int]:
        if self.link not in _VALID_LINKS:
            raise ValueError(f"Unsupported link {self.link!r}; expected one of {_VALID_LINKS}")
        c_val = float(self.C)
        if math.isnan(c_val) or c_val <= 0.0:
            raise ValueError(f"C must be positive (or inf); got {self.C!r}")
        tol_val = float(self.tol)
        if not math.isfinite(tol_val) or tol_val <= 0.0:
            raise ValueError(f"tol must be finite and positive; got {self.tol!r}")
        max_iter_val = int(self.max_iter)
        if max_iter_val < 1:
            raise ValueError(f"max_iter must be >= 1; got {self.max_iter!r}")
        if self.link == "probit" and self.solver != "lbfgs":
            raise ValueError(f"link='probit' only supports solver='lbfgs'; got {self.solver!r}")
        return str(self.link), c_val, tol_val, max_iter_val

    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: Any = None,
    ) -> BinaryLinkClassifier:
        link, c_val, tol_val, max_iter_val = self._validate_hyperparameters()

        if link == "logit":
            lr = LogisticRegression(
                C=self.C,
                fit_intercept=self.fit_intercept,
                class_weight=self.class_weight,
                tol=self.tol,
                max_iter=self.max_iter,
                solver=self.solver,
                random_state=self.random_state,
            )
            lr.fit(X, y, sample_weight=sample_weight)
            if len(lr.classes_) != 2:
                raise ValueError(
                    f"BinaryLinkClassifier requires exactly 2 classes; got {len(lr.classes_)}"
                )
            self.estimator_ = lr
            self._fitted_link_ = "logit"
            self.classes_ = lr.classes_
            self.coef_ = lr.coef_
            self.intercept_ = lr.intercept_
            self.n_features_in_ = lr.n_features_in_
            self.n_iter_ = lr.n_iter_
            if hasattr(lr, "feature_names_in_"):
                self.feature_names_in_ = lr.feature_names_in_
            elif hasattr(self, "feature_names_in_"):
                delattr(self, "feature_names_in_")
            return self

        X_val, y_val = validate_data(
            self,
            X,
            y,
            accept_sparse="csr",
            dtype=np.float64,
            order="C",
            y_numeric=False,
        )
        check_classification_targets(y_val)
        classes, y_idx = np.unique(y_val, return_inverse=True)
        if len(classes) != 2:
            raise ValueError(f"BinaryLinkClassifier requires exactly 2 classes; got {len(classes)}")

        n_samples, n_features = X_val.shape
        sw = _check_sample_weight(sample_weight, X_val, dtype=np.float64, copy=True)
        if np.any(~np.isfinite(sw)) or np.any(sw < 0.0):
            raise ValueError("sample_weight must be finite and non-negative")
        if self.class_weight is not None:
            cw = compute_class_weight(
                self.class_weight,
                classes=classes,
                y=y_val,
                sample_weight=sw,
            )
            sw *= cw[y_idx]
            if np.any(~np.isfinite(sw)) or np.any(sw < 0.0):
                raise ValueError("class_weight must produce finite non-negative sample weights")
        sw_sum = float(np.sum(sw))
        if sw_sum <= 0.0:
            raise ValueError("Total sample weight must be strictly positive")

        w_norm = sw / sw_sum
        y_sign = np.where(y_idx == 1, 1.0, -1.0)
        l2_reg = 0.0 if math.isinf(c_val) else 1.0 / (c_val * sw_sum)
        fit_intercept = bool(self.fit_intercept)

        theta0 = np.zeros(n_features + (1 if fit_intercept else 0), dtype=np.float64)
        if fit_intercept:
            p_pos = float(np.sum(w_norm[y_idx == 1]))
            p_clipped = min(max(p_pos, 1e-6), 1.0 - 1e-6)
            theta0[-1] = float(ndtri(p_clipped))

        def _loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            w = theta[:n_features]
            eta = np.asarray(X_val @ w, dtype=np.float64).ravel()
            if fit_intercept:
                eta = eta + theta[-1]
            z = y_sign * eta
            nll = -float(np.dot(w_norm, log_ndtr(z)))
            reg = 0.5 * l2_reg * float(np.dot(w, w))
            mills = _inverse_mills_ratio(z)
            d_eta = -(w_norm * y_sign * mills)
            grad = np.empty_like(theta)
            grad[:n_features] = np.asarray(X_val.T @ d_eta, dtype=np.float64).ravel() + l2_reg * w
            if fit_intercept:
                grad[-1] = float(np.sum(d_eta))
            return nll + reg, grad

        result = minimize(
            _loss_and_grad,
            theta0,
            method="L-BFGS-B",
            jac=True,
            options={
                "gtol": tol_val,
                "ftol": 0.0,
                "maxiter": max_iter_val,
            },
        )
        if not result.success:
            warnings.warn(
                f"BinaryLinkClassifier(link='probit') L-BFGS-B did not converge: {result.message}",
                ConvergenceWarning,
                stacklevel=2,
            )

        theta_hat = np.asarray(result.x, dtype=np.float64)
        self.estimator_ = None
        self._fitted_link_ = "probit"
        self.classes_ = classes
        self.coef_ = theta_hat[:n_features].reshape(1, n_features)
        self.intercept_ = np.array([theta_hat[-1] if fit_intercept else 0.0], dtype=np.float64)
        self.n_iter_ = np.array([int(getattr(result, "nit", 0))], dtype=np.int32)
        return self

    def decision_function(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "_fitted_link_")
        if self._fitted_link_ == "logit":
            return self.estimator_.decision_function(X)
        X_val = validate_data(
            self,
            X,
            accept_sparse="csr",
            dtype=np.float64,
            order="C",
            reset=False,
        )
        eta = np.asarray(X_val @ self.coef_.ravel(), dtype=np.float64).ravel()
        return eta + float(self.intercept_[0])

    def predict_proba(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "_fitted_link_")
        if self._fitted_link_ == "logit":
            return self.estimator_.predict_proba(X)
        eta = self.decision_function(X)
        return np.column_stack((ndtr(-eta), ndtr(eta)))

    def predict_log_proba(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "_fitted_link_")
        if self._fitted_link_ == "logit":
            return self.estimator_.predict_log_proba(X)
        eta = self.decision_function(X)
        return np.column_stack((log_ndtr(-eta), log_ndtr(eta)))

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "_fitted_link_")
        if self._fitted_link_ == "logit":
            return self.estimator_.predict(X)
        eta = self.decision_function(X)
        return self.classes_[(eta > 0.0).astype(np.intp)]
