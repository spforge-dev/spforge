"""Tests for BinaryLinkClassifier (default-off binary probit link)."""

from __future__ import annotations

import math
import pickle

import numpy as np
import pandas as pd
import polars as pl
import pytest
from scipy import sparse
from scipy.special import log_ndtr, ndtr, ndtri
from scipy.stats import norm
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_class_weight

from spforge import AutoPipeline
from spforge.estimator import BinaryLinkClassifier
from spforge.hyperparameter_tuning import get_default_estimator_search_space


def _reference_probit_newton(
    X: np.ndarray,
    y_bin: np.ndarray,
    *,
    C: float = 1.0,
    fit_intercept: bool = True,
    sample_weight: np.ndarray | None = None,
    max_iter: int = 100,
    tol: float = 1e-13,
) -> tuple[np.ndarray, float, float]:
    """Independent Newton-Raphson reference solver for L2-regularized binary probit."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_sign = np.where(np.asarray(y_bin) == 1, 1.0, -1.0)
    n, p = X_arr.shape
    sw = np.ones(n, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    sw_sum = float(np.sum(sw))
    w_norm = sw / sw_sum
    l2_reg = 0.0 if math.isinf(C) else 1.0 / (C * sw_sum)

    X_aug = np.column_stack([X_arr, np.ones(n, dtype=np.float64)]) if fit_intercept else X_arr
    dim = X_aug.shape[1]
    reg_diag = np.full(dim, l2_reg, dtype=np.float64)
    if fit_intercept:
        reg_diag[-1] = 0.0

    theta = np.zeros(dim, dtype=np.float64)
    for _ in range(max_iter):
        eta = X_aug @ theta
        z = y_sign * eta
        mills = norm.pdf(z) / ndtr(z)
        grad = -(X_aug.T @ (w_norm * y_sign * mills)) + reg_diag * theta
        if float(np.max(np.abs(grad))) < tol:
            break
        # d^2/dz^2 (-log Phi(z)) = mills(z) * (mills(z) + z) > 0 everywhere
        h_diag = w_norm * mills * (mills + z)
        hess = (X_aug.T * h_diag) @ X_aug + np.diag(reg_diag)
        step = np.linalg.solve(hess, grad)
        theta -= step

    eta = X_aug @ theta
    z = y_sign * eta
    mills = norm.pdf(z) / ndtr(z)
    grad = -(X_aug.T @ (w_norm * y_sign * mills)) + reg_diag * theta
    coef = theta[:p]
    intercept = float(theta[-1]) if fit_intercept else 0.0
    return coef, intercept, float(np.max(np.abs(grad)))


def test_default_logit_matches_sklearn_logistic_regression_bit_exact():
    rng = np.random.default_rng(42)
    X_np = rng.normal(size=(120, 3))
    logits = 0.9 * X_np[:, 0] - 0.5 * X_np[:, 1] + 0.2 * X_np[:, 2] - 0.15
    y_bin = (rng.uniform(size=120) < (1.0 / (1.0 + np.exp(-logits)))).astype(int)
    sw = rng.uniform(0.5, 2.5, size=120)
    X_df = pd.DataFrame(X_np, columns=["rating_diff", "court", "extra"])
    X_csr = sparse.csr_matrix(X_np)

    cases = [
        (X_np, y_bin, {}, None),
        (X_df, y_bin, {"C": 0.25}, None),
        (X_np, y_bin, {"C": 5.0, "fit_intercept": False}, sw),
        (X_np, y_bin, {"C": 1.5, "class_weight": "balanced"}, sw),
        (X_np, np.where(y_bin == 1, 2, -1), {"C": 0.7, "class_weight": {-1: 1.0, 2: 2.5}}, None),
        (X_csr, y_bin, {"C": 0.8}, sw),
    ]
    for X_in, y_in, kwargs, weights in cases:
        ref = LogisticRegression(**kwargs).fit(X_in, y_in, sample_weight=weights)
        cand = BinaryLinkClassifier(**kwargs).fit(X_in, y_in, sample_weight=weights)
        assert cand.link == "logit"
        assert np.array_equal(cand.classes_, ref.classes_)
        assert np.array_equal(cand.coef_, ref.coef_)
        assert np.array_equal(cand.intercept_, ref.intercept_)
        assert np.array_equal(cand.decision_function(X_in), ref.decision_function(X_in))
        assert np.array_equal(cand.predict_proba(X_in), ref.predict_proba(X_in))
        assert np.array_equal(cand.predict_log_proba(X_in), ref.predict_log_proba(X_in))
        assert np.array_equal(cand.predict(X_in), ref.predict(X_in))
        if isinstance(X_in, pd.DataFrame):
            assert np.array_equal(cand.feature_names_in_, ref.feature_names_in_)


def test_probit_exact_closed_form_two_group_table():
    # x=0 has 1/4 wins, x=1 has 3/4 wins -> exact unpenalized probit MLE:
    # intercept = ndtri(0.25), coef = ndtri(0.75) - ndtri(0.25).
    X = np.array([[0.0]] * 4 + [[1.0]] * 4)
    y = np.array([0, 0, 0, 1, 0, 1, 1, 1])

    clf = BinaryLinkClassifier(link="probit", C=np.inf, tol=1e-12, max_iter=500).fit(X, y)
    expected_intercept = float(ndtri(0.25))
    expected_coef = float(ndtri(0.75) - ndtri(0.25))
    assert clf.intercept_[0] == pytest.approx(expected_intercept, abs=1e-10)
    assert clf.coef_[0, 0] == pytest.approx(expected_coef, abs=1e-10)
    proba = clf.predict_proba(np.array([[0.0], [1.0]]))
    assert proba[0, 1] == pytest.approx(0.25, abs=1e-10)
    assert proba[1, 1] == pytest.approx(0.75, abs=1e-10)


@pytest.mark.parametrize(
    ("C", "fit_intercept", "use_weights", "class_weight"),
    [
        (np.inf, True, False, None),
        (1.0, True, False, None),
        (0.5, True, True, None),
        (2.0, False, True, None),
        (1.5, True, True, "balanced"),
    ],
)
def test_probit_matches_independent_newton_reference_on_known_set(
    C: float,
    fit_intercept: bool,
    use_weights: bool,
    class_weight: str | None,
):
    # Small known 16-row dataset resembling (rating_difference, signed_court).
    X = np.array(
        [
            [-2.4, -1.0],
            [-1.8, 1.0],
            [-1.5, -1.0],
            [-1.1, 1.0],
            [-0.8, -1.0],
            [-0.5, 1.0],
            [-0.2, -1.0],
            [0.0, 1.0],
            [0.2, -1.0],
            [0.5, 1.0],
            [0.8, -1.0],
            [1.1, 1.0],
            [1.4, -1.0],
            [1.8, 1.0],
            [2.1, -1.0],
            [2.5, 1.0],
        ],
        dtype=np.float64,
    )
    y = np.array([0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1], dtype=int)
    sw = np.linspace(0.5, 2.0, len(y)) if use_weights else None

    eff_sw = np.ones(len(y), dtype=np.float64) if sw is None else sw.copy()
    if class_weight is not None:
        cw = compute_class_weight(class_weight, classes=np.array([0, 1]), y=y, sample_weight=eff_sw)
        eff_sw *= cw[y]

    ref_coef, ref_intercept, ref_grad = _reference_probit_newton(
        X,
        y,
        C=C,
        fit_intercept=fit_intercept,
        sample_weight=eff_sw,
    )
    assert ref_grad < 1e-12

    clf = BinaryLinkClassifier(
        link="probit",
        C=C,
        fit_intercept=fit_intercept,
        class_weight=class_weight,
        tol=1e-12,
        max_iter=500,
    ).fit(X, y, sample_weight=sw)

    assert clf.coef_.shape == (1, 2)
    assert clf.intercept_.shape == (1,)
    assert np.max(np.abs(clf.coef_.ravel() - ref_coef)) < 1e-8
    assert abs(float(clf.intercept_[0]) - ref_intercept) < 1e-8

    ref_proba_1 = ndtr(X @ ref_coef + ref_intercept)
    got_proba = clf.predict_proba(X)
    assert np.max(np.abs(got_proba[:, 1] - ref_proba_1)) < 1e-8
    assert np.allclose(got_proba.sum(axis=1), 1.0, atol=1e-15)

    # Sparse CSR and string-label parity on the same rows
    clf_csr = BinaryLinkClassifier(
        link="probit",
        C=C,
        fit_intercept=fit_intercept,
        class_weight=class_weight,
        tol=1e-12,
        max_iter=500,
    ).fit(sparse.csr_matrix(X), np.where(y == 1, "win", "loss"), sample_weight=sw)
    assert list(clf_csr.classes_) == ["loss", "win"]
    assert np.allclose(clf_csr.coef_, clf.coef_, atol=1e-12)
    assert np.allclose(clf_csr.intercept_, clf.intercept_, atol=1e-12)


def test_inverse_mills_ratio_accuracy_and_tails():
    from spforge.estimator._binary_link_classifier import _inverse_mills_ratio  # noqa: PLC0415

    z_mid = np.linspace(-8.0, 8.0, 161)
    ref_mid = norm.pdf(z_mid) / ndtr(z_mid)
    got_mid = _inverse_mills_ratio(z_mid)
    assert np.max(np.abs(got_mid - ref_mid) / ref_mid) < 1e-13

    z_tail = np.array([-1e6, -1e3, -100.0, -30.0])
    got_tail = _inverse_mills_ratio(z_tail)
    asymp = -z_tail - 1.0 / z_tail + 2.0 / (z_tail**3)
    assert np.all(np.isfinite(got_tail))
    assert np.max(np.abs(got_tail - asymp) / got_tail) < 1e-7


def test_probit_extreme_tails_are_finite_and_exact():
    X_train = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y_train = np.array([0, 0, 1, 1])
    clf = BinaryLinkClassifier(link="probit", C=1.0, fit_intercept=False, tol=1e-12, max_iter=500).fit(
        X_train, y_train
    )

    X_extreme = np.array([[-100.0], [-50.0], [0.0], [50.0], [100.0]])
    eta = clf.decision_function(X_extreme)
    proba = clf.predict_proba(X_extreme)
    log_proba = clf.predict_log_proba(X_extreme)

    assert np.all(np.isfinite(proba))
    assert np.all(np.isfinite(log_proba))
    assert np.all(proba >= 0.0) and np.all(proba <= 1.0)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=0.0)
    assert np.allclose(log_proba[:, 0], log_ndtr(-eta), atol=1e-12)
    assert np.allclose(log_proba[:, 1], log_ndtr(eta), atol=1e-12)
    assert list(clf.predict(X_extreme)) == [0, 0, 0, 1, 1]


def test_probit_in_autopipeline_groupby_tuning_and_saved_state():
    rng = np.random.default_rng(7)
    rows = []
    for game_id in range(60):
        diff = float(rng.normal(0.0, 1.5))
        home_win = int(rng.uniform() < float(ndtr(1.2 * diff + 0.3)))
        for team_idx, (team_diff, court, won) in enumerate([(diff, 1.0, home_win), (-diff, -1.0, 1 - home_win)]):
            for player in range(3):
                rows.append(
                    {
                        "game_id": game_id,
                        "team_id": game_id * 2 + team_idx,
                        "player_id": player,
                        "rating_diff": team_diff,
                        "court": court,
                        "won": won,
                    }
                )
    df = pl.DataFrame(rows)

    base = BinaryLinkClassifier(link="logit")
    space = get_default_estimator_search_space(base)
    assert set(space) == {"C"}

    pipe = AutoPipeline(
        estimator=BinaryLinkClassifier(link="logit"),
        estimator_features=["rating_diff", "court"],
        granularity=["game_id", "team_id"],
        scale_features=True,
    )
    pipe_lr = AutoPipeline(
        estimator=LogisticRegression(),
        estimator_features=["rating_diff", "court"],
        granularity=["game_id", "team_id"],
        scale_features=True,
    )
    pipe_probit = clone(pipe).set_params(estimator__link="probit", estimator__C=2.0)
    pipe_logit = clone(pipe).set_params(estimator__link="logit", estimator__C=2.0)
    pipe_lr_c2 = clone(pipe_lr).set_params(estimator__C=2.0)
    pipe_probit.fit(df, df["won"])
    pipe_logit.fit(df, df["won"])
    pipe_lr_c2.fit(df, df["won"])

    p_probit = pipe_probit.predict_proba(df)
    p_logit = pipe_logit.predict_proba(df)
    p_lr = pipe_lr_c2.predict_proba(df)
    assert p_probit.shape == (len(df), 2)
    assert np.array_equal(p_logit, p_lr)
    assert not np.allclose(p_probit, p_logit)

    # Categorical feature auto-handling stays onehot, matching LogisticRegression bit-exact.
    df_cat = df.with_columns(
        pl.when(pl.col("court") > 0).then(pl.lit("home")).otherwise(pl.lit("away")).alias("location")
    )
    cat_link = AutoPipeline(
        estimator=BinaryLinkClassifier(link="logit"),
        estimator_features=["rating_diff", "location"],
        categorical_features=["location"],
        granularity=["game_id", "team_id"],
        scale_features=True,
    ).fit(df_cat, df_cat["won"])
    cat_lr = AutoPipeline(
        estimator=LogisticRegression(),
        estimator_features=["rating_diff", "location"],
        categorical_features=["location"],
        granularity=["game_id", "team_id"],
        scale_features=True,
    ).fit(df_cat, df_cat["won"])
    assert cat_link._resolved_categorical_handling == "onehot"
    assert np.array_equal(cat_link.predict_proba(df_cat), cat_lr.predict_proba(df_cat))

    # Pickle round-trip and RestoresInitParameters check (missing link restores default 'logit')
    restored = pickle.loads(pickle.dumps(pipe_probit))
    assert np.array_equal(restored.predict_proba(df), p_probit)

    legacy = BinaryLinkClassifier(link="logit").fit(df.select(["rating_diff", "court"]).to_pandas(), df["won"].to_numpy())
    state = legacy.__getstate__()
    del state["link"]
    rebuilt = BinaryLinkClassifier.__new__(BinaryLinkClassifier)
    rebuilt.__setstate__(state)
    assert rebuilt.link == "logit"
    assert np.array_equal(
        rebuilt.predict_proba(df.select(["rating_diff", "court"]).to_pandas()),
        legacy.predict_proba(df.select(["rating_diff", "court"]).to_pandas()),
    )


def test_validation_refusals():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y_bin = np.array([0, 0, 1, 1])

    with pytest.raises(ValueError, match="Unsupported link"):
        BinaryLinkClassifier(link="cauchit").fit(X, y_bin)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="C must be positive"):
        BinaryLinkClassifier(link="probit", C=0.0).fit(X, y_bin)
    with pytest.raises(ValueError, match="C must be positive"):
        BinaryLinkClassifier(link="probit", C=float("nan")).fit(X, y_bin)
    with pytest.raises(ValueError, match="solver='lbfgs'"):
        BinaryLinkClassifier(link="probit", solver="saga").fit(X, y_bin)
    with pytest.raises(ValueError, match="exactly 2 classes"):
        BinaryLinkClassifier(link="probit").fit(X, np.array([0, 1, 2, 1]))
    with pytest.raises(ValueError, match="exactly 2 classes"):
        BinaryLinkClassifier(link="logit").fit(X, np.array([0, 1, 2, 1]))
    with pytest.raises(ValueError, match="exactly 2 classes"):
        BinaryLinkClassifier(link="probit").fit(X, np.array([1, 1, 1, 1]))
    with pytest.raises(ValueError, match="non-negative"):
        BinaryLinkClassifier(link="probit").fit(X, y_bin, sample_weight=np.array([1.0, -0.5, 1.0, 1.0]))
    with pytest.raises(ValueError, match="strictly positive"):
        BinaryLinkClassifier(link="probit").fit(X, y_bin, sample_weight=np.zeros(4))
    with pytest.raises(ValueError):
        BinaryLinkClassifier(link="probit").fit(np.array([[0.0], [np.nan], [1.0], [2.0]]), y_bin)
