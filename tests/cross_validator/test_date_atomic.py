import copy
import pickle
import threading
import time
from datetime import date, timedelta

import narwhals as nw
import numpy as np
import polars as pl
import pytest
from sklearn.linear_model import LinearRegression

from spforge.cross_validator import (
    CV_BURN_IN_COLUMN,
    DateAtomicMatchKFoldCrossValidator,
    date_atomic,
    fold_coverage,
    fold_workers,
    scored_out_of_fold,
)


def _frame(days: int = 20, matches_per_day: int = 3) -> pl.DataFrame:
    rows = []
    start = date(2024, 1, 1)
    for day in range(days):
        for match in range(matches_per_day):
            for side in range(2):
                x = float(day * matches_per_day + match) + side
                rows.append(
                    {
                        "game_date": start + timedelta(days=day),
                        "game_id": f"g{day:03d}-{match}",
                        "x": x,
                        "target": 2.0 * x + 1.0 + (0.5 if side else -0.5),
                    }
                )
    return pl.DataFrame(rows)


def _cv(**kwargs) -> DateAtomicMatchKFoldCrossValidator:
    params = {
        "match_id_column_name": "game_id",
        "date_column_name": "game_date",
        "target_column": "target",
        "estimator": LinearRegression(),
        "prediction_column_name": "pred",
        "n_splits": 3,
        "features": ["x"],
    }
    params.update(kwargs)
    return DateAtomicMatchKFoldCrossValidator(**params)


class _RecordingRegression(LinearRegression):
    """Records the frame type and rows each fit sees."""

    seen: list = []  # noqa: RUF012 - shared by every copy a CV makes

    def fit(self, X, y, **kwargs):
        type(self).seen.append((type(X), len(X)))
        native = X.to_native() if hasattr(X, "to_native") else X
        return super().fit(np.asarray(native), np.asarray(y, dtype=float))

    def predict(self, X):
        native = X.to_native() if hasattr(X, "to_native") else X
        return super().predict(np.asarray(native))


def test_folds_never_split_a_date_and_train_before_their_start():
    frame = _frame()
    cv = _cv()
    predicted = cv.generate_validation_df(frame, add_training_predictions=True)
    assert predicted.height == frame.height
    validation = predicted.filter(pl.col("is_validation"))
    starts = cv.fold_starts(frame)
    assert len(starts) == 3
    # Half the dates train the first fold; the rest are validated once.
    assert starts[0] == date(2024, 1, 11)
    assert validation["game_date"].min() == starts[0]
    for _, rows in validation.group_by("game_date"):
        assert rows.height == 6
    burn_in = predicted.filter(pl.col(CV_BURN_IN_COLUMN))
    assert burn_in["game_date"].max() < starts[1]
    assert (
        scored_out_of_fold(predicted).filter(pl.col("is_validation"))["game_date"].min()
        == starts[1]
    )
    judged, empty, _ = fold_coverage(predicted, starts, "game_date", skip_burn_in=True)
    assert judged == starts[1:] and empty == []


def test_validation_starts_the_declared_days_after_the_first_history_date():
    frame = pl.DataFrame(
        {
            "game_id": [f"g{index}" for index in range(20)],
            "game_date": [date(2023, 11, 2) + timedelta(days=7 * index) for index in range(20)],
            "target": [0.0] * 20,
        }
    )
    cv = _cv(n_splits=2, min_training_days=56, estimator=None, features=None)
    assert cv.fold_starts(frame)[0] == date(2023, 12, 28)


def test_relative_and_fixed_validation_starts_are_exclusive():
    with pytest.raises(ValueError, match="excludes min_validation_date"):
        _cv(min_validation_date="2024-01-01", min_training_days=56)


def test_declared_fold_starts_and_label_availability():
    frame = _frame().with_columns((pl.col("game_date") + timedelta(days=2)).alias("label_at"))
    starts = [date(2024, 1, 8), date(2024, 1, 15)]
    _RecordingRegression.seen = []
    cv = _cv(
        estimator=_RecordingRegression(),
        validation_fold_starts=starts,
        label_available_at_column_name="label_at",
    )
    assert cv.fold_starts(frame) == starts
    predicted = cv.generate_validation_df(frame)
    assert predicted["game_date"].min() == starts[0]
    # A fold fits only on rows labelled before its start: two days fewer than the rows dated before it.
    assert [rows for _, rows in _RecordingRegression.seen] == [5 * 6, 12 * 6]


def test_a_late_training_scope_moves_the_fold_layout_and_every_row_is_still_predicted():
    frame = _frame()
    late = date(2024, 1, 13)

    def scope(native: pl.DataFrame) -> pl.DataFrame:
        return native.filter(pl.col("game_date") >= late)

    plain = _cv().fold_starts(frame)
    scoped = _cv(training_frame_filter=scope)
    starts = scoped.fold_starts(frame)
    assert starts != plain and starts[0] > late
    predicted = scoped.generate_validation_df(frame, add_training_predictions=True)
    assert predicted.height == frame.height


def test_prepared_rows_drop_unlabelled_rows_sample_and_transform():
    frame = _frame().with_columns(
        pl.when(pl.col("x") % 5 == 0).then(None).otherwise(pl.col("target")).alias("target")
    )
    calls = []

    def sampler(native: pl.DataFrame) -> pl.DataFrame:
        calls.append("sample")
        return native.head(native.height - 1)

    def transform(native: pl.DataFrame) -> pl.DataFrame:
        calls.append("transform")
        return native

    cv = _cv(training_row_sampler=sampler, fit_frame_transform=transform)
    frames = list(cv.fit_frames(frame))
    assert [index for index, _, _ in frames] == [0, 1, 2]
    for _, start, fit_frame in frames:
        assert isinstance(fit_frame, pl.DataFrame)
        assert fit_frame["target"].null_count() == 0
        before = frame.filter((pl.col("game_date") < start) & pl.col("target").is_not_null())
        assert fit_frame.height == before.height - 1
    assert calls == ["sample", "transform"] * 3


def test_unprepared_rows_fit_on_the_gathered_narwhals_frame():
    with pytest.raises(ValueError, match="prepare fit rows"):
        _cv(prepared_fit_rows=False, training_row_sampler=lambda native: native)
    _RecordingRegression.seen = []
    _cv(prepared_fit_rows=False, estimator=_RecordingRegression()).generate_validation_df(_frame())
    assert {frame_type for frame_type, _ in _RecordingRegression.seen} == {nw.DataFrame}
    _RecordingRegression.seen = []
    _cv(estimator=_RecordingRegression()).generate_validation_df(_frame())
    assert {frame_type for frame_type, _ in _RecordingRegression.seen} == {pl.DataFrame}


def test_fit_and_predict_functions_and_validation_inputs():
    frame = _frame().with_columns((pl.col("x") * 0).alias("x_alt"))
    fitted = []

    def fit(estimator, native, target, features):
        fitted.append((type(native), tuple(features)))
        estimator.fit(native.select(features).to_numpy(), native[target].to_numpy())

    def predict(plain, estimator, df, features):
        assert features == ["x"]
        return plain(estimator, df).with_columns((nw.col("pred") * 0 + 1).alias("evidence"))

    def inputs(native: pl.DataFrame):
        return native.with_columns(pl.col("x_alt").alias("x")), (native["x"] % 2 == 0).to_numpy()

    cv = _cv(
        estimator=_RecordingRegression(),
        fit_function=fit,
        predict_function=predict,
        validation_inputs=inputs,
    )
    predicted = cv.generate_validation_df(frame, add_training_predictions=True)
    assert fitted == [(pl.DataFrame, ("x",))] * 3
    assert (predicted["evidence"] == 1).all()
    validation = predicted.filter(pl.col("is_validation"))
    assert (validation["x"] == 0).all() and (validation["x_alt"] == 0).all()
    training = predicted.filter(~pl.col("is_validation"))
    assert training.height == frame.filter(pl.col("game_date") < cv.fold_starts(frame)[0]).height
    assert (
        validation.height
        == frame.filter(
            (pl.col("game_date") >= cv.fold_starts(frame)[0]) & (pl.col("x") % 2 == 0)
        ).height
    )


def test_parts_predicted_in_match_bounded_chunks_equal_the_whole(monkeypatch):
    frame = _frame()
    whole = _cv().generate_validation_df(frame, add_training_predictions=True)
    monkeypatch.setattr(date_atomic, "PREDICT_CHUNK_ROWS", 4)
    parts = _cv().generate_validation_df(frame, add_training_predictions=True)
    assert parts.equals(whole)


def test_spilled_folds_equal_in_memory_folds(monkeypatch):
    frame = _frame()
    whole = _cv().generate_validation_df(frame, add_training_predictions=True)
    monkeypatch.setattr(date_atomic, "DISK_SPILL_THRESHOLD", 1)
    spilled = _cv().generate_validation_df(frame, add_training_predictions=True)
    assert spilled.equals(whole)


def test_kept_and_fit_only_folds():
    frame = _frame()
    cv = _cv(keep_fold_fits=True)
    cv.generate_validation_df(frame)
    assert [start for start, _ in cv.fold_fits] == cv.fold_starts(frame)
    assert all(isinstance(fit, LinearRegression) for _, fit in cv.fold_fits)
    only = _cv(keep_fold_fits=True, fit_only_fold_indices=frozenset({1}))
    assert only.generate_validation_df(frame).height == 0
    assert [fit is None for _, fit in only.fold_fits] == [True, False, True]


def test_last_fold_only_fits_one_model_that_predicts_every_row():
    _RecordingRegression.seen = []
    predicted = _cv(estimator=_RecordingRegression(), last_fold_only=True).generate_validation_df(
        _frame(), add_training_predictions=True
    )
    assert len(_RecordingRegression.seen) == 1
    assert predicted.height == _frame().height
    assert not predicted[CV_BURN_IN_COLUMN].any()


def test_a_copy_shares_the_parent_only_callables_and_a_pickle_drops_them():
    def scope(native):
        return native

    cv = _cv(training_frame_filter=scope, training_row_sampler=scope)
    copied = copy.deepcopy(cv)
    assert copied.training_frame_filter is scope and copied.training_row_sampler is scope
    assert copied.estimator is not cv.estimator
    restored = pickle.loads(pickle.dumps(_cv(training_frame_filter=None, fit_frame_transform=None)))
    assert restored.training_frame_filter is None


class _Budget:
    """Lets the hand-off give two workers whatever the machine is doing."""

    def parallel_fit_workers(self, _fits, _per_fit_bytes):
        return 3, "test budget"

    def native_thread_budget(self):
        return 64

    def fit_worker_native_threads(self):
        return 1

    def physical_cores(self):
        return 64

    def resident_bytes(self):
        return 0

    def memory_ceiling_bytes(self):
        return 1 << 50

    def idle_cpu_seconds(self):
        return time.monotonic() * 1000

    def worker_environment(self, workers):
        return {}

    def start_fork_server(self, context):
        return None


def test_folds_fitted_in_worker_processes_equal_the_sequential_folds(monkeypatch):
    frame = _frame()
    sequential = _cv().generate_validation_df(frame, add_training_predictions=True)
    monkeypatch.setattr(fold_workers, "_OFFLOAD_AFTER_SECONDS", 0)
    fit = DateAtomicMatchKFoldCrossValidator.fit_prepared

    def slow_fit(self, est, prepared):
        # The in-process fold outlasts the hand-off's timer (workers run the class's own fit).
        time.sleep(0.5)
        fit(self, est, prepared)

    monkeypatch.setattr(DateAtomicMatchKFoldCrossValidator, "fit_prepared", slow_fit)
    cv = _cv(fold_workers=_Budget())
    offloaded = cv.generate_validation_df(frame, add_training_predictions=True)
    assert offloaded.equals(sequential)


@pytest.mark.parametrize("at_once", [1, 2, 3])
def test_folds_fitted_at_once_equal_the_sequential_folds(at_once):
    """Same rows drawn, same predictions, same order of fold callbacks; ``at_once`` fits really overlap."""
    running, most, lock = [0], [0], threading.Lock()

    class Budget:
        def parallel_fit_workers(self, fits, _per_fit_bytes):
            return min(fits, at_once), "test budget"

    def fit(est, native, target, features):
        with lock:
            running[0] += 1
            most[0] = max(most[0], running[0])
        time.sleep(0.05)
        est.fit(native.select(features).to_numpy(), native[target].to_numpy())
        with lock:
            running[0] -= 1

    def predictions(**kwargs):
        # One generator over all folds: a fold drawn out of order would fit other rows.
        draws, folds = np.random.default_rng(0), []

        def sampler(native):
            return native.filter(pl.Series(draws.random(native.height) < 0.8))

        cv = _cv(training_row_sampler=sampler, fit_function=fit, keep_fold_fits=True, **kwargs)
        out = cv.generate_validation_df(
            _frame(),
            add_training_predictions=True,
            fold_callback=lambda _rows, index: folds.append((index, running[0])),
        )
        return out, folds, [start for start, _ in cv.fold_fits]

    expected = predictions()
    assert most[0] == 1
    most[0] = 0
    actual = predictions(concurrent_fold_fits=Budget())
    assert actual[0].equals(expected[0])
    assert actual[1:] == expected[1:]
    assert actual[1] == [(0, 0), (1, 0), (2, 0)]
    assert most[0] == at_once


def test_a_failed_fit_at_once_fails_the_cross_validation():
    class Budget:
        def parallel_fit_workers(self, fits, _per_fit_bytes):
            return fits, "test budget"

    def fit(_est, native, _target, _features):
        if native.height > 10:
            raise RuntimeError("no fit")

    with pytest.raises(RuntimeError, match="no fit"):
        _cv(fit_function=fit, concurrent_fold_fits=Budget()).generate_validation_df(_frame())
    with pytest.raises(ValueError, match="give one"):
        _cv(concurrent_fold_fits=Budget(), fold_workers=_Budget())
