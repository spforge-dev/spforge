"""Fitting several folds of a date-atomic cross-validation at once: slow later folds in worker processes
(``FoldOffload``), or a few folds side by side in the caller's process (``ConcurrentFolds``).

The mechanisms are general; how many cores and bytes a job may use is the
caller's: it passes a budget that reads its own limits.
"""

from __future__ import annotations

import contextvars
import copy
import logging
import multiprocessing
import os
import pickle
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Protocol

import narwhals as nw
import pandas as pd
import polars as pl

if TYPE_CHECKING:
    from spforge.cross_validator.date_atomic import DateAtomicMatchKFoldCrossValidator

logger = logging.getLogger(__name__)

# The fold keys: each row's position in the keyed frame and its calendar day.
CV_ROW_KEY = "__cv_row"
CV_DATE_KEY = "__date_atomic_cv_date"

# One fit's peak: the worker interpreter and libraries, plus a multiple of its
# fit frame's bytes (the frame itself and the estimator's working memory over
# it). Measured on a maker-fill CV: an in-process fold's fit grew the process
# 3.1x and 3.7x its fit frame, a worker peaked 3.6x its fold's frame.
_FIT_WORKER_BASE_BYTES = 2 * 1024**3
_FIT_PEAK_PER_FIT_FRAME_BYTE = 4
# A fold still fitting after this long hands the later folds to worker
# processes; cheaper CVs never pay for starting them.
_OFFLOAD_AFTER_SECONDS = 30


class FitBudget(Protocol):
    """How many fits a job may run at once, read from the caller's own limits."""

    def parallel_fit_workers(self, _fits: int, _per_fit_bytes: int) -> tuple[int, str]:
        """How many of a number of independent fits of a peak in bytes to run at once, and why."""


class FoldWorkerBudget(FitBudget, Protocol):
    """What a job may give fold worker processes, read from the caller's own limits."""

    def native_thread_budget(self) -> int:
        """The native threads the job's processes may use together."""

    def fit_worker_native_threads(self) -> int:
        """The native threads one fit worker process runs with."""

    def physical_cores(self) -> int:
        """The machine's physical cores, SMT siblings counted once."""

    def resident_bytes(self) -> int:
        """The memory the job holds now, its worker processes included."""

    def memory_ceiling_bytes(self) -> int:
        """The memory the job may hold."""

    def idle_cpu_seconds(self) -> float:
        """CPU seconds the machine has spent idle so far, over all its CPUs."""

    def worker_environment(self, workers: int) -> dict[str, str]:
        """The environment each of ``workers`` fold workers starts with (its share of the job's limits)."""

    def start_fork_server(self, context: Any) -> None:
        """Start ``context``'s fork server with a fit worker's environment."""


def _fit_peak_bytes(fit_frame_bytes: float) -> int:
    """One fit's estimated peak memory over a fit frame of ``fit_frame_bytes``."""
    return int(_FIT_WORKER_BASE_BYTES + _FIT_PEAK_PER_FIT_FRAME_BYTE * fit_frame_bytes)


def _take(frame, rows):
    """Rows of ``frame`` at positions ``rows``, in that order."""
    native, positions = nw.to_native(frame), nw.to_native(rows)
    if isinstance(native, pd.DataFrame):
        return nw.from_native(
            native.iloc[positions.to_numpy()].reset_index(drop=True), eager_only=True
        )
    return nw.from_native(native[positions], eager_only=True)


def _write_fold(frame: Any, path: Path) -> None:
    native = nw.to_native(frame)
    if isinstance(native, pd.DataFrame):
        native = pl.from_pandas(native)
    if not isinstance(native, pl.DataFrame):
        raise TypeError(f"Unsupported cross-validation frame type {type(native)!r}")
    native.write_parquet(path)


_WORKER_CROSS_VALIDATOR: Any = None


def _initialize_fold_worker(cross_validator: bytes, environment: dict[str, str]) -> None:
    global _WORKER_CROSS_VALIDATOR
    os.environ.update(environment)
    _WORKER_CROSS_VALIDATOR = pickle.loads(cross_validator)


def _fit_and_predict_fold(
    fit_path: str, predictions: list[tuple[str, bool, bool]], output_prefix: str, spill: bool
) -> tuple[list[str], float]:
    """Fit a fresh copy of the estimator on one fold's prepared rows and predict that fold's rows.

    ``predictions`` are (rows path, is_validation, burn_in) in output order;
    each rows file holds the keyed rows in fold order. Returns the predicted
    parts' paths in order (parquet when the caller spills, else Arrow IPC).
    """
    started = time.monotonic()
    cross_validator = _WORKER_CROSS_VALIDATOR
    estimator = copy.deepcopy(cross_validator.estimator)
    cross_validator.fit_prepared(estimator, pl.read_ipc(fit_path))
    os.unlink(fit_path)
    paths: list[str] = []
    for index, (rows_path, is_validation, burn_in) in enumerate(predictions):
        keyed = nw.from_native(pl.read_ipc(rows_path), eager_only=True)
        os.unlink(rows_path)
        selection = keyed.select(cross_validator.match_id_column_name).with_row_index(CV_ROW_KEY)
        for part_index, part in enumerate(
            cross_validator._predicted_parts(
                estimator, keyed, selection, is_validation, burn_in=burn_in
            )
        ):
            path = f"{output_prefix}-{index}-{part_index}.{'parquet' if spill else 'arrow'}"
            if spill:
                _write_fold(part, Path(path))
            else:
                nw.to_native(part).write_ipc(path)
            paths.append(path)
    return paths, time.monotonic() - started


class FoldOffload:
    """Hands the folds after a slow in-process fold to worker processes.

    A fold's fit runs in the caller's process. When it is still running after
    ``_OFFLOAD_AFTER_SECONDS`` the later folds are prepared (in fold order,
    so a sampler draws as it would sequentially) and submitted to a pool of
    worker processes; their outputs are read back in fold order. A cheap model
    finishes its folds before the timer and never starts a worker.

    A worker fits the same estimator on more rows, so it keeps at least as
    many cores busy as the in-process fit was measured to (its native pools'
    busy-waiting included). Workers are admitted only where that many cores
    are idle on the machine and not given to another hand-off's workers: fits
    that together want more cores than the machine has slowed each other
    about 40-fold (the in-process fold and a worker's 1142 s, the worker's next
    fold alone 27.5 s), so a fit that keeps most cores busy stays sequential.
    Cores are physical cores: two 4-thread LightGBM fits on an 8-vCPU task's 4
    SMT cores each ran 4-6x slower than alone (1076 s and 1066 s side by side,
    the next fold alone 278 s), slower in total than one after another.

    Offloaded folds that outlast their bound fail the CV, naming them: the
    bound is the in-process fold's measured seconds per training row over the
    offloaded folds' rows, run one after another, each slowed by every fit
    that shared the cores (``outputs``).
    """

    # Cores each live hand-off of this process gave its worker processes. A
    # process may run several CVs at once: a later hand-off admits workers
    # only beside these, never onto them.
    _worker_cores: dict[int, float] = {}  # noqa: RUF012 - one record shared by every hand-off
    # The peak bytes each live hand-off admitted its workers at: a later
    # hand-off counts them whole (their current memory is also in the job's).
    _worker_bytes: dict[int, int] = {}  # noqa: RUF012 - one record shared by every hand-off
    _worker_cores_lock = threading.Lock()

    def _rows_before(self, fold_index: int) -> int:
        """The rows dated before ``fold_index``'s validation dates: the size of its fit, counted the same way for
        every fold (on the fold keys, never through ``prepare_fit_frame``, whose sampler draws once per fold)."""
        return len(self._ordered.filter(nw.col(CV_DATE_KEY) < self._date_chunks[fold_index][0]))

    def __init__(
        self, cross_validator, budget, keyed, ordered, date_chunks, spill, workers, payload, reason
    ):
        self._cv = cross_validator
        self._budget = budget
        self._keyed = keyed
        self._ordered = ordered
        self._date_chunks = date_chunks
        self._spill = spill
        self._workers = workers
        self._payload = payload
        self._reason = reason
        self._timer: threading.Timer | None = None
        self._directory: TemporaryDirectory | None = None
        self._pool: Any = None
        self._futures: list[tuple[int, Any]] = []
        self._error: BaseException | None = None
        self._started = 0.0
        self._measured_from = (0.0, 0.0, 0.0)
        # The job's memory when the in-process fit started, and that fit's estimated peak.
        self._memory_from = (0, 0)
        self._keyed_bytes = nw.to_native(keyed).estimated_size()
        self.launched = False
        # (fold, when its fit started) of the last fold armed: the in-process fold once the hand-off launched.
        self._armed = (0, 0.0)

    @classmethod
    def create(
        cls,
        cross_validator: DateAtomicMatchKFoldCrossValidator,
        budget: FoldWorkerBudget,
        keyed,
        ordered,
        date_chunks,
        spill,
    ) -> FoldOffload | None:
        if cross_validator.last_fold_only or len(date_chunks) < 2:
            return None
        # The in-process fold is one of the concurrent fits; no fold's fit frame is larger than the keyed rows.
        # An upper bound: the hand-off admits its workers again on the memory measured when it launches.
        concurrent, reason = budget.parallel_fit_workers(
            len(date_chunks), _fit_peak_bytes(nw.to_native(keyed).estimated_size())
        )
        if concurrent < 2:
            logger.info("Date-atomic CV folds run in this process (%s)", reason)
            return None
        try:
            payload = pickle.dumps(cross_validator, protocol=pickle.HIGHEST_PROTOCOL)
        except (pickle.PicklingError, TypeError, AttributeError) as error:
            logger.info(
                "Date-atomic CV folds run in this process: the estimator cannot be sent to a worker (%s)",
                error,
            )
            return None
        return cls(
            cross_validator,
            budget,
            keyed,
            ordered,
            date_chunks,
            spill,
            concurrent - 1,
            payload,
            reason,
        )

    def _fit_frame_bytes(self, fold_index: int) -> float:
        """``fold_index``'s fit frame bytes: its share of the keyed rows (a sampler only draws fewer)."""
        return self._keyed_bytes * self._rows_before(fold_index) / max(1, len(self._ordered))

    def arm(self, fold_index: int) -> None:
        """Offload the folds after ``fold_index`` if its fit outlasts the threshold."""
        if fold_index + 1 >= len(self._date_chunks):
            return
        self._armed = (fold_index, time.monotonic())
        self._memory_from = (
            self._budget.resident_bytes(),
            _fit_peak_bytes(self._fit_frame_bytes(fold_index)),
        )
        self._measured_from = (
            time.process_time(),
            time.monotonic(),
            self._budget.idle_cpu_seconds(),
        )
        self._timer = threading.Timer(_OFFLOAD_AFTER_SECONDS, self._launch, args=(fold_index + 1,))
        self._timer.daemon = True
        self._timer.start()

    def settle(self) -> None:
        """After the in-process fit: stop a pending hand-off, or wait until it has submitted every fold."""
        if self._timer is None:
            return
        self._timer.cancel()
        self._timer.join()
        self._timer = None
        if self._error is not None:
            raise self._error

    def _launch(self, first_fold: int) -> None:
        budget = self._budget
        # The cores the in-process fit actually keeps busy (this process's
        # CPU over the window) is what each worker fitting the same estimator
        # needs too, never less than the threads a worker is given. Workers go
        # only onto cores that stayed idle on the machine over the window and
        # that no other hand-off of this process gave its workers.
        cpu_started, wall_started, idle_started = self._measured_from
        window = max(1e-9, time.monotonic() - wall_started)
        cores_used = (time.process_time() - cpu_started) / window
        # Physical cores only: an idle SMT sibling of a busy core is no spare core.
        physical = budget.physical_cores()
        idle_cores = (budget.idle_cpu_seconds() - idle_started) / window - (
            (os.cpu_count() or physical) - physical
        )
        thread_budget = min(budget.native_thread_budget(), physical)
        per_worker = max(cores_used, float(budget.fit_worker_native_threads()))
        # Memory, measured now: the ceiling over the whole job, less what the
        # job holds, the rest of the in-process fit's estimated peak (it is
        # still growing), the largest offloaded fit frame this process
        # prepares while that fit runs, and other hand-offs' admitted workers.
        # Each worker needs the estimated peak of the largest offloaded fold.
        resident = budget.resident_bytes()
        ceiling = budget.memory_ceiling_bytes()
        resident_at_fit, in_process_peak = self._memory_from
        in_process_rest = max(0, in_process_peak - max(0, resident - resident_at_fit))
        largest_frame = max(
            self._fit_frame_bytes(index) for index in range(first_fold, len(self._date_chunks))
        )
        worker_bytes = _fit_peak_bytes(largest_frame)
        with self._worker_cores_lock:
            given = sum(self._worker_cores.values())
            given_bytes = sum(self._worker_bytes.values())
            spare_cores = min(thread_budget - cores_used - given, idle_cores)
            headroom = ceiling - resident - in_process_rest - int(largest_frame) - given_bytes
            by_memory = max(0, headroom) // max(1, worker_bytes)
            workers = min(
                self._workers,
                len(self._date_chunks) - first_fold,
                int(max(0.0, spare_cores) // per_worker),
                by_memory,
            )
            if workers >= 1:
                self._worker_cores[id(self)] = workers * per_worker
                self._worker_bytes[id(self)] = workers * worker_bytes
        gib = 1024**3
        cores = (
            f"using {cores_used:.1f} of {thread_budget} physical cores ({idle_cores:.1f} idle on the machine, "
            f"{given:.1f} given to "
            f"other folds' workers; a worker needs {per_worker:.1f}) and {resident / gib:.1f} GiB of the "
            f"{ceiling / gib:.1f} GiB ceiling ({in_process_rest / gib:.1f} GiB still to "
            f"come for the in-process fit, {largest_frame / gib:.1f} GiB per fit frame prepared here, "
            f"{given_bytes / gib:.1f} GiB given to other folds' workers; a worker needs {worker_bytes / gib:.1f} GiB, "
            f"{by_memory} fit)"
        )
        if workers < 1:
            logger.info(
                "Date-atomic CV fold %d is still fitting after %ds %s: the later folds stay in this process",
                first_fold - 1,
                _OFFLOAD_AFTER_SECONDS,
                cores,
            )
            return
        self._workers = workers
        self.launched = True
        self._started = time.monotonic()
        try:
            logger.info(
                "Date-atomic CV fold %d is still fitting after %ds %s: folds %d-%d go to %d worker processes (%s)",
                first_fold - 1,
                _OFFLOAD_AFTER_SECONDS,
                cores,
                first_fold,
                len(self._date_chunks) - 1,
                self._workers,
                self._reason,
            )
            environment = budget.worker_environment(self._workers)
            # Forked from a server that never ran this process's native thread
            # pools (a plain fork would inherit dead ones); the server imports
            # the entry module and this one once, so each worker starts quickly.
            context = multiprocessing.get_context("forkserver")
            context.set_forkserver_preload(["__main__", __name__])
            budget.start_fork_server(context)
            self._directory = TemporaryDirectory(prefix="date_atomic_cv_folds_")
            self._pool = ProcessPoolExecutor(
                max_workers=self._workers,
                mp_context=context,
                initializer=_initialize_fold_worker,
                initargs=(self._payload, environment),
            )
            cv = self._cv
            for fold_index in range(first_fold, len(self._date_chunks)):
                train_df, validation_rows = cv._fold_rows(
                    self._keyed, self._ordered, self._date_chunks[fold_index]
                )
                prefix = Path(self._directory.name) / f"fold-{fold_index}"
                fit_path = f"{prefix}-fit.arrow"
                fit_frame = nw.to_native(cv.prepare_fit_frame(train_df), pass_through=True)
                del train_df
                fit_frame.write_ipc(fit_path)
                del fit_frame
                rows_path = f"{prefix}-validation-rows.arrow"
                nw.to_native(_take(self._keyed, validation_rows[CV_ROW_KEY])).write_ipc(rows_path)
                self._futures.append(
                    (
                        fold_index,
                        self._pool.submit(
                            _fit_and_predict_fold,
                            fit_path,
                            [(rows_path, True, False)],
                            f"{prefix}-out",
                            self._spill,
                        ),
                    )
                )
        except BaseException as error:  # re-raised in the caller's thread by settle()
            self._error = error

    def outputs(self) -> list[str]:
        """The offloaded folds' output paths, in fold order; folds that outlast their measured bound fail the CV."""
        # Read right after the in-process fold predicted (the CV's loop stops at the first offloaded fold).
        fold, fit_started = self._armed
        seconds = time.monotonic() - fit_started
        rows = self._rows_before(fold)
        offloaded_rows = sum(self._rows_before(index) for index, _ in self._futures)
        # A fold's fit and prediction grow with its training rows. At the
        # in-process fold's measured seconds per row, the offloaded folds take
        # this long one after another, each slowed at most by every fit that
        # shared the cores with it (the workers and the in-process fold).
        bound = (self._workers + 1) * seconds * offloaded_rows / max(1, rows)
        logger.info(
            "Date-atomic CV fold %d took %.1fs for %d rows in this process: folds %s (%d rows) have until %.0fs after "
            "the hand-off",
            fold,
            seconds,
            rows,
            [index for index, _ in self._futures],
            offloaded_rows,
            bound,
        )
        paths: list[str] = []
        for fold_index, future in self._futures:
            try:
                fold_paths, fold_seconds = future.result(
                    timeout=max(0.0, self._started + bound - time.monotonic())
                )
            except TimeoutError:
                pending = [index for index, waiting in self._futures if not waiting.done()]
                raise TimeoutError(
                    f"Date-atomic CV fold {pending[0]} has not finished in its worker process "
                    f"{time.monotonic() - self._started:.0f}s after the hand-off (pending folds {pending}); the bound "
                    f"is {bound:.0f}s: fold {fold} took {seconds:.1f}s for {rows} rows in this process, the offloaded "
                    f"folds have {offloaded_rows} rows and {self._workers + 1} fits shared the cores. The workers "
                    "are stopped."
                ) from None
            logger.info(
                "Date-atomic CV fold %d fitted and predicted in a worker in %.1fs for %d rows",
                fold_index,
                fold_seconds,
                self._rows_before(fold_index),
            )
            paths.extend(fold_paths)
        logger.info(
            "Date-atomic CV offloaded folds complete %.1fs after the hand-off",
            time.monotonic() - self._started,
        )
        return paths

    def close(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer.join()
        if self._pool is not None:
            pending = any(not future.done() for _, future in self._futures)
            if pending:
                # The CV failed before its offloaded folds finished: stop them now.
                for _, future in self._futures:
                    future.cancel()
                for process in list(getattr(self._pool, "_processes", {}).values()):
                    process.terminate()
            self._pool.shutdown(wait=True, cancel_futures=True)
        with self._worker_cores_lock:
            self._worker_cores.pop(id(self), None)
            self._worker_bytes.pop(id(self), None)
        if self._directory is not None:
            self._directory.cleanup()


class ConcurrentFolds:
    """Fits a cross-validation's folds a group at a time, each group's fits side by side in threads of this process.

    ``fitted(fold)`` gives a fold's estimator and validation rows. The first
    fold asked of a group fits the whole group: its fit rows are prepared one
    fold after another in the caller's thread (a sampler draws as it would
    sequentially), then fitted at once, and no fit runs while the caller
    predicts or scores. LightGBM keeps its thread count in one variable per
    process, so a prediction at another count would change a fit still running.

    The budget is asked again for every fold a group takes, over the memory
    held at that moment and the group's largest fit frame. It admits as many
    fits as fit on physical cores (``FoldOffload`` records what two fits on
    the same cores cost); when it admits one, folds are fitted sequentially.
    A fit must release the GIL to gain, as LightGBM's does.
    """

    def __init__(self, cross_validator, budget: FitBudget, keyed, ordered, date_chunks, folds):
        self._cv = cross_validator
        self._budget = budget
        self._keyed = keyed
        self._ordered = ordered
        self._date_chunks = date_chunks
        self._waiting: list[int] = list(folds)
        self._fitted: dict[int, tuple[Any, Any]] = {}

    def _admitted(self, fits: int, frame_bytes: int) -> int:
        workers, reason = self._budget.parallel_fit_workers(fits, _fit_peak_bytes(frame_bytes))
        logger.info("Date-atomic CV: %d of %d folds may fit at once (%s)", workers, fits, reason)
        return workers

    def _fit_group(self) -> None:
        group: list[tuple[int, Any, Any, Any]] = []
        largest, workers = 0, 1
        while self._waiting and len(group) < max(1, workers):
            fold_index = self._waiting.pop(0)
            train_df, validation_rows = self._cv._fold_rows(
                self._keyed, self._ordered, self._date_chunks[fold_index]
            )
            estimator = copy.deepcopy(self._cv.estimator)
            frame = self._cv.prepare_fit_frame(train_df)
            del train_df
            group.append((fold_index, estimator, frame, validation_rows))
            native = nw.to_native(frame, pass_through=True)
            largest = max(
                largest,
                int(
                    native.memory_usage(index=True, deep=True).sum()
                    if isinstance(native, pd.DataFrame)
                    else native.estimated_size()
                ),
            )
            if len(group) + len(self._waiting) > 1:
                workers = self._admitted(len(group) + len(self._waiting), largest)
        started = time.monotonic()
        # A thread starts with an empty context: each fit gets the caller's, as it would sequentially.
        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(group)))) as pool:
            fits = [
                pool.submit(contextvars.copy_context().run, self._cv.fit_prepared, estimator, frame)
                for _, estimator, frame, _ in group
            ]
        for fit in fits:
            fit.result()
        logger.info(
            "Date-atomic CV folds %s fitted, %d at once, in %.1fs",
            [fold_index for fold_index, *_ in group],
            min(workers, len(group)),
            time.monotonic() - started,
        )
        self._fitted = {
            fold_index: (estimator, validation_rows)
            for fold_index, estimator, _, validation_rows in group
        }

    def fitted(self, fold_index: int) -> tuple[Any, Any]:
        """``fold_index``'s fitted estimator and its validation rows; folds are asked for in fold order, once each."""
        if fold_index not in self._fitted:
            self._fit_group()
        return self._fitted.pop(fold_index)
