"""Expanding chronological cross-validation whose folds never split one calendar day."""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable, Sequence
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, TypeVar

import narwhals as nw
import numpy as np
import pandas as pd
import polars as pl

from spforge.cross_validator.cross_validator import (
    _DISK_SPILL_THRESHOLD as DISK_SPILL_THRESHOLD,
    MatchKFoldCrossValidator,
)
from spforge.cross_validator.fold_workers import (
    CV_DATE_KEY,
    CV_ROW_KEY,
    DECLARED_LATE_INPUTS,
    FoldOffload,
    FoldWorkerBudget,
    _take,
    _write_fold,
)

logger = logging.getLogger(__name__)

# Prediction converts its rows for the estimator pipeline; whole-frame calls on
# millions of rows multiplied peak memory, so larger frames predict in parts.
PREDICT_CHUNK_ROWS = 1_000_000
CV_LABEL_AVAILABLE_KEY = "__date_atomic_cv_label_available"
# Marks the first validation fold's rows: valid out-of-fold predictions whose
# model saw only the opening stretch of history, never scored (``scored_out_of_fold``).
CV_BURN_IN_COLUMN = "is_cv_burn_in"

Frame = Any
FrameFunction = Callable[[Frame], Frame]


def _memory_checkpoint(stage: str) -> None:
    """Log this process's resident memory and its peak so far (VmRSS, VmHWM) at ``stage``."""
    try:
        status = Path("/proc/self/status").read_text().splitlines()
    except OSError:
        return
    values = {
        line.split(":")[0]: int(line.split()[1]) * 1024
        for line in status
        if line.startswith(("VmRSS:", "VmHWM:"))
    }
    logger.info(
        "memory checkpoint: stage=%s rss=%.2fGiB peak=%.2fGiB",
        stage,
        values.get("VmRSS", 0) / 1024**3,
        values.get("VmHWM", 0) / 1024**3,
    )


def _calendar_date_expression(frame, column_name: str, *, alias: str):
    """Return a calendar-day key while preserving already date-like values."""
    expression = nw.col(column_name)
    if isinstance(frame.schema[column_name], nw.Datetime):
        expression = expression.dt.date()
    return expression.alias(alias)


class DateAtomicMatchKFoldCrossValidator(MatchKFoldCrossValidator):
    """Expanding folds that never split one calendar day.

    ``MatchKFoldCrossValidator`` advances by match count. When several matches
    share a date, that can put same-date outcomes in a later fold's training
    set while other matches from that date are validation rows. Here every
    fold boundary is a calendar day: a fold trains on the rows dated before its
    first validation day (and, with ``label_available_at_column_name``, whose
    label was available by then) and validates its days.

    Each fold fits on its prepared rows (``prepare_fit_frame``): the native
    training rows ``training_frame_filter`` keeps, with a label, drawn by
    ``training_row_sampler``, then ``fit_frame_transform``. With a
    ``training_frame_filter``, folds are laid out over the days a fold may fit
    on, so a training scope that starts late never yields an empty fold;
    every row is still predicted. With
    ``prepared_fit_rows=False`` a fold fits on its training rows as gathered
    (a narwhals frame, unlabelled rows included) and folds are laid out over
    every day.

    The first validation fold is a burn-in when there are several: its rows
    carry ``CV_BURN_IN_COLUMN`` and are valid predictions that metrics leave
    out (``scored_out_of_fold``).

    Arguments beyond ``MatchKFoldCrossValidator``'s:

    - ``label_available_at_column_name``: when each row's label became known;
      a fold trains only on rows labelled before its first validation day.
    - ``min_training_days``: validation starts once the history spans this many
      days (excludes ``min_validation_date``).
    - ``last_fold_only``: fit only the last fold's model; it predicts every row,
      the rows before that fold as training predictions (a screen).
    - ``validation_fold_starts``: the first validation date of every fold,
      given instead of derived (each fold trains on the rows before its start
      and validates until the next one; the last runs to the end).
    - ``late_input_features``: inputs declared as unknown (null) where not
      yet recorded. One whose first value comes on or after the last fold's
      start gets one more fold start, at the middle date of its own dated
      history (the split used when no validation date is declared), so a fold
      trains on it; without the declaration such an input is refused
      (``_require_trained_features``). Applies to derived and given starts.
      A cross-validator built inside an open ``declared_late_inputs(...)``
      (a component's nested CV within a fit) also takes those inputs.
    - ``prepared_fit_rows``: whether folds fit on prepared rows (above).
    - ``training_frame_filter``, ``training_row_sampler``: native frame ->
      native frame, run in the caller's process in fold order.
    - ``fit_frame_transform``: native frame -> native frame, last step of a
      fold's fit-row preparation.
    - ``fit_function(estimator, frame, target_column, features)``: fits a
      fold's estimator on its prepared native frame, instead of
      ``estimator.fit(frame[features], frame[target_column])``.
    - ``predict_function(predict, estimator, frame, features)``: a fold's
      predictions, where ``predict(estimator, frame)`` is the plain prediction
      and ``features`` the columns it reads; it may add columns or predict
      parts of ``frame`` apart.
    - ``validation_inputs(native frame) -> (native frame, covered)``: the frame
      validation rows are predicted from, and a boolean per row of whether it
      is predicted at all (training predictions read the rows as they are).
    - ``fold_workers``: when a fold's fit is slow, fit the later folds in
      worker processes, as many at once as its budget allows
      (``fold_workers.FoldOffload``). Fit rows are prepared in fold order and
      outputs assembled in fold order, so the result is the sequential one.
    - ``keep_fold_fits``: keep each fold's fitted estimator as ``fold_fits``
      (``(first validation date, estimator)``, in fold order).
    - ``fit_only_fold_indices``: fit only these folds (kept in ``fold_fits``)
      and predict nothing.
    """

    # Attributes a fold worker never reads (callables that may close over the
    # caller): they are dropped when the cross-validator is pickled for a
    # worker, and shared, not copied, by ``copy.deepcopy``.
    _PARENT_ONLY_ATTRIBUTES: tuple[str, ...] = ("training_frame_filter", "training_row_sampler")

    def __init__(
        self,
        match_id_column_name: str,
        date_column_name: str,
        target_column: str,
        estimator,
        prediction_column_name: str,
        n_splits: int = 3,
        min_validation_date: str | None = None,
        features: list[str] | None = None,
        binomial_probabilities_to_index1: bool = True,
        *,
        label_available_at_column_name: str | None = None,
        min_training_days: int | None = None,
        last_fold_only: bool = False,
        validation_fold_starts: list[Any] | None = None,
        late_input_features: Sequence[str] = (),
        prepared_fit_rows: bool = True,
        training_frame_filter: FrameFunction | None = None,
        training_row_sampler: FrameFunction | None = None,
        fit_frame_transform: FrameFunction | None = None,
        fit_function: Callable[[Any, Frame, str, list[str]], Any] | None = None,
        predict_function: Callable[[Callable[[Any, Frame], Frame], Any, Frame, list[str]], Frame]
        | None = None,
        validation_inputs: Callable[[Frame], tuple[Frame, np.ndarray]] | None = None,
        fold_workers: FoldWorkerBudget | None = None,
        keep_fold_fits: bool = False,
        fit_only_fold_indices: frozenset[int] | None = None,
    ) -> None:
        super().__init__(
            match_id_column_name=match_id_column_name,
            date_column_name=date_column_name,
            target_column=target_column,
            estimator=estimator,
            prediction_column_name=prediction_column_name,
            n_splits=n_splits,
            min_validation_date=min_validation_date,
            features=features,
            binomial_probabilities_to_index1=binomial_probabilities_to_index1,
        )
        if min_training_days is not None and (
            min_training_days < 1 or self.min_validation_date is not None
        ):
            raise ValueError("min_training_days must be positive and excludes min_validation_date")
        if validation_fold_starts is not None and (
            not validation_fold_starts
            or sorted(set(validation_fold_starts)) != list(validation_fold_starts)
        ):
            raise ValueError("validation_fold_starts must be strictly increasing dates")
        self.label_available_at_column_name = label_available_at_column_name
        self.min_training_days = min_training_days
        self.last_fold_only = last_fold_only
        self.validation_fold_starts = (
            None if validation_fold_starts is None else list(validation_fold_starts)
        )
        self.late_input_features = tuple(dict.fromkeys((*late_input_features, *DECLARED_LATE_INPUTS.get())))
        if not prepared_fit_rows and (
            training_frame_filter or training_row_sampler or fit_frame_transform
        ):
            raise ValueError(
                "training_frame_filter, training_row_sampler and fit_frame_transform prepare fit rows"
            )
        self.prepared_fit_rows = prepared_fit_rows
        self.training_frame_filter = training_frame_filter
        self.training_row_sampler = training_row_sampler
        self.fit_frame_transform = fit_frame_transform
        self.fit_function = fit_function
        self.predict_function = predict_function
        self.validation_inputs = validation_inputs
        self.fold_workers = fold_workers
        self.keep_fold_fits = keep_fold_fits
        self.fit_only_fold_indices = fit_only_fold_indices

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        for name in self._PARENT_ONLY_ATTRIBUTES:
            state[name] = None
        return state

    def __deepcopy__(self, memo: dict[int, Any]) -> DateAtomicMatchKFoldCrossValidator:
        copied = copy.copy(self)
        memo[id(self)] = copied
        for name, value in self.__dict__.items():
            setattr(
                copied,
                name,
                value if name in self._PARENT_ONLY_ATTRIBUTES else copy.deepcopy(value, memo),
            )
        return copied

    # Folds.

    def _layout_date_chunks(self, keyed) -> list[list[Any]]:
        """Validate structural fold inputs and return date-atomic chunks of ``keyed``'s days."""
        if (
            self.label_available_at_column_name is not None
            and self.label_available_at_column_name not in keyed.columns
        ):
            raise ValueError(
                "Purged date-atomic cross-validation is missing label availability "
                f"column {self.label_available_at_column_name!r}"
            )
        match_dates = keyed.group_by(self.match_id_column_name).agg(
            nw.col(CV_DATE_KEY).n_unique().alias("__date_count")
        )
        if len(match_dates.filter(nw.col("__date_count") != 1)):
            raise ValueError("Cross-validation match ids must map to exactly one date")

        unique_dates = sorted(keyed[CV_DATE_KEY].unique().to_list())
        if (starts := self.validation_fold_starts) is not None:
            chunks = [
                [value for value in unique_dates if value >= start and (end is None or value < end)]
                for start, end in zip(starts, [*starts[1:], None], strict=True)
            ]
            if (
                not unique_dates
                or unique_dates[0] >= starts[0]
                or any(not chunk for chunk in chunks)
            ):
                raise ValueError(
                    f"validation_fold_starts {[str(start) for start in starts]} need training rows before the "
                    f"first and at least one date in every fold (the rows run "
                    f"{unique_dates[0] if unique_dates else 'none'} to {unique_dates[-1] if unique_dates else 'none'})"
                )
            return chunks
        if len(unique_dates) < self.n_splits + 1:
            raise ValueError(
                f"Date-atomic cross-validation has too few dates for {self.n_splits} folds"
            )
        if self.min_training_days is not None:
            # Validation starts once the model's own history spans the declared
            # days, wherever that history begins (an upstream burn-in moves it).
            start = unique_dates[0] + timedelta(days=int(self.min_training_days))
            first_validation_index = next(
                (index for index, value in enumerate(unique_dates) if value >= start),
                len(unique_dates),
            )
        elif self.min_validation_date is None:
            first_validation_index = len(unique_dates) // 2
        else:
            requested = str(self.min_validation_date)
            first_validation_index = next(
                (index for index, value in enumerate(unique_dates) if str(value) >= requested),
                len(unique_dates),
            )
            if first_validation_index == 0:
                first_validation_index = len(unique_dates) // 2
        validation_dates = unique_dates[first_validation_index:]
        if len(validation_dates) < self.n_splits:
            raise ValueError("Date-atomic cross-validation has fewer validation dates than folds")
        return [
            [validation_dates[int(index)] for index in chunk]
            for chunk in np.array_split(np.arange(len(validation_dates)), self.n_splits)
        ]

    def _eligible(self, keyed):
        """The keyed rows a fold may fit on: kept by ``training_frame_filter``, with a label."""
        native = nw.to_native(keyed)
        if self.training_frame_filter is not None:
            native = self.training_frame_filter(native)
        return nw.from_native(native, eager_only=True).filter(~nw.col(self.target_column).is_null())

    def _validation_date_chunks(self, keyed) -> list[list[Any]]:
        """``_fit_date_chunks`` with one more fold start per declared late input (``late_input_features``)."""
        return self._with_late_input_starts(keyed, self._fit_date_chunks(keyed))

    def _with_late_input_starts(self, keyed, chunks: list[list[Any]]) -> list[list[Any]]:
        """Split the last fold at the middle of each declared late input's dated history, so a fold trains on it."""
        declared = [feature for feature in self.late_input_features if feature in keyed.columns]
        if not declared or not chunks:
            return chunks
        last = chunks[-1][0]
        added: dict[Any, list[str]] = {}
        for feature in declared:
            dates = sorted(
                keyed.filter(~nw.col(feature).is_null())[CV_DATE_KEY].unique().to_list()
            )
            # structural: two dated values put the first in the fold before the added start.
            if len(dates) < 2 or dates[0] < last:
                continue
            start = dates[len(dates) // 2]
            if start > last:
                added.setdefault(start, []).append(feature)
        if not added:
            return chunks
        for start, features in sorted(added.items()):
            print(f"fold start {start} appended so a fold trains on late input(s) {features}", flush=True)
        starts = [*(chunk[0] for chunk in chunks), *sorted(added)]
        days = [day for chunk in chunks for day in chunk]
        return [
            [day for day in days if day >= start and (end is None or day < end)]
            for start, end in zip(starts, [*starts[1:], None], strict=True)
        ]

    def _fit_date_chunks(self, keyed) -> list[list[Any]]:
        """Lay out folds over the dates a fold may actually fit on.

        With ``training_frame_filter``, fold boundaries follow the labelled
        rows it keeps, so a training scope that starts late never yields an
        empty fold. Every row is still predicted.
        """
        original_chunks = self._layout_date_chunks(keyed)
        if not self.prepared_fit_rows or self.training_frame_filter is None:
            return original_chunks
        eligible = self._eligible(keyed)
        # Preserve existing fold identities whenever their first fit has
        # eligible evidence. A fit-only scope must not silently move holdouts.
        if len(eligible) and eligible[CV_DATE_KEY].min() < original_chunks[0][0]:
            return original_chunks
        try:
            scoped_chunks = self._layout_date_chunks(eligible)
        except ValueError as error:
            raise ValueError(f"{error}. {self._eligible_rows_start(keyed)}") from error
        # The scope determines fit eligibility and, when needed, the initial
        # burn-in. Prediction coverage still includes all intervening and later
        # dates, including an unlabelled or excluded trailing season.
        all_dates = sorted(keyed[CV_DATE_KEY].unique().to_list())
        starts = [chunk[0] for chunk in scoped_chunks]
        return [
            [
                day
                for day in all_dates
                if day >= start and (index + 1 == len(starts) or day < starts[index + 1])
            ]
            for index, start in enumerate(starts)
        ]

    def _eligible_rows_start(self, keyed) -> str:
        """Where each step of fit eligibility first has rows: a late start names the step that removed
        the earlier rows (the training frame filter or an unlabelled target), never "no data"."""
        native = nw.to_native(keyed)
        scoped = nw.from_native(
            native if self.training_frame_filter is None else self.training_frame_filter(native),
            eager_only=True,
        )
        labelled = scoped.filter(~nw.col(self.target_column).is_null())

        def first(frame) -> str:
            return "none" if len(frame) == 0 else str(frame[CV_DATE_KEY].min())

        return (
            f"The input rows start {first(keyed)}; after the training_frame_filter they start {first(scoped)}; "
            f"with {self.target_column!r} labelled they start {first(labelled)}"
        )

    def _require_trained_features(self, keyed, last_validation_start) -> None:
        """Every feature has a value in the last fold's training rows.

        An input that starts later than every fold's training data (e.g. a
        rating with values only from the last validation stretch) is dropped by
        each fold's model: its out-of-fold predictions, and everything trained
        on them, never use it while the final model does.
        """
        features = [feature for feature in self._get_features(keyed) if feature in keyed.columns]
        # A declared late input with no value anywhere in the frame (a window before it was recorded) is used by no
        # fit on this frame, the full fit included: nothing to refuse. With values, its own fold start applies.
        absent = {
            feature
            for feature in self.late_input_features
            if feature in features and keyed[feature].null_count() == len(keyed)
        }
        features = [feature for feature in features if feature not in absent]
        training = keyed.filter(nw.col(CV_DATE_KEY) < last_validation_start)
        if not features or len(training) == 0:
            return
        nulls = training.select(nw.col(feature).null_count() for feature in features).row(0)
        unseen = [
            feature
            for feature, count in zip(features, nulls, strict=True)
            if count == len(training)
        ]
        if unseen:
            raise ValueError(
                f"Cross-validation never trains on {unseen}: they have no value before the last fold "
                f"({last_validation_start}). Declare folds (cv_n_splits) so a fold trains on them."
            )

    def _with_date_keys(self, df):
        expressions = [_calendar_date_expression(df, self.date_column_name, alias=CV_DATE_KEY)]
        if self.label_available_at_column_name is not None:
            expressions.append(
                _calendar_date_expression(
                    df, self.label_available_at_column_name, alias=CV_LABEL_AVAILABLE_KEY
                )
            )
        return df.with_columns(*expressions)

    def _drop_date_keys(self, df):
        columns = [CV_DATE_KEY]
        if CV_LABEL_AVAILABLE_KEY in df.columns:
            columns.append(CV_LABEL_AVAILABLE_KEY)
        return df.drop(columns)

    def _ordered_keys(self, keyed):
        """The fold keys with each row's position, sorted by date and match: folds gather rows by this permutation,
        so no sorted copy of every column is held."""
        key_columns = [
            column
            for column in (CV_DATE_KEY, CV_LABEL_AVAILABLE_KEY, self.match_id_column_name)
            if column in keyed.columns
        ]
        return (
            keyed.select(key_columns)
            .with_row_index(CV_ROW_KEY)
            .sort([CV_DATE_KEY, self.match_id_column_name])
        )

    def _fold_rows(self, keyed, ordered, fold_dates):
        """A fold's training rows (without date keys) and its validation rows' fold-key selection."""
        validation_start = fold_dates[0]
        validation_end = fold_dates[-1]
        training_filter = nw.col(CV_DATE_KEY) < validation_start
        if self.label_available_at_column_name is not None:
            training_filter = training_filter & (nw.col(CV_LABEL_AVAILABLE_KEY) < validation_start)
        train_df = self._drop_date_keys(_take(keyed, ordered.filter(training_filter)[CV_ROW_KEY]))
        validation_rows = ordered.filter(
            (nw.col(CV_DATE_KEY) >= validation_start) & (nw.col(CV_DATE_KEY) <= validation_end)
        )
        if len(train_df) == 0:
            raise ValueError("Date-atomic cross-validation training data is empty")
        if len(validation_rows) == 0:
            raise ValueError("Date-atomic cross-validation validation data is empty")
        return train_df, validation_rows

    @nw.narwhalify
    def fold_starts(self, df) -> list[Any]:
        """First validation date of every fold: each fold trains on the rows before it."""
        return [chunk[0] for chunk in self._validation_date_chunks(self._with_date_keys(df))]

    @nw.narwhalify
    def validate_input_contract(self, df) -> None:
        """Fail before model search when chronological folds are impossible."""
        self._validation_date_chunks(self._with_date_keys(df))

    # Fitting.

    def prepare_fit_frame(self, train_df):
        """The rows a fold's estimator is fitted on (in the caller's process, in fold order)."""
        if not self.prepared_fit_rows:
            return train_df
        native = nw.to_native(train_df, pass_through=True)
        if self.training_frame_filter is not None:
            native = self.training_frame_filter(native)
        native = nw.to_native(
            nw.from_native(native, eager_only=True).filter(~nw.col(self.target_column).is_null())
        )
        if len(native) == 0:
            raise ValueError("Cross-validation fold has no eligible labeled training rows")
        if self.training_row_sampler is not None:
            native = self.training_row_sampler(native)
        if self.fit_frame_transform is not None:
            native = self.fit_frame_transform(native)
        return native

    def fit_prepared(self, est, frame) -> None:
        """Fit ``est`` on a fold's prepared rows."""
        if self.fit_function is not None:
            self.fit_function(
                est,
                nw.to_native(frame, pass_through=True),
                self.target_column,
                self._get_features(frame),
            )
            return
        if not isinstance(frame, pl.DataFrame):
            frame = nw.from_native(frame, eager_only=True)
        MatchKFoldCrossValidator._fit_estimator(self, est, frame)

    def _fit_estimator(self, est, train_df) -> None:
        self.fit_prepared(est, self.prepare_fit_frame(train_df))

    def fit_frames(self, df):
        """``(fold index, first validation date, prepared native fit rows)`` of every fold the cross-validation
        fits, in fold order, with no estimator fitted: the rows each fold's fit sees."""
        keyed = self._with_date_keys(nw.from_native(df, eager_only=True))
        ordered = self._ordered_keys(keyed)
        chunks = self._validation_date_chunks(keyed)
        for index, fold_dates in enumerate(chunks):
            if self.last_fold_only and index < len(chunks) - 1:
                continue
            train_df, _ = self._fold_rows(keyed, ordered, fold_dates)
            yield index, fold_dates[0], self.prepare_fit_frame(train_df)

    # Predicting.

    def _predict_smart(self, est, df):
        """A fold's predictions of ``df``: ``predict_function``'s, when given, around the plain prediction."""
        if self.predict_function is None:
            return super()._predict_smart(est, df)
        return self.predict_function(super()._predict_smart, est, df, self._get_features(df))

    def _predicted_parts(
        self, estimator, keyed, selection, is_validation: bool, burn_in: bool = False
    ):
        """Predict the keyed rows at ``selection``'s positions in match-bounded parts.

        ``selection`` is in fold order; each part gathers at most about
        ``PREDICT_CHUNK_ROWS`` rows and never splits a match, so no frame of
        the whole selection is built and parts concatenate to the full result.
        Validation rows read ``validation_inputs`` when it is given.
        """
        if is_validation and self.validation_inputs is not None:
            native = nw.to_native(keyed)
            if not isinstance(native, pl.DataFrame):
                raise TypeError("validation_inputs needs a polars frame")
            swapped, covered = self.validation_inputs(native)
            chosen = nw.to_native(selection)
            kept = chosen.filter(pl.Series(covered).gather(chosen[CV_ROW_KEY]))
            if kept.is_empty():
                return
            keyed = nw.from_native(swapped, eager_only=True)
            selection = nw.from_native(kept, eager_only=True)
        match_ids = nw.to_native(selection[self.match_id_column_name])
        bounds = [0]
        if len(selection) > PREDICT_CHUNK_ROWS and isinstance(match_ids, pl.Series):
            starts = np.flatnonzero(np.r_[True, (match_ids[1:] != match_ids[:-1]).to_numpy()])
            for start in starts:
                if start - bounds[-1] >= PREDICT_CHUNK_ROWS:
                    bounds.append(int(start))
        bounds.append(len(selection))
        positions = selection[CV_ROW_KEY]
        for begin, end in zip(bounds[:-1], bounds[1:], strict=True):
            rows = self._drop_date_keys(_take(keyed, positions[begin:end]))
            yield self._predict_smart(estimator, rows).with_columns(
                nw.lit(is_validation).alias("is_validation"),
                nw.lit(burn_in).alias(CV_BURN_IN_COLUMN),
            )

    @nw.narwhalify
    def generate_validation_df(
        self,
        df,
        add_training_predictions: bool = False,
        fold_callback: Callable[[Any, int], None] | None = None,
    ):
        # Sort only the fold keys and gather each fold by that permutation: the
        # rows and their order are those of the sorted frame, without holding a
        # sorted copy of every column (it doubled peak memory on 10M-row tables).
        keyed = self._with_date_keys(df)
        ordered = self._ordered_keys(keyed)
        date_chunks = self._validation_date_chunks(keyed)
        self._require_trained_features(keyed, date_chunks[-1][0])
        spill = len(keyed) >= DISK_SPILL_THRESHOLD
        offload = (
            FoldOffload.create(self, self.fold_workers, keyed, ordered, date_chunks, spill)
            if self.fold_workers is not None
            and fold_callback is None
            and isinstance(nw.to_native(keyed), pl.DataFrame)
            else None
        )
        results = []
        if self.keep_fold_fits:
            self.fold_fits: list[tuple[Any, Any]] = []
        spilled_paths: list[Path] = []
        temporary_directory = TemporaryDirectory(prefix="date_atomic_cv_") if spill else None
        added_training_predictions = False
        try:
            for fold_index, fold_dates in enumerate(date_chunks):
                if self.last_fold_only and fold_index < len(date_chunks) - 1:
                    continue
                if (
                    self.fit_only_fold_indices is not None
                    and fold_index not in self.fit_only_fold_indices
                ):
                    if self.keep_fold_fits:
                        self.fold_fits.append((fold_dates[0], None))
                    continue
                if offload is not None and offload.launched:
                    # This and every later fold were handed to the workers.
                    break
                train_df, validation_rows = self._fold_rows(keyed, ordered, fold_dates)
                _memory_checkpoint(
                    f"CV fold {fold_index} rows gathered train={len(train_df)} columns={len(train_df.columns)}"
                )

                estimator = copy.deepcopy(self.estimator)
                fit_frame = self.prepare_fit_frame(train_df)
                del train_df
                _memory_checkpoint(f"CV fold {fold_index} fit frame prepared rows={len(fit_frame)}")
                if offload is not None:
                    offload.arm(fold_index)
                self.fit_prepared(estimator, fit_frame)
                del fit_frame
                if self.keep_fold_fits:
                    self.fold_fits.append((fold_dates[0], estimator))
                _memory_checkpoint(f"CV fold {fold_index} fitted")
                if self.fit_only_fold_indices is not None:
                    logger.info("CV fold %d fitted (fit_only_fold_indices)", fold_index)
                    del estimator
                    continue
                if offload is not None:
                    offload.settle()
                validation_start = fold_dates[0]
                if add_training_predictions and not added_training_predictions:
                    # Label availability controls fitting, never publication
                    # coverage. Score every pre-validation row, including rows
                    # whose delayed labels were correctly excluded from fit.
                    training_rows = ordered.filter(nw.col(CV_DATE_KEY) < validation_start)
                    for part_index, part in enumerate(
                        self._predicted_parts(estimator, keyed, training_rows, False)
                    ):
                        if temporary_directory is None:
                            results.append(part)
                        else:
                            path = (
                                Path(temporary_directory.name)
                                / f"train-{fold_index}-{part_index}.parquet"
                            )
                            _write_fold(part, path)
                            spilled_paths.append(path)
                    added_training_predictions = True
                # The first validation fold's model saw only the opening stretch of
                # history: its out-of-fold rows are valid predictions but are never
                # scored (scored_out_of_fold).
                parts = self._predicted_parts(
                    estimator,
                    keyed,
                    validation_rows,
                    True,
                    burn_in=fold_index == 0 and len(date_chunks) > 1 and not self.last_fold_only,
                )
                if fold_callback is not None or temporary_directory is None:
                    predicted = nw.concat(list(parts))
                    if fold_callback is not None:
                        fold_callback(predicted, fold_index)
                    parts = [predicted]
                for part_index, part in enumerate(parts):
                    if temporary_directory is None:
                        results.append(part)
                    else:
                        path = (
                            Path(temporary_directory.name)
                            / f"validation-{fold_index}-{part_index}.parquet"
                        )
                        _write_fold(part, path)
                        spilled_paths.append(path)
                del estimator
                _memory_checkpoint(f"CV fold {fold_index} predicted")
            if offload is not None and offload.launched:
                for path in offload.outputs():
                    if temporary_directory is None:
                        results.append(nw.from_native(pl.read_ipc(path), eager_only=True))
                    else:
                        spilled_paths.append(Path(path))

            if self.fit_only_fold_indices is not None:
                return keyed.head(0)
            if temporary_directory is None:
                return nw.concat(results)
            combined = pl.concat(
                [pl.read_parquet(path) for path in spilled_paths],
                how="vertical_relaxed",
            )
            if isinstance(nw.to_native(keyed), pd.DataFrame):
                return nw.from_native(combined.to_pandas(), eager_only=True)
            return nw.from_native(combined, eager_only=True)
        finally:
            if offload is not None:
                offload.close()
            if temporary_directory is not None:
                temporary_directory.cleanup()


_FrameT = TypeVar("_FrameT", pl.DataFrame, pl.LazyFrame)


def fold_coverage(
    predictions: pl.DataFrame, starts: Sequence[Any], column: str, *, skip_burn_in: bool = False
) -> tuple[list[Any], list[str], list[Any]]:
    """``(judged, empty, days)``: the fold starts judged, those of them whose fold (from its start to the next
    start) holds no out-of-fold row of ``predictions``, and the out-of-fold dates. A row is out of fold when it is
    marked ``is_validation`` or is the burn-in fold's (``CV_BURN_IN_COLUMN``); a frame without ``is_validation``
    (scored out-of-fold rows only) is out of fold throughout. ``skip_burn_in``: the first of several folds is not
    judged (its rows are never scored, so a scored out-of-fold output holds none of them)."""
    starts = [
        start if isinstance(start, date) else date.fromisoformat(str(start)[:10])
        for start in starts
    ]
    judged = starts[1:] if skip_burn_in and len(starts) > 1 else starts
    rows = predictions
    if "is_validation" in rows.columns:
        out_of_fold = pl.col("is_validation")
        if CV_BURN_IN_COLUMN in rows.columns:
            # The burn-in fold's rows are out of fold too, though its scoring leaves them unmarked
            # (``scored_out_of_fold``).
            out_of_fold = out_of_fold | pl.col(CV_BURN_IN_COLUMN).fill_null(False)
        rows = rows.filter(out_of_fold)
    values = rows.get_column(column).unique()
    if values.dtype == pl.String:
        values = values.str.slice(0, 10).str.to_date()
    elif isinstance(values.dtype, pl.Datetime):
        values = values.dt.date()
    days = values.drop_nulls().sort().to_list()
    empty = []
    for index, start in enumerate(starts):
        if start not in judged:
            continue
        end = starts[index + 1] if index + 1 < len(starts) else None
        if not any(start <= day and (end is None or day < end) for day in days):
            empty.append(str(start))
    return judged, empty, days


def scored_out_of_fold(frame: _FrameT) -> _FrameT:
    """The frame with only scored out-of-fold rows marked ``is_validation``.

    The first validation fold is a burn-in: its model was fitted on the opening
    stretch of history only, so every metric leaves it out. Its rows stay
    out-of-fold predictions for downstream joins.
    """
    columns = frame.collect_schema().names() if isinstance(frame, pl.LazyFrame) else frame.columns
    if CV_BURN_IN_COLUMN not in columns or "is_validation" not in columns:
        return frame
    return frame.with_columns(pl.col("is_validation") & ~pl.col(CV_BURN_IN_COLUMN).fill_null(False))
