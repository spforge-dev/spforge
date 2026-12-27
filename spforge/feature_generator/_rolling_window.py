from typing import Literal

import narwhals.stable.v2 as nw
import numpy as np
from narwhals.typing import IntoFrameT
from numba import njit

from spforge.data_structures import ColumnNames
from spforge.feature_generator._base import LagGenerator
from spforge.feature_generator._utils import (
    future_lag_transformations_wrapper,
    future_validator,
    historical_lag_transformations_wrapper,
    numeric_null_literal,
    required_lag_column_names,
    transformation_validator,
    with_row_index_compatible,
)


@njit(cache=True)
def _sum_prior_window(
    terms: np.ndarray, group_rows: np.ndarray, window: int, dropped: np.ndarray
) -> np.ndarray:
    result = np.zeros_like(terms)
    if window <= 0:
        return result
    capacity = 1
    while capacity < window:
        capacity *= 2
    tree = np.zeros((capacity * 2, terms.shape[1]))
    cursor = 0
    for row in range(len(terms)):
        if group_rows[row] == 1:
            tree[:] = 0
            # A term's place in the ring, and with it the order a window is added up in, is its
            # number among all its group's events, those no longer retained (``dropped``) included.
            cursor = dropped[row] % window
        result[row] = tree[1]
        leaf = capacity + cursor
        tree[leaf] = terms[row]
        parent = leaf // 2
        while parent:
            for column in range(terms.shape[1]):
                tree[parent, column] = tree[parent * 2, column] + tree[parent * 2 + 1, column]
            parent //= 2
        cursor = (cursor + 1) % window
    return result


class RollingWindowTransformer(LagGenerator):
    """
    Calculates the rolling mean for a list of features over a window of matches.
    Rolling Mean Values are also shifted by one match to avoid data leakage.

    Use .generate_historical() to generate rolling mean for historical data.
        The historical data is stored as instance-variables after calling .generate_historical()
    Use .generate_future() to generate rolling mean for future data after having called .generate_historical()
    """

    # By entity, how many of its events came before the first retained one. Not saved: a loaded state
    # numbers its events from there, which adds a window up in another order (equal but for rounding).
    _dropped_events: IntoFrameT | None = None

    def __init__(
        self,
        features: list[str],
        window: int,
        granularity: list[str] | str,
        add_opponent: bool = False,
        scale_by_participation_weight: bool = False,
        min_periods: int = 1,
        are_estimator_features=True,
        prefix: str = "rolling_mean",
        aggregation: Literal["mean", "sum", "var"] = "mean",
        group_to_granularity: list[str] | None = None,
        unique_constraint: list[str] | None = None,
        match_id_column: str | None = None,
        update_column: str | None = None,
        weight_group_rows: bool = False,
        exact_group_reductions: bool = False,
    ):
        """
        :param exact_group_reductions: Group sums and means (events aggregated to ``group_to_granularity``,
            opponent means, the saved window state) are correctly rounded and independent of row order, and an
            entity's rows at one event are ordered by ``unique_constraint``, so the same rows give bit-identical
            output and state on every run and engine. Default False (the dataframe engine's own reductions).
        :param weight_group_rows: With ``group_to_granularity``, weight each grouped event by its number of input
            rows, so the window's mean is the mean over the rows of its events (the rows' sum over their count)
            instead of each event's mean counting once. Default False (each event counts once).
        :param features:   Features to create rolling mean for
        :param window: Window size for rolling mean.
            If 10 will calculate rolling mean over the prior 10 observations
        :param min_periods: Minimum number of observations in window required to have a non-null result
        :param granularity: Columns to group by before rolling mean. E.g. player_id or [player_id, position].
             In the latter case it will get the rolling mean for each player_id and position combination.
             Defaults to player_id
        :param add_opponent: If True, will add new columns containing rolling mean for the opponent team.
        :param are_estimator_features: If True, the features will be added to the estimator features.
            If false, it makes it possible for the outer layer (Pipeline) to exclude these features from the estimator.
        :param prefix: Prefix for the new rolling mean columns
        """
        if prefix == "rolling_mean":
            prefix = (
                "rolling_mean"
                if aggregation == "mean"
                else "rolling_sum"
                if aggregation == "sum"
                else "rolling_var"
            )
        super().__init__(
            features=features,
            add_opponent=add_opponent,
            iterations=[window],
            prefix=prefix,
            granularity=granularity,
            are_estimator_features=are_estimator_features,
            unique_constraint=unique_constraint,
            group_to_granularity=group_to_granularity,
            update_column=update_column,
            match_id_column=match_id_column,
        )
        self.aggregation = aggregation
        self.scale_by_participation_weight = scale_by_participation_weight
        if self.aggregation == "var" and self.scale_by_participation_weight:
            raise NotImplementedError(
                "Rolling variance with participation weight is not implemented yet."
            )
        self.window = window
        self.min_periods = min_periods
        self._future_state_df = None
        self.weight_group_rows = weight_group_rows
        self.exact_group_reductions = exact_group_reductions
        if weight_group_rows:
            if scale_by_participation_weight or aggregation == "var":
                raise NotImplementedError(
                    "weight_group_rows combines with neither a participation weight nor a variance."
                )
            if not self._aggregates_to_group_granularity():
                raise ValueError(
                    "weight_group_rows needs group_to_granularity events finer than unique_constraint."
                )

    @nw.narwhalify
    @historical_lag_transformations_wrapper
    @required_lag_column_names
    @transformation_validator
    def _fit_transform(self, df: IntoFrameT, column_names: ColumnNames | None = None) -> IntoFrameT:
        """
        Generates rolling mean for historical data
        Stored the historical data as instance-variables so it's possible to generate future data afterwards

        :param df: Historical data
        :param column_names: Column names
        """

        grouped = self._maybe_group(df)
        if self.column_names:
            grouped_with_feats = self._fit_touched_entities(
                grouped, "_future_state_df", lambda: self._fit_batch(grouped)
            )
            df = self._merge_into_input_df(
                df=df,
                concat_df=grouped_with_feats,
            )

        else:
            join_on_cols = (
                self.group_to_granularity
                if self.group_to_granularity
                else [*self.granularity, self.update_column]
            )
            grouped_with_feats = self._generate_features(grouped).sort("__row_index")
            df = df.join(
                grouped_with_feats.select([*join_on_cols, *self.features_out]),
                on=join_on_cols,
                how="left",
            ).unique("__row_index")

        return self._post_features_generated(df)

    @nw.narwhalify
    @future_lag_transformations_wrapper
    @future_validator
    @transformation_validator
    def _transform_future(self, df: IntoFrameT) -> IntoFrameT:
        """
        Generates rolling mean for future data
        Assumes that .generate_historical() has been called before
        Regardless of the scheduled data of the future match, all future matches are perceived as being played in the same date.
        That is to ensure that a team's 2nd future match has the same rolling means as the 1st future match.
        :param df: Future data
        """
        return self._future_transform_from_state(df)

    def _future_transform_from_state(self, df: IntoFrameT) -> IntoFrameT:
        if self._future_state_df is None:
            raise ValueError(
                "No stored rolling state found. Call fit_transform() before future_transform()."
            )

        for granularity_col in self.granularity:
            if granularity_col not in df.columns:
                raise ValueError(
                    f"Granularity column '{granularity_col}' not found in future dataframe "
                    f"for {self.__class__.__name__}(id={id(self)})."
                )

        history = self._history_without_requested_updates(df)
        state = self._future_state_df if history is None else self._window_state(history)
        state_df = self._align_backend(df, nw.from_native(state))
        joined_df = df.join(state_df, on=self.granularity, how="left")
        return self._post_features_generated(joined_df)

    def _fit_batch(self, grouped: IntoFrameT) -> IntoFrameT:
        self._store_df(grouped_df=grouped)
        features = self._generate_features(grouped)
        # Trim only after the batch's predictors used pre-batch evidence.
        self._retain_last_events(self.window)
        self._store_future_state()
        return features

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("_dropped_events", None)
        return state

    def _note_retained(self, retained: IntoFrameT, count: int) -> None:
        first = retained.filter(
            (nw.col("__row_num") == 1)
            | (nw.col("__group_size") - nw.col("__row_num") == count - 1)
        ).select([*self.granularity, nw.col("__row_num").cast(nw.Int64).alias("__more")])
        dropped = nw.col("__more") - 1
        if self._dropped_events is not None:
            earlier = nw.from_native(self._dropped_events)
            first = first.join(earlier, on=self.granularity, how="left")
            dropped = dropped + nw.col("__dropped").fill_null(0)
            others = earlier.join(first.select(self.granularity), on=self.granularity, how="anti")
        counted = first.select([*self.granularity, dropped.alias("__dropped")]).filter(
            nw.col("__dropped") > 0
        )
        if self._dropped_events is not None:
            counted = nw.concat([others, counted])
        self._dropped_events = counted.to_native()

    def _store_future_state(self) -> None:
        """Persist post-final window statistics from the retained final events."""
        if self._df is None:
            self._future_state_df = None
            return
        self._future_state_df = self._window_state(nw.from_native(self._df))

    def _window_state(self, history: IntoFrameT) -> IntoFrameT:
        """Window statistics of each entity's final ``window`` events."""
        history_df = self._last_events(history, self.window)
        terms = self._window_terms()
        aggregated = (
            history_df.with_columns(self._term_columns(terms))
            .group_by(self.granularity)
            .agg(
                [
                    nw.col(column).sum()
                    for feature_terms in terms.values()
                    for column, _ in feature_terms.values()
                ]
            )
        )
        if self.exact_group_reductions:
            from spforge.utils import exact_group_agg  # noqa: PLC0415

            aggregated = exact_group_agg(
                history_df.with_columns(self._term_columns(terms)),
                self.granularity,
                {
                    column: "sum"
                    for feature_terms in terms.values()
                    for column, _ in feature_terms.values()
                },
            )
        return (
            aggregated.with_columns(
                [
                    self._window_statistic(
                        feature,
                        {name: nw.col(column) for name, (column, _) in terms[feature].items()},
                        aggregated,
                    )
                    for feature in self.features
                ]
            )
            .select(
                [*self.granularity, *[f"{self.prefix}_{f}{self.window}" for f in self.features]]
            )
            .to_native()
        )

    def _window_terms(self) -> dict[str, dict[str, tuple[str, nw.Expr]]]:
        """Per-event additive window terms; unknown labels contribute nothing.

        A label is known when it is non-null; a weighted label additionally
        needs measured positive exposure, so an unknown label's exposure never
        enters the denominator.
        """
        terms = {}
        for index, feature in enumerate(self.features):
            label = nw.col(feature).cast(nw.Float64)
            known = ~label.is_null()
            if self.scale_by_participation_weight:
                weight = nw.col(self.column_names.participation_weight).cast(nw.Float64)
                known = known & ~weight.is_null() & (weight > 0)
            else:
                weight = nw.lit(1.0)
            if self.weight_group_rows:
                weight = nw.col("__group_rows").cast(nw.Float64)
                known = known & ~weight.is_null() & (weight > 0)
            known = known.fill_null(False)
            terms[feature] = {
                "count": (f"__window_count{index}", nw.when(known).then(1).otherwise(0)),
                "sum": (f"__window_sum{index}", nw.when(known).then(label * weight).otherwise(0.0)),
                "weight": (f"__window_weight{index}", nw.when(known).then(weight).otherwise(0.0)),
            }
            if self.aggregation == "var":
                terms[feature]["sumsq"] = (
                    f"__window_sumsq{index}",
                    nw.when(known).then(label * label).otherwise(0.0),
                )
        return terms

    @staticmethod
    def _term_columns(terms: dict[str, dict[str, tuple[str, nw.Expr]]]) -> list[nw.Expr]:
        return [
            expression.alias(column)
            for feature_terms in terms.values()
            for column, expression in feature_terms.values()
        ]

    def _window_statistic(
        self, feature: str, window: dict[str, nw.Expr], df: IntoFrameT
    ) -> nw.Expr:
        count = window["count"]
        supported = count >= self.min_periods
        if self.aggregation == "sum":
            value = nw.when(supported).then(window["sum"])
        elif self.aggregation == "mean":
            value = nw.when(supported & (window["weight"] > 0)).then(
                window["sum"] / window["weight"]
            )
        else:
            value = nw.when(supported & (count > 1)).then(
                (window["sumsq"] - window["sum"] * window["sum"] / count) / (count - 1)
            )
        return self._float_output(value, f"{self.prefix}_{feature}{self.window}", df)

    def _feature_window_descriptors(self) -> list[str]:
        return [f"{feature}[window={self.window}]" for feature in self.features]

    def _generate_features(self, df: IntoFrameT) -> IntoFrameT:
        dated = bool(self.column_names and self._df is not None)
        if dated:
            concat_df = self._concat_with_stored()
            order_by = self._event_order_columns(concat_df)
        else:
            concat_df = df
            if "__row_index" not in concat_df.columns:
                concat_df = with_row_index_compatible(concat_df, "__row_index")
            order_by = ["__row_index"]
        concat_df = concat_df.sort(order_by)

        terms = self._window_terms()
        concat_df = concat_df.with_columns(self._term_columns(terms))
        # Group once, then sum only each window's actual prior terms. Repeating
        # an ordered group shift for every lag sorts the same history hundreds
        # of times. A ring's sum tree recomputes from its current terms without
        # subtracting cumulative sums: logarithmic updates, exact empty zeros.
        grouped = with_row_index_compatible(concat_df, "__window_order")
        if dated and self._dropped_events is not None:
            grouped = grouped.join(
                nw.from_native(self._dropped_events), on=self.granularity, how="left"
            ).with_columns(nw.col("__dropped").fill_null(0))
        grouped = grouped.sort([*self.granularity, *order_by])
        dropped = (
            grouped["__dropped"].to_numpy().astype(np.int64)
            if "__dropped" in grouped.columns
            else np.zeros(len(grouped), dtype=np.int64)
        )
        term_columns = [
            column for feature_terms in terms.values() for column, _ in feature_terms.values()
        ]
        group_rows = (
            grouped.select(nw.col(order_by[0]).cum_count().over(self.granularity))
            .to_numpy()
            .ravel()
        )
        sums = _sum_prior_window(
            grouped.select(nw.col(term_columns).cast(nw.Float64)).to_numpy(),
            group_rows,
            self.window,
            dropped,
        )
        grouped = grouped.with_columns(
            [
                nw.new_series(f"{column}_in_window", sums[:, index], backend=grouped.implementation)
                for index, column in enumerate(term_columns)
            ]
        )
        concat_df = grouped.sort("__window_order").drop("__window_order", "__dropped", strict=False)
        windows = {}
        for feature, feature_terms in terms.items():
            windows[feature] = {}
            for name, (column, _) in feature_terms.items():
                windows[feature][name] = nw.col(f"{column}_in_window")
        concat_df = concat_df.with_columns(
            [
                self._window_statistic(feature, windows[feature], concat_df)
                for feature in self.features
            ]
        )
        if dated:
            concat_df = self._as_of_event_timestamp(concat_df, self._entity_features_out, order_by)
        return concat_df

    def _float_output(self, expr: nw.Expr, alias: str, df: IntoFrameT) -> nw.Expr:
        return expr.otherwise(numeric_null_literal(df)).cast(nw.Float64).alias(alias)

    def reset(self) -> "RollingWindowTransformer":
        super().reset()
        self._future_state_df = None
        self.__dict__.pop("_dropped_events", None)
        return self
