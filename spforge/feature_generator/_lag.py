import narwhals.stable.v2 as nw
import pandas as pd
from narwhals.typing import IntoFrameT

from spforge.data_structures import ColumnNames
from spforge.feature_generator._base import LagGenerator
from spforge.feature_generator._utils import (
    future_lag_transformations_wrapper,
    future_validator,
    historical_lag_transformations_wrapper,
    required_lag_column_names,
    transformation_validator,
    with_row_index_compatible,
)

_MISSING_STATE_MSG = "No stored lag state found. Call fit_transform() before future_transform()."


class LagTransformer(LagGenerator):
    """Lag numeric observations or preserve declared atomic categorical/temporal labels.

    Numeric history retains the shared Float64 output contract. Nonnumeric
    observations retain their dtype and cannot be averaged across conflicting
    labels or used in opponent means.
    """

    def __init__(
        self,
        features: list[str],
        lag_length: int,
        granularity: list[str],
        future_lag: bool = False,
        prefix: str = "lag",
        add_opponent: bool = False,
        column_names: ColumnNames | None = None,
        group_to_granularity: list[str] | None = None,
        unique_constraint: list[str] | None = None,
        update_column: str | None = None,
        match_id_column: str | None = None,
        exact_group_reductions: bool = False,
    ):
        """
        :param exact_group_reductions: Group means (events aggregated to ``group_to_granularity``, opponent
            means) are correctly rounded and independent of row order, and an entity's rows at one event are
            ordered by ``unique_constraint``. Default False (the dataframe engine's own reductions).
        """
        super().__init__(
            features=features,
            add_opponent=add_opponent,
            prefix=prefix,
            iterations=[i for i in range(1, lag_length + 1)],
            granularity=granularity,
            column_names=column_names,
            unique_constraint=unique_constraint,
            group_to_granularity=group_to_granularity,
            update_column=update_column,
            match_id_column=match_id_column,
        )
        self.lag_length = lag_length
        self.exact_group_reductions = exact_group_reductions
        self.future_lag = future_lag
        self._df = None
        self._future_state_df = None

    def _cast_history_features(self, df: IntoFrameT) -> IntoFrameT:
        numeric = []
        nullable = {}
        for feature in self.features:
            if feature not in df.columns:
                continue
            dtype = df.schema[feature]
            if dtype.is_numeric():
                numeric.append(feature)
            elif not isinstance(
                dtype,
                (nw.String, nw.Categorical, nw.Enum, nw.Boolean, nw.Date, nw.Datetime, nw.Duration),
            ):
                raise ValueError(f"Lag feature {feature!r} requires an atomic dtype, not {dtype}")
            elif self.add_opponent:
                raise ValueError(f"Nonnumeric lag feature {feature!r} has no opponent mean")
            elif dtype == nw.String:
                nullable[feature] = pd.StringDtype()
            elif dtype == nw.Boolean:
                nullable[feature] = pd.BooleanDtype()
        df = df.with_columns([nw.col(feature).cast(nw.Float64) for feature in numeric])
        native = nw.to_native(df)
        if isinstance(native, pd.DataFrame):
            for feature in self.features:
                if feature not in native.columns:
                    continue
                dtype = native[feature].dtype
                if isinstance(dtype, pd.CategoricalDtype) and (
                    dtype.categories.empty
                    or all(isinstance(value, str) for value in dtype.categories)
                ):
                    # An empty categorical vocabulary is still a typed label
                    # domain, not an untyped Null Arrow array. Preserve that
                    # domain without adding a fictitious category/observation.
                    nullable[feature] = pd.CategoricalDtype(
                        categories=pd.Index(dtype.categories, dtype="string"), ordered=dtype.ordered
                    )
        if nullable and isinstance(native, pd.DataFrame):
            # Object strings/all-null shifted columns have no persisted dtype;
            # nullable pandas types preserve labels and unknowns without
            # converting None into the literal string "None".
            df = nw.from_native(native.astype(nullable))
        return df

    def _concat_history_frames(self, frames: list[IntoFrameT]) -> IntoFrameT:
        """Append label history only under one declared label type.

        Open (unordered) pandas categoricals with the same category type grow
        their vocabulary. Any other change, including a different closed
        domain (ordered categorical/Enum), is a different label type: there is
        no correct merged order, so it fails instead of coercing labels.
        """
        native = [nw.to_native(frame) for frame in frames]
        union = {}
        for feature in self.features:
            dtypes = [
                frame[feature].dtype if isinstance(frame, pd.DataFrame) else frame.schema[feature]
                for frame in native
                if feature in frame.columns
            ]
            if not dtypes or all(
                nw.from_native(frame).schema[feature].is_numeric()
                for frame in native
                if feature in frame.columns
            ):
                continue
            open_categoricals = (
                all(
                    isinstance(dtype, pd.CategoricalDtype) and not dtype.ordered for dtype in dtypes
                )
                and len({dtype.categories.dtype for dtype in dtypes}) == 1
            )
            if open_categoricals:
                union[feature] = pd.api.types.union_categoricals(
                    [frame[feature] for frame in native if feature in frame.columns]
                ).dtype
            elif any(dtype != dtypes[0] for dtype in dtypes[1:]):
                raise ValueError(
                    f"Lag feature {feature!r} label type changed across fits "
                    f"({dtypes[0]} vs {next(d for d in dtypes if d != dtypes[0])}); "
                    "rebuild the history with one declared label type"
                )
        if union:
            frames = [
                nw.from_native(
                    frame.astype(
                        {
                            column: dtype
                            for column, dtype in union.items()
                            if column in frame.columns
                        }
                    )
                )
                for frame in native
            ]
        return super()._concat_history_frames(frames)

    def _group_to_granularity_level(
        self, df: IntoFrameT, sort_col, additional_cols: list[str] | None = None
    ) -> IntoFrameT:
        labels = [
            feature
            for feature in self.features
            if feature in df.columns and not df.schema[feature].is_numeric()
        ]
        if not labels or not self._aggregates_to_group_granularity():
            return super()._group_to_granularity_level(
                df, sort_col=sort_col, additional_cols=additional_cols
            )
        grouped = super()._group_to_granularity_level(
            df.drop(labels), sort_col=sort_col, additional_cols=additional_cols
        )
        keys = list(
            dict.fromkeys(
                [*self.group_to_granularity, *((self.update_column,) if self.update_column else ())]
            )
        )
        for label in labels:
            # A null label is a missing observation, not a disagreeing value:
            # the event's label is its consistent observed (non-null) value.
            observed = df.filter(~nw.col(label).is_null()).select([*keys, label]).unique()
            conflicts = observed.group_by(keys).agg(nw.len().alias("__labels"))
            conflicts = conflicts.filter(nw.col("__labels") > 1)
            if len(conflicts):
                raise ValueError(
                    "Nonnumeric lag observations disagree within the declared event grain"
                )
            grouped = grouped.join(observed, on=keys, how="left")
        return grouped.sort(sort_col)

    @nw.narwhalify
    @historical_lag_transformations_wrapper
    @required_lag_column_names
    @transformation_validator
    def _fit_transform(self, df: IntoFrameT, column_names: ColumnNames | None = None) -> IntoFrameT:
        grouped = self._maybe_group(df)
        if self.column_names:
            df_with_feats = self._fit_touched_entities(
                grouped, "_future_state_df", lambda: self._fit_batch(grouped)
            )
            df = self._merge_into_input_df(df=df, concat_df=df_with_feats)

        else:
            assert self.add_opponent is False, (
                "Column Names must be passed for opponent features to be added"
            )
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
        return self._future_transform_from_state(df)

    def _future_transform_from_state(self, df: IntoFrameT) -> IntoFrameT:
        if self._future_state_df is None:
            raise ValueError(_MISSING_STATE_MSG)

        history = self._history_without_requested_updates(df)
        state = self._future_state_df if history is None else self._lag_state(history)
        state_df = self._align_backend(df, nw.from_native(state))
        joined_df = df.join(state_df, on=self.granularity, how="left")
        return self._post_features_generated(joined_df)

    def _fit_batch(self, grouped: IntoFrameT) -> IntoFrameT:
        self._store_df(grouped)
        features = self._generate_features(grouped)
        # Current-batch historical predictors still need pre-update evidence.
        # Trim only after computing them, then retain the final completed
        # observations for future queries.
        self._retain_last_events(self.lag_length)
        self._store_future_state()
        return features

    def _store_future_state(self) -> None:
        """Precompute lag values per entity from the trimmed stored history."""
        if self._df is None:
            self._future_state_df = None
            return
        self._future_state_df = self._lag_state(nw.from_native(self._df))

    def _lag_state(self, history_df: IntoFrameT) -> IntoFrameT:
        """Each entity's lag values after its final retained event."""
        sort_cols = self._event_order_columns(history_df)

        ranked = with_row_index_compatible(
            history_df.sort(sort_cols), "__state_order"
        ).with_columns(
            [
                nw.col(feature)
                .shift(lag - 1)
                .over(self.granularity)
                .alias(f"{self.prefix}_{feature}{lag}")
                for feature in self.features
                for lag in range(1, self.lag_length + 1)
            ]
        )

        lag_cols = [
            f"{self.prefix}_{feature}{lag}"
            for feature in self.features
            for lag in range(1, self.lag_length + 1)
        ]

        return (
            ranked.unique(self.granularity, keep="last", maintain_order=True)
            .select([*self.granularity, *lag_cols])
            .to_native()
        )

    def _generate_features(self, df: IntoFrameT) -> IntoFrameT:
        dated = bool(self.column_names and self._df is not None)
        if dated:
            concat_df = self._concat_with_stored()
            order_by = self._event_order_columns(concat_df)
        else:
            order_by = ["__row_index"]
            concat_df = df
        concat_df = concat_df.sort(order_by)

        lag_columns = [
            f"{self.prefix}_{feature}{lag}"
            for feature in self.features
            for lag in range(1, self.lag_length + 1)
        ]
        concat_df = concat_df.with_columns(
            [
                nw.col(feature)
                .shift(-lag if self.future_lag else lag)
                .over(self.granularity)
                .alias(f"{self.prefix}_{feature}{lag}")
                for feature in self.features
                for lag in range(1, self.lag_length + 1)
            ]
        )
        if dated:
            concat_df = self._as_of_event_timestamp(
                concat_df, lag_columns, order_by, from_last=self.future_lag
            )
        return concat_df

    def reset(self) -> "LagTransformer":
        super().reset()
        self._future_state_df = None
        return self

    @property
    def features_out(self) -> list[str]:
        return self._features_out
