from __future__ import annotations

from typing import Literal

import narwhals.stable.v2 as nw
from narwhals.typing import IntoFrameT

from spforge.base_feature_generator import FeatureGenerator
from spforge.data_structures import ColumnNames
from spforge.feature_fit import FeatureHistoryContract
from spforge.feature_generator._base import LagGenerator
from spforge.feature_generator._rolling_window import RollingWindowTransformer
from spforge.feature_generator._utils import (
    future_lag_transformations_wrapper,
    future_validator,
    historical_lag_transformations_wrapper,
    required_lag_column_names,
    transformation_validator,
)


class RollingAgainstOpponentTransformer(LagGenerator):
    """
    Performs a rolling calculation of the features from the entities perspective against the opponent.

    Unlike `RollingWindowTransformer` with `add_opponent=True`, the `RollingAgainstOpponentTransformer`
    does not compute a rolling mean for the entity itself. Instead, it aggregates how opponents
    perform *against* the specified granularity over a defined rolling window.

    This allows for creation of features that reflect opponent tendencies in various contexts.

    Example use case:
        - Do opponents tend to allow more points to centers than to players in other positions?

    Example:
        df = get_sub_sample_nba_data(as_polars=True, as_pandas=False)
        transformer = RollingAgainstOpponentTransformer(
            features=["points"],
            window=15,
            granularity=["position"],
            opponent_column="opponent_team_id"
        )
        df = transformer.fit_transform(df, column_names=column_names)

    fit_transform() stores completed opponent-conditioned observations.
    future_transform() reads that saved state for each actual fixture context.
    """

    def __init__(
        self,
        features: list[str],
        window: int,
        granularity: list[str] | str,
        min_periods: int = 1,
        are_estimator_features=True,
        prefix: str = "rolling_against_opponent",
        update_column: str | None = None,
        match_id_column: str | None = None,
        team_column: str | None = None,
        opponent_column: str = "__opponent",
        transformation: Literal["rolling_mean"] = "rolling_mean",
        exact_group_reductions: bool = False,
    ):
        """
        :param exact_group_reductions: The opponent window's group means and state are exact and independent of
            row order (``RollingWindowTransformer``'s option). Default False.
        :param features:   Features to create rolling mean for
        :param window: Window size for rolling mean.
            If 10 will calculate rolling mean over the prior 10 observations
        :param min_periods: Minimum number of observations in window required to have a non-null result
        :param granularity: Columns to group by before rolling mean. E.g. player_id or [player_id, position].
             In the latter case it will get the rolling mean for each player_id and position combination.
             Defaults to player_id
        :param are_estimator_features: If True, the features will be added to the estimator features.
            If false, it makes it possible for the outer layer (Pipeline) to exclude these features from the estimator.
        :param prefix: Prefix for the new rolling mean columns
        :match_id_update_column: Column to join on when updating the match_id. Must be set if column_names is not passed.
        :opponent_column: Column name for the opponent team_id. Must be set if column_names is not passed.
        """

        super().__init__(
            features=features,
            add_opponent=False,
            iterations=[window],
            prefix=prefix,
            granularity=granularity,
            are_estimator_features=are_estimator_features,
            update_column=update_column,
            match_id_column=match_id_column,
        )
        self.window = window
        self.min_periods = min_periods
        self.team_column = team_column
        self.opponent_column = opponent_column
        self.transformation = transformation
        self.exact_group_reductions = exact_group_reductions
        self._transformer: LagGenerator
        self._reset_pandas_index_output = True
        self._opponent_is_provided: bool | None = None

    def __setstate__(self, state):
        if "_opponent_is_provided" not in state:
            raise RuntimeError(
                "Obsolete opponent rolling history artifact; rebuild through fit_transform"
            )
        super().__setstate__(state)

    @property
    def history_validation_contract(self) -> FeatureHistoryContract | None:
        contract = super().history_validation_contract
        if contract is None or self._opponent_is_provided is None:
            return None
        return FeatureHistoryContract(
            date_column=contract.date_column,
            key_columns=contract.key_columns,
            historical_only_columns=contract.historical_only_columns,
            produced_columns=contract.produced_columns,
            future_required_columns=tuple(
                dict.fromkeys(
                    [
                        *contract.future_required_columns,
                        self.team_column,
                        *((self.opponent_column,) if self._opponent_is_provided else ()),
                    ]
                )
            ),
            # Derived-opponent empirical state belongs to the separately
            # observed child. The composition's source grain must use actual
            # input columns, never an invented field on its parent's frame.
            entity_columns=tuple(
                [
                    *((self.opponent_column,) if self._opponent_is_provided else ()),
                    *self.granularity,
                ]
            ),
        )

    def reset(self) -> "RollingAgainstOpponentTransformer":
        super().reset()
        self.__dict__.pop("_transformer", None)
        return self

    @property
    def feature_children(self) -> tuple[FeatureGenerator, ...]:
        transformer = getattr(self, "_transformer", None)
        return (transformer,) if transformer is not None else ()

    @nw.narwhalify
    @historical_lag_transformations_wrapper
    @required_lag_column_names
    @transformation_validator
    def _fit_transform(self, df: IntoFrameT, column_names: ColumnNames | None = None) -> IntoFrameT:
        """
        Generates rolling mean for historical data

        :param df: Historical data
        :param column_names: Column names
        """

        if self.column_names:
            self.update_column = self.column_names.update_match_id or self.update_column
            self.team_column = self.column_names.team_id or self.team_column
        else:
            assert self.team_column is not None, (
                "team_column must be set if column names is not passed"
            )
            assert self.update_column is not None, (
                "match_id_update_column must be set if column names is not passed"
            )
        self._opponent_is_provided = self.opponent_column in df.columns
        if self.transformation != "rolling_mean":
            raise NotImplementedError("Only rolling_mean transformation is supported")
        # A further fit continues the child's windows, as the window owner itself does.
        if getattr(self, "_transformer", None) is None:
            self._transformer = RollingWindowTransformer(
                granularity=[self.opponent_column, *self.granularity],
                features=self.features,
                window=self.window,
                min_periods=self.min_periods,
                update_column=self.update_column,
                match_id_column=self.match_id_column,
                group_to_granularity=[
                    self.opponent_column,
                    self.update_column,
                    *self.granularity,
                ],
                exact_group_reductions=self.exact_group_reductions,
            )

        if self.column_names:
            concat_df = self._concat_with_stored_and_calculate_feats(df, is_future=False)
            concat_df = self._rename_features(concat_df)
            return self._merge_into_input_df(
                df=df, concat_df=concat_df, match_id_join_on=self.update_column
            )

        else:
            concat_df = self._concat_with_stored_and_calculate_feats(df, is_future=False).sort(
                "__row_index"
            )
            concat_df = self._rename_features(concat_df)
            return (
                df.join(
                    concat_df.select(
                        [
                            *self.granularity,
                            self.team_column,
                            self.update_column,
                            *self.features_out,
                        ]
                    ),
                    on=[
                        *self.granularity,
                        self.update_column,
                        self.team_column,
                    ],
                    how="left",
                )
                .unique("__row_index")
                .sort("__row_index")
            )

    @nw.narwhalify
    @future_lag_transformations_wrapper
    @future_validator
    @transformation_validator
    def _transform_future(self, df: IntoFrameT) -> IntoFrameT:
        """
        Generates rolling mean opponent for future data
        Scheduled future fixtures never update history. Each fixture still uses
        its own actual opponent and scenario, not another fixture's lookup.
        :param df: Future data
        """

        # The saved child's lookup is row-local to the actual opponent. Preserve
        # upstream outputs whose names happen to match the child's own outputs;
        # only this owner's renamed features may enter the request frame.
        transformed = self._rename_features(
            self._concat_with_stored_and_calculate_feats(df=df, is_future=True)
        )
        return df.join(
            transformed.select(["__row_index", *self.features_out]),
            on="__row_index",
            how="left",
        )

    def _concat_with_stored_and_calculate_feats(
        self, df: IntoFrameT, is_future: bool
    ) -> IntoFrameT:
        cols_to_drop = [c for c in self.features_out if c in df.columns]
        df = df.drop(cols_to_drop)
        concat_df = df

        if is_future and self._opponent_is_provided and self.opponent_column not in df.columns:
            raise ValueError(
                f"Future context requires fitted opponent column {self.opponent_column!r}"
            )

        if self.opponent_column not in concat_df.columns:
            context = [self.match_id_column]
            if self.column_names:
                context.append(self.column_names.start_date)
            if "scenario_id" in df.columns:
                context.append("scenario_id")
            gt = concat_df.unique([*context, self.team_column]).select([*context, self.team_column])
            gt_opponent = gt.join(gt, on=context, how="left", suffix="__opp")
            gt_opponent = gt_opponent.filter(
                nw.col(self.team_column) != nw.col(f"{self.team_column}__opp")
            )
            gt_opponent = gt_opponent.with_columns(
                nw.col(f"{self.team_column}__opp").alias(self.opponent_column)
            ).drop(f"{self.team_column}__opp")
            concat_df = concat_df.join(
                gt_opponent,
                on=[*context, self.team_column],
                how="left",
            ).sort("__row_index")

        if is_future:
            concat_df = nw.from_native(self._transformer.future_transform(concat_df))

        else:
            concat_df = nw.from_native(
                self._transformer.fit_transform(concat_df, column_names=self.column_names)
            )
        return concat_df

    def _merge_into_input_df(
        self, df: IntoFrameT, concat_df: IntoFrameT, match_id_join_on: str | None = None
    ) -> IntoFrameT:
        _ = match_id_join_on
        sort_cols = (
            [
                self.column_names.start_date,
                self.column_names.match_id,
                self.column_names.team_id,
                self.column_names.player_id,
            ]
            if self.column_names.player_id
            else [
                self.column_names.start_date,
                self.column_names.match_id,
                self.column_names.team_id,
            ]
        )
        join_cols = [self.update_column, self.team_column, *self.granularity]
        join_frame = self._prepare_join_frame(
            df=df,
            concat_df=concat_df,
            join_cols=join_cols,
            feature_cols=self.features_out,
        )
        return df.join(join_frame, on=join_cols, how="left").sort(sort_cols)

    def _rename_features(self, df: IntoFrameT) -> IntoFrameT:
        rename_cols = {
            feature: self.features_out[idx]
            for idx, feature in enumerate(self._transformer.features_out)
        }
        return df.rename(rename_cols)
