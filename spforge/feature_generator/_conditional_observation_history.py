"""Bounded, cutoff-safe empirical history over explicitly eligible observations."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

from spforge.base_feature_generator import FeatureGenerator
from spforge.data_structures import ColumnNames
from spforge.feature_generator._polars_native import polars_native
from spforge.feature_generator._source_evidence import (
    canonical_history_projection,
)
from spforge.serving_contract import (
    FeatureGeneratorServingContract,
)

_DAY_NS = 86_400_000_000_000
_INSTANT = "__conditional_history_instant"
_GROUP = "__conditional_history_group"
_VALUE = "__conditional_history_value"
_INDEX = "__conditional_history_index"
_PREFIX = "__conditional_history_prefix"
_END = "__conditional_history_end"
_END_SUM = "__conditional_history_end_sum"
_BEGIN = "__conditional_history_begin_"
_BEGIN_SUM = "__conditional_history_begin_sum_"
_CUTOFF = "__conditional_history_cutoff"
_ROW = "__conditional_history_row"
_ORIGIN = "__conditional_history_origin"
_COUNT = "__conditional_history_count"
_START = "__conditional_history_start"
_TOTAL = "__conditional_history_total"


@dataclass(frozen=True)
class _ObservationState:
    """One group's state in the per-group form saved state has; read only while loading it."""

    dates: tuple[int, ...]
    values: tuple[float, ...]
    sums: tuple[float, ...]
    count: int


@dataclass(frozen=True, eq=False)
class _ObservationStates:
    """Every group's retained observations, columnar.

    Group ``g`` (row ``g`` of ``keys``) retains ``dates`` and ``values``
    ``[starts[g], starts[g + 1])``; its window sums, from 0.0 at the first
    retained observation, are ``sums[starts[g] + g : starts[g + 1] + g + 1]``;
    ``counts[g]`` counts all its eligible observations ever.
    """

    keys: pl.DataFrame
    starts: np.ndarray
    dates: np.ndarray
    values: np.ndarray
    sums: np.ndarray
    counts: np.ndarray

    @classmethod
    def from_groups(
        cls, granularity: Sequence[str], groups: Mapping[tuple, _ObservationState]
    ) -> "_ObservationStates":
        """Columnar form of per-group saved state."""
        items = list(groups.items())
        lengths = np.array([len(state.dates) for _, state in items], dtype=np.int64)
        return cls(
            keys=pl.DataFrame(
                [list(key) for key, _ in items], schema=list(granularity), orient="row"
            ),
            starts=np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
            dates=np.array([date for _, state in items for date in state.dates], dtype=np.int64),
            values=np.array(
                [value for _, state in items for value in state.values],
                dtype=np.float64,
            ),
            sums=np.array([value for _, state in items for value in state.sums], dtype=np.float64),
            counts=np.array([state.count for _, state in items], dtype=np.int64),
        )


class ConditionalObservationHistoryGenerator(FeatureGenerator):
    """Lags/windows/counts advance only on observed eligible events.

    The historical pass emits every timestamp's features before ingesting any
    event at that timestamp. Saved sufficient state contains actual post-final
    observations, not training outputs. A further fit on later events extends
    that state: its rows count, sum and lag the retained observations before
    their own, which are what one fit on all the events reads. A future call performs only bounded
    read-only queries; phase gaps do not insert null lags or reset history.
    Calendar windows are [query_date - days, query_date). The caller owns the
    factual eligibility/identity context, never an inferred missing-label zero.
    An expanding mean uses every earlier eligible observation; its saved
    prefix sums retain the complete observed population.
    """

    # ``_state.sums`` before their origin is taken off: an extension continues the very sums a whole
    # fit adds up. Not saved: a loaded state continues its own, equal but for rounding.
    _totals: np.ndarray | None = None

    def __init__(
        self,
        *,
        target_column: str,
        date_column: str,
        event_keys: tuple[str, ...],
        granularity: tuple[str, ...],
        eligibility_column: str,
        day_means: Mapping[str, int] | None = None,
        observation_means: Mapping[str, int] | None = None,
        lags: Mapping[str, int] | None = None,
        count_column: str | None = None,
        expanding_mean_column: str | None = None,
    ):
        self.target_column = target_column
        self.date_column = date_column
        self.event_keys = tuple(event_keys)
        self.granularity = tuple(granularity)
        self.eligibility_column = eligibility_column
        self.day_means = dict(day_means or {})
        self.observation_means = dict(observation_means or {})
        self.lags = dict(lags or {})
        self.count_column = count_column
        self.expanding_mean_column = expanding_mean_column
        self._expanding_observation_count = 0
        outputs = [
            *self.day_means,
            *self.observation_means,
            *self.lags,
            *([count_column] if count_column else []),
            *([expanding_mean_column] if expanding_mean_column else []),
        ]
        required = frozenset({*self.event_keys, *self.granularity, date_column})
        if (
            not self.event_keys
            or not self.granularity
            or not outputs
            or len(set(outputs)) != len(outputs)
        ):
            raise ValueError(
                "Conditional history needs identity, granularity and distinct output columns"
            )
        if set(outputs) & (required | {target_column, eligibility_column, _INSTANT}):
            raise ValueError("Conditional history outputs cannot overwrite factual evidence")
        if any(
            type(window) is not int or window <= 0
            for window in [
                *self.day_means.values(),
                *self.observation_means.values(),
                *self.lags.values(),
            ]
        ):
            raise ValueError("Conditional history windows and lags must be positive integers")
        super().__init__(features_out=outputs, history_date_column=date_column)
        self.serving_contract = FeatureGeneratorServingContract(
            historical_required_columns=required | {target_column, eligibility_column},
            future_required_columns=required,
            key_columns=self.event_keys,
            produced_columns=tuple(outputs),
            entity_columns=self.granularity,
        )
        self._state: _ObservationStates | None = None

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("_totals", None)
        return state

    def __setstate__(self, state):
        # State saved as one object per group is converted to the columnar form.
        state = dict(state)
        state.setdefault("expanding_mean_column", None)
        state.setdefault("_expanding_observation_count", 0)
        groups = state.pop("_states", None)
        if groups is not None:
            state["_state"] = (
                _ObservationStates.from_groups(state["granularity"], groups) if groups else None
            )
        super().__setstate__(state)

    def _with_instants(self, df: pl.DataFrame) -> pl.DataFrame:
        if _INSTANT in df.columns:
            raise ValueError("Conditional history reserved instant column already exists")
        if (
            not isinstance(df.schema[self.date_column], pl.Datetime)
            or df[self.date_column].null_count()
        ):
            raise ValueError("Conditional history requires non-null datetime evidence")
        return df.with_columns(
            pl.col(self.date_column).cast(pl.Datetime("ns", "UTC")).cast(pl.Int64).alias(_INSTANT)
        )

    @polars_native
    def _fit_transform(
        self, df: pl.DataFrame, column_names: ColumnNames | None = None
    ) -> pl.DataFrame:
        del column_names
        self.serving_contract.validate_historical(df, owner=type(self).__name__)
        if "scenario_id" in df.columns:
            raise ValueError("Conditional history must fit factual events, not scenarios")
        source = canonical_history_projection(
            df,
            keys=self.event_keys,
            columns=tuple(sorted(self.serving_contract.historical_required_columns)),
            non_null_columns=(self.date_column, self.eligibility_column),
            owner=type(self).__name__,
        )
        if (
            source[self.eligibility_column].dtype != pl.Boolean
            or not source[self.target_column].dtype.is_numeric()
        ):
            raise ValueError(
                "Conditional history needs observed Boolean eligibility and finite numeric labels"
            )
        observed = source.filter(pl.col(self.eligibility_column))[self.target_column]
        if observed.null_count() or not observed.is_finite().all():
            raise ValueError(
                "Eligible history observations require actual finite labels; unavailable targets are not zero"
            )
        source = self._with_instants(source).sort([_INSTANT, *self.event_keys])
        groups, retained = self._retained(source)
        source = source.join(
            groups,
            on=list(self.granularity),
            how="left",
            nulls_equal=True,
            maintain_order="left",
        )
        # Eligible observations in ingestion order; _PREFIX is the group's sum up to and with each.
        new = (
            source.filter(pl.col(self.eligibility_column))
            .select(
                _GROUP,
                _INSTANT,
                pl.col(self.target_column).cast(pl.Float64).alias(_VALUE),
            )
            .join(groups.select(_GROUP, _COUNT, _TOTAL), on=_GROUP, how="left", maintain_order="left")
            .with_columns(
                (pl.col(_COUNT) + pl.int_range(pl.len(), dtype=pl.Int64).over(_GROUP)).alias(_INDEX),
                self._running_total(),
            )
            .select(_GROUP, _INSTANT, _VALUE, _INDEX, _PREFIX)
        )
        every = new if retained is None else pl.concat([retained, new])
        asked = groups
        observations = every
        if retained is not None:
            # A row reads its own group alone.
            asked = groups.join(source.select(_GROUP).unique(), on=_GROUP, how="semi")
            observations = every.join(asked, on=_GROUP, how="semi", maintain_order="left")
        prefix = self._prefixes(asked, observations)
        queries = source.select(*self.event_keys, _GROUP, _INSTANT).join(
            asked.select(_GROUP, _START), on=_GROUP, how="left", maintain_order="left"
        )
        queries = queries.with_columns(
            self._observed_before(queries, observations, pl.col(_INSTANT)).alias(_END)
        )
        queries = self._with_prefix(queries, prefix, _END, _END_SUM)
        features = []
        for column, days in self.day_means.items():
            begin, begin_sum = f"{_BEGIN}{column}", f"{_BEGIN_SUM}{column}"
            queries = queries.with_columns(
                self._observed_before(
                    queries, observations, pl.col(_INSTANT) - days * _DAY_NS
                ).alias(begin)
            )
            queries = self._with_prefix(queries, prefix, begin, begin_sum)
            features.append(self._window_mean(begin, begin_sum).alias(column))
        for column, window in self.observation_means.items():
            begin, begin_sum = f"{_BEGIN}{column}", f"{_BEGIN_SUM}{column}"
            queries = queries.with_columns((pl.col(_END) - window).clip(lower_bound=0).alias(begin))
            queries = self._with_prefix(queries, prefix, begin, begin_sum)
            features.append(self._window_mean(begin, begin_sum).alias(column))
        for column, lag in self.lags.items():
            position = f"{_BEGIN}{column}"
            queries = queries.with_columns((pl.col(_END) - lag).alias(position)).join(
                observations.select(
                    _GROUP, pl.col(_INDEX).alias(position), pl.col(_VALUE).alias(column)
                ),
                on=[_GROUP, position],
                how="left",
                maintain_order="left",
            )
            features.append(pl.col(column))
        if self.expanding_mean_column:
            features.append(
                pl.when(pl.col(_END) > 0)
                .then(pl.col(_END_SUM) / pl.col(_END))
                .otherwise(None)
                .cast(pl.Float64)
                .alias(self.expanding_mean_column)
            )
        if self.count_column:
            features.append(pl.col(_END).cast(pl.UInt64).alias(self.count_column))
        computed = queries.select(*self.event_keys, *features)
        self._expanding_observation_count = every.height if self.expanding_mean_column else 0
        self._keep(groups, every, int(source[_INSTANT].max() or 0))
        return df.drop(self.features_out, strict=False).join(
            computed,
            on=list(self.event_keys),
            how="left",
            validate="m:1",
            maintain_order="left",
        )

    def _retained(self, source: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame | None]:
        """Every group with its number (``_GROUP``), the observations it has had (``_COUNT``), the
        position of the first it retains (``_START``) and its sums before that one and in all
        (``_ORIGIN``, ``_TOTAL``); and the observations earlier fits retained, None for a first fit.
        """
        found = source.select(self.granularity).unique(maintain_order=True)
        unseen = [
            pl.lit(0, dtype=pl.Int64).alias(_COUNT),
            pl.lit(0, dtype=pl.Int64).alias(_START),
            pl.lit(0.0).alias(_ORIGIN),
            pl.lit(0.0).alias(_TOTAL),
        ]
        state = self._state
        if state is None:
            return found.with_columns(unseen).with_row_index(_GROUP), None
        totals = state.sums if self._totals is None else self._totals
        number = np.arange(len(state.counts))
        lengths = np.diff(state.starts)
        first = state.counts - lengths
        # Group g's sums start with its origin, one place further on for each group before it.
        origins = state.starts[:-1] + number
        keys = state.keys.cast({column: source.schema[column] for column in self.granularity})
        held = keys.with_columns(
            pl.Series(_COUNT, state.counts, dtype=pl.Int64),
            pl.Series(_START, first, dtype=pl.Int64),
            pl.Series(_ORIGIN, totals[origins], dtype=pl.Float64),
            pl.Series(_TOTAL, totals[state.starts[1:] + number], dtype=pl.Float64),
        )
        added = found.join(
            keys, on=list(self.granularity), how="anti", nulls_equal=True, maintain_order="left"
        )
        groups = pl.concat([held, added.with_columns(unseen)]).with_row_index(_GROUP)
        group = np.repeat(number, lengths)
        place = np.arange(len(state.dates))
        retained = pl.DataFrame(
            {
                _GROUP: pl.Series(group, dtype=groups.schema[_GROUP]),
                _INSTANT: pl.Series(state.dates, dtype=pl.Int64),
                _VALUE: pl.Series(state.values, dtype=pl.Float64),
                _INDEX: pl.Series(
                    place - state.starts[:-1][group] + first[group], dtype=pl.Int64
                ),
                _PREFIX: pl.Series(totals[place + group + 1], dtype=pl.Float64),
            }
        )
        return groups, retained

    @staticmethod
    def _running_total() -> pl.Expr:
        """Each observation's sum with all before it in its group, continuing the group's ``_TOTAL``."""
        first = pl.int_range(pl.len()) == 0
        continued = pl.when(first).then(pl.col(_TOTAL) + pl.col(_VALUE)).otherwise(pl.col(_VALUE))
        return continued.cum_sum().over(_GROUP).alias(_PREFIX)

    @staticmethod
    def _prefixes(groups: pl.DataFrame, observations: pl.DataFrame) -> pl.DataFrame:
        """Per group, its sum before its ``_INDEX``-th observation, from the first it retains on."""
        return pl.concat(
            [
                groups.select(
                    _GROUP, pl.col(_START).alias(_INDEX), pl.col(_ORIGIN).alias(_PREFIX)
                ),
                observations.select(_GROUP, (pl.col(_INDEX) + 1).alias(_INDEX), _PREFIX),
            ]
        )

    @staticmethod
    def _observed_before(
        queries: pl.DataFrame, observations: pl.DataFrame, cutoff: pl.Expr
    ) -> pl.Series:
        """Per query, the number of its group's eligible observations strictly before ``cutoff``."""
        located = (
            queries.select(_GROUP, _START, cutoff.alias(_CUTOFF))
            .with_row_index(_ROW)
            .sort(_CUTOFF)
            .join_asof(
                observations.group_by(_GROUP, _INSTANT)
                .agg((pl.col(_INDEX).max() + 1).alias(_END))
                .rename({_INSTANT: _CUTOFF})
                .sort(_CUTOFF),
                on=_CUTOFF,
                by=_GROUP,
                strategy="backward",
                allow_exact_matches=False,
                check_sortedness=False,
            )
            .sort(_ROW)
        )
        # Those no longer retained were all before it.
        return located.select(pl.col(_END).fill_null(pl.col(_START)))[_END]

    @staticmethod
    def _with_prefix(
        queries: pl.DataFrame, prefix: pl.DataFrame, index: str, alias: str
    ) -> pl.DataFrame:
        return queries.join(
            prefix.rename({_INDEX: index, _PREFIX: alias}),
            on=[_GROUP, index],
            how="left",
            maintain_order="left",
        )

    @staticmethod
    def _window_mean(begin: str, begin_sum: str) -> pl.Expr:
        return (
            pl.when(pl.col(_END) > pl.col(begin))
            .then((pl.col(_END_SUM) - pl.col(begin_sum)) / (pl.col(_END) - pl.col(begin)))
            .otherwise(None)
            .cast(pl.Float64)
        )

    def _keep(
        self, groups: pl.DataFrame, observations: pl.DataFrame, final_instant: int
    ) -> None:
        """Retain of every group's observations what a later row can read."""
        keep = max([*self.observation_means.values(), *self.lags.values()], default=0)
        per_group = observations.group_by(_GROUP).agg(
            pl.len().cast(pl.Int64).alias(_END),
            (
                (pl.col(_INSTANT) < final_instant - max(self.day_means.values()) * _DAY_NS)
                .sum()
                .cast(pl.Int64)
                if self.day_means
                else pl.lit(None, dtype=pl.Int64)
            ).alias(_CUTOFF),
        )
        begin = pl.lit(0, dtype=pl.Int64) if self.expanding_mean_column else pl.col(_END) - keep
        if self.day_means:
            begin = pl.min_horizontal(begin, pl.col(_CUTOFF))
        per_group = (
            groups.join(per_group, on=_GROUP, how="left", maintain_order="left")
            .with_columns(
                pl.col(column).fill_null(0) + pl.col(_START) for column in (_END, _CUTOFF)
            )
            .filter(pl.col(_END) > 0)
            .with_columns(pl.max_horizontal(begin, pl.col(_START)).alias(_BEGIN))
            .with_row_index(_ROW)
        )
        if per_group.is_empty():
            self._state = self._totals = None
            return
        kept = (
            self._prefixes(groups, observations)
            .join(per_group.select(_GROUP, _ROW, _BEGIN), on=_GROUP)
            .filter(pl.col(_INDEX) >= pl.col(_BEGIN))
            .sort(_ROW, _INDEX)
        )
        # The window sums start at the retained observations' origin: the sum before the first one.
        sums = kept.select(pl.col(_PREFIX) - pl.col(_PREFIX).first().over(_ROW))[_PREFIX]
        retained = (
            observations.join(per_group.select(_GROUP, _ROW, _BEGIN), on=_GROUP)
            .filter(pl.col(_INDEX) >= pl.col(_BEGIN))
            .sort(_ROW, _INDEX)
        )
        lengths = (per_group[_END] - per_group[_BEGIN]).to_numpy()
        self._totals = kept[_PREFIX].to_numpy().astype(np.float64)
        self._state = _ObservationStates(
            keys=per_group.select(self.granularity),
            starts=np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
            dates=retained[_INSTANT].to_numpy().astype(np.int64),
            values=retained[_VALUE].to_numpy().astype(np.float64),
            sums=sums.to_numpy().astype(np.float64),
            counts=per_group[_END].to_numpy().astype(np.int64),
        )

    @polars_native
    def _transform_future(self, df: pl.DataFrame) -> pl.DataFrame:
        self.serving_contract.validate_future(df, owner=type(self).__name__)
        if any(df[column].null_count() for column in self.event_keys):
            raise ValueError("Conditional history future event identity cannot be null")
        frame = self._with_instants(df)
        state = self._state
        if self.expanding_mean_column and self._expanding_observation_count and state is None:
            raise ValueError("Expanding history is missing its completed observation state")
        if state is None:
            located = np.full(frame.height, -1, dtype=np.int64)
        else:
            keys = state.keys.cast({column: frame.schema[column] for column in self.granularity})
            # Each row's group in the state, -1 for a group with no retained history.
            located = (
                frame.select(self.granularity)
                .join(
                    keys.with_row_index(_GROUP),
                    on=list(self.granularity),
                    how="left",
                    nulls_equal=True,
                )
                .get_column(_GROUP)
                .cast(pl.Int64)
                .fill_null(-1)
                .to_numpy()
                if frame.height
                else np.empty(0, dtype=np.int64)
            )
        outputs = self._feature_columns(state, located, frame[_INSTANT].to_numpy().astype(np.int64))
        if supplied := [column for column in self.features_out if column in df.columns]:
            df = df.drop(supplied)
        return pl.concat([df, outputs], how="horizontal")

    def _feature_columns(
        self, state: "_ObservationStates | None", located: np.ndarray, instants: np.ndarray
    ) -> pl.DataFrame:
        """``_features`` of every row at once, with the same float64 arithmetic as ``_features`` row by row.

        A row's window bounds are positions in its group's retained dates. The groups the rows name are laid
        side by side and each retained date is replaced by its rank among their dates, so (group, rank) orders
        every group's observations in one array and one searchsorted finds every row's bound in its own group."""
        n = len(instants)
        groups = np.asarray(located, dtype=np.int64)
        columns = {}
        valid = {}
        for column in self.features_out:
            if column != self.count_column:
                columns[column] = np.zeros(n, dtype=np.float64)
                valid[column] = np.zeros(n, dtype=bool)
        counts = np.zeros(n, dtype=np.uint64)
        rows = np.flatnonzero(groups >= 0)
        if state is not None and rows.size:
            present = np.unique(groups[rows])
            first = state.starts[present]
            lengths = state.starts[present + 1] - first
            laid = np.concatenate([[0], np.cumsum(lengths)])
            retained = np.repeat(first - laid[:-1], lengths) + np.arange(laid[-1], dtype=np.int64)
            dates = state.dates[retained]
            ranks = np.unique(dates)
            span = ranks.size + 1
            order = np.repeat(
                np.arange(present.size, dtype=np.int64), lengths
            ) * span + np.searchsorted(ranks, dates)
            g = groups[rows]
            local = np.searchsorted(present, g)
            own = laid[local]
            at = instants[rows]

            def before(instant: np.ndarray) -> np.ndarray:
                # How many of the row's group's retained dates precede ``instant``.
                return (
                    np.searchsorted(
                        order,
                        local * span + np.searchsorted(ranks, instant, side="left"),
                        side="left",
                    )
                    - own
                )

            end = before(at)
            values_at = state.starts[g]
            sums_at = values_at + g
            for column, days in self.day_means.items():
                begin = before(at - days * _DAY_NS)
                ok = end > begin
                columns[column][rows[ok]] = (
                    state.sums[sums_at[ok] + end[ok]] - state.sums[sums_at[ok] + begin[ok]]
                ) / (end[ok] - begin[ok])
                valid[column][rows[ok]] = True
            for column, window in self.observation_means.items():
                begin = np.maximum(0, end - window)
                ok = end > begin
                columns[column][rows[ok]] = (
                    state.sums[sums_at[ok] + end[ok]] - state.sums[sums_at[ok] + begin[ok]]
                ) / (end[ok] - begin[ok])
                valid[column][rows[ok]] = True
            for column, lag in self.lags.items():
                ok = end >= lag
                columns[column][rows[ok]] = state.values[values_at[ok] + end[ok] - lag]
                valid[column][rows[ok]] = True
            if self.expanding_mean_column:
                ok = end > 0
                columns[self.expanding_mean_column][rows[ok]] = (
                    state.sums[sums_at[ok] + end[ok]] / end[ok]
                )
                valid[self.expanding_mean_column][rows[ok]] = True
            counts[rows] = state.counts[g]
        series = []
        for column in self.features_out:
            if column == self.count_column:
                series.append(pl.Series(column, counts, dtype=pl.UInt64))
                continue
            values = pl.Series(column, columns[column], dtype=pl.Float64)
            if missing := np.flatnonzero(~valid[column]).tolist():
                values = values.scatter(missing, None)
            series.append(values)
        return pl.DataFrame(series)
