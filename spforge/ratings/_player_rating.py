# player_rating_generator.py
from __future__ import annotations

import copy
import json
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, Literal

import narwhals.stable.v2 as nw
import numpy as np
import polars as pl
from narwhals.stable.v2 import DataFrame
from narwhals.stable.v2.typing import IntoFrameT
from numba import njit

from spforge.base_feature_generator import (
    _history_dates,
    collect_lazy_input,
    restore_lazy_output,
)
from spforge.data_structures import (
    ColumnNames,
    PlayerRating,
    PlayerRatingsResult,
)
from spforge.feature_fit import (
    FeatureEvidenceCutoffError,
    FeatureFutureExecution,
    FeatureHistoryAdmissibility,
    FeatureHistoryContract,
)
from spforge.feature_generator._utils import to_polars
from spforge.performance_transformers._performance_manager import (
    ColumnWeight,
    PerformanceManager,
    PerformanceWeightsManager,
)
from spforge.ratings._base import (
    RatingGenerator,
    RatingKnownFeatures,
    RatingUnknownFeatures,
    required_update_multiplier,
    resolve_defense_update_multiplier,
)
from spforge.ratings._compiled_performance_predictor import (
    _TARGET_MODEL_IDS,
    REVERSION_ANCHOR_CODES,
    CompiledPerformancePredictor,
    HistoricalRatingKernelResult,
    LeagueLevelArrays,
    MatchSideSpans,
    StartPoolArrays,
    TeamEntityArrays,
    _arithmetic_log_step,
    _confidence_shock_array,
    _defense_context_weight_array,
    _entry_uncertainty,
    _league_level_kernel_args,
    _league_propagation_arrays,
    _league_weights,
    _logistic_share_step,
    _population_anchor_array,
    _prediction_exponents,
    _read_only,
    _start_mean_scale,
    _start_value_arrays,
    _team_entity_kernel_args,
    _teammate_population_array,
    build_match_side_spans,
    build_prediction_sample_arrays,
    densify_nonnegative_indices,
    kernel_input,
    new_population_anchor,
    new_teammate_population,
    resumed_population_anchor,
    run_historical_rating_kernel,
    run_staged_historical_rating_kernel,
    run_weighted_mse_loss_kernel,
    scatter_historical_outputs,
)
from spforge.ratings._player_rating_state import (
    ArrayPlayerRatingState,
    ArrayRatingMapping,
    StartPoolSnapshot,
    canonical_player_id,
)
from spforge.ratings._replayed_loss_kernel import (
    LOSS_BINOMIAL,
    LOSS_POISSON,
    LOSS_WEIGHTED_MSE,
    ReplayedLossContext,
)
from spforge.ratings.league_identifier import LeagueIdentifer2
from spforge.ratings.performance_calibration import (
    PerformancePredictorFittedState,
    PerformanceRatingCalibration,
    PerformanceRatingSelectionEvidence,
    bound_columns,
    calibration_source_identity,
    calibration_source_recipe,
    column_bindings,
)
from spforge.ratings.player_performance_predictor import (
    COMPUTED_PERFORMANCE_FEATURES,
    PerformancePredictor,
    PredictedPerformanceSample,
    PredictedPerformanceSampleBatch,
    create_performance_predictor,
)
from spforge.ratings.start_rating_generator import StartRatingGenerator
from spforge.ratings.utils import (
    add_opp_team_rating,
    add_player_opponent_mean_projected,
    add_rating_difference_projected,
    add_rating_mean_projected,
    add_rating_mean_projected_exact,
    add_team_rating,
    add_team_rating_exact,
    add_team_rating_projected,
    add_team_rating_projected_exact,
)
from spforge.saved_state import FromDefault

PLAYER_STATS = "__PLAYER_STATS"
_SCALED_PW = "__scaled_participation_weight__"
_SCALED_PPW = "__scaled_projected_participation_weight__"
_SCALED_DPW = "__scaled_defense_participation_weight__"
_SCALED_PDPW = "__scaled_projected_defense_participation_weight__"
_OFF_PRIOR = "__offense_update_prior_strength__"


def _prior_strength_values(priors: float | dict[str, float]) -> list[float]:
    """The declared precision prior strengths: one k, or one per position."""
    return list(priors.values()) if isinstance(priors, dict) else [float(priors)]


_START_POPULATION = "__spforge_start_population__"
_MISSING_START_POPULATION = "__spforge_missing__"
# Newton steps of the flagged-row mapping's rate-ratio fit (it converges in a few).
_FLAG_MAPPING_NEWTON_STEPS = 50
# Passes refitting the flagged-row mapping on the expectations it produces, and the largest
# coefficient change that ends them (numerical convergence; it converges in a few).
_FLAG_MAPPING_FIXED_POINT_PASSES = 20
_FLAG_MAPPING_FIXED_POINT_TOLERANCE = 1e-4
_FLAG_MAPPING_TERM = "__spforge_flag_newcomer_term__"
_FLAG_MAPPING_ROW = "__spforge_flag_mapping_row__"
_FLAG_MAPPING_INSTANT = "__spforge_flag_mapping_instant__"
_FLAG_LOG_SHIFT = "__spforge_flag_log_shift__"
_FLAG_EXPONENT = "__spforge_flag_exponent__"
_FLAG_NEWCOMER = "__spforge_flag_newcomer__"
_REVERSION_PERIOD = "__spforge_reversion_period__"
_DEBUT_PRIOR = "__spforge_debut_start_prior__"
_MAX_PRIOR_GAIN_GAMES = 1000

_MIN_CALIBRATION_SAMPLES = 100
# Output roles for readable rating columns of a non-linear target: offense and
# defense ratings become expected performance against an average opponent and
# means are mapped through the inverse link. Differences stay score
# differences (a log ratio or log-odds difference): antisymmetric, so a
# pass-through of one side's difference is the other side's negated.
_PLAYER_OFFENSE_RATING_OUTPUTS = frozenset(
    {
        str(RatingKnownFeatures.PLAYER_RATING),
        str(RatingKnownFeatures.PLAYER_OFF_RATING),
    }
)
_TEAM_OFFENSE_RATING_OUTPUTS = frozenset(
    {
        str(RatingKnownFeatures.TEAM_OFF_RATING),
        str(RatingKnownFeatures.TEAM_OFF_RATING_PROJECTED),
        str(RatingKnownFeatures.OPPONENT_OFF_RATING_PROJECTED),
        str(RatingKnownFeatures.TEAM_RATING_PROJECTED),
        str(RatingUnknownFeatures.TEAM_RATING),
    }
)
_OFFENSE_RATING_OUTPUTS = _PLAYER_OFFENSE_RATING_OUTPUTS | _TEAM_OFFENSE_RATING_OUTPUTS
_DEFENSE_RATING_OUTPUTS = frozenset(
    {
        str(RatingKnownFeatures.PLAYER_DEF_RATING),
        str(RatingKnownFeatures.TEAM_DEF_RATING),
        str(RatingKnownFeatures.TEAM_DEF_RATING_PROJECTED),
        str(RatingKnownFeatures.OPPONENT_DEF_RATING_PROJECTED),
        str(RatingKnownFeatures.OPPONENT_RATING_PROJECTED),
        str(RatingUnknownFeatures.OPPONENT_RATING),
    }
)
_MEAN_RATING_OUTPUTS = frozenset(
    {
        str(RatingKnownFeatures.RATING_MEAN_PROJECTED),
        str(RatingKnownFeatures.PLAYER_OPPONENT_MEAN_PROJECTED),
        str(RatingUnknownFeatures.RATING_MEAN),
    }
)
_LOG_RATING_TERMS = frozenset(
    {
        "log_player_rating",
        "log_team_rating",
        "log_opponent_team_rating",
        "log_opponent_rating",
        "log_rating_mean",
        "log_teammates_rating",
    }
)
_BUILT_IN_PERFORMANCE_FEATURES = {
    "player_rating",
    "log_player_rating",
    "team_rating",
    "log_team_rating",
    "rating",
    "opponent_team_rating",
    "log_opponent_team_rating",
    "opponent_rating",
    "log_opponent_rating",
    "rating_difference",
    "rating_diff_team_from_entity",
    "team_rating_diff",
    "team_rating_difference",
    "rating_mean",
    "log_rating_mean",
    "rating_over_reference",
    "rating_mean_over_reference",
}
# Built-in performance-predictor features that, in history, aggregate the
# teammates' or opponents' ratings by their realized playing time
# (team_players_playing_time / opponent_players_playing_time). A predicted
# performance using any of them is not known before the match, so it is an
# unknown feature (player_predicted_performance). Only ``player_rating``,
# ``log_player_rating``, the intercept and the row's own context columns are
# pre-match; a predictor restricted to those yields the known
# player_expected_performance.
PARTICIPATION_DEPENDENT_PERFORMANCE_FEATURES = frozenset(
    _BUILT_IN_PERFORMANCE_FEATURES - {"player_rating", "log_player_rating", "rating_over_reference"}
)

_RATING_UPDATE_RELATION_MODE_IDS = {
    "provenance": 0,
    "schedule_overlap": 1,
    # A match between leagues moves both leagues' other entities
    # (column_names.league per match side).
    "league": 2,
}


# The shares nearest 0 and 1 that a double holds: a finite log-odds is a share
# strictly inside (0, 1), never rounded onto 0 or 1 (structural: float encoding).
_MIN_SHARE = float(np.nextafter(0.0, 1.0))
_MAX_SHARE = float(np.nextafter(1.0, 0.0))


@njit(cache=True)
def _share_of_score(score: float) -> float:
    if score >= 0.0:
        share = 1.0 / (1.0 + math.exp(-score))
    else:
        odds = math.exp(score)
        share = odds / (1.0 + odds)
    return min(max(share, _MIN_SHARE), _MAX_SHARE)


@njit(cache=True)
def _expectation_level_offset_pass(
    order: np.ndarray,
    day: np.ndarray,
    raw: np.ndarray,
    positive: np.ndarray,
    levels: np.ndarray,
    outcome: np.ndarray,
    weight: np.ndarray,
    update: np.ndarray,
    offsets: np.ndarray,
    rate: float,
    logistic: bool,
    linear: bool,
    pooled: bool,
) -> np.ndarray:
    """``logistic``: the offset is on the log-odds and a row moves its level's
    expected share ``rate * weight`` of the way to the observed share (the
    rating's own share-space step, ``_logistic_share_step``, taken on the
    log-odds so a share within float precision of 0 or 1 moves exactly),
    whose fixed point is the level's mean outcome. ``linear``: the offset is
    added in target units and a row moves it ``rate * weight`` of the way to
    the observed outcome (fixed point: the level's mean outcome). Otherwise
    the offset is on the log rate.

    ``pooled``: a date's update rows are pooled per level into one step that
    moves the level's expected total ``f`` of the way to its observed total,
    ``f = rate * W / (1 + rate * W)`` with ``W`` the date's summed update
    weight (logistic: the level's mean expected share moves ``f`` of the way
    to its mean observed share, taken on the log-odds). Same fixed point as
    the per-row step, but a date with many rows can never swing the offset
    past it (the per-row step moves ``rate * W`` against one stale
    expectation), and a zero outcome stays finite on the log rate."""
    adjusted = raw.copy()
    scores = np.zeros(raw.shape[0], dtype=np.float64)
    n = order.shape[0]
    start = 0
    while start < n:
        stop = start
        while stop < n and day[order[stop]] == day[order[start]]:
            stop += 1
        for k in range(start, stop):
            i = order[k]
            if positive[i]:
                if logistic:
                    scores[i] = math.log(raw[i]) - math.log1p(-raw[i]) + offsets[levels[i]]
                    adjusted[i] = _share_of_score(scores[i])
                elif linear:
                    adjusted[i] = raw[i] + offsets[levels[i]]
                else:
                    adjusted[i] = raw[i] * math.exp(offsets[levels[i]])
        if pooled:
            nlev = offsets.shape[0]
            total_w = np.zeros(nlev, dtype=np.float64)
            total_o = np.zeros(nlev, dtype=np.float64)
            total_e = np.zeros(nlev, dtype=np.float64)
            for k in range(start, stop):
                i = order[k]
                if update[i]:
                    total_w[levels[i]] += weight[i]
                    total_o[levels[i]] += weight[i] * outcome[i]
                    total_e[levels[i]] += weight[i] * adjusted[i]
            for lev in range(nlev):
                if total_w[lev] <= 0.0:
                    continue
                step = rate * total_w[lev]
                f = step / (1.0 + step)
                if logistic:
                    share = total_e[lev] / total_w[lev]
                    moved = share + f * (total_o[lev] / total_w[lev] - share)
                    if 0.0 < share < 1.0 and 0.0 < moved < 1.0:
                        offsets[lev] += (math.log(moved) - math.log1p(-moved)) - (
                            math.log(share) - math.log1p(-share)
                        )
                elif linear:
                    offsets[lev] += f * (total_o[lev] - total_e[lev]) / total_w[lev]
                elif total_e[lev] > 0.0:
                    offsets[lev] += math.log1p(f * (total_o[lev] / total_e[lev] - 1.0))
            start = stop
            continue
        for k in range(start, stop):
            i = order[k]
            if update[i]:
                expected = adjusted[i]
                if logistic:
                    move = _logistic_share_step(outcome[i], scores[i], rate * weight[i])
                elif linear:
                    move = rate * weight[i] * (outcome[i] - expected)
                else:
                    move = rate * weight[i] * (outcome[i] / expected - 1.0)
                    if outcome[i] > expected:
                        move = min(move, math.log(outcome[i] / expected))
                offsets[levels[i]] += move
        start = stop
    return adjusted


def _earlier_expectation_levels(
    reference: np.ndarray,
    day: np.ndarray,
    raw: np.ndarray,
    positive: np.ndarray,
    bins: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each row's level: its expectation's quantile bin among ``reference``
    (every earlier fit's expectations, sorted) and the positive expectations
    of the rows' strictly earlier days, ``min(bins - 1, bins * rank // n)``
    with ``rank`` the number of those at or below it. Also whether a row has
    any earlier expectation, and the reference extended by every positive row."""
    values = raw[positive]
    pool = np.unique(np.concatenate([reference, values]))
    reference_codes = np.searchsorted(pool, reference)
    row_codes = np.searchsorted(pool, np.where(positive, raw, pool[0] if pool.size else 0.0))
    levels, ranked = _earlier_levels_pass(
        kernel_input(reference_codes.astype(np.int64)),
        kernel_input(row_codes.astype(np.int64)),
        kernel_input(np.argsort(day, kind="stable").astype(np.int64)),
        kernel_input(day),
        kernel_input(positive),
        pool.shape[0],
        bins,
    )
    return levels, ranked, np.sort(np.concatenate([reference, values]))


def _earlier_expectation_levels_unlearned(
    reference: np.ndarray,
    day: np.ndarray,
    raw: np.ndarray,
    positive: np.ndarray,
    bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    """``_earlier_expectation_levels``' levels and ranked flags when nothing is learned (a future
    transform): the same integer ranks without sorting ``reference`` with the rows. ``reference`` is
    sorted (it is only ever stored sorted), so its count at or below a row is a binary search; the
    rows' own earlier days are counted among the rows. A reference stored unsorted takes the full
    computation."""
    if reference.shape[0] > 1 and not bool((reference[1:] >= reference[:-1]).all()):
        levels, ranked, _ = _earlier_expectation_levels(reference, day, raw, positive, bins)
        return levels, ranked
    pool = np.unique(raw[positive])
    row_codes = np.searchsorted(pool, np.where(positive, raw, pool[0] if pool.size else 0.0))
    reference_rank = np.searchsorted(reference, np.where(positive, raw, 0.0), side="right")
    return _earlier_levels_after_reference_pass(
        kernel_input(reference_rank.astype(np.int64)),
        kernel_input(row_codes.astype(np.int64)),
        kernel_input(np.argsort(day, kind="stable").astype(np.int64)),
        kernel_input(day),
        kernel_input(positive),
        pool.shape[0],
        reference.shape[0],
        bins,
    )


@njit(cache=True)
def _earlier_levels_after_reference_pass(
    reference_rank: np.ndarray,
    row_codes: np.ndarray,
    order: np.ndarray,
    day: np.ndarray,
    positive: np.ndarray,
    n_codes: int,
    n_reference: int,
    bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    # _earlier_levels_pass with the reference already counted: ``reference_rank`` is each row's count
    # of reference values at or below it, ``n_reference`` the reference's size; the Fenwick tree holds
    # only the rows' codes.
    tree = np.zeros(n_codes + 1, dtype=np.int64)
    inserted = n_reference
    levels = np.zeros(row_codes.shape[0], dtype=np.int64)
    ranked = np.zeros(row_codes.shape[0], dtype=np.bool_)
    n = order.shape[0]
    start = 0
    while start < n:
        stop = start
        while stop < n and day[order[stop]] == day[order[start]]:
            stop += 1
        if inserted > 0:
            for k in range(start, stop):
                i = order[k]
                if positive[i]:
                    rank = reference_rank[i]
                    j = row_codes[i] + 1
                    while j > 0:
                        rank += tree[j]
                        j -= j & -j
                    levels[i] = min(bins - 1, (bins * rank) // inserted)
                    ranked[i] = True
        for k in range(start, stop):
            i = order[k]
            if positive[i]:
                j = row_codes[i] + 1
                while j <= n_codes:
                    tree[j] += 1
                    j += j & -j
                inserted += 1
        start = stop
    return levels, ranked


@njit(cache=True)
def _earlier_levels_pass(
    reference_codes: np.ndarray,
    row_codes: np.ndarray,
    order: np.ndarray,
    day: np.ndarray,
    positive: np.ndarray,
    n_codes: int,
    bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    # Fenwick tree over the value codes: counts of the expectations inserted so far.
    tree = np.zeros(n_codes + 1, dtype=np.int64)
    inserted = 0
    for code in reference_codes:
        j = code + 1
        while j <= n_codes:
            tree[j] += 1
            j += j & -j
        inserted += 1
    levels = np.zeros(row_codes.shape[0], dtype=np.int64)
    ranked = np.zeros(row_codes.shape[0], dtype=np.bool_)
    n = order.shape[0]
    start = 0
    while start < n:
        stop = start
        while stop < n and day[order[stop]] == day[order[start]]:
            stop += 1
        if inserted > 0:
            for k in range(start, stop):
                i = order[k]
                if positive[i]:
                    rank = 0
                    j = row_codes[i] + 1
                    while j > 0:
                        rank += tree[j]
                        j -= j & -j
                    levels[i] = min(bins - 1, (bins * rank) // inserted)
                    ranked[i] = True
        for k in range(start, stop):
            i = order[k]
            if positive[i]:
                j = row_codes[i] + 1
                while j <= n_codes:
                    tree[j] += 1
                    j += j & -j
                inserted += 1
        start = stop
    return levels, ranked


@dataclass(slots=True)
class EncodedPredictionSampleInput:
    row_indices: np.ndarray
    player_indices: np.ndarray
    player_league_indices: np.ndarray
    league_names: tuple[Any, ...]
    player_start_ratings: np.ndarray
    player_defense_start_ratings: np.ndarray
    player_start_priors: np.ndarray
    spans: MatchSideSpans
    performance: np.ndarray
    performance_valid: np.ndarray
    participation_weight: np.ndarray
    offense_update_prior_strength: np.ndarray
    projected_participation_weight: np.ndarray
    defense_weight: np.ndarray
    defense_performance: np.ndarray
    defense_performance_valid: np.ndarray
    extra_values: np.ndarray
    rating_reversion_period: np.ndarray
    rating_reversion_count: np.ndarray
    rating_transition_code: np.ndarray
    n_players: int
    side_leagues: tuple[Any, ...] = ()
    offense_update_prediction_exponent: np.ndarray | None = None
    offense_update_only: np.ndarray | None = None
    projected_defense_weight: np.ndarray | None = None
    defense_context_weight: np.ndarray | None = None
    row_league_indices: np.ndarray | None = None
    league_start_ratings: np.ndarray | None = None
    league_defense_start_ratings: np.ndarray | None = None


class _FlagMappingReplay:
    """What the flagged rows are expected to do under a mapping of their performance: the history
    replayed up to its last flagged row (no later row reaches one), encoded once for every
    mapping tried."""

    def __init__(
        self, unfitted: PlayerPerformanceRatingGenerator, rows: pl.DataFrame, multiplier: float
    ) -> None:
        self.height = rows.height
        self._rating = unfitted._flag_mapping_probe(multiplier)
        self._encoded = self._rating._prepare_prediction_sample_batch_input(
            rows, unfitted.column_names
        )
        ordered = rows[self._encoded.row_indices]
        self._rows = ordered.select(_FLAG_MAPPING_ROW)
        self._flagged = (
            ordered[unfitted.offense_update_flag_column]
            .cast(pl.Boolean)
            .fill_null(False)
            .to_numpy()
        )
        self._newcomer_term = self._rating._flag_newcomer_term(ordered)

    def expectations(self, coefficients: np.ndarray) -> pl.DataFrame:
        """Each row's id and expectation with the flagged rows mapped by ``coefficients``
        (intercept, slope, newcomer)."""
        rating, encoded = self._rating, self._encoded
        rating._set_fitted_flag_mapping(coefficients)
        exponent = rating._flag_performance_mapping()[1]
        result = rating._run_prepared_historical_rating_kernel(
            replace(
                encoded,
                performance=rating._flag_mapped_performance(
                    encoded.performance, self._flagged, lambda: self._newcomer_term
                ),
                offense_update_prediction_exponent=(
                    np.where(self._flagged, exponent, 0.0) if exponent != 0.0 else None
                ),
            )
        )
        return self._rows.with_columns(
            pl.Series("e", np.array(result.predicted_offense, dtype=np.float64)).fill_nan(None)
        )


@dataclass(frozen=True, slots=True)
class _FlagMappingEvidence:
    """The rows fitted so far, as the flagged rows' performance mapping reads them.

    The mapping of the next flagged rows is fitted on the whole history, so a further fit refits
    it: on these rows and the new ones, exactly as one fit of them all does. Held only while the
    rating is in memory (never saved or copied with it)."""

    # The rating before its first row.
    unfitted: PlayerPerformanceRatingGenerator
    # Every row in instant order: the columns the rating reads.
    frame: pl.DataFrame
    # The rating after them had no flagged row updated it, and what it expected of each
    # (None: no flagged row yet).
    unmapped: PlayerPerformanceRatingGenerator | None = None
    base: pl.DataFrame | None = None
    # Each flagged block's coefficients, by the unflagged rows before it: all strictly earlier,
    # so no later row changes them.
    fits: Mapping[int, tuple[float, float, float]] = field(default_factory=dict)
    # The last whole-history fit's replay: the same until another flagged row comes.
    replay: _FlagMappingReplay | None = None


@dataclass(slots=True)
class EncodedWeightedMSEEvaluation:
    loss: float
    gradients: np.ndarray
    intercept_gradient: float


@dataclass(slots=True)
class EncodedRatingState:
    off_ratings: np.ndarray
    def_ratings: np.ndarray
    off_confidence: np.ndarray
    def_confidence: np.ndarray
    off_games: np.ndarray
    def_games: np.ndarray
    off_last_day: np.ndarray
    def_last_day: np.ndarray
    off_entry_weight: np.ndarray


@dataclass(slots=True)
class EncodedPeriodReversionState:
    current_period: np.ndarray
    current_period_count: np.ndarray
    current_period_off_rating_sum: np.ndarray
    current_period_def_rating_sum: np.ndarray
    completed_period_count: np.ndarray
    history_cursor: np.ndarray
    history_off_rating: np.ndarray
    history_def_rating: np.ndarray
    history_count: np.ndarray


def _safe_log_rating(value: float) -> float:
    return math.log(max(float(value), 1e-12))


@dataclass(slots=True)
class _MatchPerformanceView:
    performance_value: float | None
    participation_weight: float | None
    projected_participation_weight: float
    defense_participation_weight: float | None = None
    projected_defense_participation_weight: float | None = None
    defense_performance_value: float | None = None
    team_players_playing_time: dict[str, float] | None = None
    opponent_players_playing_time: dict[str, float] | None = None


@dataclass(slots=True)
class _PreMatchPlayerView:
    id: str
    rating_value: float
    games_played: int
    league: str | None
    position: str | None
    match_performance: _MatchPerformanceView
    other: dict[str, Any] | None = None


@dataclass(slots=True)
class _PreMatchTeamView:
    id: str
    players: list[_PreMatchPlayerView]
    rating_value: float


class _PlayerPerformanceRatingCore(RatingGenerator):
    """
    Offense/Defense version:

    Player OFF rating is updated from the player's own performance_column.
    Player DEF rating is updated from the declared defense_performance_column
    (participation-weighted over the side's participating rows). Only without
    a declared value for a participating row is it derived as
        def_perf(team) = 1 - off_perf(opponent_team)
    which then applies to all players on that team in that match.

    Predictions:
      - player offense vs opponent TEAM defense
      - player defense vs opponent TEAM offense
    """

    # Constructor defaults __init__ stores in another form (spforge/saved_state.py).
    _saved_state_defaults = {
        "confidence_shocks": FromDefault(lambda d: dict(d or {})),
        "extra_granularity": FromDefault(lambda d: list(d) if d else []),
        "rating_transition_shifts": FromDefault(lambda d: dict(d or {})),
        "defense_rating_transition_shifts": FromDefault(lambda d: dict(d or {})),
    }

    # Optional period-transition shifts; a fitted state saved without them has none.
    rating_transition_shift_column: str | None = None
    rating_transition_shifts: dict[str, float] = {}  # noqa: RUF012 - replaced per instance
    defense_rating_transition_shifts: dict[str, float] = {}  # noqa: RUF012 - replaced per instance

    @property
    def context_feature_columns(self) -> tuple[str, ...]:
        """Row columns the rating reads besides its own state: its predictor's context terms
        (e.g. a league environment offset) and its confidence-shock columns, known before the match.
        Terms the kernels compute from the rating state (the teammate terms) are not columns."""
        if getattr(self, "opponent_context_entity_2", None):
            return tuple(
                f
                for f in self._performance_features
                if f not in COMPUTED_PERFORMANCE_FEATURES
                and f not in ("opponent_context_state", "opponent_context_state_2")
            )
        if self.opponent_context_entity:
            return tuple(
                f
                for f in self._performance_features
                if f not in COMPUTED_PERFORMANCE_FEATURES and f != "opponent_context_state"
            )
        return tuple(
            f for f in self._performance_features if f not in COMPUTED_PERFORMANCE_FEATURES
        )

    @property
    def start_offense_league_quantile(self) -> float:
        return float(getattr(self, "_start_league_quantile", 0.2))

    @start_offense_league_quantile.setter
    def start_offense_league_quantile(self, value: float) -> None:
        quantile = float(value)
        self._start_league_quantile = quantile
        if hasattr(self, "start_rating_generator"):
            self.start_rating_generator.league_quantile = quantile

    @property
    def start_defense_league_quantile(self) -> float:
        return float(getattr(self, "_start_defense_league_quantile", 0.8))

    @start_defense_league_quantile.setter
    def start_defense_league_quantile(self, value: float) -> None:
        quantile = float(value)
        self._start_defense_league_quantile = quantile
        if hasattr(self, "defense_start_rating_generator"):
            self.defense_start_rating_generator.league_quantile = quantile

    @property
    def start_newcomer_experience_games(self) -> int:
        return int(getattr(self, "_start_newcomer_experience_games", 0))

    @start_newcomer_experience_games.setter
    def start_newcomer_experience_games(self, value: int) -> None:
        games = int(value)
        self._start_newcomer_experience_games = games
        if hasattr(self, "start_rating_generator"):
            self.start_rating_generator.newcomer_experience_games = games

    @property
    def start_defense_newcomer_experience_games(self) -> int:
        return int(getattr(self, "_start_defense_newcomer_experience_games", 0))

    @start_defense_newcomer_experience_games.setter
    def start_defense_newcomer_experience_games(self, value: int) -> None:
        games = int(value)
        self._start_defense_newcomer_experience_games = games
        if hasattr(self, "defense_start_rating_generator"):
            self.defense_start_rating_generator.newcomer_experience_games = games

    @property
    def start_max_days_ago_league_entities(self) -> int:
        return int(getattr(self, "_start_max_days_ago_league_entities", 600))

    @start_max_days_ago_league_entities.setter
    def start_max_days_ago_league_entities(self, value: int) -> None:
        max_days = int(value)
        self._start_max_days_ago_league_entities = max_days
        if hasattr(self, "start_rating_generator"):
            self.start_rating_generator.max_days_ago_league_entities = max_days

    def __init__(
        self,
        performance_column: str,
        performance_weights: list[ColumnWeight | dict[str, float]] | None = None,
        performance_manager: PerformanceManager | None = None,
        auto_scale_performance: bool = False,
        performance_predictor: Literal[
            "difference", "mean", "ignore_opponent", "linear_difference"
        ] = "difference",
        use_off_def_split: bool = True,
        shared_defense_credit: bool = False,
        defense_prediction_uses_opponent_role: bool = False,
        defense_prediction_uses_team_mixture: bool = False,
        defense_context_side: str = "own",
        defense_prediction_uses_observed_team_mixture: bool = False,
        defense_weighted_team_rating: bool = False,
        rating_change_multiplier_offense: float | None = None,
        rating_change_multiplier_defense: float | None = None,
        confidence_days_ago_multiplier: float = 0.06,
        confidence_max_days: int = 90,
        confidence_value_denom: float = 140,
        confidence_max_sum: float = 150,
        confidence_weight: float = 0.9,
        features_out: list[RatingKnownFeatures] | None = None,
        non_predictor_features_out: list[RatingKnownFeatures | RatingUnknownFeatures] | None = None,
        min_rating_change_multiplier_ratio: float = 0.1,
        confidence_shocks: dict[str, float] | None = None,
        start_league_ratings: dict[str, float] | None = None,
        start_offense_league_quantile: float = 0.2,
        start_team_rating_subtract: float = 80,
        start_team_weight: float = 0,
        start_max_days_ago_league_entities: int = 600,
        start_newcomer_experience_games: int = 0,
        start_defense_newcomer_experience_games: int = 0,
        start_newcomer_experience_split: bool = False,
        start_prior_column: str | None = None,
        start_prior_games: float = 0.0,
        start_prior_evidence_gain: bool = False,
        start_prior_label_games: int | None = None,
        start_prior_implied_label: bool = False,
        start_prior_debut_column: str | None = None,
        start_prior_debut_start_month: int | None = None,
        start_prior_keep_level: bool = False,
        arithmetic_log_step: bool = False,
        start_newcomer_uncertainty: float = 0.0,
        start_min_match_count_team_rating: int = 2,
        start_defense_league_ratings: dict[str, float] | None = None,
        start_defense_league_quantile: float | None = None,
        column_names: ColumnNames | None = None,
        output_suffix: str | None = None,
        scale_participation_weights: bool = False,
        auto_scale_participation_weights: bool = True,
        rating_mean_adjustment_enabled: bool = False,
        rating_mean_adjustment_target: float | None = None,
        rating_mean_adjustment_check_frequency: int = 50,
        rating_mean_adjustment_active_days: int = 250,
        defense_performance_column: str | None = None,
        defense_position_group_column: str | None = None,
        defense_participation_weight_multipliers: dict[str, float] | None = None,
        defense_update_participation_weight_multipliers: dict[str, float] | None = None,
        defense_projection_participation_weight_multipliers: dict[str, float] | None = None,
        offense_update_prior_strength: float | dict[str, float] | None = None,
        offense_update_participation_weight_multipliers: dict[str, float] | None = None,
        offense_update_flag_column: str | None = None,
        offense_update_flag_multiplier: float = 1.0,
        offense_update_flag_performance_scale: float = 1.0,
        offense_update_flag_performance_exponent: float = 0.0,
        offense_update_flag_fit_performance_mapping: bool = False,
        offense_update_flag_fit_newcomer_only: bool = False,
        defense_event_credit_column: str | None = None,
        defense_event_credit_multiplier: float = 0.0,
        auto_scale_defense_performance: bool = False,
        defense_performance_weights: list[ColumnWeight] | None = None,
        defense_performance_manager: PerformanceManager | None = None,
        defense_lower_is_better: bool = False,
        extra_granularity: list[str] | None = None,
        exact_group_reductions: bool = False,
        **kwargs: Any,
    ):
        super().__init__(
            performance_column=performance_column,
            column_names=column_names,
            output_suffix=output_suffix,
            rating_change_multiplier_offense=required_update_multiplier(
                rating_change_multiplier_offense, "rating_change_multiplier_offense"
            ),
            rating_change_multiplier_defense=resolve_defense_update_multiplier(
                rating_change_multiplier_defense, use_off_def_split=use_off_def_split
            ),
            confidence_days_ago_multiplier=confidence_days_ago_multiplier,
            confidence_max_days=confidence_max_days,
            confidence_value_denom=confidence_value_denom,
            confidence_max_sum=confidence_max_sum,
            confidence_weight=confidence_weight,
            min_rating_change_multiplier_ratio=min_rating_change_multiplier_ratio,
            features_out=features_out,  # unsuffixed (enums)
            performance_manager=performance_manager,
            auto_scale_performance=auto_scale_performance,
            performance_predictor=performance_predictor,
            performance_weights=performance_weights,
            non_predictor_features_out=non_predictor_features_out,  # unsuffixed (enums)
            **kwargs,
        )

        self._derive_column_names()

        self.start_league_ratings = start_league_ratings
        self.start_offense_league_quantile = start_offense_league_quantile
        self.start_team_rating_subtract = start_team_rating_subtract
        self.start_team_weight = start_team_weight
        self.start_max_days_ago_league_entities = start_max_days_ago_league_entities
        self.start_newcomer_experience_games = start_newcomer_experience_games
        self.start_defense_newcomer_experience_games = start_defense_newcomer_experience_games
        # Off (today's output): the newcomer curve learns each newcomer's full
        # rating change, summed over the newcomers sharing a column, and can
        # diverge at a fast update (a precision update's entry step, a rookie
        # class debuting together). On: each column learns the share of its
        # newcomers' miss their own steps left, averaged over them, and every
        # rating carries its column's current value; stable for every step
        # (see _learn_and_apply_experience_offsets).
        self.start_newcomer_experience_split = bool(start_newcomer_experience_split)
        # A row column with an entity's pre-entry evidence (null when absent).
        # An entity with one starts its offense rating where earlier
        # prior-started entities of its population settled, by least squares
        # on their priors (learned chronologically inside the rating).
        self.start_prior_column = start_prior_column
        # How many games of evidence the prior is worth (0: no prior gain).
        self.start_prior_games = float(start_prior_games)
        # False: the prior's gain wears off with the entity's games, as if each
        # game were a full-weight observation. True: it wears off with the
        # participation evidence the entity accumulates (the entry-uncertainty
        # step of start_newcomer_uncertainty, started from the prior's
        # uncertainty), so a game with little participation uses up little of
        # the prior. start_prior_games then counts full-weight observations.
        self.start_prior_evidence_gain = bool(start_prior_evidence_gain)
        # Log target only: move the expected rate a share of the way to the
        # observed rate (an unbiased mean) instead of the working-residual
        # step, whose fixed point overpredicts by each rating's state variance.
        self.arithmetic_log_step = bool(arithmetic_log_step)
        # Initial excess uncertainty of a new entity's offense rating, relative
        # to the settled uncertainty its steady step implies (0: off). Its
        # step is then the Kalman gain, faster while its evidence is thin.
        self.start_newcomer_uncertainty = float(start_newcomer_uncertainty)
        if (
            not math.isfinite(self.start_newcomer_uncertainty)
            or self.start_newcomer_uncertainty < 0
        ):
            raise ValueError("start_newcomer_uncertainty must be finite and nonnegative")
        # After how many games a prior-started entity labels the prior map
        # (None: once the start has washed out at the steady speed, ~2/speed
        # games). Entities that leave before the label game never teach the
        # map, so a slow rating whose short-career entities differ from its
        # survivors needs an earlier label; the prior gain then makes the
        # early rating a precision-weighted mean of the entity's own games.
        self.start_prior_label_games = (
            None if start_prior_label_games is None else int(start_prior_label_games)
        )
        # False: the label is the entity's rating at the label game, which a
        # rating with a large prior strength still holds mostly at its start.
        # True: the label is the entity's weight-averaged implied rating over
        # its games up to the label game (pre-game rating plus the residual
        # over the prediction's slope), which carries none of the start.
        self.start_prior_implied_label = bool(start_prior_implied_label)
        # A row column with the season the entity debuted in (structural
        # eligibility). Set, the prior holds only on rows of that season or
        # before: an entity first seen after its debut season has history the
        # rating never saw, so it neither starts from the prior nor labels it.
        # Seasons start in start_prior_debut_start_month (year - (month < it)).
        self.start_prior_debut_column = start_prior_debut_column
        self.start_prior_debut_start_month = start_prior_debut_start_month
        if (start_prior_debut_column is None) != (start_prior_debut_start_month is None):
            raise ValueError(
                "start_prior_debut_column and start_prior_debut_start_month are set together"
            )
        if (
            start_prior_debut_start_month is not None
            and not 1 <= int(start_prior_debut_start_month) <= 12
        ):
            raise ValueError("start_prior_debut_start_month must be a month (1-12)")
        if start_prior_debut_column is not None and start_prior_column is None:
            raise ValueError("start_prior_debut_column requires start_prior_column")
        # False: a prior-started entity starts at the map's least-squares
        # rating at its prior. True: it starts at its population's start moved
        # by the map's slope times its prior's distance from the mean prior of
        # the entities that taught the map, so the prior spreads the start
        # without moving the population's start level.
        self.start_prior_keep_level = bool(start_prior_keep_level)
        if self.start_prior_keep_level and start_prior_column is None:
            raise ValueError("start_prior_keep_level requires start_prior_column")
        self.start_min_match_count_team_rating = start_min_match_count_team_rating
        self.start_defense_league_ratings = (
            start_league_ratings
            if start_defense_league_ratings is None
            else start_defense_league_ratings
        )
        self.start_defense_league_quantile = (
            1.0 - start_offense_league_quantile
            if start_defense_league_quantile is None
            else start_defense_league_quantile
        )

        if hasattr(self._performance_predictor, "reference_rating"):
            effective_start = None

            if self.start_league_ratings:
                league_ratings = list(self.start_league_ratings.values())
                effective_start = sum(league_ratings) / len(league_ratings)

            if effective_start is None:
                effective_start = 1000

            self._performance_predictor.reference_rating = effective_start

        # Declared row columns that make a player's level less certain (a team
        # change, a long absence, a new role): each lowers her confidence by its
        # tuned size times the column's value before that game's update.
        self.confidence_shocks = {
            str(column): float(size) for column, size in (confidence_shocks or {}).items()
        }
        self.column_names = column_names
        self.extra_granularity: list[str] = list(extra_granularity) if extra_granularity else []

        self.use_off_def_split = bool(use_off_def_split)
        # A defender's on-court outcome is the five defenders' together: with
        # shared credit his expected outcome is his side's defense rating, so
        # each is moved by his share of the side's miss, not judged alone.
        self.shared_defense_credit = bool(shared_defense_credit)
        self.defense_prediction_uses_opponent_role = bool(defense_prediction_uses_opponent_role)
        self.defense_prediction_uses_team_mixture = bool(defense_prediction_uses_team_mixture)
        if self.defense_prediction_uses_team_mixture and not (
            self.use_off_def_split
            and self.shared_defense_credit
            and self.defense_prediction_uses_opponent_role
            and defense_performance_column is not None
            and self.column_names is not None
            and self.column_names.projected_participation_weight is not None
            and not defense_lower_is_better
            and not auto_scale_defense_performance
        ):
            raise ValueError(
                "Team-mixture defense prediction requires an explicit allowed-outcome "
                "defense target on the offense scale, shared defense credit, "
                "opponent-role semantics and an offense/defense split"
            )

        self.defense_prediction_uses_observed_team_mixture = bool(
            defense_prediction_uses_observed_team_mixture
        )
        if self.defense_prediction_uses_observed_team_mixture and (
            defense_context_side != "opponent"
            or not self.use_off_def_split
            or defense_performance_column is None
            or defense_lower_is_better
            or auto_scale_defense_performance
            or self.defense_prediction_uses_opponent_role
            or self.defense_prediction_uses_team_mixture
        ):
            raise ValueError(
                "Observed team mixture requires an explicit allowed-outcome target "
                "on the offense scale, split opponent observation context, "
                "and is distinct from legacy role and projected mixture modes"
            )
        if defense_context_side not in {"own", "opponent"}:
            raise ValueError("Defense context side must be own or opponent")
        if defense_context_side == "opponent" and (
            not use_off_def_split or defense_performance_column is None
        ):
            raise ValueError("Opponent context requires explicit split defensive observations")
        self.defense_context_side = defense_context_side
        if defense_context_side == "opponent" and self.defense_prediction_uses_team_mixture:
            raise ValueError("Raw observed context and projected team mixture are distinct modes")
        # A side's defense rating averages its defenders by their projected
        # defensive participation instead of by their projected offense usage.
        self.defense_weighted_team_rating = bool(defense_weighted_team_rating)
        # Team and match rating means (features out) are correctly rounded and
        # independent of row order (spforge.utils). Off: the engine's own.
        self.exact_group_reductions = bool(exact_group_reductions)
        if (
            self.defense_weighted_team_rating
            and not self.column_names.projected_defense_participation_weight
        ):
            raise ValueError(
                "defense_weighted_team_rating requires "
                "column_names.projected_defense_participation_weight"
            )
        self.scale_participation_weights = bool(scale_participation_weights)
        self.auto_scale_participation_weights = bool(auto_scale_participation_weights)
        self._participation_weight_max: float | None = None
        self._projected_participation_weight_max: float | None = None
        self._defense_participation_weight_max: float | None = None
        self._projected_defense_participation_weight_max: float | None = None

        self._player_off_ratings: dict[str, PlayerRating] = {}
        self._player_def_ratings: dict[str, PlayerRating] = {}

        self._rating_mean_adjustment_enabled = bool(rating_mean_adjustment_enabled)
        self._rating_mean_adjustment_target = (
            None if rating_mean_adjustment_target is None else float(rating_mean_adjustment_target)
        )
        self._rating_mean_adjustment_check_frequency = int(rating_mean_adjustment_check_frequency)
        self._rating_mean_adjustment_active_days = int(rating_mean_adjustment_active_days)
        self._population_anchor: np.ndarray | None = None

        self.defense_performance_column = defense_performance_column
        self.defense_position_group_column = defense_position_group_column
        self.defense_participation_weight_multipliers = {
            str(group): float(multiplier)
            for group, multiplier in (defense_participation_weight_multipliers or {}).items()
        }
        if any(
            not math.isfinite(multiplier) or multiplier < 0.0
            for multiplier in self.defense_participation_weight_multipliers.values()
        ):
            raise ValueError(
                "defense_participation_weight_multipliers must be finite and non-negative"
            )
        self.defense_update_participation_weight_multipliers = (
            {
                str(group): float(multiplier)
                for group, multiplier in defense_update_participation_weight_multipliers.items()
            }
            if defense_update_participation_weight_multipliers is not None
            else None
        )
        self.defense_projection_participation_weight_multipliers = (
            {
                str(group): float(multiplier)
                for group, multiplier in defense_projection_participation_weight_multipliers.items()
            }
            if defense_projection_participation_weight_multipliers is not None
            else None
        )
        for name, multipliers in (
            (
                "defense_update_participation_weight_multipliers",
                self.defense_update_participation_weight_multipliers,
            ),
            (
                "defense_projection_participation_weight_multipliers",
                self.defense_projection_participation_weight_multipliers,
            ),
        ):
            if multipliers is not None and any(
                not math.isfinite(multiplier) or multiplier < 0.0
                for multiplier in multipliers.values()
            ):
                raise ValueError(f"{name} must be finite and non-negative")
        # Positions whose offense rating is a running shrunk mean: a row's raw
        # observation count is its weight and it moves the rating by
        # count / (accumulated observations + k) of its residual. Other rows
        # keep the confidence-scheduled multiplier on scaled participation.
        # A single number is one k for every row (no position column).
        self.offense_update_prior_strength = (
            None
            if offense_update_prior_strength is None
            else float(offense_update_prior_strength)
            if isinstance(offense_update_prior_strength, (int, float))
            else {str(position): float(k) for position, k in offense_update_prior_strength.items()}
        )
        if self.offense_update_prior_strength is not None and any(
            not math.isfinite(k) or k <= 0.0
            for k in _prior_strength_values(self.offense_update_prior_strength)
        ):
            raise ValueError("offense_update_prior_strength must be finite and positive")
        # Per position group scale on each realized offense update step (the
        # offense counterpart of defense_update_participation_weight_multipliers).
        # Applied after scaling participation to [0, 1], so a group can update
        # faster as well as slower than the shared multiplier.
        self.offense_update_participation_weight_multipliers = (
            {
                str(group): float(multiplier)
                for group, multiplier in offense_update_participation_weight_multipliers.items()
            }
            if offense_update_participation_weight_multipliers is not None
            else None
        )
        if self.offense_update_participation_weight_multipliers is not None:
            if any(
                not math.isfinite(multiplier) or multiplier < 0.0
                for multiplier in self.offense_update_participation_weight_multipliers.values()
            ):
                raise ValueError(
                    "offense_update_participation_weight_multipliers must be finite and non-negative"
                )
            if not scale_participation_weights:
                raise ValueError(
                    "offense_update_participation_weight_multipliers scales the scaled participation "
                    "weight; it requires scale_participation_weights=True"
                )
        # Rows of a different kind of game (e.g. preseason) flagged by a boolean column:
        # their realized offense update step is scaled by a tuned multiplier. Off (None)
        # by default: every row updates as before.
        self.offense_update_flag_column = offense_update_flag_column
        self.offense_update_flag_multiplier = float(offense_update_flag_multiplier)
        if offense_update_flag_column is not None:
            if (
                not math.isfinite(self.offense_update_flag_multiplier)
                or self.offense_update_flag_multiplier < 0.0
            ):
                raise ValueError("offense_update_flag_multiplier must be finite and non-negative")
            if not scale_participation_weights:
                raise ValueError(
                    "offense_update_flag_multiplier scales the scaled participation weight; "
                    "it requires scale_participation_weights=True"
                )
        # A flagged row updates the rating with its performance times a tuned scale: the
        # other kind of game's level read on the regular games' scale (1.0: as observed).
        self.offense_update_flag_performance_scale = float(offense_update_flag_performance_scale)
        if (
            not math.isfinite(self.offense_update_flag_performance_scale)
            or self.offense_update_flag_performance_scale <= 0.0
        ):
            raise ValueError("offense_update_flag_performance_scale must be finite and positive")
        if offense_update_flag_column is None and self.offense_update_flag_performance_scale != 1.0:
            raise ValueError(
                "offense_update_flag_performance_scale needs an offense_update_flag_column"
            )
        # A flagged row's level follows the regular expectation E as S * (E / S)**(1 - k), S the
        # calibrated mean level (exp of the predictor's reference score), up to the scale above:
        # it updates toward performance * (E / S)**k (k = 0: as observed; log target only).
        self.offense_update_flag_performance_exponent = float(
            offense_update_flag_performance_exponent
        )
        if not math.isfinite(self.offense_update_flag_performance_exponent):
            raise ValueError("offense_update_flag_performance_exponent must be finite")
        if (
            offense_update_flag_column is None
            and self.offense_update_flag_performance_exponent != 0.0
        ):
            raise ValueError(
                "offense_update_flag_performance_exponent needs an offense_update_flag_column"
            )
        # Fitted instead of declared: each historical fit first replays the history with the
        # flagged rows not updating, fits each flagged row's performance / expectation, over
        # the entity's realized / expected ratio on its following unflagged rows (up to its
        # next flagged block), as exp(linear) in log(expectation / S) and 1 / (1 + the
        # entity's earlier unflagged games) (participation-weighted, the weighted mean ratio 1 given
        # both; refit on the expectations a replay with the mapping applied emits until it
        # reproduces itself), and removes that systematic part from their updates (scale
        # exp(-intercept), exponent -slope, and the newcomer term).
        self.offense_update_flag_fit_performance_mapping = bool(
            offense_update_flag_fit_performance_mapping
        )
        if self.offense_update_flag_fit_performance_mapping and (
            offense_update_flag_column is None
            or self.offense_update_flag_performance_scale != 1.0
            or self.offense_update_flag_performance_exponent != 0.0
        ):
            raise ValueError(
                "offense_update_flag_fit_performance_mapping needs an offense_update_flag_column "
                "and replaces a declared performance scale or exponent"
            )
        # The fitted mapping keeps only its newcomer term (shift and exponent held at 0): an
        # established entity's flagged rows update as observed.
        self.offense_update_flag_fit_newcomer_only = bool(offense_update_flag_fit_newcomer_only)
        if (
            self.offense_update_flag_fit_newcomer_only
            and not self.offense_update_flag_fit_performance_mapping
        ):
            raise ValueError(
                "offense_update_flag_fit_newcomer_only needs offense_update_flag_fit_performance_mapping"
            )
        self.offense_update_flag_fitted_log_shift = 0.0
        self.offense_update_flag_fitted_exponent = 0.0
        self.offense_update_flag_fitted_newcomer_shift = 0.0
        self.defense_event_credit_column = defense_event_credit_column
        self.defense_event_credit_multiplier = float(defense_event_credit_multiplier)
        if (
            not math.isfinite(self.defense_event_credit_multiplier)
            or self.defense_event_credit_multiplier < 0.0
        ):
            raise ValueError("defense_event_credit_multiplier must be finite and non-negative")
        self.auto_scale_defense_performance = bool(auto_scale_defense_performance)
        self.defense_performance_weights = defense_performance_weights
        self.defense_lower_is_better = bool(defense_lower_is_better)
        self._defense_performance_manager = self._create_defense_performance_manager(
            defense_performance_manager
        )
        if self._defense_performance_manager:
            self.defense_performance_column = self._defense_performance_manager.performance_column
        if not self.use_off_def_split:
            declared_defense = {
                "defense_performance_column": self.defense_performance_column is not None,
                "defense_position_group_column": self.defense_position_group_column is not None,
                "defense_participation_weight_multipliers": bool(
                    self.defense_participation_weight_multipliers
                ),
                "defense_update_participation_weight_multipliers": bool(
                    self.defense_update_participation_weight_multipliers
                ),
                "defense_projection_participation_weight_multipliers": bool(
                    self.defense_projection_participation_weight_multipliers
                ),
                "defense_event_credit_column": self.defense_event_credit_column is not None,
                "defense_event_credit_multiplier": self.defense_event_credit_multiplier != 0.0,
                "auto_scale_defense_performance": self.auto_scale_defense_performance,
                "defense_performance_weights": bool(self.defense_performance_weights),
                "defense_lower_is_better": self.defense_lower_is_better,
                "shared_defense_credit": self.shared_defense_credit,
                "defense_prediction_uses_opponent_role": self.defense_prediction_uses_opponent_role,
                "defense_prediction_uses_team_mixture": self.defense_prediction_uses_team_mixture,
                "defense_weighted_team_rating": self.defense_weighted_team_rating,
                "start_defense_league_ratings": start_defense_league_ratings is not None,
                "start_defense_league_quantile": start_defense_league_quantile is not None,
                "start_defense_newcomer_experience_games": start_defense_newcomer_experience_games
                != 0,
            }
            if declared := sorted(name for name, given in declared_defense.items() if given):
                raise ValueError(
                    "A rating without the offense/defense split (use_off_def_split=False) has one "
                    f"state per entity and no defense; remove {declared}"
                )

        self.start_rating_generator = StartRatingGenerator(
            league_ratings=self.start_league_ratings,
            league_quantile=self.start_offense_league_quantile,
            min_match_count_team_rating=self.start_min_match_count_team_rating,
            team_weight=self.start_team_weight,
            team_rating_subtract=self.start_team_rating_subtract,
            max_days_ago_league_entities=self.start_max_days_ago_league_entities,
            newcomer_experience_games=self.start_newcomer_experience_games,
        )
        self.defense_start_rating_generator = StartRatingGenerator(
            league_ratings=self.start_defense_league_ratings,
            league_quantile=self.start_defense_league_quantile,
            min_match_count_team_rating=self.start_min_match_count_team_rating,
            team_weight=self.start_team_weight,
            team_rating_subtract=self.start_team_rating_subtract,
            max_days_ago_league_entities=self.start_max_days_ago_league_entities,
            newcomer_experience_games=self.start_defense_newcomer_experience_games,
        )

    def _derive_column_names(self) -> None:
        """Every output column name, derived from the suffix.

        Called on construction and on load, so a state saved before a column
        existed still names it (such a model cannot have requested it).
        """
        self.PLAYER_OFF_RATING_COL = self._suffix(str(RatingKnownFeatures.PLAYER_OFF_RATING))
        self.PLAYER_OFF_CONFIDENCE_COL = self._suffix(
            str(RatingKnownFeatures.PLAYER_OFF_CONFIDENCE)
        )
        self.IN_CALIBRATION_EVIDENCE_COL = self._suffix(
            str(RatingKnownFeatures.IN_CALIBRATION_EVIDENCE)
        )
        self.PLAYER_DEF_RATING_COL = self._suffix(str(RatingKnownFeatures.PLAYER_DEF_RATING))

        self.PLAYER_PRED_OFF_PERF_COL = self._suffix(
            str(RatingUnknownFeatures.PLAYER_PREDICTED_OFF_PERFORMANCE)
        )
        self.PLAYER_PRED_DEF_PERF_COL = self._suffix(
            str(RatingUnknownFeatures.PLAYER_PREDICTED_DEF_PERFORMANCE)
        )

        self.PLAYER_RATING_COL = self._suffix(str(RatingKnownFeatures.PLAYER_RATING))
        self.PLAYER_PRED_PERF_COL = self._suffix(
            str(RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE)
        )

        self.TEAM_RATING_PROJ_COL = self._suffix(str(RatingKnownFeatures.TEAM_RATING_PROJECTED))
        self.OPP_RATING_PROJ_COL = self._suffix(str(RatingKnownFeatures.OPPONENT_RATING_PROJECTED))
        self.DIFF_PROJ_COL = self._suffix(str(RatingKnownFeatures.TEAM_RATING_DIFFERENCE_PROJECTED))
        self.PLAYER_DIFF_PROJ_COL = self._suffix(
            str(RatingKnownFeatures.PLAYER_RATING_DIFFERENCE_PROJECTED)
        )
        self.MEAN_PROJ_COL = self._suffix(str(RatingKnownFeatures.RATING_MEAN_PROJECTED))
        self.PLAYER_DIFF_FROM_TEAM_PROJ_COL = self._suffix(
            str(RatingKnownFeatures.PLAYER_RATING_DIFFERENCE_FROM_TEAM_PROJECTED)
        )
        self.PLAYER_OPP_MEAN_PROJ_COL = self._suffix(
            str(RatingKnownFeatures.PLAYER_OPPONENT_MEAN_PROJECTED)
        )

        self.TEAM_OFF_RATING_PROJ_COL = self._suffix(
            str(RatingKnownFeatures.TEAM_OFF_RATING_PROJECTED)
        )
        self.TEAM_DEF_RATING_PROJ_COL = self._suffix(
            str(RatingKnownFeatures.TEAM_DEF_RATING_PROJECTED)
        )
        self.OPP_OFF_RATING_PROJ_COL = self._suffix(
            str(RatingKnownFeatures.OPPONENT_OFF_RATING_PROJECTED)
        )
        self.OPP_DEF_RATING_PROJ_COL = self._suffix(
            str(RatingKnownFeatures.OPPONENT_DEF_RATING_PROJECTED)
        )

        self.TEAM_RATING_COL = self._suffix(str(RatingUnknownFeatures.TEAM_RATING))
        self.OPP_RATING_COL = self._suffix(str(RatingUnknownFeatures.OPPONENT_RATING))
        self.DIFF_COL = self._suffix(str(RatingUnknownFeatures.TEAM_RATING_DIFFERENCE))

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Reject incomplete saved state; never manufacture historical policy."""
        # Saved before start percentiles were gated by population age; each
        # start generator keeps its saved decision when loaded.
        state.pop("_start_min_count_for_percentiles", None)
        state.pop("_start_defense_min_count_for_percentiles", None)
        # Constructor options the state predates load at their defaults
        # (RestoresInitParameters, spforge/saved_state.py).
        # A fixed start no longer exists: a state that used one must be rebuilt.
        for name in (
            "start_hardcoded_start_rating",
            "start_defense_hardcoded_start_rating",
        ):
            if state.pop(name, None) is not None:
                raise RuntimeError(
                    f"{type(self).__name__}: obsolete fitted rating state with a fixed start; rebuild"
                )
        super().__setstate__(state)
        self._derive_column_names()
        required = {
            "defense_start_rating_generator",
            "start_defense_league_ratings",
            "_start_defense_league_quantile",
            "defense_position_group_column",
            "defense_participation_weight_multipliers",
            "defense_update_participation_weight_multipliers",
            "defense_projection_participation_weight_multipliers",
            "defense_event_credit_column",
            "defense_event_credit_multiplier",
        }
        if missing := required.difference(state):
            raise RuntimeError(
                f"{type(self).__name__}: obsolete fitted rating state; rebuild; missing={sorted(missing)}"
            )

    def _create_defense_performance_manager(
        self, defense_performance_manager: PerformanceManager | None
    ) -> PerformanceManager | None:
        if defense_performance_manager:
            if (
                self.defense_performance_column
                and self.defense_performance_column
                != defense_performance_manager.performance_column
            ):
                defense_performance_manager.performance_column = self.defense_performance_column
            elif not self.defense_performance_column:
                self.defense_performance_column = defense_performance_manager.performance_column
            return defense_performance_manager

        if not self.defense_performance_column:
            return None

        if self.defense_performance_weights:
            weights = self.defense_performance_weights
            if isinstance(weights[0], dict):
                converted = []
                for w in weights:
                    wd = dict(w)
                    if "col" in wd and "name" not in wd:
                        wd["name"] = wd.pop("col")
                    converted.append(ColumnWeight(**wd))
                weights = converted
            return PerformanceWeightsManager(
                weights=weights,
                performance_column=self.defense_performance_column,
            )

        if self.auto_scale_defense_performance:
            return PerformanceManager(
                features=[self.defense_performance_column],
                performance_column=self.defense_performance_column,
            )

        return None

    def _with_expectation_level_offset(
        self, df: pl.DataFrame, *, learn: bool, fresh: bool
    ) -> pl.DataFrame:
        """The emitted expectation moved by its level's chronologically learned offset.

        A log target multiplies the expected rate by exp(offset); a logistic
        target adds the offset to the expected share's log-odds; a linear
        target adds the offset in target units (any sign).

        Rows are taken in date order; a date's rows are all emitted before any
        of its outcomes update the offsets, so an expectation only uses
        outcomes from earlier dates. ``learn`` rows with a realized outcome
        and a positive update weight update their level's offset; future rows
        never do. A fresh rating state starts fresh offsets and levels.
        """
        rate = float(getattr(self, "expectation_level_offset_rate", 0.0))
        if rate <= 0.0:
            return df
        target_model = self._performance_predictor.target_model_name
        if target_model not in ("log", "logistic", "linear"):
            raise ValueError(
                "expectation_level_offset_rate requires a log, logistic or linear target model"
            )
        logistic = target_model == "logistic"
        linear = target_model == "linear"
        if logistic and rate >= 1.0:
            # A full step would land a 0 or 1 share on an infinite log-odds.
            raise ValueError("expectation_level_offset_rate must be below 1 on a logistic target")
        expectation_columns = [
            column
            for column in (self.PLAYER_PRED_PERF_COL, self.PLAYER_EXPECTED_PERF_COL)
            if column in df.columns
        ]
        if not expectation_columns:
            raise ValueError(
                "expectation_level_offset_rate needs the rating's expectation in its output "
                f"({self.PLAYER_PRED_PERF_COL!r} or {self.PLAYER_EXPECTED_PERF_COL!r})"
            )
        if df.height == 0:
            return df
        raw = df.get_column(expectation_columns[0]).cast(pl.Float64).to_numpy().copy()
        pooled = bool(getattr(self, "expectation_level_offset_pooled", False))
        # UTC nanoseconds since the epoch, as whole days; pooled: the start
        # instant itself, so an expectation uses every earlier event's outcome
        # (as the rating does) and a fit up to any instant serves the same
        # expectation its history emits, also with several events on one day.
        day = _history_dates(df, self.column_names.start_date).cast(pl.Int64).to_numpy()
        if not pooled:
            day = day // 86_400_000_000_000
        # The rows the offset applies to: any finite expectation on a linear target.
        positive = np.isfinite(raw) if linear else np.isfinite(raw) & (raw > 0.0)
        if logistic:
            positive &= raw < 1.0
        if fresh:
            self._expectation_level_edges = None
            self._expectation_level_reference = None
            self._expectation_level_offsets = None
        if getattr(self, "expectation_level_offset_earlier_levels", False):
            if self._expectation_level_offsets is None:
                if not learn:
                    raise ValueError(
                        "expectation level offset has no fitted levels; fit history first"
                    )
                self._expectation_level_offsets = np.zeros(
                    int(self.expectation_level_offset_bins), dtype=np.float64
                )
            reference = self._expectation_level_reference
            if reference is None:
                reference = np.empty(0, dtype=np.float64)
            if learn:
                levels, ranked, reference = _earlier_expectation_levels(
                    reference, day, raw, positive, int(self.expectation_level_offset_bins)
                )
                self._expectation_level_reference = reference
            else:
                levels, ranked = _earlier_expectation_levels_unlearned(
                    reference, day, raw, positive, int(self.expectation_level_offset_bins)
                )
            # A row with no earlier expectation has no level: emitted as is,
            # and its outcome moves no offset.
            positive = positive & ranked
        elif self._expectation_level_edges is None:
            if not learn:
                raise ValueError("expectation level offset has no fitted levels; fit history first")
            if not positive.any():
                raise ValueError(
                    "expectation level offset needs positive expectations to set levels"
                )
            early = positive & (day <= np.quantile(day[positive], 0.25))
            bins = int(self.expectation_level_offset_bins)
            self._expectation_level_edges = np.quantile(
                raw[early], np.linspace(0.0, 1.0, bins + 1)[1:-1]
            ).astype(np.float64)
            self._expectation_level_offsets = np.zeros(bins, dtype=np.float64)
        if not getattr(self, "expectation_level_offset_earlier_levels", False):
            levels = np.searchsorted(
                self._expectation_level_edges, np.where(positive, raw, 0.0)
            ).astype(np.int64)
        if learn and self.performance_column in df.columns:
            outcome = df.get_column(self.performance_column).cast(pl.Float64).to_numpy()
            weight = self._expectation_level_update_weight(df)
            update = positive & np.isfinite(outcome) & (weight > 0.0)
            if not linear:
                update &= outcome >= 0.0
            if logistic:
                update &= outcome <= 1.0
        else:
            outcome = np.zeros(df.height, dtype=np.float64)
            weight = np.zeros(df.height, dtype=np.float64)
            update = np.zeros(df.height, dtype=np.bool_)
        order = np.argsort(day, kind="stable").astype(np.int64)
        offsets = self._expectation_level_offsets.copy()
        adjusted = _expectation_level_offset_pass(
            kernel_input(order),
            kernel_input(day),
            kernel_input(raw),
            kernel_input(positive),
            kernel_input(levels),
            kernel_input(outcome),
            kernel_input(weight),
            kernel_input(update),
            offsets,
            rate,
            logistic,
            linear,
            pooled,
        )
        self._expectation_level_offsets = offsets
        return df.with_columns(pl.Series(column, adjusted) for column in expectation_columns)

    def _expectation_level_update_weight(self, df: pl.DataFrame) -> np.ndarray:
        """The rating's own update weight of a row: its scaled participation, clipped to [0, 1].

        When ``expectation_level_offset_unclipped_weight`` is enabled with unscaled
        participation weights (e.g. attempt counts), return nonnegative raw weights
        so pooled level offsets match the exposure-weighted mean outcome.
        """
        cn = self.column_names
        column = cn.participation_weight if cn else None
        if not column or column not in df.columns:
            return np.ones(df.height, dtype=np.float64)
        values = np.nan_to_num(df.get_column(column).cast(pl.Float64).to_numpy(), nan=0.0)
        scale = getattr(self, "_participation_weight_max", None)
        if self.scale_participation_weights and scale is not None and scale > 0:
            values = values / float(scale)
        if self.expectation_level_offset_unclipped_weight and not (
            self.scale_participation_weights and scale is not None and scale > 0
        ):
            return np.maximum(values, 0.0)
        return np.clip(values, 0.0, 1.0)

    def _reset_rating_state(self) -> None:
        """Clear all accumulated rating state for re-processing."""
        self._expectation_level_edges = None
        self._expectation_level_reference = None
        self._expectation_level_offsets = None
        self._player_off_ratings = {}
        self._player_def_ratings = {}
        self._population_anchor = None
        self.start_rating_generator.reset()
        self._performance_predictor.reset()

    def _maybe_enable_participation_weight_scaling(self, df: DataFrame) -> None:
        if self.scale_participation_weights or not self.auto_scale_participation_weights:
            return
        cn = self.column_names
        if not cn:
            return

        pl_df = df.to_native() if df.implementation.is_polars() else df.to_polars().to_native()

        def _out_of_bounds(col_name: str | None) -> bool:
            if not col_name or col_name not in df.columns:
                return False
            col = pl_df[col_name]
            min_val = col.min()
            max_val = col.max()
            if min_val is None or max_val is None:
                return False
            eps = 1e-6
            return min_val < -eps or max_val > (1.0 + eps)

        if (
            _out_of_bounds(cn.participation_weight)
            or _out_of_bounds(cn.projected_participation_weight)
            or _out_of_bounds(cn.defense_participation_weight)
            or _out_of_bounds(cn.projected_defense_participation_weight)
        ):
            self.scale_participation_weights = True
            logging.warning(
                "Auto-scaling participation weights because values exceed [0, 1]. "
                "Set scale_participation_weights=True explicitly to silence this warning."
            )

    def _set_participation_weight_max(self, df: DataFrame) -> None:
        self._participation_weight_max = None
        self._projected_participation_weight_max = None
        self._defense_participation_weight_max = None
        self._projected_defense_participation_weight_max = None
        if not self.scale_participation_weights:
            return
        cn = self.column_names
        if not cn:
            return

        pl_df = df.to_native() if df.implementation.is_polars() else df.to_polars().to_native()

        if cn.participation_weight and cn.participation_weight in df.columns:
            q_val = pl_df[cn.participation_weight].quantile(0.99, "linear")
            if q_val is not None:
                self._participation_weight_max = float(q_val)

        if cn.projected_participation_weight and cn.projected_participation_weight in df.columns:
            q_val = pl_df[cn.projected_participation_weight].quantile(0.99, "linear")
            if q_val is not None:
                self._projected_participation_weight_max = float(q_val)

        if cn.defense_participation_weight and cn.defense_participation_weight in df.columns:
            q_val = (
                pl_df.select(
                    self._defense_realized_weight_expression(
                        cn.defense_participation_weight
                    ).quantile(0.99, "linear")
                )
                .to_series()
                .item()
            )
            if q_val is not None:
                self._defense_participation_weight_max = float(q_val)
        elif self._participation_weight_max is not None:
            self._defense_participation_weight_max = self._participation_weight_max

        if (
            cn.projected_defense_participation_weight
            and cn.projected_defense_participation_weight in df.columns
        ):
            q_val = (
                pl_df.select(
                    self._defense_position_weight_expression(
                        cn.projected_defense_participation_weight,
                        multipliers=self._defense_projection_multipliers(),
                    ).quantile(0.99, "linear")
                )
                .to_series()
                .item()
            )
            if q_val is not None:
                self._projected_defense_participation_weight_max = float(q_val)

    @property
    def _start_group_column(self) -> str | None:
        """The declared start rating group, else the position (unchanged behaviour when no group is declared)."""
        cn = self.column_names
        return getattr(cn, "start_rating_group", None) or cn.position

    @property
    def _start_population_column(self) -> str | None:
        """Column naming a new entity's start population.

        Entities of different start rating groups (positions by default) never
        share one: a percentile or active-entity count over mixed groups
        describes no group.
        """
        cn = self.column_names
        return _START_POPULATION if self._start_group_column else cn.league

    @property
    def _start_prior_column_name(self) -> str | None:
        if self.start_prior_debut_column is not None:
            return _DEBUT_PRIOR
        return self.start_prior_column

    def _encoded_player_start_priors(
        self,
        work_df: pl.DataFrame,
        player_indices: np.ndarray,
        n_players: int,
        prior_values: dict[Any, float] | None = None,
    ) -> np.ndarray:
        """Each player's start prior (NaN without one) from its first row;
        ``prior_values`` keeps them by player id."""
        priors = np.full(n_players, np.nan, dtype=np.float64)
        column = self._start_prior_column_name
        if column is None:
            return priors
        seen = np.zeros(n_players, dtype=np.bool_)
        for player_index, value, player_id in zip(
            player_indices,
            work_df[column].to_list(),
            work_df[self.column_names.player_id].to_list(),
            strict=True,
        ):
            if seen[player_index]:
                continue
            seen[player_index] = True
            if value is not None and math.isfinite(float(value)):
                priors[player_index] = float(value)
                if prior_values is not None:
                    prior_values[player_id] = float(value)
        return priors

    def _state_start_priors(self, state: ArrayPlayerRatingState) -> np.ndarray:
        priors = np.full(state.off_rating.shape[0], np.nan, dtype=np.float64)
        # Kept by the id the rows carry (a number, say); the state names every entity canonically.
        prior_values = {
            canonical_player_id(player_id): value
            for player_id, value in self.start_rating_generator.prior_values.items()
        }
        if prior_values:
            for state_index, player_id in enumerate(state.ids):
                value = prior_values.get(player_id)
                if value is not None:
                    priors[state_index] = value
        return priors

    def _start_prior_kwargs(
        self, priors: np.ndarray, league_names: tuple[Any, ...], *, fresh: bool
    ) -> dict[str, Any]:
        """Kernel prior arguments; prior stats are indexed by population + 1."""
        stats = np.zeros((len(league_names) + 1, 5), dtype=np.float64)
        if self.start_prior_keep_level:
            stats = np.zeros((len(league_names) + 1, 6), dtype=np.float64)
            stats[:, 5] = 1.0
        kernel_start_prior_options = (
            self.start_prior_implied_label,
            self.start_prior_keep_level,
            self.start_prior_debut_column is not None,
        )
        if any(kernel_start_prior_options):
            self._require_start_prior_options_supported()
        if not fresh:
            for slot, league in enumerate((None, *league_names)):
                saved = self.start_rating_generator.prior_stats.get(league)
                if saved is not None:
                    stats[slot] = saved
        return {
            "player_start_priors": priors,
            "start_prior_gain_ratios": self._start_prior_gain_ratios(),
            "start_prior_uncertainty": self._start_prior_uncertainty(),
            "start_prior_stats": stats,
            "start_prior_label_games": self._start_prior_label_game_count(),
            "start_prior_label_sums": (
                np.zeros(priors.shape[0], dtype=np.float64)
                if self.start_prior_implied_label and self._start_prior_column_name
                else np.empty(0, dtype=np.float64)
            ),
        }

    def _require_start_prior_options_supported(self) -> None:
        """The start-prior options run in this kernel; a kernel without them refuses."""

    def _start_prior_label_game_count(self) -> int:
        if not self._start_prior_column_name:
            return 0
        if self.start_prior_label_games is not None:
            if self.start_prior_label_games < 1:
                raise ValueError("start_prior_label_games must be at least 1")
            return self.start_prior_label_games
        speed = self.rating_change_multiplier_offense
        # Settled once the start has mostly washed out: ~2 / speed games.
        return int(math.ceil(2.0 / speed)) if speed > 0 else 0

    def _store_start_prior_stats(
        self, league_names: tuple[Any, ...], prior_kwargs: dict[str, Any]
    ) -> None:
        for slot, league in enumerate((None, *league_names)):
            row = prior_kwargs["start_prior_stats"][slot]
            if row[0] > 0:
                self.start_rating_generator.prior_stats[league] = [float(v) for v in row]

    def _start_prior_uncertainty(self) -> float:
        """A prior-started entity's initial excess uncertainty (NaN: off).

        The prior worth ``start_prior_games`` full-weight observations has
        uncertainty 1/k of one observation's noise; the settled uncertainty
        whose Kalman gain is the steady speed m is m / (1 - m). The excess is
        their ratio minus one (negative when the prior is surer than the
        settled state).
        """
        prior_games = self.start_prior_games
        speed = self.rating_change_multiplier_offense
        if not self.start_prior_evidence_gain or prior_games <= 0.0 or not 0.0 < speed < 1.0:
            return math.nan
        return (1.0 / prior_games) / (speed / (1.0 - speed)) - 1.0

    def _start_prior_gain_ratios(self) -> np.ndarray:
        """Kalman gain after g games, relative to the steady-state speed.

        The offense multiplier is the rating's steady-state gain m. A prior worth
        ``start_prior_games`` games starts the entity's uncertainty at 1/k of
        one game's noise; each game the gain is p/(p+1) and the uncertainty
        evolves as p/(p+1) + q, where q keeps the steady-state gain at m.
        """
        if self.start_prior_evidence_gain:
            return np.ones(0, dtype=np.float64)
        prior_games = self.start_prior_games
        speed = self.rating_change_multiplier_offense
        if prior_games <= 0.0 or not 0.0 < speed < 1.0:
            return np.ones(0, dtype=np.float64)
        steady = speed / (1.0 - speed)
        drift = steady * steady / (steady + 1.0)
        uncertainty = 1.0 / prior_games
        ratios = []
        for _ in range(_MAX_PRIOR_GAIN_GAMES):
            ratio = uncertainty / (uncertainty + 1.0) / speed
            ratios.append(ratio)
            if abs(ratio - 1.0) < 1e-4:
                break
            uncertainty = uncertainty / (uncertainty + 1.0) + drift
        return np.asarray(ratios, dtype=np.float64)

    def _with_start_population(self, df: pl.DataFrame) -> pl.DataFrame:
        cn = self.column_names
        debut = getattr(self, "start_prior_debut_column", None)
        if (
            debut is not None
            and _DEBUT_PRIOR not in df.columns
            and debut in df.columns
            and self.start_prior_column in df.columns
        ):
            date = pl.col(cn.start_date)
            if df.schema[cn.start_date] == pl.String:
                date = date.str.to_datetime(strict=True)
            season = date.dt.year().cast(pl.Int64) - (
                date.dt.month() < int(self.start_prior_debut_start_month)
            ).cast(pl.Int64)
            df = df.with_columns(
                pl.when(season <= pl.col(debut).cast(pl.Int64))
                .then(pl.col(self.start_prior_column).cast(pl.Float64))
                .otherwise(None)
                .alias(_DEBUT_PRIOR)
            )
        month = getattr(self, "rating_reversion_period_start_month", None)
        if month is not None and _REVERSION_PERIOD not in df.columns:
            date = pl.col(cn.start_date)
            if df.schema[cn.start_date] == pl.String:
                date = date.str.to_datetime(strict=True)
            months = int(getattr(self, "rating_reversion_period_months", 12))
            # Periods of ``months`` calendar months, aligned to the start
            # month; 12 is the season (year - (month < start month)).
            df = df.with_columns(
                (
                    (
                        date.dt.year().cast(pl.Int64) * 12
                        + date.dt.month().cast(pl.Int64)
                        - int(month)
                    )
                    // months
                )
                .cast(pl.Int64)
                .alias(_REVERSION_PERIOD)
            )
        if self._current_league_start_population and (not cn.league or cn.league not in df.columns):
            raise ValueError(
                "start_population_follows_current_league requires a declared league column"
            )
        group = self._start_group_column
        if not group:
            return df
        if self._current_league_start_population:
            keys = [cn.league, group]
            return df.with_columns(
                pl.concat_str(
                    [
                        pl.col(key).cast(pl.String).fill_null(_MISSING_START_POPULATION)
                        for key in keys
                    ],
                    separator="|",
                ).alias(_START_POPULATION)
            )
        keys = [cn.league, group] if cn.league else [group]
        return df.with_columns(
            pl.concat_str([pl.col(key).cast(pl.String) for key in keys], separator="|").alias(
                _START_POPULATION
            )
        )

    def _scale_participation_weight_columns(
        self, df: pl.DataFrame, *, realized: bool
    ) -> pl.DataFrame:
        """Create internal scaled participation weight columns without mutating originals.

        ``realized`` rows are historical updates; only they carry observed
        defensive event credit. Future rows never read it.
        """
        df = self._with_offense_update_prior(df)
        if not self.scale_participation_weights:
            return df

        cn = self.column_names
        if not cn:
            return df

        if (
            cn.participation_weight
            and cn.participation_weight in df.columns
            and self._participation_weight_max is not None
            and self._participation_weight_max > 0
        ):
            denom = float(self._participation_weight_max)
            df = df.with_columns(
                pl.when(pl.col(_OFF_PRIOR).is_nan())
                .then(
                    (pl.col(cn.participation_weight) / denom).clip(0.0, 1.0)
                    * self._offense_update_weight_multiplier()
                    * self._offense_update_flag_scale(df, realized=realized)
                )
                .otherwise(pl.col(cn.participation_weight).cast(pl.Float64))
                .alias(_SCALED_PW)
            )

        if (
            cn.projected_participation_weight
            and cn.projected_participation_weight in df.columns
            and self._projected_participation_weight_max is not None
            and self._projected_participation_weight_max > 0
        ):
            denom = float(self._projected_participation_weight_max)
            df = df.with_columns(
                (
                    self._defense_position_weight_expression(
                        cn.projected_participation_weight,
                        multipliers=self._defense_projection_multipliers(),
                    )
                    / denom
                )
                .clip(0.0, 1.0)
                .alias(_SCALED_PPW)
            )

        if (
            cn.defense_participation_weight
            and cn.defense_participation_weight in df.columns
            and self._defense_participation_weight_max is not None
            and self._defense_participation_weight_max > 0
        ):
            denom = float(self._defense_participation_weight_max)
            df = df.with_columns(
                (
                    self._defense_realized_weight_expression(
                        cn.defense_participation_weight, with_event_credit=realized
                    )
                    / denom
                )
                .clip(0.0, 1.0)
                .alias(_SCALED_DPW)
            )

        if (
            cn.projected_defense_participation_weight
            and cn.projected_defense_participation_weight in df.columns
            and self._projected_defense_participation_weight_max is not None
            and self._projected_defense_participation_weight_max > 0
        ):
            denom = float(self._projected_defense_participation_weight_max)
            df = df.with_columns(
                (
                    self._defense_position_weight_expression(
                        cn.projected_defense_participation_weight,
                        multipliers=self._defense_projection_multipliers(),
                    )
                    / denom
                )
                .clip(0.0, 1.0)
                .alias(_SCALED_PDPW)
            )

        return df

    def _offense_update_weight_multiplier(self) -> pl.Expr:
        """Per-row offense update scale from the position group (1.0 when undeclared)."""
        multipliers = self.offense_update_participation_weight_multipliers
        if not multipliers:
            return pl.lit(1.0)
        position = self.column_names.position
        if not position:
            raise ValueError(
                "offense_update_participation_weight_multipliers requires a position column"
            )
        multiplier = pl.lit(1.0)
        for group, value in multipliers.items():
            multiplier = (
                pl.when(pl.col(position) == group).then(pl.lit(float(value))).otherwise(multiplier)
            )
        return multiplier

    def _offense_update_flag_scale(self, df: pl.DataFrame, *, realized: bool) -> pl.Expr:
        """offense_update_flag_multiplier on flagged rows, 1.0 elsewhere (1.0 when undeclared).

        Realized rows must carry the flag column; a future row without it is unflagged.
        """
        column = getattr(self, "offense_update_flag_column", None)
        if column is None:
            return pl.lit(1.0)
        if column not in df.columns:
            if realized:
                raise ValueError(f"offense_update_flag_column {column!r} is missing from the rows")
            return pl.lit(1.0)
        flagged = pl.col(column).cast(pl.Boolean)
        if realized and df.select(flagged.is_null().any()).item():
            raise ValueError(f"offense_update_flag_column {column!r} has missing values")
        return (
            pl.when(flagged)
            .then(pl.lit(float(self.offense_update_flag_multiplier)))
            .otherwise(pl.lit(1.0))
        )

    def _flag_performance_mapping(self) -> tuple[float, float]:
        """The flagged rows' (scale, exponent): declared, times or plus the fitted part."""
        scale = float(getattr(self, "offense_update_flag_performance_scale", 1.0)) * math.exp(
            -float(getattr(self, "offense_update_flag_fitted_log_shift", 0.0))
        )
        exponent = float(getattr(self, "offense_update_flag_performance_exponent", 0.0)) + float(
            getattr(self, "offense_update_flag_fitted_exponent", 0.0)
        )
        return scale, exponent

    def _flagged_update_rows(self, work_df: pl.DataFrame) -> np.ndarray | None:
        """Which rows are flagged (offense_update_flag_column), or None when no flagged-row
        performance mapping applies or the rows carry no flag (future rows)."""
        column = getattr(self, "offense_update_flag_column", None)
        scale, exponent = self._flag_performance_mapping()
        newcomer = float(getattr(self, "offense_update_flag_fitted_newcomer_shift", 0.0))
        if (
            column is None
            or (scale == 1.0 and exponent == 0.0 and newcomer == 0.0)
            or column not in work_df.columns
        ):
            return None
        return work_df[column].cast(pl.Boolean).fill_null(False).to_numpy()

    def _kernel_performance_values(self, work_df: pl.DataFrame) -> np.ndarray:
        """The performance each row updates with: a flagged row's times
        offense_update_flag_performance_scale * S**-k, S the calibrated mean level and k
        offense_update_flag_performance_exponent (the kernel multiplies it by its expectation**k).
        Only the update reads it; the published performance and every prediction stay as observed."""
        values = work_df[self.performance_column].to_numpy().astype(np.float64, copy=False)
        if _FLAG_LOG_SHIFT in work_df.columns:
            return self._causal_kernel_performance_values(work_df, values)
        flagged = self._flagged_update_rows(work_df)
        if flagged is None:
            return values
        return self._flag_mapped_performance(
            values, flagged, lambda: self._flag_newcomer_term(work_df)
        )

    def _flag_mapped_performance(
        self, values: np.ndarray, flagged: np.ndarray, newcomer_term: Callable[[], np.ndarray]
    ) -> np.ndarray:
        """``values`` with the ``flagged`` rows' mapped by the one mapping the rating holds."""
        factor, exponent = self._flag_performance_mapping()
        if exponent != 0.0:
            reference = float(self._performance_predictor.reference_rating)
            if not math.isfinite(reference):
                raise ValueError(
                    "offense_update_flag_performance_exponent needs the calibrated reference level"
                )
            factor *= math.exp(-exponent * reference)
        newcomer = float(getattr(self, "offense_update_flag_fitted_newcomer_shift", 0.0))
        if newcomer != 0.0:
            factor = factor * np.exp(-newcomer * newcomer_term())
        return np.where(flagged, values * factor, values)

    def _causal_kernel_performance_values(
        self, work_df: pl.DataFrame, values: np.ndarray
    ) -> np.ndarray:
        column = getattr(self, "offense_update_flag_column", None)
        if column is None or column not in work_df.columns:
            return values
        flagged = work_df[column].cast(pl.Boolean).fill_null(False).to_numpy()
        if not np.any(flagged):
            return values
        log_shift = work_df[_FLAG_LOG_SHIFT].to_numpy().astype(np.float64, copy=False)
        fitted_exponent = work_df[_FLAG_EXPONENT].to_numpy().astype(np.float64, copy=False)
        newcomer = work_df[_FLAG_NEWCOMER].to_numpy().astype(np.float64, copy=False)
        base_scale = float(getattr(self, "offense_update_flag_performance_scale", 1.0))
        base_exponent = float(getattr(self, "offense_update_flag_performance_exponent", 0.0))
        exponent = base_exponent + fitted_exponent
        factor = base_scale * np.exp(-log_shift)
        if np.any(flagged & (exponent != 0.0)):
            reference = float(self._performance_predictor.reference_rating)
            if not math.isfinite(reference):
                raise ValueError(
                    "offense_update_flag_performance_exponent needs the calibrated reference level"
                )
            factor = factor * np.exp(-exponent * reference)
        if np.any(flagged & (newcomer != 0.0)):
            factor = factor * np.exp(-newcomer * self._causal_flag_newcomer_term(work_df))
        return np.where(flagged, values * factor, values)

    def _causal_flag_newcomer_term(self, work_df: pl.DataFrame) -> np.ndarray:
        """1 / (1 + the entity's earlier unflagged games) before each row: its stored unflagged
        games plus its earlier unflagged rows in this frame, so an entity stays a newcomer through
        its first flagged block."""
        state = self._array_player_state
        ids = work_df[self.column_names.player_id].cast(pl.String)
        unflagged_games = getattr(self, "_flag_unflagged_games", None)
        if unflagged_games is not None:
            stored = np.array(
                [float(unflagged_games.get(pid, 0.0)) for pid in ids.to_list()],
                dtype=np.float64,
            )
        else:
            stored = np.array(
                [
                    float(state.off_games[state.id_to_index[pid]])
                    if pid in state.id_to_index
                    else 0.0
                    for pid in ids.to_list()
                ],
                dtype=np.float64,
            )
        column = getattr(self, "offense_update_flag_column", None)
        unflagged = (
            ~work_df[column].cast(pl.Boolean).fill_null(False)
            if column is not None and column in work_df.columns
            else pl.Series(np.ones(work_df.height, dtype=bool))
        )
        earlier = (
            pl.DataFrame({"pid": ids, "u": unflagged.cast(pl.Float64)})
            .select((pl.col("u").cum_sum() - pl.col("u")).over("pid"))
            .to_series()
            .to_numpy()
            .astype(np.float64)
        )
        return 1.0 / (1.0 + stored + earlier)

    def _flag_newcomer_term(self, work_df: pl.DataFrame) -> np.ndarray:
        """1 / (1 + the entity's earlier games) before each row: its stored games plus its
        earlier unflagged rows in this frame, so an entity stays a newcomer through its first
        flagged block."""
        state = self._array_player_state
        ids = work_df[self.column_names.player_id].cast(pl.String)
        stored = np.array(
            [
                float(state.off_games[state.id_to_index[pid]]) if pid in state.id_to_index else 0.0
                for pid in ids.to_list()
            ],
            dtype=np.float64,
        )
        column = getattr(self, "offense_update_flag_column", None)
        unflagged = (
            ~work_df[column].cast(pl.Boolean).fill_null(False)
            if column is not None and column in work_df.columns
            else pl.Series(np.ones(work_df.height, dtype=bool))
        )
        earlier = (
            pl.DataFrame({"pid": ids, "u": unflagged.cast(pl.Float64)})
            .select((pl.col("u").cum_sum() - pl.col("u")).over("pid"))
            .to_series()
            .to_numpy()
            .astype(np.float64)
        )
        return 1.0 / (1.0 + stored + earlier)

    @staticmethod
    def _league_weight_values(
        participation_weight: np.ndarray, update_only: np.ndarray | None
    ) -> np.ndarray:
        """Each row's weight as a league game: its participation weight, 0 on an update-only
        row. The coefficient fit's samples read it, so update-only rows fit no coefficient."""
        if update_only is None:
            return participation_weight
        return np.where(update_only, 0.0, participation_weight)

    def _kernel_update_only_rows(self, work_df: pl.DataFrame) -> np.ndarray | None:
        """Which rows are update-only (offense_update_flag_column): they move the entity's
        rating but are not league games, so they stay out of the population the teammate term
        is measured against. None when no flag column is declared or the rows carry none."""
        column = getattr(self, "offense_update_flag_column", None)
        if column is None or column not in work_df.columns:
            return None
        return work_df[column].cast(pl.Boolean).fill_null(False).to_numpy()

    def _causal_kernel_prediction_exponents(self, work_df: pl.DataFrame) -> np.ndarray | None:
        column = getattr(self, "offense_update_flag_column", None)
        if column is None or column not in work_df.columns:
            return None
        flagged = work_df[column].cast(pl.Boolean).fill_null(False).to_numpy()
        exponent = float(getattr(self, "offense_update_flag_performance_exponent", 0.0)) + work_df[
            _FLAG_EXPONENT
        ].to_numpy().astype(np.float64, copy=False)
        if not np.any(flagged & (exponent != 0.0)):
            return None
        if self._performance_predictor.target_model_name != "log":
            raise ValueError(
                "offense_update_flag_performance_exponent is defined for the log target model"
            )
        return np.where(flagged, exponent, 0.0)

    def _kernel_prediction_exponents(self, work_df: pl.DataFrame) -> np.ndarray | None:
        """Each row's offense_update_prediction_exponent: the flagged rows' declared exponent,
        0 elsewhere; None when it is 0 everywhere."""
        if _FLAG_EXPONENT in work_df.columns:
            return self._causal_kernel_prediction_exponents(work_df)
        exponent = self._flag_performance_mapping()[1]
        flagged = self._flagged_update_rows(work_df)
        if flagged is None or exponent == 0.0:
            return None
        if self._performance_predictor.target_model_name != "log":
            raise ValueError(
                "offense_update_flag_performance_exponent is defined for the log target model"
            )
        return np.where(flagged, exponent, 0.0)

    def _set_fitted_flag_mapping(self, coefficients: Sequence[float]) -> None:
        """Map the flagged rows by ``coefficients`` (intercept, slope, newcomer)."""
        intercept, slope, newcomer = (float(c) for c in coefficients)
        self.offense_update_flag_fitted_log_shift = intercept
        self.offense_update_flag_fitted_exponent = -slope
        self.offense_update_flag_fitted_newcomer_shift = newcomer

    def _flag_mapping_probe(self, multiplier: float) -> PlayerPerformanceRatingGenerator:
        """This rating with the flagged rows updating at ``multiplier``, unmapped, and each row's
        expectation in its output."""
        probe = copy.deepcopy(self)
        probe.offense_update_flag_fit_performance_mapping = False
        probe._set_fitted_flag_mapping((0.0, 0.0, 0.0))
        probe.offense_update_flag_multiplier = multiplier
        predicted = probe._suffix(str(RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE))
        probe.non_predictor_features_out = list(
            dict.fromkeys([*(probe.non_predictor_features_out or []), predicted])
        )
        return probe

    def _flag_mapping_replay(
        self,
        unfitted: PlayerPerformanceRatingGenerator,
        frame: pl.DataFrame,
        multiplier: float,
        earlier: _FlagMappingReplay | None,
    ) -> _FlagMappingReplay:
        """The replay of ``frame`` up to its last flagged row; ``earlier`` when it holds those
        rows (``frame`` only ever continues it)."""
        cn = self.column_names
        # The day a replay takes each row on: its update group's first.
        days = self._add_day_number(
            frame.select({cn.start_date, cn.update_match_id}),
            cn.start_date,
            "__day_number",
        ).select(pl.col("__day_number").min().over(cn.update_match_id))["__day_number"]
        flagged = frame[self.offense_update_flag_column].cast(pl.Boolean).fill_null(False)
        kept = days <= days.filter(flagged).max()
        if earlier is not None and earlier.height == kept.sum():
            return earlier
        return _FlagMappingReplay(unfitted, frame.filter(kept), multiplier)

    @staticmethod
    def _flag_mapping_coefficients(
        rows: pl.DataFrame, reference: float, newcomer_only: bool = False
    ) -> np.ndarray:
        """(intercept, slope, newcomer) with performance / (expectation * target) =
        exp(intercept + slope * (log expectation - reference) + newcomer * n): the update moves
        on the rate ratio, so the weighted mean ratio is 1 given the regressors (log-link score
        equations, Newton steps from the log fit; a log fit leaves a noisy row's mean ratio
        above 1). ``newcomer_only`` fits the newcomer term alone (intercept and slope 0)."""
        e = rows["e"].to_numpy()
        y = np.log(rows["p"].to_numpy()) - np.log(e) - np.log(rows["r"].to_numpy())
        x = np.log(e) - reference
        w = rows["w"].to_numpy()
        columns = [np.ones_like(x), x, rows["n"].to_numpy()]
        fitted = [2] if newcomer_only else [0, 1, 2]
        design = np.column_stack([columns[i] for i in fitted])
        gram = design.T @ (design * w[:, None])
        coefficients, *_ = np.linalg.lstsq(gram, design.T @ (w * y), rcond=None)
        ratio = np.exp(y)
        for _ in range(_FLAG_MAPPING_NEWTON_STEPS):
            mapped = ratio * np.exp(-design @ coefficients)
            score = design.T @ (w * (mapped - 1.0))
            hessian = design.T @ (design * (w * mapped)[:, None])
            step, *_ = np.linalg.lstsq(hessian, score, rcond=None)
            coefficients = coefficients + step
            if float(np.max(np.abs(step))) < 1e-10:
                break
        full = np.zeros(3)
        full[fitted] = coefficients
        return full

    def _fit_flag_mapping_on_prefix(
        self,
        prefix_base: pl.DataFrame,
        replayed: Callable[[], _FlagMappingReplay],
        reference: float,
        newcomer_only: bool,
    ) -> tuple[float, float, float]:
        """Fit (log_shift, exponent, newcomer_shift) using only rows in ``prefix_base``, which
        ``replayed`` replays."""
        if prefix_base.height < 3:
            return 0.0, 0.0, 0.0
        rows = prefix_base.sort("pid", "instant", _FLAG_MAPPING_ROW).with_columns(
            (pl.col("f") & ~pl.col("f").shift(1).fill_null(False).over("pid"))
            .cum_sum()
            .over("pid")
            .alias("block")
        )
        # Each flagged block's target: the entity's realized / expected ratio over its
        # unflagged rows after the block and before its next flagged block (participation-
        # weighted sums, flagged rows not updating), restricted to rows in this prefix.
        unflagged = ~pl.col("f") & (pl.col("p") > 0) & (pl.col("e") > 0) & (pl.col("w") > 0)
        rows = (
            rows.with_columns(
                (
                    pl.when(unflagged).then(pl.col("p") * pl.col("w")).otherwise(0.0).sum()
                    / pl.when(unflagged).then(pl.col("e") * pl.col("w")).otherwise(0.0).sum()
                )
                .over("pid", "block")
                .alias("r")
            )
            .filter(
                pl.col("f")
                & (pl.col("p") > 0)
                & (pl.col("e") > 0)
                & (pl.col("w") > 0)
                & pl.col("r").is_finite()
                & (pl.col("r") > 0)
            )
            .select(_FLAG_MAPPING_ROW, "p", "w", "n", "r", "e")
        )
        if rows.height < 3 or float(rows["e"].log().std() or 0.0) == 0.0:
            return 0.0, 0.0, 0.0
        if not newcomer_only and float(rows["n"].std() or 0.0) == 0.0:
            # Every flagged row in this prefix shares the same prior-game count (e.g., all
            # newcomers before any veteran preseason exists), so the newcomer regressor is
            # collinear with the intercept and the 3-parameter mapping is not identifiable.
            return 0.0, 0.0, 0.0
        coefficients = self._flag_mapping_coefficients(rows, reference, newcomer_only)
        # The mapping reads each flagged row's expectation, which its own earlier flagged
        # updates move (an entity with few games most): refit on the expectations a replay
        # with the mapping applied emits, until the mapping reproduces itself.
        replay = replayed()
        for _ in range(_FLAG_MAPPING_FIXED_POINT_PASSES):
            refit_rows = (
                rows.drop("e")
                .join(replay.expectations(coefficients), on=_FLAG_MAPPING_ROW, how="left")
                .filter(pl.col("e") > 0)
            )
            if refit_rows.height < 3 or float(refit_rows["e"].log().std() or 0.0) == 0.0:
                break
            refit = self._flag_mapping_coefficients(refit_rows, reference, newcomer_only)
            change = float(np.max(np.abs(refit - coefficients)))
            coefficients = refit
            if change < _FLAG_MAPPING_FIXED_POINT_TOLERANCE:
                break
        intercept, slope, newcomer = (float(c) for c in coefficients)
        return intercept, -slope, newcomer

    def _flag_mapping_columns(self, frame: pl.DataFrame) -> list[str]:
        """The columns of ``frame`` a replay of it reads."""
        contract = self.history_validation_contract
        if contract is None:
            return frame.columns
        read = {
            *contract.future_required_columns,
            *contract.historical_only_columns,
            *contract.optional_future_columns,
        }
        return [column for column in frame.columns if column in read]

    def _fit_causal_flag_performance_mapping(
        self, pl_df: pl.DataFrame, evidence: _FlagMappingEvidence | None
    ) -> pl.DataFrame:
        """Fit the flagged rows' performance mapping causally on this history: ``pl_df`` alone,
        or after the rows ``evidence`` holds of earlier fits.

        Each flagged block is updated using coefficients fitted strictly on earlier rows,
        so no historical row depends on events after it. The fit over the full history is
        retained on the generator for subsequent flagged blocks.
        """
        if self._performance_predictor.target_model_name != "log":
            raise ValueError(
                "offense_update_flag_fit_performance_mapping is defined for the log target model"
            )
        if evidence is None:
            self._set_fitted_flag_mapping((0.0, 0.0, 0.0))
        if pl_df.height == 0:
            return pl_df
        cn = self.column_names
        weight_column = cn.participation_weight
        flag = pl.col(self.offense_update_flag_column).cast(pl.Boolean).fill_null(False)
        instants = _history_dates(pl_df, cn.start_date).cast(pl.Int64)
        first_row = 0 if evidence is None else evidence.frame.height
        new = (
            pl_df.select(self._flag_mapping_columns(pl_df))
            .with_columns(
                pl.int_range(first_row, first_row + pl.len(), dtype=pl.UInt32).alias(
                    _FLAG_MAPPING_ROW
                ),
                instants.alias(_FLAG_MAPPING_INSTANT),
            )
            .sort(_FLAG_MAPPING_INSTANT, _FLAG_MAPPING_ROW)
        )
        new = new.with_columns(
            pl.Series(_FLAG_MAPPING_TERM, self._causal_flag_newcomer_term(new)),
        )
        if evidence is None:
            evidence = _FlagMappingEvidence(copy.deepcopy(self), new)
        else:
            evidence = replace(
                evidence,
                frame=pl.concat([evidence.frame, new], how="diagonal_relaxed", rechunk=False),
            )
        self._flag_mapping_evidence = evidence
        frame, unfitted = evidence.frame, evidence.unfitted
        if evidence.base is None:
            if not frame.select(flag.any()).item():
                return pl_df
            unmapped, unseen = unfitted._flag_mapping_probe(0.0), frame
        else:
            unmapped, unseen = copy.deepcopy(evidence.unmapped), new
        # The flagged rows do not update this replay, so every expectation it emits is the one
        # the history without them would have; slicing it to instant < start_instant equals
        # replaying that prefix alone.
        replayed = unmapped._historical_transform(unseen)
        predicted = self._suffix(str(RatingUnknownFeatures.PLAYER_PREDICTED_PERFORMANCE))
        base = replayed.select(
            pl.col(_FLAG_MAPPING_ROW),
            pl.col(_FLAG_MAPPING_INSTANT).alias("instant"),
            pl.col(cn.player_id).cast(pl.String).alias("pid"),
            flag.alias("f"),
            pl.col(_FLAG_MAPPING_TERM).cast(pl.Float64).alias("n"),
            (
                pl.col(weight_column).cast(pl.Float64)
                if weight_column and weight_column in unseen.columns
                else pl.lit(1.0, dtype=pl.Float64)
            ).alias("w"),
            pl.col(self.performance_column).cast(pl.Float64).fill_nan(None).alias("p"),
            pl.col(predicted).cast(pl.Float64).fill_nan(None).alias("e"),
        )
        if evidence.base is not None:
            base = pl.concat([evidence.base, base], rechunk=True)
        # Flagged instants separated by no unflagged rows share identical strictly-earlier
        # (flagged block, following unflagged rows) evidence and therefore one causal fit.
        prior_u_by_instant = (
            base.group_by("instant")
            .agg((~pl.col("f")).sum().cast(pl.Int64).alias("_u"))
            .sort("instant")
            .with_columns((pl.col("_u").cum_sum() - pl.col("_u")).alias("prior_u"))
            .select("instant", "prior_u")
        )
        flagged_groups = (
            base.filter(pl.col("f"))
            .select(_FLAG_MAPPING_ROW, "instant")
            .join(prior_u_by_instant, on="instant", how="left")
        )
        group_starts = (
            flagged_groups.group_by("prior_u")
            .agg(pl.col("instant").min().alias("start_instant"))
            .sort("prior_u")
        )
        reference = float(self._performance_predictor.reference_rating)
        newcomer_only = bool(getattr(self, "offense_update_flag_fit_newcomer_only", False))
        multiplier = float(self.offense_update_flag_multiplier)
        mapping = np.zeros((pl_df.height, 3), dtype=np.float64)
        fits = dict(evidence.fits)
        for prior_u, start_instant in group_starts.iter_rows():
            if prior_u not in fits:
                prefix = frame.filter(pl.col(_FLAG_MAPPING_INSTANT) < start_instant)
                fits[prior_u] = self._fit_flag_mapping_on_prefix(
                    base.filter(pl.col("instant") < start_instant),
                    partial(self._flag_mapping_replay, unfitted, prefix, multiplier, None),
                    reference,
                    newcomer_only,
                )
            rows = flagged_groups.filter(
                (pl.col("prior_u") == prior_u) & (pl.col(_FLAG_MAPPING_ROW) >= first_row)
            )[_FLAG_MAPPING_ROW].to_numpy()
            mapping[rows.astype(np.int64) - first_row] = fits[prior_u]
        replay = evidence.replay
        total_unflagged = int((~base["f"]).sum())
        if total_unflagged in fits:
            final = fits[total_unflagged]
        else:

            def whole() -> _FlagMappingReplay:
                nonlocal replay
                replay = self._flag_mapping_replay(unfitted, frame, multiplier, replay)
                return replay

            final = self._fit_flag_mapping_on_prefix(base, whole, reference, newcomer_only)
        self._flag_mapping_evidence = replace(
            evidence, unmapped=unmapped, base=base, fits=fits, replay=replay
        )
        self.offense_update_flag_fitted_log_shift = final[0]
        self.offense_update_flag_fitted_exponent = final[1]
        self.offense_update_flag_fitted_newcomer_shift = final[2]
        return pl_df.with_columns(
            pl.Series(_FLAG_LOG_SHIFT, mapping[:, 0]),
            pl.Series(_FLAG_EXPONENT, mapping[:, 1]),
            pl.Series(_FLAG_NEWCOMER, mapping[:, 2]),
        )

    def _prepare_causal_flag_performance_mapping(
        self, pl_df: pl.DataFrame, *, fresh_state: bool
    ) -> pl.DataFrame:
        if not getattr(self, "offense_update_flag_fit_performance_mapping", False):
            return pl_df
        if fresh_state:
            self._flag_unflagged_games = {}
            self._flag_mapping_evidence = None
            return self._fit_causal_flag_performance_mapping(pl_df, None)
        if getattr(self, "_flag_unflagged_games", None) is None:
            state = self._array_player_state
            self._flag_unflagged_games = {
                pid: float(state.off_games[idx]) for pid, idx in state.id_to_index.items()
            }
        evidence = getattr(self, "_flag_mapping_evidence", None)
        if evidence is not None:
            return self._fit_causal_flag_performance_mapping(pl_df, evidence)
        # A saved rating holds no earlier row to refit its mapping on: it keeps the one it has.
        if pl_df.height == 0:
            return pl_df
        return pl_df.with_columns(
            pl.lit(
                float(getattr(self, "offense_update_flag_fitted_log_shift", 0.0)),
                dtype=pl.Float64,
            ).alias(_FLAG_LOG_SHIFT),
            pl.lit(
                float(getattr(self, "offense_update_flag_fitted_exponent", 0.0)),
                dtype=pl.Float64,
            ).alias(_FLAG_EXPONENT),
            pl.lit(
                float(getattr(self, "offense_update_flag_fitted_newcomer_shift", 0.0)),
                dtype=pl.Float64,
            ).alias(_FLAG_NEWCOMER),
        )

    def _record_flag_unflagged_games(self, pl_df: pl.DataFrame) -> None:
        if not getattr(self, "offense_update_flag_fit_performance_mapping", False):
            return
        counts = getattr(self, "_flag_unflagged_games", None)
        if counts is None:
            counts = {}
            self._flag_unflagged_games = counts
        flag_col = getattr(self, "offense_update_flag_column", None)
        unflagged = (
            ~pl_df[flag_col].cast(pl.Boolean).fill_null(False)
            if flag_col is not None and flag_col in pl_df.columns
            else pl.Series(np.ones(pl_df.height, dtype=bool))
        )
        for pid, n_rows in (
            pl_df.filter(unflagged)
            .select(pl.col(self.column_names.player_id).cast(pl.String).alias("pid"))
            .group_by("pid")
            .len()
            .iter_rows()
        ):
            counts[pid] = float(counts.get(pid, 0.0)) + float(n_rows)

    def _with_offense_update_prior(self, df: pl.DataFrame) -> pl.DataFrame:
        """Per-row precision prior strength (NaN: confidence-scheduled update)."""
        priors = self.offense_update_prior_strength
        if priors is None or (isinstance(priors, dict) and not priors):
            return df.with_columns(pl.lit(math.nan, dtype=pl.Float64).alias(_OFF_PRIOR))
        if not isinstance(priors, dict):
            return df.with_columns(pl.lit(float(priors), dtype=pl.Float64).alias(_OFF_PRIOR))
        position = self.column_names.position
        if not position:
            raise ValueError("offense_update_prior_strength requires a position column")
        prior = pl.lit(math.nan, dtype=pl.Float64)
        for value, k in priors.items():
            prior = pl.when(pl.col(position) == value).then(pl.lit(float(k))).otherwise(prior)
        return df.with_columns(prior.alias(_OFF_PRIOR))

    def _defense_update_multipliers(self) -> dict[str, float]:
        return (
            self.defense_update_participation_weight_multipliers
            if self.defense_update_participation_weight_multipliers is not None
            else self.defense_participation_weight_multipliers
        )

    def _defense_projection_multipliers(self) -> dict[str, float]:
        return (
            self.defense_projection_participation_weight_multipliers
            if self.defense_projection_participation_weight_multipliers is not None
            else self.defense_participation_weight_multipliers
        )

    def _defense_position_weight_expression(
        self,
        weight_column: str,
        *,
        multipliers: dict[str, float],
    ) -> pl.Expr:
        expr = pl.col(weight_column).cast(pl.Float64)
        if not self.defense_position_group_column or not multipliers:
            return expr
        multiplier = pl.lit(1.0)
        for group, value in multipliers.items():
            multiplier = (
                pl.when(pl.col(self.defense_position_group_column) == group)
                .then(pl.lit(float(value)))
                .otherwise(multiplier)
            )
        return expr * multiplier

    def _defense_realized_weight_expression(
        self, weight_column: str, *, with_event_credit: bool = True
    ) -> pl.Expr:
        """Apply position responsibility and observed event credit to updates.

        Event credit deliberately affects only realized defensive update
        weight. Projected team aggregation remains prediction-time safe and
        cannot depend on who will receive a future box-score credit.
        """
        expr = self._defense_position_weight_expression(
            weight_column,
            multipliers=self._defense_update_multipliers(),
        )
        if not self.defense_event_credit_column or not with_event_credit:
            return expr
        return expr + (
            pl.col(self.defense_event_credit_column).cast(pl.Float64)
            * float(self.defense_event_credit_multiplier)
        )

    def _remove_internal_scaled_columns(self, df: pl.DataFrame) -> pl.DataFrame:
        """Remove internal scaled columns before returning."""
        cols_to_drop = [
            c
            for c in [
                _SCALED_PW,
                _SCALED_PPW,
                _SCALED_DPW,
                _SCALED_PDPW,
                _OFF_PRIOR,
                _DEBUT_PRIOR,
                _FLAG_LOG_SHIFT,
                _FLAG_EXPONENT,
                _FLAG_NEWCOMER,
            ]
            if c in df.columns
        ]
        if cols_to_drop:
            df = df.drop(cols_to_drop)
        return df

    def _future_transform(self, df: pl.DataFrame) -> pl.DataFrame:
        if (
            getattr(self, "rating_reversion_enabled", False)
            and getattr(self, "rating_reversion_period_start_month", None) is None
            and self.rating_reversion_period_column not in df.columns
        ):
            raise ValueError(
                f"Future rating reversion requires column {self.rating_reversion_period_column!r}"
            )
        df = self._scale_participation_weight_columns(
            self._with_start_population(df), realized=False
        )
        match_df = self._create_match_df(df)
        # The future kernel runs on a discarded copy and writes nothing back.
        # It only reads the start-rating generators and never reads the public
        # rating views, so the copy shares them: they are most of a copy's cost.
        shared = (
            self.start_rating_generator,
            self.defense_start_rating_generator,
            self._player_off_ratings,
            self._player_def_ratings,
        )
        memo = {id(value): value for value in shared}
        # Each fitted entity's history end: a dict of dicts of atoms, copied without deepcopy's element walk.
        ArrayPlayerRatingState.deepcopy_atom_containers(self._feature_entity_history_end, memo)
        future_generator = copy.deepcopy(self, memo)
        future_generator._rating_reversion_future_inference = True
        ratings = future_generator._future_ratings_encoded(match_df)
        player_id_column = self.column_names.player_id
        ratings = ratings.with_columns(pl.col(player_id_column).cast(df.schema[player_id_column]))

        # Keep scaled columns for now - they're needed by _add_rating_features
        cols = [
            c
            for c in df.columns
            if c
            not in (
                self.PLAYER_OFF_RATING_COL,
                self.PLAYER_OFF_CONFIDENCE_COL,
                self.PLAYER_DEF_RATING_COL,
                self.PLAYER_PRED_OFF_PERF_COL,
                self.PLAYER_PRED_DEF_PERF_COL,
                self.PLAYER_RATING_COL,
                self.PLAYER_PRED_PERF_COL,
                self.PLAYER_EXPECTED_PERF_COL,
            )
        ]

        join_on = [
            self.column_names.player_id,
            self.column_names.match_id,
            self.column_names.team_id,
        ]
        for col in getattr(self, "extra_granularity", []):
            if col in df.columns and col in ratings.columns:
                join_on.append(col)

        df_with_ratings = df.select(cols).join(ratings, on=join_on, how="left")

        result = self._add_rating_features(df_with_ratings)
        return self._remove_internal_scaled_columns(result)

    def _predict_performance_for_view(
        self,
        player: _PreMatchPlayerView,
        player_rating_value: float,
        opponent_team: _PreMatchTeamView,
        team: _PreMatchTeamView,
        record_sample: bool = False,
    ) -> float:
        return self._performance_predictor.predict_performance_value(
            player_rating_value=player_rating_value,
            opponent_team_rating_value=opponent_team.rating_value,
            team_rating_value=team.rating_value,
            match_performance=player.match_performance,
            opponent_team_rating=opponent_team,
            team_rating=team,
        )

    @property
    def aggregates_projected_participation(self) -> bool:
        """Team and opponent terms aggregate the declared projected participation weight.

        Then every prediction is known before the match, history and serving
        alike, and ``player_expected_performance`` is the rating's one
        pre-match prediction, team and opponent terms included.
        """
        return self.column_names is not None and bool(
            self.column_names.projected_participation_weight
        )

    @property
    def participation_dependent_predictor_features(self) -> tuple[str, ...]:
        """Predictor terms that read teammates' or opponents' realized playing time.

        Empty: the predicted performance uses only pre-match state, so
        ``player_expected_performance`` exists. With a declared
        ``projected_participation_weight`` the team and opponent terms are
        aggregated by it (the compiled kernel, history and serving alike), the
        same projected ratings the ``*_projected`` outputs publish: known
        before the match, so the expectation carries the opponent.
        """
        if self.aggregates_projected_participation:
            return ()
        predictor = self._performance_predictor
        fitted = set(predictor.fit_features)
        return tuple(
            sorted(
                feature
                for feature, coefficient in predictor.coefficients.items()
                if feature in PARTICIPATION_DEPENDENT_PERFORMANCE_FEATURES
                and (coefficient != 0.0 or feature in fitted)
            )
        )

    def _require_pre_match_performance_predictor(self) -> None:
        """player_expected_performance is known only if the predictor reads no realized playing time."""
        dependent = list(self.participation_dependent_predictor_features)
        if dependent:
            raise ValueError(
                f"{RatingKnownFeatures.PLAYER_EXPECTED_PERFORMANCE} requires a performance predictor that reads "
                f"only the player's own rating and row context; {dependent} aggregate teammates' or opponents' "
                "realized playing time, so the prediction is not known before the match"
            )

    def _add_rating_features(self, df: pl.DataFrame) -> pl.DataFrame:
        cols_to_add = set((self._features_out or []) + (self.non_predictor_features_out or []))
        if self.PLAYER_EXPECTED_PERF_COL in cols_to_add:
            # The predictor in use, not only the declared one: a tuned artifact
            # or calibration can give a team/opponent term a coefficient.
            self._require_pre_match_performance_predictor()
            # The predicted performance: with a pre-match predictor (validated
            # just above) it uses no realized participation.
            if self.PLAYER_EXPECTED_PERF_COL not in df.columns:
                df = df.with_columns(
                    pl.col(self.PLAYER_PRED_PERF_COL).alias(self.PLAYER_EXPECTED_PERF_COL)
                )

        cn = self.column_names
        extra_granularity = [
            col for col in getattr(self, "extra_granularity", []) if col in df.columns
        ]

        if (
            self.TEAM_OFF_RATING_PROJ_COL in cols_to_add
            or self.TEAM_RATING_PROJ_COL in cols_to_add
            or self.OPP_OFF_RATING_PROJ_COL in cols_to_add
            or self.OPP_RATING_PROJ_COL in cols_to_add
            or self.DIFF_PROJ_COL in cols_to_add
            or self.MEAN_PROJ_COL in cols_to_add
            or self.PLAYER_DIFF_FROM_TEAM_PROJ_COL in cols_to_add
        ):
            df = add_team_rating_projected(
                df=df,
                column_names=cn,
                player_rating_col=self.PLAYER_OFF_RATING_COL,
                team_rating_out=self.TEAM_OFF_RATING_PROJ_COL,
                extra_granularity=extra_granularity,
            )
            if getattr(self, "exact_group_reductions", False):
                df = add_team_rating_projected_exact(
                    df=df,
                    column_names=cn,
                    player_rating_col=self.PLAYER_OFF_RATING_COL,
                    team_rating_out=self.TEAM_OFF_RATING_PROJ_COL,
                    extra_granularity=extra_granularity,
                )

        if (
            self.TEAM_DEF_RATING_PROJ_COL in cols_to_add
            or self.OPP_DEF_RATING_PROJ_COL in cols_to_add
            or self.OPP_RATING_PROJ_COL in cols_to_add
            or self.DIFF_PROJ_COL in cols_to_add
            or self.PLAYER_DIFF_PROJ_COL in cols_to_add
            or self.PLAYER_OPP_MEAN_PROJ_COL in cols_to_add
        ):
            df = add_team_rating_projected(
                df=df,
                column_names=cn,
                player_rating_col=self.PLAYER_DEF_RATING_COL,
                team_rating_out=self.TEAM_DEF_RATING_PROJ_COL,
                extra_granularity=extra_granularity,
                projected_weight_col=(
                    _SCALED_PDPW
                    if _SCALED_PDPW in df.columns
                    else cn.projected_defense_participation_weight
                )
                if self.defense_weighted_team_rating
                else None,
            )
            if getattr(self, "exact_group_reductions", False):
                df = add_team_rating_projected_exact(
                    df=df,
                    column_names=cn,
                    player_rating_col=self.PLAYER_DEF_RATING_COL,
                    team_rating_out=self.TEAM_DEF_RATING_PROJ_COL,
                    extra_granularity=extra_granularity,
                    projected_weight_col=(
                        _SCALED_PDPW
                        if _SCALED_PDPW in df.columns
                        else cn.projected_defense_participation_weight
                    )
                    if self.defense_weighted_team_rating
                    else None,
                )

        if self.OPP_OFF_RATING_PROJ_COL in cols_to_add:
            df = add_opp_team_rating(
                df=df,
                column_names=cn,
                team_rating_col=self.TEAM_OFF_RATING_PROJ_COL,
                opp_team_rating_out=self.OPP_OFF_RATING_PROJ_COL,
                extra_granularity=extra_granularity,
            )

        if (
            self.OPP_DEF_RATING_PROJ_COL in cols_to_add
            or self.OPP_RATING_PROJ_COL in cols_to_add
            or self.DIFF_PROJ_COL in cols_to_add
            or self.PLAYER_DIFF_PROJ_COL in cols_to_add
            or self.PLAYER_OPP_MEAN_PROJ_COL in cols_to_add
        ):
            df = add_opp_team_rating(
                df=df,
                column_names=cn,
                team_rating_col=self.TEAM_DEF_RATING_PROJ_COL,
                opp_team_rating_out=self.OPP_DEF_RATING_PROJ_COL,
                extra_granularity=extra_granularity,
            )

        # Batch independent alias/arithmetic expressions to reduce DataFrame materializations
        batch_exprs = []
        # Always alias TEAM_OFF_RATING_PROJ_COL → TEAM_RATING_PROJ_COL when available,
        # since downstream steps (DIFF_PROJ_COL, MEAN_PROJ_COL) use it as an intermediate.
        if self.TEAM_OFF_RATING_PROJ_COL in df.columns:
            batch_exprs.append(
                pl.col(self.TEAM_OFF_RATING_PROJ_COL).alias(self.TEAM_RATING_PROJ_COL)
            )
        # Always alias OPP_DEF_RATING_PROJ_COL → OPP_RATING_PROJ_COL when available,
        # since downstream steps (DIFF_PROJ_COL, PLAYER_OPP_MEAN_PROJ_COL) use it as an intermediate.
        if self.OPP_DEF_RATING_PROJ_COL in df.columns:
            batch_exprs.append(pl.col(self.OPP_DEF_RATING_PROJ_COL).alias(self.OPP_RATING_PROJ_COL))
        if self.PLAYER_DIFF_PROJ_COL in cols_to_add and self.OPP_DEF_RATING_PROJ_COL in df.columns:
            batch_exprs.append(
                (pl.col(self.PLAYER_RATING_COL) - pl.col(self.OPP_DEF_RATING_PROJ_COL)).alias(
                    self.PLAYER_DIFF_PROJ_COL
                )
            )
        if (
            self.PLAYER_DIFF_FROM_TEAM_PROJ_COL in cols_to_add
            and self.TEAM_OFF_RATING_PROJ_COL in df.columns
        ):
            batch_exprs.append(
                (pl.col(self.PLAYER_OFF_RATING_COL) - pl.col(self.TEAM_OFF_RATING_PROJ_COL)).alias(
                    self.PLAYER_DIFF_FROM_TEAM_PROJ_COL
                )
            )
        if batch_exprs:
            df = df.with_columns(*batch_exprs)

        if (
            self.TEAM_RATING_COL in cols_to_add
            or self.OPP_RATING_COL in cols_to_add
            or self.DIFF_COL in cols_to_add
        ):
            df = add_team_rating(
                df=df,
                column_names=cn,
                player_rating_col=self.PLAYER_OFF_RATING_COL,
                team_rating_out=self.TEAM_RATING_COL,
                extra_granularity=extra_granularity,
            )
            if getattr(self, "exact_group_reductions", False):
                df = add_team_rating_exact(
                    df=df,
                    column_names=cn,
                    player_rating_col=self.PLAYER_OFF_RATING_COL,
                    team_rating_out=self.TEAM_RATING_COL,
                    extra_granularity=extra_granularity,
                )

        if self.OPP_RATING_COL in cols_to_add or self.DIFF_COL in cols_to_add:
            df = add_opp_team_rating(
                df=df,
                column_names=cn,
                team_rating_col=self.TEAM_RATING_COL,
                opp_team_rating_out=self.OPP_RATING_COL,
                extra_granularity=extra_granularity,
            )

        if self.DIFF_PROJ_COL in cols_to_add:
            df = add_rating_difference_projected(
                df=df,
                team_rating_col=self.TEAM_RATING_PROJ_COL,  # OFF
                opp_team_rating_col=self.OPP_RATING_PROJ_COL,  # DEF
                rating_diff_out=self.DIFF_PROJ_COL,
            )

        if self.MEAN_PROJ_COL in cols_to_add:
            df = add_rating_mean_projected(
                df=df,
                column_names=cn,
                player_rating_col=self.PLAYER_OFF_RATING_COL,
                rating_mean_out=self.MEAN_PROJ_COL,
                extra_granularity=extra_granularity,
            )
            if getattr(self, "exact_group_reductions", False):
                df = add_rating_mean_projected_exact(
                    df=df,
                    column_names=cn,
                    player_rating_col=self.PLAYER_OFF_RATING_COL,
                    rating_mean_out=self.MEAN_PROJ_COL,
                    extra_granularity=extra_granularity,
                )

        if self.PLAYER_OPP_MEAN_PROJ_COL in cols_to_add:
            df = add_player_opponent_mean_projected(
                df=df,
                column_names=cn,
                player_rating_col=self.PLAYER_RATING_COL,
                opp_team_rating_col=self.OPP_RATING_PROJ_COL,
                out_col=self.PLAYER_OPP_MEAN_PROJ_COL,
            )

        if self.DIFF_COL in cols_to_add and self.DIFF_COL not in df.columns:
            if self.TEAM_RATING_COL not in df.columns:
                df = add_team_rating(
                    df=df,
                    column_names=cn,
                    player_rating_col=self.PLAYER_OFF_RATING_COL,
                    team_rating_out=self.TEAM_RATING_COL,
                    extra_granularity=extra_granularity,
                )
                if getattr(self, "exact_group_reductions", False):
                    df = add_team_rating_exact(
                        df=df,
                        column_names=cn,
                        player_rating_col=self.PLAYER_OFF_RATING_COL,
                        team_rating_out=self.TEAM_RATING_COL,
                        extra_granularity=extra_granularity,
                    )
            if self.OPP_RATING_COL not in df.columns:
                df = add_opp_team_rating(
                    df=df,
                    column_names=cn,
                    team_rating_col=self.TEAM_RATING_COL,
                    opp_team_rating_out=self.OPP_RATING_COL,
                    extra_granularity=extra_granularity,
                )
            if self.TEAM_RATING_COL in df.columns and self.OPP_RATING_COL in df.columns:
                df = df.with_columns(
                    (pl.col(self.TEAM_RATING_COL) - pl.col(self.OPP_RATING_COL)).alias(
                        self.DIFF_COL
                    )
                )

        base_known = [f.value for f in RatingKnownFeatures]
        base_unknown = [f.value for f in RatingUnknownFeatures]
        cols_to_eval = [self._suffix(c) for c in (base_known + base_unknown)]

        cols_to_drop = [c for c in cols_to_eval if (c in df.columns and c not in cols_to_add)]
        return self._readable_rating_outputs(df.drop(cols_to_drop), cols_to_add)

    def _readable_rating_outputs(self, df: pl.DataFrame, columns: set[str]) -> pl.DataFrame:
        """Express rating outputs of a non-linear target on the target scale.

        Ratings are learned on the link scale; consumers read target units.
        A linear target's link is the identity, so its outputs are unchanged.
        """
        compiled = self._compiled_performance_predictor
        if compiled is None or compiled.target_model_id == _TARGET_MODEL_IDS["linear"]:
            return df
        average_offense = float(self.start_rating_generator.default_start_rating)
        average_defense = float(self.defense_start_rating_generator.default_start_rating)
        replacements = []
        for feature in (
            *_OFFENSE_RATING_OUTPUTS,
            *_DEFENSE_RATING_OUTPUTS,
            *_MEAN_RATING_OUTPUTS,
        ):
            column = self._suffix(feature)
            if column not in columns or column not in df.columns:
                continue
            values = df[column].cast(pl.Float64).fill_null(float("nan")).to_numpy()
            if feature in _MEAN_RATING_OUTPUTS:
                readable = compiled.inverse(values)
            else:
                readable = compiled.readable_ratings(
                    values,
                    opponent_rating=average_defense,
                    as_defense=feature in _DEFENSE_RATING_OUTPUTS,
                    own_rating=average_offense,
                    as_team=feature in _TEAM_OFFENSE_RATING_OUTPUTS,
                )
            replacements.append(pl.Series(column, readable).fill_nan(None))
        return df.with_columns(replacements) if replacements else df

    def internal_ratings(self, values: np.ndarray, *, defense: bool) -> np.ndarray:
        """The learned (link-scale) ratings behind readable rating outputs.

        Exact inverse of the readable offense (``defense=False``) or defense
        output; a linear target's outputs are already internal. The readable
        score is affine in the rating, so two probes give its intercept and
        slope on the link scale.
        """
        values = np.asarray(values, dtype=np.float64)
        compiled = self._compiled_performance_predictor
        if compiled is None:
            raise ValueError("internal_ratings requires a fitted rating generator")
        if compiled.target_model_id == _TARGET_MODEL_IDS["linear"]:
            return values.copy()
        if math.isfinite(compiled.min_prediction) or math.isfinite(compiled.max_prediction):
            raise ValueError("Clamped predictions make readable ratings non-invertible")
        link = self._performance_predictor.target_model.link
        probes = compiled.readable_ratings(
            np.array([0.0, 1.0]),
            opponent_rating=float(self.defense_start_rating_generator.default_start_rating),
            as_defense=defense,
            own_rating=float(self.start_rating_generator.default_start_rating),
        )
        score_at_zero = link(float(probes[0]))
        slope = link(float(probes[1])) - score_at_zero
        if slope == 0.0:
            raise ValueError("The rating does not enter its readable output")
        return np.array([(link(float(value)) - score_at_zero) / slope for value in values])

    def _create_match_df(self, df: pl.DataFrame) -> pl.DataFrame:
        if len(df[self.column_names.team_id].unique()) < 2:
            raise ValueError("df needs at least two different team ids")
        if self.league_identifier:
            df = self.league_identifier.add_leagues(df)

        cn = self.column_names

        player_stat_cols = [cn.player_id]
        if self.performance_column in df.columns:
            player_stat_cols.append(self.performance_column)

        if cn.participation_weight and cn.participation_weight in df.columns:
            player_stat_cols.append(cn.participation_weight)
        if _SCALED_PW in df.columns:
            player_stat_cols.append(_SCALED_PW)

        if cn.projected_participation_weight and cn.projected_participation_weight in df.columns:
            player_stat_cols.append(cn.projected_participation_weight)
        if _SCALED_PPW in df.columns:
            player_stat_cols.append(_SCALED_PPW)

        if cn.defense_participation_weight and cn.defense_participation_weight in df.columns:
            player_stat_cols.append(cn.defense_participation_weight)
        if _SCALED_DPW in df.columns:
            player_stat_cols.append(_SCALED_DPW)

        if (
            cn.projected_defense_participation_weight
            and cn.projected_defense_participation_weight in df.columns
        ):
            player_stat_cols.append(cn.projected_defense_participation_weight)
        if _SCALED_PDPW in df.columns:
            player_stat_cols.append(_SCALED_PDPW)

        if cn.position and cn.position in df.columns:
            player_stat_cols.append(cn.position)
        start_group = getattr(cn, "start_rating_group", None)
        if start_group and start_group in df.columns and start_group not in player_stat_cols:
            player_stat_cols.append(start_group)

        start_population = self._start_population_column
        if start_population and start_population in df.columns:
            player_stat_cols.append(start_population)
        if self._start_prior_column_name and self._start_prior_column_name in df.columns:
            player_stat_cols.append(self._start_prior_column_name)

        if cn.team_players_playing_time and cn.team_players_playing_time in df.columns:
            player_stat_cols.append(cn.team_players_playing_time)

        if cn.opponent_players_playing_time and cn.opponent_players_playing_time in df.columns:
            player_stat_cols.append(cn.opponent_players_playing_time)

        if self.defense_performance_column and self.defense_performance_column in df.columns:
            player_stat_cols.append(self.defense_performance_column)

        for feature in getattr(self, "_performance_features", []):
            if feature in df.columns and feature not in player_stat_cols:
                player_stat_cols.append(feature)
        if getattr(self, "rating_reversion_enabled", False):
            period_column = self.rating_reversion_period_column
            if period_column not in df.columns:
                raise ValueError(f"Missing rating reversion column: {period_column}")
            player_stat_cols.append(period_column)
            count_column = self.rating_reversion_count_column
            if count_column in df.columns and count_column not in player_stat_cols:
                player_stat_cols.append(count_column)
            transition_column = self.rating_transition_shift_column
            if transition_column is not None:
                if transition_column not in df.columns:
                    raise ValueError(f"Missing rating transition column: {transition_column}")
                player_stat_cols.append(transition_column)

        player_stat_cols = list(dict.fromkeys(player_stat_cols))
        df = df.with_columns(pl.struct(player_stat_cols).alias(PLAYER_STATS))

        group_cols = [cn.match_id, cn.team_id, cn.start_date]
        if cn.update_match_id != cn.match_id:
            group_cols.append(cn.update_match_id)
        for col in getattr(self, "extra_granularity", []):
            if col in df.columns:
                group_cols.append(col)

        # Player order has no sporting meaning, but it must be stable.  The
        # start-rating generator can consult the already-known population when
        # it encounters a debutant, so a hash-dependent list order here makes
        # an otherwise identical chronological replay produce different
        # fitted states.
        agg_df = (
            df.sort([*group_cols, cn.player_id])
            .group_by(group_cols, maintain_order=True)
            .agg(pl.col(PLAYER_STATS).alias(PLAYER_STATS))
        )

        team_id_col = cn.team_id

        match_key_cols = [cn.match_id]
        if cn.update_match_id != cn.match_id and cn.update_match_id in agg_df.columns:
            match_key_cols.append(cn.update_match_id)
        for col in getattr(self, "extra_granularity", []):
            if col in agg_df.columns and col not in match_key_cols:
                match_key_cols.append(col)

        right_cols = [c for c in agg_df.columns if c not in [*match_key_cols, cn.start_date]]
        right_df = agg_df.select(
            match_key_cols + [pl.col(c).alias(f"{c}_opponent") for c in right_cols]
        )
        # The self-join emits both A-v-B and B-v-A.  ``unique(match_key_cols)``
        # used to retain an arbitrary orientation selected by Polars' hash
        # table.  Besides changing output order, that changed which group of
        # same-match debutants was initialized first and therefore changed the
        # fitted rating state across processes.  Choose one canonical
        # orientation explicitly instead.
        opponent_team_id_col = f"{team_id_col}_opponent"
        match_df = agg_df.join(right_df, on=match_key_cols, how="inner").filter(
            pl.col(team_id_col).cast(pl.String) < pl.col(opponent_team_id_col).cast(pl.String)
        )

        if cn.update_match_id != cn.match_id:
            update_start_date_col = "__update_match_start_date"
            match_df = match_df.with_columns(
                pl.col(cn.start_date).min().over(cn.update_match_id).alias(update_start_date_col)
            )
            sort_cols = [update_start_date_col, cn.update_match_id, cn.start_date]
            sort_cols.extend(col for col in match_key_cols if col != cn.update_match_id)
            match_df = match_df.sort(sort_cols).drop(update_start_date_col)
        else:
            match_df = match_df.sort([cn.start_date] + match_key_cols)

        match_df = self._add_day_number(match_df, cn.start_date, "__day_number")
        return match_df

    def _get_players_playing_time(
        self, source: Mapping[str, Any], column_name: str | None
    ) -> dict[str, float] | None:
        if not column_name:
            return None
        return self._normalize_players_playing_time(source.get(column_name))

    @staticmethod
    def _normalize_players_playing_time(raw_value: Any) -> dict[str, float] | None:
        if raw_value is None:
            return None

        if isinstance(raw_value, str):
            raw_text = raw_value
            raw_value = raw_value.strip()
            if not raw_value:
                return None
            try:
                raw_value = json.loads(raw_value)
            except json.JSONDecodeError as exc:
                raise ValueError(f"unable to parse playing time JSON {raw_text!r}: {exc}") from exc

        if isinstance(raw_value, Mapping):
            normalized: dict[str, float] = {}
            for key, value in raw_value.items():
                if value is None:
                    continue
                normalized[str(key)] = float(value)
            return normalized or None

        return None

    @property
    def player_ratings(self) -> dict[str, PlayerRatingsResult]:
        """Return combined offense and defense ratings for all players."""
        result: dict[str, PlayerRatingsResult] = {}
        all_player_ids = set(self._player_off_ratings.keys()) | set(self._player_def_ratings.keys())

        for player_id in all_player_ids:
            off_state = self._player_off_ratings.get(player_id)
            def_state = self._player_def_ratings.get(player_id)

            result[player_id] = PlayerRatingsResult(
                id=player_id,
                offense_rating=off_state.rating_value if off_state else 0.0,
                defense_rating=def_state.rating_value if def_state else 0.0,
                offense_games_played=off_state.games_played if off_state else 0.0,
                defense_games_played=def_state.games_played if def_state else 0.0,
                offense_confidence_sum=off_state.confidence_sum if off_state else 0.0,
                defense_confidence_sum=def_state.confidence_sum if def_state else 0.0,
                offense_last_match_day_number=(
                    off_state.last_match_day_number if off_state else None
                ),
                defense_last_match_day_number=(
                    def_state.last_match_day_number if def_state else None
                ),
                most_recent_team_id=off_state.most_recent_team_id if off_state else None,
            )

        return result


class PlayerPerformanceRatingGenerator(_PlayerPerformanceRatingCore):
    # Saved before the switch existed: off.
    defense_team_entity_rating_scale: bool = False
    # The opponent context entity (off unless opponent_context_entity names its context column), saved before it
    # existed: off. Its state: (team index, values, weights, periods), None until a pass builds it.
    opponent_context_entity: str | None = None
    opponent_context_entity_prior_strength: float | None = None
    opponent_context_entity_max_weight: float | None = None
    opponent_context_entity_reversion_retention: float | None = None
    # A secondary context column (off: weight 0, today's output): each context value the state reads is its context
    # column plus this weight times the secondary column, so one state learns along a blend of two measures of the
    # same quantity (a recent and a long-run one). The weight is tunable.
    opponent_context_entity_secondary: str | None = None
    opponent_context_entity_secondary_weight: float = 0.0
    _opponent_context_entity_state: tuple | None = None
    # A second opponent context state (off unless opponent_context_entity_2 names its context column): the same
    # learning on another context column, read through the computed predictor term opponent_context_state_2.
    opponent_context_entity_2: str | None = None
    opponent_context_entity_2_prior_strength: float | None = None
    opponent_context_entity_2_max_weight: float | None = None
    opponent_context_entity_2_reversion_retention: float | None = None
    _opponent_context_entity_2_state: tuple | None = None

    def __init__(
        self,
        performance_column: str,
        performance_predictor: (
            PerformancePredictor | Literal["difference", "mean", "ignore_opponent"] | None
        ) = None,
        use_off_def_split: bool = True,
        shared_defense_credit: bool = False,
        defense_prediction_uses_opponent_role: bool = False,
        defense_prediction_uses_team_mixture: bool = False,
        defense_context_side: str = "own",
        defense_prediction_uses_observed_team_mixture: bool = False,
        defense_weighted_team_rating: bool = False,
        rating_change_multiplier_offense: float | None = None,
        rating_change_multiplier_defense: float | None = None,
        confidence_days_ago_multiplier: float = 0.06,
        confidence_max_days: int = 90,
        confidence_value_denom: float = 140,
        confidence_max_sum: float = 150,
        confidence_weight: float = 0.0,
        features_out: list[RatingKnownFeatures] | None = None,
        non_predictor_features_out: list[RatingKnownFeatures | RatingUnknownFeatures] | None = None,
        min_rating_change_multiplier_ratio: float = 0.1,
        confidence_shocks: dict[str, float] | None = None,
        start_league_ratings: dict[str, float] | None = None,
        start_team_rating_subtract: float = 0.0,
        start_team_weight: float = 0,
        start_max_days_ago_league_entities: int = 600,
        start_newcomer_experience_games: int = 0,
        start_defense_newcomer_experience_games: int = 0,
        start_newcomer_experience_split: bool = False,
        start_prior_column: str | None = None,
        start_prior_games: float = 0.0,
        start_prior_evidence_gain: bool = False,
        start_prior_label_games: int | None = None,
        start_prior_implied_label: bool = False,
        start_prior_debut_column: str | None = None,
        start_prior_debut_start_month: int | None = None,
        start_prior_keep_level: bool = False,
        arithmetic_log_step: bool = False,
        start_newcomer_uncertainty: float = 0.0,
        start_min_match_count_team_rating: int = 2,
        start_offense_use_league_quantile: bool = False,
        start_offense_league_quantile: float = 0.2,
        start_defense_use_league_quantile: bool | None = None,
        start_defense_league_quantile: float | None = None,
        start_offense_earned_quantile: bool = False,
        start_defense_earned_quantile: bool = False,
        start_offense_target_scale_mean: bool = False,
        column_names: ColumnNames | None = None,
        output_suffix: str | None = None,
        scale_participation_weights: bool = False,
        auto_scale_participation_weights: bool = True,
        rating_mean_adjustment_enabled: bool = False,
        rating_mean_adjustment_target: float | None = None,
        rating_mean_adjustment_check_frequency: int = 50,
        rating_mean_adjustment_active_days: int = 250,
        defense_performance_column: str | None = None,
        extra_granularity: list[str] | None = None,
        performance_coefficients: Mapping[str, float] | None = None,
        sigmoid: bool = False,
        requires_centered_target_mean: bool = False,
        rating_update_propagation_strength: float = 0.0,
        rating_update_propagation_decay: float = 0.5,
        rating_update_propagation_iterations: int = 1,
        rating_update_relation_update_rate: float = 0.05,
        rating_update_relation_mode: str = "provenance",
        rating_update_propagation_cross_weight_power: float = 0.0,
        rating_update_schedule_direct_weight: float = 1.0,
        rating_update_schedule_common_weight: float = 1.0,
        rating_update_schedule_score_scale: float = 1.0,
        rating_update_relation_decay_days: float = 0.0,
        rating_reversion_period_column: str | None = None,
        rating_reversion_count_column: str | None = None,
        rating_reversion_retention: float = 1.0,
        rating_reversion_defense_retention: float | None = None,
        offense_game_retention: float = 1.0,
        offense_population_game_retention: float = 1.0,
        offense_anchor_game_retention: float | None = None,
        rating_reversion_lookback_periods: int = 3,
        rating_reversion_min_periods: int = 2,
        rating_reversion_min_count: float = 0.0,
        rating_reversion_anchor: str = "history",
        rating_reversion_period_start_month: int | None = None,
        rating_reversion_period_months: int = 12,
        expectation_level_offset_rate: float = 0.0,
        expectation_level_offset_bins: int = 10,
        expectation_level_offset_pooled: bool = False,
        expectation_level_offset_earlier_levels: bool = False,
        rating_transition_shift_column: str | None = None,
        rating_transition_shifts: dict[str, float] | None = None,
        defense_rating_transition_shifts: dict[str, float] | None = None,
        team_entity_prior_strength: float | None = None,
        team_entity_max_weight: float | None = None,
        team_entity_reversion_retention: float = 1.0,
        center_opponent_on_league: bool = False,
        calibrate_offset_residual: bool = False,
        calibration_state: PerformanceRatingCalibration | None = None,
        selection_evidence: PerformanceRatingSelectionEvidence | None = None,
        teammate_rate: bool = False,
        team_rate: bool = False,
        team_budget_rate: bool = False,
        *,
        opponent_context_terms: bool = False,
        defense_team_entity_prior_strength: float | None = None,
        defense_team_entity_max_weight: float | None = None,
        defense_team_entity_reversion_retention: float = 1.0,
        defense_team_entity_rating_scale: bool = False,
        opponent_context_entity_prior_strength: float | None = None,
        opponent_context_entity_max_weight: float | None = None,
        opponent_context_entity_reversion_retention: float | None = None,
        opponent_context_entity: str | None = None,
        opponent_context_entity_secondary: str | None = None,
        opponent_context_entity_secondary_weight: float = 0.0,
        opponent_context_entity_2: str | None = None,
        opponent_context_entity_2_prior_strength: float | None = None,
        opponent_context_entity_2_max_weight: float | None = None,
        opponent_context_entity_2_reversion_retention: float | None = None,
        rating_reversion_team_shrink: float = 0.0,
        exact_group_reductions: bool = False,
        start_population_follows_current_league: bool = False,
        expectation_level_offset_unclipped_weight: bool = False,
        **kwargs: Any,
    ):
        # Fixed context terms (a coefficient on a row column that is not in
        # fit_features, e.g. a league environment at 1.0) are an offset: when
        # on, calibration fits the intercept and the start ratings on the
        # target minus those terms, so the ratings are deviations from them.
        self.calibrate_offset_residual = bool(calibrate_offset_residual)
        self._calibration_state: PerformanceRatingCalibration | None = None
        self._selection_evidence: PerformanceRatingSelectionEvidence | None = None
        unsupported_transform_args = {
            "auto_scale_performance",
            "performance_weights",
            "performance_manager",
            "auto_scale_defense_performance",
            "defense_performance_weights",
            "defense_performance_manager",
            "defense_lower_is_better",
        } & kwargs.keys()
        if unsupported_transform_args:
            unsupported = ", ".join(sorted(unsupported_transform_args))
            raise TypeError(f"{unsupported} is not supported for PlayerPerformanceRatingGenerator")
        if performance_coefficients is None and performance_predictor in (
            None,
            "difference",
        ):
            performance_coefficients = {"player_rating": 1.0}
            performance_predictor = None

        super().__init__(
            performance_column=performance_column,
            performance_weights=None,
            performance_manager=None,
            auto_scale_performance=False,
            performance_predictor="difference",
            use_off_def_split=use_off_def_split,
            shared_defense_credit=shared_defense_credit,
            defense_prediction_uses_opponent_role=defense_prediction_uses_opponent_role,
            defense_prediction_uses_team_mixture=defense_prediction_uses_team_mixture,
            defense_context_side=defense_context_side,
            defense_prediction_uses_observed_team_mixture=defense_prediction_uses_observed_team_mixture,
            defense_weighted_team_rating=defense_weighted_team_rating,
            rating_change_multiplier_offense=required_update_multiplier(
                rating_change_multiplier_offense, "rating_change_multiplier_offense"
            ),
            rating_change_multiplier_defense=resolve_defense_update_multiplier(
                rating_change_multiplier_defense, use_off_def_split=use_off_def_split
            ),
            confidence_days_ago_multiplier=confidence_days_ago_multiplier,
            confidence_max_days=confidence_max_days,
            confidence_value_denom=confidence_value_denom,
            confidence_max_sum=confidence_max_sum,
            confidence_weight=confidence_weight,
            features_out=features_out,
            non_predictor_features_out=non_predictor_features_out,
            min_rating_change_multiplier_ratio=min_rating_change_multiplier_ratio,
            confidence_shocks=confidence_shocks,
            start_league_ratings=start_league_ratings,
            start_offense_league_quantile=start_offense_league_quantile,
            start_team_rating_subtract=start_team_rating_subtract,
            start_team_weight=start_team_weight,
            start_max_days_ago_league_entities=start_max_days_ago_league_entities,
            start_newcomer_experience_games=start_newcomer_experience_games,
            start_defense_newcomer_experience_games=start_defense_newcomer_experience_games,
            start_newcomer_experience_split=start_newcomer_experience_split,
            start_prior_column=start_prior_column,
            start_prior_games=start_prior_games,
            start_prior_evidence_gain=start_prior_evidence_gain,
            start_prior_label_games=start_prior_label_games,
            start_prior_implied_label=start_prior_implied_label,
            start_prior_debut_column=start_prior_debut_column,
            start_prior_debut_start_month=start_prior_debut_start_month,
            start_prior_keep_level=start_prior_keep_level,
            arithmetic_log_step=arithmetic_log_step,
            start_newcomer_uncertainty=start_newcomer_uncertainty,
            start_min_match_count_team_rating=start_min_match_count_team_rating,
            start_defense_league_quantile=start_defense_league_quantile,
            column_names=column_names,
            output_suffix=output_suffix,
            scale_participation_weights=scale_participation_weights,
            auto_scale_participation_weights=auto_scale_participation_weights,
            rating_mean_adjustment_enabled=rating_mean_adjustment_enabled,
            rating_mean_adjustment_target=rating_mean_adjustment_target,
            rating_mean_adjustment_check_frequency=rating_mean_adjustment_check_frequency,
            rating_mean_adjustment_active_days=rating_mean_adjustment_active_days,
            defense_performance_column=defense_performance_column,
            auto_scale_defense_performance=False,
            defense_performance_weights=None,
            defense_performance_manager=None,
            defense_lower_is_better=False,
            extra_granularity=extra_granularity,
            **kwargs,
        )
        self.exact_group_reductions = exact_group_reductions

        predictor_params = {
            name: kwargs[name]
            for name in create_performance_predictor.__annotations__
            if name in kwargs
        }
        predictor_params["sigmoid"] = sigmoid
        predictor_params["requires_centered_target_mean"] = requires_centered_target_mean
        self._performance_predictor = create_performance_predictor(
            performance_predictor,
            performance_coefficients=performance_coefficients,
            **predictor_params,
        )
        self.performance_predictor = self._performance_predictor
        self._performance_features = [
            feature
            for feature in self._performance_predictor.coefficients
            if feature not in _BUILT_IN_PERFORMANCE_FEATURES
        ]
        # opponent_context_terms (off by default): a coefficient named
        # ``opponent_team_rating*<column>`` multiplies the opponent rating by a
        # declared context column, so how strongly the expectation reads the
        # opponent is fitted per context. It is computed, never a row column.
        self.opponent_context_terms = bool(opponent_context_terms)
        if getattr(self, "opponent_context_terms", False):
            self._performance_features = [
                feature
                for feature in self._performance_features
                if not feature.startswith("opponent_team_rating*")
            ]
        self._performance_features.extend(
            column
            for column in getattr(self, "confidence_shocks", {})
            if column not in self._performance_features
        )
        if self.PLAYER_EXPECTED_PERF_COL in set(
            (self._features_out or []) + (self.non_predictor_features_out or [])
        ):
            self._require_pre_match_performance_predictor()
        self._prediction_samples: list[PredictedPerformanceSample] = []
        self._prediction_sample_batch: PredictedPerformanceSampleBatch | None = None
        self._collect_prediction_sample_batch = False
        self._collect_prediction_samples = False
        self._prediction_sample_target = "offense"
        self._performance_mean_last_sample_count = int(kwargs.get("last_sample_count", 1500))
        self._performance_mean_ratings: list[float] = []
        self._compiled_performance_predictor: CompiledPerformancePredictor | None = None
        self._array_player_state = ArrayPlayerRatingState()
        if not self.use_off_def_split:
            self._array_player_state.share_defense_with_offense()
        # A season starting in this month is the reversion period, derived
        # from the match date (no period column in history or requests).
        self.rating_reversion_period_start_month = rating_reversion_period_start_month
        if rating_reversion_period_start_month is not None:
            if not 1 <= int(rating_reversion_period_start_month) <= 12:
                raise ValueError("rating_reversion_period_start_month must be a month (1-12)")
            if rating_reversion_period_column is not None:
                raise ValueError(
                    "rating_reversion_period_start_month derives the period; "
                    "do not also declare rating_reversion_period_column"
                )
            rating_reversion_period_column = _REVERSION_PERIOD
        # Length of a derived reversion period in months: 12 (default) is the
        # season; a shorter period reverts within the season as well.
        if int(rating_reversion_period_months) not in (1, 2, 3, 4, 6, 12):
            raise ValueError("rating_reversion_period_months must divide 12 (1, 2, 3, 4, 6 or 12)")
        if (
            int(rating_reversion_period_months) != 12
            and rating_reversion_period_start_month is None
        ):
            raise ValueError(
                "rating_reversion_period_months requires rating_reversion_period_start_month"
            )
        self.rating_reversion_period_months = int(rating_reversion_period_months)
        # Chronologically learned level calibration of the emitted expectation
        # (0: off). The expectation is multiplied by exp(offset[level]) (log
        # target), moved on the log-odds (logistic) or shifted by offset[level]
        # (linear); each
        # level's offset follows its own past outcomes with this rate. Levels
        # are quantile bins of the first fit's early expectations. Rating
        # state and updates are unchanged.
        if not (
            math.isfinite(float(expectation_level_offset_rate))
            and float(expectation_level_offset_rate) >= 0.0
        ):
            raise ValueError("expectation_level_offset_rate must be finite and nonnegative")
        if int(expectation_level_offset_bins) < 1:
            raise ValueError(
                "expectation_level_offset_bins must be at least 1 (1: one league-wide level)"
            )
        self.expectation_level_offset_rate = float(expectation_level_offset_rate)
        self.expectation_level_offset_bins = int(expectation_level_offset_bins)
        # Log or linear target: pool a date's update rows per level into one
        # bounded step (``_expectation_level_offset_pass``). Off keeps the per-row step.
        self.expectation_level_offset_pooled = bool(expectation_level_offset_pooled)
        # On: a row's level is its expectation's quantile among the
        # expectations of every earlier date (instant, pooled), so a fit up to
        # any date serves the levels its history emits. Off keeps the edges of
        # the first fit's early quarter, whose boundary moves with where the
        # history ends.
        self.expectation_level_offset_earlier_levels = bool(expectation_level_offset_earlier_levels)
        self.expectation_level_offset_unclipped_weight = bool(
            expectation_level_offset_unclipped_weight
        )
        if (
            self.expectation_level_offset_unclipped_weight
            and not self.expectation_level_offset_pooled
        ):
            raise ValueError(
                "expectation_level_offset_unclipped_weight requires expectation_level_offset_pooled=True"
            )
        self._expectation_level_reference: np.ndarray | None = None
        self._expectation_level_edges: np.ndarray | None = None
        self._expectation_level_offsets: np.ndarray | None = None
        self.rating_reversion_period_column = rating_reversion_period_column
        self.rating_reversion_count_column = rating_reversion_count_column
        self.rating_reversion_retention = float(rating_reversion_retention)
        # The share of the deviation a side's players carry into a new period together that the period removes (0: off).
        self.rating_reversion_team_shrink = rating_reversion_team_shrink
        # The defense rating's own season retention (None: the offense's).
        self.rating_reversion_defense_retention = (
            None
            if rating_reversion_defense_retention is None
            else float(rating_reversion_defense_retention)
        )
        # Before each game the offense rating keeps this share of its deviation
        # from the player's own level this period (1: no per-game pull).
        self.offense_game_retention = float(offense_game_retention)
        # Before each game the offense rating keeps this share of its log
        # deviation from its active population, re-centred so the population's
        # mean active rate is unchanged (1: no pull; population anchor only).
        self.offense_population_game_retention = float(offense_population_game_retention)
        # Before each game the offense rating keeps this share of its deviation
        # from the zero rating, whatever the period anchor; a precision update's
        # evidence ages with it (1: no pull).
        # None: no per-game pull (the same as 1); a saved state without it loads
        # to None, so every earlier fitted state is unchanged.
        self.offense_anchor_game_retention = (
            None if offense_anchor_game_retention is None else float(offense_anchor_game_retention)
        )
        self.rating_reversion_lookback_periods = int(rating_reversion_lookback_periods)
        self.rating_reversion_min_periods = int(rating_reversion_min_periods)
        self.rating_reversion_min_count = float(rating_reversion_min_count)
        # Where a new period's reversion pulls the rating: the entity's own
        # recent periods ("history"), its start population's active mean
        # ("population", a mean-reverting level) or the zero rating ("zero":
        # no deviation from what the expectation's other terms, e.g. fitted
        # contexts, predict; the rating is a mean-reverting deviation from them).
        self.rating_reversion_anchor = str(rating_reversion_anchor)
        self.rating_transition_shift_column = rating_transition_shift_column
        self.rating_transition_shifts = dict(rating_transition_shifts or {})
        self.defense_rating_transition_shifts = dict(defense_rating_transition_shifts or {})
        self._validate_rating_reversion_config()
        self._array_period_reversion_state: EncodedPeriodReversionState | None = None
        self._rating_reversion_period_codes: dict[Any, int] = {}
        self._rating_reversion_future_inference = False
        # The team entity (off when team_entity_prior_strength is None): a
        # component every player on a team shares, learned from all of that
        # team's outcomes beyond its players' own ratings. A match of
        # participation W moves it W / (accumulated participation +
        # prior_strength + W) of the way along its players' mean residual; the
        # accumulated participation is capped at team_entity_max_weight (its
        # memory) and a new reversion period keeps
        # team_entity_reversion_retention of it.
        self.team_entity_prior_strength = (
            None if team_entity_prior_strength is None else float(team_entity_prior_strength)
        )
        self.team_entity_max_weight = (
            None if team_entity_max_weight is None else float(team_entity_max_weight)
        )
        self.team_entity_reversion_retention = float(team_entity_reversion_retention)
        # The defense team entity (off when defense_team_entity_prior_strength
        # is None): the same shrunk running mean on the defense side, a level
        # every defender on a team shares, learned from the defense residuals
        # (what the attackers faced do beyond the side's defense rating). It is
        # part of the side's defense rating the opposing attackers face.
        self.defense_team_entity_prior_strength = (
            None
            if defense_team_entity_prior_strength is None
            else float(defense_team_entity_prior_strength)
        )
        self.defense_team_entity_max_weight = (
            None
            if defense_team_entity_max_weight is None
            else float(defense_team_entity_max_weight)
        )
        self.defense_team_entity_reversion_retention = float(
            defense_team_entity_reversion_retention
        )
        # On: the defense team component steps in the defending rating's units (its defenders' mean residual over
        # the prediction's slope in that rating), so the attackers face the whole level it learns. Off (today's
        # output): target units, read through the opponent_team_rating coefficient.
        self.defense_team_entity_rating_scale = bool(defense_team_entity_rating_scale)
        # The opponent context entity (off unless opponent_context_entity names a context column, a declared
        # predictor term): one state per team, how far the attackers it faces tilt along that column (their working
        # residuals' slope on it, the column centered on their side), a shrunk running mean of what that team's
        # defence does to how the attackers' expectation splits between them. The attackers read it through the
        # computed predictor term ``opponent_context_state`` (the state times their side-centered context value),
        # so it moves predictions only between a side's players. Without a prior strength it learns nothing and
        # the term reads 0 (a rating may declare it before its tuning selects the prior); a reversion retention
        # (None: 1, none) shrinks it toward 0 at each reversion period.
        self.opponent_context_entity_prior_strength = opponent_context_entity_prior_strength
        self.opponent_context_entity_max_weight = opponent_context_entity_max_weight
        self.opponent_context_entity_reversion_retention = (
            opponent_context_entity_reversion_retention
        )
        self.opponent_context_entity = opponent_context_entity
        self.opponent_context_entity_secondary = opponent_context_entity_secondary
        self.opponent_context_entity_secondary_weight = opponent_context_entity_secondary_weight
        if self.opponent_context_entity_secondary and not self.opponent_context_entity:
            raise ValueError(
                "opponent_context_entity_secondary needs opponent_context_entity (its context column)"
            )
        if self.opponent_context_entity_prior_strength and not self.opponent_context_entity:
            raise ValueError(
                "opponent_context_entity_prior_strength needs opponent_context_entity (its context column)"
            )
        if self.opponent_context_entity:
            self._validate_opponent_context_entity()
        self.opponent_context_entity_2 = opponent_context_entity_2
        self.opponent_context_entity_2_prior_strength = opponent_context_entity_2_prior_strength
        self.opponent_context_entity_2_max_weight = opponent_context_entity_2_max_weight
        self.opponent_context_entity_2_reversion_retention = (
            opponent_context_entity_2_reversion_retention
        )
        if self.opponent_context_entity_2:
            self._validate_opponent_context_entity_2()
        self._validate_team_entity_config()
        self._team_entity_index: dict[Any, int] = {}
        self._team_entity_state: tuple[np.ndarray, np.ndarray, np.ndarray] = (
            TeamEntityArrays.new_state(0)
        )
        self._defense_team_entity_index: dict[Any, int] = {}
        self._defense_team_entity_state: tuple[np.ndarray, np.ndarray, np.ndarray] = (
            TeamEntityArrays.new_state(0)
        )
        # center_opponent_on_league (off by default: today's raw opponent
        # rating): the predictor's opponent slot reads the opponent's side
        # rating less the league's level of that side, the mean of every
        # team's latest committed pre-match rating (games before the row
        # only). A fitted opponent coefficient then reads the matchup, not
        # the league-wide drift of the ratings' level. Kept across passes
        # like the team entity, so serving continues from history.
        self.center_opponent_on_league = bool(center_opponent_on_league)
        # teammate_rate (off by default): teammates_rating reads the
        # teammates' mean rate exp(rating) against the population's, in logs
        # (the kernels' teammate_rate), for a log-target rating whose
        # teammates share one opportunity.
        self.teammate_rate = bool(teammate_rate)
        # team_rate (off by default): a side's rating, the one its opponent
        # faces, is its players' projected-weighted mean rate exp(rating) in
        # logs (the kernels' team_rate), for a log-target rating whose players
        # share one opportunity.
        self.team_rate = bool(team_rate)
        if team_budget_rate and not self.team_rate:
            raise ValueError("team_budget_rate requires team_rate=True")
        # team_budget_rate (off by default): includes within-team context Jensen
        # dispersion in the side's log rate budget (r_mean + log E_w[exp(score - mean)])
        # so team expected usage stays conserved across roster talent and context spreads.
        self.team_budget_rate = bool(team_budget_rate)
        self._league_level_index: dict[Any, int] = {}
        self._league_level_state: tuple[np.ndarray, np.ndarray] = LeagueLevelArrays.new_state(0)
        self.rating_update_propagation_strength = float(rating_update_propagation_strength)
        self.rating_update_propagation_decay = float(rating_update_propagation_decay)
        self.rating_update_propagation_iterations = int(rating_update_propagation_iterations)
        self.rating_update_relation_update_rate = float(rating_update_relation_update_rate)
        if rating_update_relation_mode not in _RATING_UPDATE_RELATION_MODE_IDS:
            supported = ", ".join(sorted(_RATING_UPDATE_RELATION_MODE_IDS))
            raise ValueError(
                f"Unsupported rating_update_relation_mode {rating_update_relation_mode!r}; "
                f"supported values: {supported}"
            )
        self.rating_update_relation_mode = rating_update_relation_mode
        # League relation mode: each entity's league at its latest update.
        self._player_current_leagues: dict[str, Any] = {}
        self.rating_update_propagation_cross_weight_power = float(
            rating_update_propagation_cross_weight_power
        )
        self.rating_update_schedule_direct_weight = float(rating_update_schedule_direct_weight)
        self.rating_update_schedule_common_weight = float(rating_update_schedule_common_weight)
        self.rating_update_schedule_score_scale = float(rating_update_schedule_score_scale)
        self.rating_update_relation_decay_days = float(rating_update_relation_decay_days)
        self.start_offense_use_league_quantile = bool(start_offense_use_league_quantile)
        self.start_defense_use_league_quantile = bool(
            start_offense_use_league_quantile
            if start_defense_use_league_quantile is None
            else start_defense_use_league_quantile
        )
        if start_defense_earned_quantile and not self.use_off_def_split:
            raise ValueError(
                "A rating without the offense/defense split has no defense start; "
                "remove start_defense_earned_quantile"
            )
        self.start_offense_earned_quantile = bool(start_offense_earned_quantile)
        self.start_defense_earned_quantile = bool(start_defense_earned_quantile)
        # Log target only: the offense start's population mean is taken on the
        # target scale (the mean expectation), not as the link-scale
        # (geometric) mean, which sits below it by about half the pool's
        # rating variance.
        self.start_offense_target_scale_mean = bool(start_offense_target_scale_mean)
        self.start_population_follows_current_league = bool(start_population_follows_current_league)
        self._set_explicit_default_start_reference()
        self._refresh_compiled_performance_predictor()
        if calibration_state is not None:
            self.install_calibration_state(calibration_state)
        if selection_evidence is not None:
            self.install_selection_evidence(selection_evidence)

    def _derive_column_names(self) -> None:
        super()._derive_column_names()
        self.PLAYER_EXPECTED_PERF_COL = self._suffix(
            str(RatingKnownFeatures.PLAYER_EXPECTED_PERFORMANCE)
        )

    def __getstate__(self) -> dict[str, Any]:
        """The rating as it is saved, copied and compared: without the rows it holds for its next
        fit in this process."""
        state = dict(vars(self))
        state.pop("_flag_mapping_evidence", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        # Saved before the expectation level offset existed: off.
        state.setdefault("_expectation_level_reference", None)
        state.setdefault("_expectation_level_edges", None)
        state.setdefault("_expectation_level_offsets", None)
        # Saved before the team entity existed: off.
        state.setdefault("_team_entity_index", {})
        state.setdefault("_team_entity_state", TeamEntityArrays.new_state(0))
        # Saved before the defense team entity existed: off.
        state.setdefault("defense_team_entity_prior_strength", None)
        state.setdefault("defense_team_entity_max_weight", None)
        state.setdefault("defense_team_entity_reversion_retention", 1.0)
        state.setdefault("_defense_team_entity_index", {})
        state.setdefault("_defense_team_entity_state", TeamEntityArrays.new_state(0))
        # Saved before the league level existed: off.
        state.setdefault("_league_level_index", {})
        state.setdefault("_league_level_state", LeagueLevelArrays.new_state(0))
        super().__setstate__(state)
        required = {
            "_calibration_state",
            "_selection_evidence",
            "_start_defense_use_league_quantile",
            "rating_reversion_period_column",
            "rating_reversion_count_column",
            "rating_reversion_retention",
            "rating_reversion_lookback_periods",
            "rating_reversion_min_periods",
            "rating_reversion_min_count",
            "_array_period_reversion_state",
            "_rating_reversion_period_codes",
            "_rating_reversion_future_inference",
        }
        if missing := required.difference(state):
            raise RuntimeError(
                f"{type(self).__name__}: obsolete fitted rating state; rebuild; missing={sorted(missing)}"
            )
        if "_player_current_leagues" not in state:
            # Released before league propagation: its state never used it.
            self._player_current_leagues = {}
        if not self.use_off_def_split and self._array_player_state.has_defense_state:
            # Saved before a rating without the split had one state: its
            # defense arrays were never read by the offense rating, so the
            # rating is its offense state.
            self._array_player_state.share_defense_with_offense()

    @property
    def calibration_state(self) -> PerformanceRatingCalibration | None:
        return self._calibration_state

    @property
    def history_admissibility(self) -> FeatureHistoryAdmissibility:
        state = self._require_calibration_state()
        selected = self._selection_evidence
        return FeatureHistoryAdmissibility(
            available_after_ns=max(state.source_end_ns, selected.available_after_ns)
            if selected
            else state.source_end_ns,
            learned_source_sha256=state.source_sha256,
            learned_source_start_ns=state.source_start_ns,
            learned_source_end_ns=state.source_end_ns,
            learned_source_rows=state.source_rows,
            selection_artifact_sha256=selected.artifact_sha256 if selected else None,
            selected_available_after_ns=selected.available_after_ns if selected else None,
        )

    @property
    def selection_evidence(self) -> PerformanceRatingSelectionEvidence | None:
        return self._selection_evidence

    def install_selection_evidence(self, evidence: PerformanceRatingSelectionEvidence) -> None:
        FeatureFutureExecution.require_historical()
        self._require_calibration_state()
        if not isinstance(evidence, PerformanceRatingSelectionEvidence):
            raise TypeError("Expected typed factual PerformanceRatingSelectionEvidence")
        evidence.validate()
        if self._array_player_state.ids:
            raise ValueError(
                "Cannot replace model-selection evidence underneath factual player history"
            )
        self._selection_evidence = evidence
        self._feature_fit_receipt = None

    def _produced_history_roles(self) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
        known = {self._suffix(str(feature)) for feature in RatingKnownFeatures}
        # These enum values currently have no complete native production owner.
        unsupported = {
            self._suffix(str(feature))
            for feature in (
                RatingKnownFeatures.TEAM_OFF_RATING,
                RatingKnownFeatures.TEAM_DEF_RATING,
                RatingKnownFeatures.PLAYER_LEAGUE,
                RatingKnownFeatures.TEAM_LEAGUE,
                RatingKnownFeatures.OPPONENT_LEAGUE,
                RatingUnknownFeatures.PLAYER_RATING_CHANGE,
                RatingUnknownFeatures.RATING_MEAN,
                RatingUnknownFeatures.PLAYER_RATING_DIFFERENCE,
                RatingUnknownFeatures.PLAYER_RATING_DIFFERENCE_FROM_TEAM,
            )
        }
        predictions = {
            self.PLAYER_PRED_PERF_COL,
            self.PLAYER_PRED_OFF_PERF_COL,
            self.PLAYER_PRED_DEF_PERF_COL,
        }
        realized = {
            self._suffix(str(feature))
            for feature in (
                RatingUnknownFeatures.PERFORMANCE,
                RatingUnknownFeatures.TEAM_RATING,
                RatingUnknownFeatures.OPPONENT_RATING,
                RatingUnknownFeatures.TEAM_RATING_DIFFERENCE,
            )
        }
        primary = set(self._features_out)
        requested = tuple(dict.fromkeys(self.non_predictor_features_out))
        if (
            primary & unsupported
            or not primary <= known
            or any(
                feature in unsupported or feature not in known | predictions | realized
                for feature in requested
            )
        ):
            return None
        return (
            tuple(
                feature
                for feature in requested
                if feature not in primary and feature in known | predictions
            ),
            tuple(feature for feature in requested if feature in realized),
        )

    @property
    def history_validation_contract(self) -> FeatureHistoryContract | None:
        if self._calibration_state is None or (roles := self._produced_history_roles()) is None:
            return None
        self._require_calibration_state()
        cn = self.column_names
        required = [
            cn.match_id,
            cn.update_match_id,
            cn.team_id,
            cn.player_id,
            cn.start_date,
            *self.context_feature_columns,
        ]
        required.extend(
            column
            for column in (
                cn.projected_participation_weight,
                cn.projected_defense_participation_weight,
                cn.league if self._current_league_start_population else None,
                cn.position,
                getattr(cn, "start_rating_group", None),
                self.start_prior_column,
                getattr(self, "start_prior_debut_column", None),
                self.defense_position_group_column,
                self.rating_reversion_period_column
                if self.rating_reversion_enabled
                and getattr(self, "rating_reversion_period_start_month", None) is None
                else None,
                self.rating_transition_shift_column,
            )
            if column
        )
        historical_only = [
            column
            for column in (
                self.performance_column,
                self.defense_performance_column,
                cn.participation_weight,
                cn.defense_participation_weight,
                self.defense_event_credit_column,
                self.rating_reversion_count_column if self.rating_reversion_enabled else None,
                getattr(self, "offense_update_flag_column", None),
            )
            if column and column not in required
        ]
        return FeatureHistoryContract(
            date_column=cn.start_date,
            key_columns=tuple(dict.fromkeys([cn.match_id, cn.team_id, cn.player_id])),
            historical_only_columns=tuple(dict.fromkeys(historical_only)),
            produced_columns=tuple(dict.fromkeys([*self._features_out, *roles[0]])),
            future_required_columns=tuple(dict.fromkeys(required)),
            entity_columns=(cn.player_id,),
            additional_causal_produced_columns=roles[0],
            historical_only_produced_columns=roles[1],
            optional_future_columns=tuple(
                column
                for column in (
                    cn.league,
                    cn.position,
                    cn.team_players_playing_time,
                    cn.opponent_players_playing_time,
                )
                if column and column not in required and column not in historical_only
            ),
            historical_structure_columns=tuple(
                column
                for column in (getattr(self, "offense_update_flag_column", None),)
                if column and column in historical_only
            ),
        )

    def fit_calibration(
        self, df: IntoFrameT, column_names: ColumnNames | None = None
    ) -> PerformanceRatingCalibration:
        """Learn the rating's fixed (non-history) state on explicit evidence, before any player history.

        What it fits, on ``df`` with a fresh player state:

        - the performance predictor's free parameters: a least-squares fit of
          the transformed target on the predictor's ``fit_features`` (context
          such as ``is_home``) and the intercept when ``fit_intercept``;
        - the start ratings (default and per league) and the participation
          weight scaling.

        What it does not fit: the coefficient of the rating itself
        (``player_rating``/``log_player_rating`` in ``performance_coefficients``).
        No rating exists yet, so that coefficient stays as declared and is
        never learned here. ``fit_calibration`` therefore does not calibrate
        predicted performance against outcomes by rating level: a rating whose
        predicted performance spreads players too far apart is not corrected
        by it.

        This is a model-learning stage, not a history feature transform. Source
        facts are canonically identified here; callers cannot supply a guessed
        cutoff or receipt. No player history is learned or serialized with it.
        """
        FeatureFutureExecution.require_historical()
        if self._array_player_state.ids:
            raise ValueError("Calibration requires a fresh chronological player state")
        self.column_names = column_names or self.column_names
        cn = self.column_names
        if cn is None or not cn.player_id:
            raise ValueError("Calibration requires resolved player/event/date ColumnNames")
        frame = self._with_computed_feature_columns(
            nw.from_native(collect_lazy_input(df)[0]).to_polars()
        )
        flag_column = getattr(self, "offense_update_flag_column", None)
        if flag_column is not None and flag_column in frame.columns:
            # Update-only rows move an entity's rating; they are not evidence of the
            # league's level, its start ratings or the context coefficients.
            frame = frame.filter(~pl.col(flag_column).cast(pl.Boolean).fill_null(False))
        self.validate_projected_exposure(frame)
        # Validate declared inputs before projecting the canonical source.
        self._validate_performance_features(frame)
        columns = [
            cn.match_id,
            cn.update_match_id,
            cn.team_id,
            cn.player_id,
            cn.start_date,
            self.performance_column,
            *self.context_feature_columns,
            *(
                f
                for f in self._performance_predictor.fit_features
                if f not in COMPUTED_PERFORMANCE_FEATURES
            ),
        ]
        if self.defense_performance_column:
            columns.append(self.defense_performance_column)
        if self.defense_position_group_column:
            columns.append(self.defense_position_group_column)
        if self.defense_event_credit_column:
            columns.append(self.defense_event_credit_column)
        for column in (
            cn.league,
            cn.position,
            getattr(cn, "start_rating_group", None),
            cn.participation_weight,
            cn.projected_participation_weight,
            cn.defense_participation_weight,
            cn.projected_defense_participation_weight,
        ):
            if column and column in frame.columns:
                columns.append(column)
        frame, identity = calibration_source_identity(frame, cn, columns)
        if self.calibrate_offset_residual:
            frame = self._subtract_fixed_offsets(frame)
        wrapped = nw.from_native(frame)
        self._maybe_enable_participation_weight_scaling(wrapped)
        self._set_participation_weight_max(wrapped)
        self._performance_predictor.fit(wrapped, self.performance_column)
        self._validate_predictor_target(wrapped)
        self._prepare_rating_start_values(nw.from_native(self._with_start_population(frame)))
        self._refresh_compiled_performance_predictor()
        state = PerformanceRatingCalibration(
            version=1,
            **identity,
            column_names=column_bindings(cn),
            source_recipe=calibration_source_recipe(self),
            performance_column=self.performance_column,
            defense_performance_column=self.defense_performance_column,
            use_off_def_split=self.use_off_def_split,
            default_start_rating=self.start_rating_generator.default_start_rating,
            league_ratings=tuple(self.start_rating_generator.league_ratings.items()),
            default_defense_start_rating=self.defense_start_rating_generator.default_start_rating,
            defense_league_ratings=tuple(
                self.defense_start_rating_generator.league_ratings.items()
            ),
            scale_participation_weights=self.scale_participation_weights,
            participation_weight_max=self._participation_weight_max,
            projected_participation_weight_max=self._projected_participation_weight_max,
            defense_participation_weight_max=self._defense_participation_weight_max,
            projected_defense_participation_weight_max=self._projected_defense_participation_weight_max,
            predictor_state=PerformancePredictorFittedState.from_predictor(
                self._performance_predictor
            ),
        )
        state.validate()
        self._calibration_state = state
        self._selection_evidence = None
        self._feature_fit_receipt = None
        return state

    def install_calibration_state(self, state: PerformanceRatingCalibration) -> None:
        FeatureFutureExecution.require_historical()
        if not isinstance(state, PerformanceRatingCalibration):
            raise TypeError("Expected complete typed PerformanceRatingCalibration learned artifact")
        state.validate()
        if self.column_names is None or column_bindings(self.column_names) != bound_columns(
            state.column_names
        ):
            raise ValueError(
                "Calibration resolved source ColumnNames differ from this rating owner"
            )
        if (
            self.performance_column,
            self.defense_performance_column,
            self.use_off_def_split,
        ) != (
            state.performance_column,
            state.defense_performance_column,
            state.use_off_def_split,
        ):
            raise ValueError("Calibration target identity differs from this rating owner")
        if calibration_source_recipe(self) != state.source_recipe:
            raise ValueError(
                "Calibration source transformation recipe differs from this rating owner"
            )
        if set(self._performance_predictor.coefficients) != set(
            dict(state.predictor_state.coefficients)
        ):
            raise ValueError(
                "Calibration predictor feature identity differs from this rating owner"
            )
        for name in (
            "target_model_name",
            "requires_centered_target_mean",
            "min_prediction",
            "max_prediction",
        ):
            if getattr(self._performance_predictor, name) != getattr(state.predictor_state, name):
                raise ValueError(
                    f"Calibration predictor configuration {name!r} differs from this rating owner"
                )
        if self._array_player_state.ids:
            raise ValueError(
                "Cannot replace learned calibration underneath existing player history"
            )
        self._performance_predictor = state.predictor_state.build()
        self.performance_predictor = self._performance_predictor
        self.start_rating_generator.default_start_rating = state.default_start_rating
        self.start_rating_generator.league_ratings = dict(state.league_ratings)
        self.defense_start_rating_generator.default_start_rating = (
            state.default_defense_start_rating
        )
        self.defense_start_rating_generator.league_ratings = dict(state.defense_league_ratings)
        self.scale_participation_weights = state.scale_participation_weights
        self._participation_weight_max = state.participation_weight_max
        self._projected_participation_weight_max = state.projected_participation_weight_max
        self._defense_participation_weight_max = state.defense_participation_weight_max
        self._projected_defense_participation_weight_max = (
            state.projected_defense_participation_weight_max
        )
        self._calibration_state = state
        self._selection_evidence = None
        self._feature_fit_receipt = None
        self._refresh_compiled_performance_predictor()

    def _require_calibration_state(self) -> PerformanceRatingCalibration:
        state = self._calibration_state
        if state is None:
            raise ValueError(
                "Missing learned performance calibration; fit_calibration on earlier evidence or load a complete learned artifact"
            )
        state.validate()
        if self._selection_evidence is not None:
            self._selection_evidence.validate()
        if column_bindings(self.column_names) != bound_columns(state.column_names):
            raise ValueError("Rating column identity changed after calibration")
        if (
            self.performance_column,
            self.defense_performance_column,
            self.use_off_def_split,
        ) != (
            state.performance_column,
            state.defense_performance_column,
            state.use_off_def_split,
        ):
            raise ValueError("Rating target identity changed after calibration")
        if calibration_source_recipe(self) != state.source_recipe:
            raise ValueError("Rating source transformation recipe changed after calibration")
        for name, actual in (
            ("default_start_rating", self.start_rating_generator.default_start_rating),
            (
                "default_defense_start_rating",
                self.defense_start_rating_generator.default_start_rating,
            ),
            ("scale_participation_weights", self.scale_participation_weights),
            ("participation_weight_max", self._participation_weight_max),
            (
                "projected_participation_weight_max",
                self._projected_participation_weight_max,
            ),
            (
                "defense_participation_weight_max",
                self._defense_participation_weight_max,
            ),
            (
                "projected_defense_participation_weight_max",
                self._projected_defense_participation_weight_max,
            ),
        ):
            if actual != getattr(state, name):
                raise ValueError(
                    f"Learned calibration parameter {name!r} changed outside its owning learning stage"
                )
        for name, actual in (
            ("league_ratings", self.start_rating_generator.league_ratings),
            (
                "defense_league_ratings",
                self.defense_start_rating_generator.league_ratings,
            ),
        ):
            if dict(actual) != dict(getattr(state, name)):
                raise ValueError(
                    f"Learned calibration parameter {name!r} changed outside its owning "
                    "learning stage; set league starts before fit_calibration"
                )
        if (
            PerformancePredictorFittedState.from_predictor(self._performance_predictor)
            != state.predictor_state
        ):
            raise ValueError(
                "Predictor parameters changed outside the owning calibration/learning stage"
            )
        return state

    def _with_calibration_evidence_flag(self, frame: pl.DataFrame, *, future: bool) -> pl.DataFrame:
        """Every rating is published; a requested flag marks the rows inside learned evidence."""
        if self.IN_CALIBRATION_EVIDENCE_COL not in self._requested_output_columns():
            return frame
        if future:
            return frame.with_columns(pl.lit(False).alias(self.IN_CALIBRATION_EVIDENCE_COL))
        self._require_calibration_state()
        return frame.with_columns(
            (
                _history_dates(frame, self.column_names.start_date)
                <= self.history_admissibility.available_after_ns
            ).alias(self.IN_CALIBRATION_EVIDENCE_COL)
        )

    @property
    def rating_reversion_enabled(self) -> bool:
        # Period transitions are tracked whenever they can change a rating:
        # reversion toward the lookback anchor, a declared transition shift or
        # the team entity's own reversion.
        if (
            self.opponent_context_entity
            and (self.opponent_context_entity_reversion_retention or 1.0) < 1.0
        ):
            return True
        if (
            self.opponent_context_entity_2
            and (self.opponent_context_entity_2_reversion_retention or 1.0) < 1.0
        ):
            return True
        if getattr(self, "rating_reversion_team_shrink", 0.0):
            return True
        return (
            self.rating_reversion_retention < 1.0
            or self._effective_rating_reversion_defense_retention < 1.0
            or self.rating_transition_shift_column is not None
            or getattr(self, "team_entity_reversion_retention", 1.0) < 1.0
            or getattr(self, "defense_team_entity_reversion_retention", 1.0) < 1.0
            or self.offense_game_retention < 1.0
            or self.offense_population_game_retention < 1.0
            or self._effective_offense_anchor_game_retention < 1.0
        )

    @property
    def _effective_offense_anchor_game_retention(self) -> float:
        value = getattr(self, "offense_anchor_game_retention", None)
        return 1.0 if value is None else value

    @property
    def _effective_rating_reversion_defense_retention(self) -> float:
        defense = getattr(self, "rating_reversion_defense_retention", None)
        return self.rating_reversion_retention if defense is None else float(defense)

    @property
    def rating_reversion_configured(self) -> bool:
        return bool(self.rating_reversion_period_column or self.rating_reversion_count_column)

    def _validate_rating_reversion_config(self) -> None:
        if not 0.0 <= self.rating_reversion_retention <= 1.0:
            raise ValueError("rating_reversion_retention must be in [0, 1]")
        if getattr(self, "rating_reversion_team_shrink", 0.0) and not (
            0.0 < getattr(self, "rating_reversion_team_shrink", 0.0) <= 1.0
        ):
            raise ValueError("rating_reversion_team_shrink must be in [0, 1]")
        if not 0.0 <= self._effective_rating_reversion_defense_retention <= 1.0:
            raise ValueError("rating_reversion_defense_retention must be in [0, 1]")
        if not 0.0 < self.offense_game_retention <= 1.0:
            raise ValueError("offense_game_retention must be in (0, 1]")
        if not 0.0 < self.offense_population_game_retention <= 1.0:
            raise ValueError("offense_population_game_retention must be in (0, 1]")
        if not 0.0 < self._effective_offense_anchor_game_retention <= 1.0:
            raise ValueError("offense_anchor_game_retention must be in (0, 1]")
        if self.rating_reversion_lookback_periods < 1:
            raise ValueError("rating_reversion_lookback_periods must be at least 1")
        if self.rating_reversion_min_periods < 1:
            raise ValueError("rating_reversion_min_periods must be at least 1")
        if self.rating_reversion_min_count < 0.0:
            raise ValueError("rating_reversion_min_count must be non-negative")
        if self.rating_reversion_anchor not in REVERSION_ANCHOR_CODES:
            raise ValueError("rating_reversion_anchor must be 'history', 'population' or 'zero'")
        if (
            self.offense_population_game_retention < 1.0
            and self.rating_reversion_anchor != "population"
        ):
            raise ValueError(
                "offense_population_game_retention needs rating_reversion_anchor='population'"
            )
        if self.rating_reversion_configured and not self.rating_reversion_period_column:
            raise ValueError(
                "rating_reversion_period_column is required when rating reversion is configured"
            )
        if self.rating_reversion_configured and not self.rating_reversion_count_column:
            raise ValueError(
                "rating_reversion_count_column is required when rating reversion is configured"
            )
        if self.rating_reversion_enabled and not self.rating_reversion_configured:
            raise ValueError(
                "rating reversion period and count columns are required when reversion is enabled"
            )
        if self.rating_transition_shift_column is None and (
            self.rating_transition_shifts or self.defense_rating_transition_shifts
        ):
            raise ValueError("rating transition shifts require rating_transition_shift_column")
        for shifts in (
            self.rating_transition_shifts,
            self.defense_rating_transition_shifts,
        ):
            if any(not math.isfinite(float(value)) for value in shifts.values()):
                raise ValueError("rating transition shifts must be finite")

    def _rating_transition_bucket_keys(self) -> tuple[str, ...]:
        return tuple(
            sorted(set(self.rating_transition_shifts) | set(self.defense_rating_transition_shifts))
        )

    def _encode_rating_transition_codes(self, values: Sequence[Any]) -> np.ndarray:
        """Bucket index of each occurrence's declared transition value; -1 for null or no column.

        Every non-null value must be a declared bucket: an undeclared bucket
        would silently receive no shift.
        """
        if self.rating_transition_shift_column is None:
            return np.full(len(values), -1, dtype=np.int64)
        index = {
            key: position for position, key in enumerate(self._rating_transition_bucket_keys())
        }
        unknown = sorted(
            {str(value) for value in values if value is not None and str(value) not in index}
        )
        if unknown:
            raise ValueError(f"rating transition buckets without a declared shift: {unknown}")
        return np.asarray(
            [-1 if value is None else index[str(value)] for value in values],
            dtype=np.int64,
        )

    def _encoded_rating_transition_codes(self, df: pl.DataFrame) -> np.ndarray:
        if self.rating_transition_shift_column is None:
            return np.full(df.height, -1, dtype=np.int64)
        if self.rating_transition_shift_column not in df.columns:
            raise ValueError(
                f"Missing rating transition column: {self.rating_transition_shift_column}"
            )
        return self._encode_rating_transition_codes(
            df[self.rating_transition_shift_column].to_list()
        )

    def _new_period_reversion_state(self, n_players: int) -> EncodedPeriodReversionState:
        lookback = self.rating_reversion_lookback_periods
        return EncodedPeriodReversionState(
            current_period=np.full(n_players, -1, dtype=np.int64),
            current_period_count=np.zeros(n_players, dtype=np.float64),
            current_period_off_rating_sum=np.zeros(n_players, dtype=np.float64),
            current_period_def_rating_sum=np.zeros(n_players, dtype=np.float64),
            completed_period_count=np.zeros(n_players, dtype=np.int64),
            history_cursor=np.zeros(n_players, dtype=np.int64),
            history_off_rating=np.zeros((n_players, lookback), dtype=np.float64),
            history_def_rating=np.zeros((n_players, lookback), dtype=np.float64),
            history_count=np.zeros((n_players, lookback), dtype=np.float64),
        )

    def _ensure_array_period_reversion_state(self, n_players: int) -> EncodedPeriodReversionState:
        state = self._array_period_reversion_state
        lookback = self.rating_reversion_lookback_periods
        if state is None:
            state = self._new_period_reversion_state(n_players)
            self._array_period_reversion_state = state
            return state
        if state.history_count.shape[1] != lookback:
            raise ValueError(
                "rating_reversion_lookback_periods cannot change after rating state is fitted"
            )
        current_size = state.current_period.shape[0]
        if current_size >= n_players:
            return state
        grown = self._new_period_reversion_state(n_players)
        grown.current_period[:current_size] = state.current_period
        grown.current_period_count[:current_size] = state.current_period_count
        grown.current_period_off_rating_sum[:current_size] = state.current_period_off_rating_sum
        grown.current_period_def_rating_sum[:current_size] = state.current_period_def_rating_sum
        grown.completed_period_count[:current_size] = state.completed_period_count
        grown.history_cursor[:current_size] = state.history_cursor
        grown.history_off_rating[:current_size] = state.history_off_rating
        grown.history_def_rating[:current_size] = state.history_def_rating
        grown.history_count[:current_size] = state.history_count
        self._array_period_reversion_state = grown
        return grown

    def _encode_rating_reversion_period(self, value: Any) -> int:
        code = self._rating_reversion_period_codes.get(value)
        if code is None:
            code = len(self._rating_reversion_period_codes)
            self._rating_reversion_period_codes[value] = code
        return code

    def _encoded_rating_reversion_arrays(self, df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        # Historical fit consumes period/count evidence exactly when reversion
        # can change a rating (retention < 1), matching the declared history
        # contract and future requirements. At retention 1.0 configured
        # columns are inert. (Tuning preparation separately encodes configured
        # columns so candidate retentions can be evaluated.)
        if not self.rating_reversion_enabled:
            return (
                np.zeros(df.height, dtype=np.int64),
                np.zeros(df.height, dtype=np.float64),
            )
        period_column = self.rating_reversion_period_column
        count_column = self.rating_reversion_count_column
        missing = [column for column in (period_column, count_column) if column not in df.columns]
        if missing:
            raise ValueError(f"Missing rating reversion columns: {missing}")
        periods = df[period_column].to_list()
        if any(value is None for value in periods):
            raise ValueError("rating reversion period values cannot be null")
        counts = df[count_column].to_numpy().astype(np.float64, copy=False)
        if np.any(~np.isfinite(counts)) or np.any(counts < 0.0):
            raise ValueError("rating reversion count values must be finite and non-negative")
        return (
            np.asarray(
                [self._encode_rating_reversion_period(value) for value in periods],
                dtype=np.int64,
            ),
            counts,
        )

    def _team_shrink_period_reversion_kernel_kwargs(self, *args: Any) -> dict[str, Any]:
        # The kernel arguments with the team shrink switch off, plus the shrink itself.
        off = copy.copy(self)
        off.rating_reversion_team_shrink = 0.0
        return {
            **off._period_reversion_kernel_kwargs(*args),
            "rating_reversion_team_shrink": getattr(self, "rating_reversion_team_shrink", 0.0),
        }

    def _period_reversion_kernel_kwargs(
        self,
        state: EncodedPeriodReversionState,
        period: np.ndarray,
        count: np.ndarray,
        transition_code: np.ndarray,
    ) -> dict[str, Any]:
        if getattr(self, "rating_reversion_team_shrink", 0.0):
            return self._team_shrink_period_reversion_kernel_kwargs(
                state, period, count, transition_code
            )
        self._validate_rating_reversion_config()
        # Shift values are read from the current parameters on every call, so a
        # tuning trial evaluates its own shifts on shared encoded codes.
        keys = self._rating_transition_bucket_keys()
        return {
            "rating_reversion_period": _read_only(period),
            "rating_reversion_count": _read_only(count),
            "rating_transition_code": transition_code,
            "rating_transition_off_shifts": np.asarray(
                [float(self.rating_transition_shifts.get(key, 0.0)) for key in keys],
                dtype=np.float64,
            ),
            "rating_transition_def_shifts": np.asarray(
                [float(self.defense_rating_transition_shifts.get(key, 0.0)) for key in keys],
                dtype=np.float64,
            ),
            "reversion_current_period": state.current_period,
            "reversion_current_period_count": state.current_period_count,
            "reversion_current_period_off_rating_sum": (state.current_period_off_rating_sum),
            "reversion_current_period_def_rating_sum": (state.current_period_def_rating_sum),
            "reversion_completed_period_count": state.completed_period_count,
            "reversion_history_cursor": state.history_cursor,
            "reversion_history_off_rating": state.history_off_rating,
            "reversion_history_def_rating": state.history_def_rating,
            "reversion_history_count": state.history_count,
            "rating_reversion_retention": self.rating_reversion_retention,
            "rating_reversion_defense_retention": self._effective_rating_reversion_defense_retention,
            "offense_game_retention": self.offense_game_retention,
            "offense_population_game_retention": self.offense_population_game_retention,
            "offense_anchor_game_retention": self._effective_offense_anchor_game_retention,
            "rating_reversion_min_periods": self.rating_reversion_min_periods,
            "rating_reversion_min_count": self.rating_reversion_min_count,
            "rating_reversion_population_anchor": REVERSION_ANCHOR_CODES[
                self.rating_reversion_anchor
            ],
        }

    def clear_prediction_samples(self) -> None:
        self._prediction_samples = []
        self._prediction_sample_batch = None

    def enable_prediction_sample_collection(
        self,
        enabled: bool = True,
        sample_target: str = "offense",
    ) -> None:
        if sample_target != "offense":
            raise ValueError("Only offense prediction sample collection is supported")
        self._prediction_sample_target = sample_target
        self._collect_prediction_samples = bool(enabled)
        self._collect_prediction_sample_batch = False
        if enabled:
            self.clear_prediction_samples()

    @property
    def prediction_samples(self) -> list[PredictedPerformanceSample]:
        return list(self._prediction_samples)

    def enable_prediction_sample_batch_collection(
        self,
        enabled: bool = True,
        sample_target: str = "offense",
    ) -> None:
        if sample_target != "offense":
            raise ValueError("Only offense prediction sample collection is supported")
        self._prediction_sample_target = sample_target
        self._collect_prediction_samples = bool(enabled)
        self._collect_prediction_sample_batch = bool(enabled)
        if enabled:
            self.clear_prediction_samples()

    @property
    def prediction_sample_batch(self) -> PredictedPerformanceSampleBatch | None:
        return self._prediction_sample_batch

    def _new_encoded_rating_state(self, n_players: int) -> EncodedRatingState:
        state_size = max(16, n_players)
        offense_start_rating = float(self.start_rating_generator.default_start_rating)
        off_ratings = np.full(state_size, offense_start_rating, dtype=np.float64)
        off_confidence = np.zeros(state_size, dtype=np.float64)
        off_games = np.zeros(state_size, dtype=np.float64)
        off_last_day = np.full(state_size, -1, dtype=np.int64)
        if not self.use_off_def_split:
            # One state per player: the defense arrays are the offense arrays.
            return EncodedRatingState(
                off_ratings=off_ratings,
                def_ratings=off_ratings,
                off_confidence=off_confidence,
                def_confidence=off_confidence,
                off_games=off_games,
                def_games=off_games,
                off_last_day=off_last_day,
                def_last_day=off_last_day,
                off_entry_weight=np.zeros(state_size, dtype=np.float64),
            )
        defense_start_rating = float(self.defense_start_rating_generator.default_start_rating)
        return EncodedRatingState(
            off_ratings=off_ratings,
            def_ratings=np.full(state_size, defense_start_rating, dtype=np.float64),
            off_confidence=off_confidence,
            def_confidence=np.zeros(state_size, dtype=np.float64),
            off_games=off_games,
            def_games=np.zeros(state_size, dtype=np.float64),
            off_last_day=off_last_day,
            def_last_day=np.full(state_size, -1, dtype=np.int64),
            off_entry_weight=np.zeros(state_size, dtype=np.float64),
        )

    def _encoded_kernel_start_rating_kwargs(
        self, league_names: tuple[Any, ...], *, fresh: bool
    ) -> dict[str, Any]:
        """Start-rating kernel arguments; population first days are indexed by
        population code + 1 (slot 0 holds entities without a population)."""
        offense = self.start_rating_generator
        defense = self.defense_start_rating_generator
        return {
            "default_start_rating": float(offense.default_start_rating),
            "start_use_league_quantile": bool(offense.use_league_quantile),
            "start_league_quantile": float(offense.league_quantile),
            "start_mean_scale": _start_mean_scale(
                getattr(self, "start_offense_target_scale_mean", False),
                self._compiled_performance_predictor,
            ),
            "start_population_first_days": self._population_first_day_array(
                offense, league_names, fresh
            ),
            "start_experience_offsets": self._experience_offset_array(offense, league_names, fresh),
            "start_experience_split": bool(getattr(self, "start_newcomer_experience_split", False)),
            "start_max_days_ago_league_entities": int(offense.max_days_ago_league_entities),
            "default_defense_start_rating": float(defense.default_start_rating),
            "start_defense_use_league_quantile": bool(defense.use_league_quantile),
            "start_defense_league_quantile": float(defense.league_quantile),
            "start_defense_mean_scale": 0.0,
            "start_defense_population_first_days": self._population_first_day_array(
                defense, league_names, fresh
            ),
            "start_defense_experience_offsets": self._experience_offset_array(
                defense, league_names, fresh
            ),
            "start_defense_max_days_ago_league_entities": int(defense.max_days_ago_league_entities),
        }

    @staticmethod
    def _population_first_day_array(
        generator: StartRatingGenerator, league_names: tuple[Any, ...], fresh: bool
    ) -> np.ndarray:
        first_days = np.full(len(league_names) + 1, -1, dtype=np.int64)
        if not fresh:
            for slot, league in enumerate((None, *league_names)):
                first_days[slot] = generator.population_first_days.get(league, -1)
        return first_days

    @staticmethod
    def _experience_offset_array(
        generator: StartRatingGenerator, league_names: tuple[Any, ...], fresh: bool
    ) -> np.ndarray:
        n_games = int(generator.newcomer_experience_games)
        offsets = np.zeros((len(league_names) + 1, n_games), dtype=np.float64)
        if not fresh:
            for slot, league in enumerate((None, *league_names)):
                saved = generator.experience_offsets.get(league)
                if saved is not None:
                    offsets[slot, : len(saved)] = saved[:n_games]
        return offsets

    def _store_population_first_days(
        self, league_names: tuple[Any, ...], start_kwargs: dict[str, Any]
    ) -> None:
        """Keep the days the kernel first observed each population and the
        newcomer experience curves it learned."""
        for generator, key in (
            (self.start_rating_generator, "start_population_first_days"),
            (
                self.defense_start_rating_generator,
                "start_defense_population_first_days",
            ),
        ):
            for slot, league in enumerate((None, *league_names)):
                if start_kwargs[key][slot] >= 0:
                    generator.population_first_days[league] = int(start_kwargs[key][slot])
            generator._start_rating_cache = {}
        for generator, key in (
            (self.start_rating_generator, "start_experience_offsets"),
            (self.defense_start_rating_generator, "start_defense_experience_offsets"),
        ):
            for slot, league in enumerate((None, *league_names)):
                generator.experience_offsets[league] = [float(v) for v in start_kwargs[key][slot]]

    def _start_pool_arrays(
        self,
        state: ArrayPlayerRatingState,
        league_names: tuple[Any, ...],
        prior_kwargs: dict[str, Any],
        start_kwargs: dict[str, Any],
        *,
        player_league_indices: np.ndarray | None = None,
    ) -> StartPoolArrays:
        """Kernel start pool: the persisted day-start state when one was kept,
        otherwise the current state (a pool is frozen when a day's first
        update lands)."""
        pool = StartPoolArrays.from_current(
            state.off_rating,
            state.def_rating,
            state.off_last_day,
            state.def_last_day,
            prior_kwargs["start_prior_stats"],
            start_kwargs["start_experience_offsets"],
            start_kwargs["start_defense_experience_offsets"],
            player_league_indices=player_league_indices,
        )
        snapshot: StartPoolSnapshot | None = getattr(self, "_start_pool_snapshot", None)
        if snapshot is None:
            return pool
        known = snapshot.off_rating.shape[0]
        pool.day[0] = snapshot.day
        pool.off_ratings[:known] = snapshot.off_rating
        pool.def_ratings[:known] = snapshot.def_rating
        pool.off_last_day[:known] = snapshot.off_last_day
        pool.def_last_day[:known] = snapshot.def_last_day
        if player_league_indices is not None and snapshot.leagues is not None:
            league_to_index = {league: idx for idx, league in enumerate(league_names)}
            pool.player_league_indices[:known] = -1
            for idx, league in enumerate(snapshot.leagues[:known]):
                if league is not None:
                    norm = self._normalize_start_population(league)
                    if norm in league_to_index:
                        pool.player_league_indices[idx] = league_to_index[norm]
        pool.prior_stats[:] = 0.0
        pool.experience_offsets[:] = 0.0
        pool.defense_experience_offsets[:] = 0.0
        for slot, league in enumerate((None, *league_names)):
            if (saved := snapshot.prior_stats.get(league)) is not None:
                pool.prior_stats[slot] = saved
            for target, values in (
                (pool.experience_offsets, snapshot.experience_offsets),
                (pool.defense_experience_offsets, snapshot.defense_experience_offsets),
            ):
                if (saved := values.get(league)) is not None:
                    width = target.shape[1]
                    target[slot, : len(saved)] = saved[:width]
        # The day's evidence is saved; how the prior moves a start is the configuration's.
        pool.prior_stats[:, 5:] = prior_kwargs["start_prior_stats"][:, 5:]
        return pool

    def _store_start_pool(
        self,
        state: ArrayPlayerRatingState,
        league_names: tuple[Any, ...],
        pool: StartPoolArrays,
    ) -> None:
        if pool.day[0] < 0:
            self._start_pool_snapshot = None
            return
        n_players = len(state.ids)
        slots = tuple(enumerate((None, *league_names)))
        self._start_pool_snapshot = StartPoolSnapshot(
            day=int(pool.day[0]),
            off_rating=pool.off_ratings[:n_players].copy(),
            def_rating=pool.def_ratings[:n_players].copy(),
            off_last_day=pool.off_last_day[:n_players].copy(),
            def_last_day=pool.def_last_day[:n_players].copy(),
            prior_stats={
                league: [float(v) for v in pool.prior_stats[slot]]
                for slot, league in slots
                if pool.prior_stats[slot][0] > 0
            },
            experience_offsets={
                league: [float(v) for v in pool.experience_offsets[slot]] for slot, league in slots
            },
            defense_experience_offsets={
                league: [float(v) for v in pool.defense_experience_offsets[slot]]
                for slot, league in slots
            },
            leagues=(
                [
                    league_names[int(idx)] if int(idx) >= 0 else None
                    for idx in pool.player_league_indices[:n_players]
                ]
                if self._current_league_start_population and pool.player_league_indices.size
                else None
            ),
        )

    def _rating_update_propagation_kwargs(self) -> dict[str, float | int]:
        return {
            "rating_update_propagation_strength": float(self.rating_update_propagation_strength),
            "rating_update_propagation_decay": float(self.rating_update_propagation_decay),
            "rating_update_propagation_iterations": int(self.rating_update_propagation_iterations),
            "rating_update_relation_update_rate": float(self.rating_update_relation_update_rate),
            "rating_update_relation_mode_id": int(
                _RATING_UPDATE_RELATION_MODE_IDS[self.rating_update_relation_mode]
            ),
            "rating_update_propagation_cross_weight_power": float(
                self.rating_update_propagation_cross_weight_power
            ),
            "rating_update_schedule_direct_weight": float(
                self.rating_update_schedule_direct_weight
            ),
            "rating_update_schedule_common_weight": float(
                self.rating_update_schedule_common_weight
            ),
            "rating_update_schedule_score_scale": float(self.rating_update_schedule_score_scale),
            "rating_update_relation_decay_days": float(self.rating_update_relation_decay_days),
        }

    @to_polars
    @nw.narwhalify
    def _prepare_prediction_sample_batch_input(
        self,
        df: IntoFrameT,
        column_names: ColumnNames | None = None,
    ) -> EncodedPredictionSampleInput:
        FeatureFutureExecution.require_historical()
        pl_df = self._as_polars(collect_lazy_input(df)[0])
        df = nw.from_native(pl_df)
        self.column_names = column_names if column_names else self.column_names
        self._require_calibration_state()
        pl_df = self._with_computed_feature_columns(pl_df)
        self.validate_projected_exposure(pl_df)
        self._validate_performance_features(pl_df)
        self._refresh_compiled_performance_predictor()
        pl_df = self._scale_participation_weight_columns(
            self._with_start_population(pl_df), realized=True
        )
        self._validate_compiled_historical_transform(pl_df)
        if self._array_player_state.ids:
            raise ValueError("Prediction batch preparation requires a fresh rating state")
        return self._build_encoded_prediction_sample_input(pl_df)

    def _collect_prediction_sample_batch_with_fixed_performance_predictor(
        self,
        prepared_input: EncodedPredictionSampleInput,
    ) -> PredictedPerformanceSampleBatch:
        if self._prediction_sample_target != "offense":
            raise ValueError("Only offense prediction sample collection is supported")
        kernel_result = self._run_prepared_historical_rating_kernel(prepared_input)
        feature_names = tuple(self._performance_predictor.coefficients)
        features, predictions, targets, weights = build_prediction_sample_arrays(
            compiled_predictor=self._compiled_performance_predictor,
            player_ratings=kernel_result.pre_off_ratings,
            team_ratings=kernel_result.team_ratings,
            opponent_ratings=self._league_centered(
                kernel_result.opponent_ratings, kernel_result.league_def_levels
            ),
            extra_values=prepared_input.extra_values,
            predictions=kernel_result.predicted_offense,
            targets=prepared_input.performance,
            target_valid=prepared_input.performance_valid,
            weights=self._league_weight_values(
                prepared_input.participation_weight, prepared_input.offense_update_only
            ),
        )
        self._prediction_sample_batch = PredictedPerformanceSampleBatch(
            feature_names=feature_names,
            features=features,
            predictions=predictions,
            targets=targets,
            weights=weights,
        )
        return self._prediction_sample_batch

    def _replayed_offense_samples_with_fixed_performance_predictor(
        self,
        prepared_input: EncodedPredictionSampleInput,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The predictions, targets and weights of a prediction sample batch's
        rows (in its order), without building its feature matrix."""
        if self._prediction_sample_target != "offense":
            raise ValueError("Only offense prediction sample collection is supported")
        kernel_result = self._run_prepared_historical_rating_kernel(prepared_input)
        weights = self._league_weight_values(
            prepared_input.participation_weight, prepared_input.offense_update_only
        )
        kept = prepared_input.performance_valid & np.isfinite(weights) & (weights > 0.0)
        return (
            kernel_result.predicted_offense[kept],
            prepared_input.performance[kept],
            weights[kept],
        )

    def _replayed_defense_term_values(
        self,
        prepared_input: EncodedPredictionSampleInput,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray] | None:
        """The predictor's feature values, targets and weights of the defense
        side's predictions on a replay with the current predictor, read in the
        kernel's defense slots; None for an unsplit rating (one side). Without
        a defense column the kernel derives each side's defense outcome from
        the opposing offense, so every weighted row is a defense row and the
        targets are None."""
        if not self.use_off_def_split:
            return None
        if self.defense_prediction_uses_observed_team_mixture:
            # The observed mixture's defense expectation is the offense
            # predictor on the attacking rows the defender faced, each read in
            # its offense slots (the defending rating in the opponent slot):
            # its terms are the offense rows' terms, centered at the offense
            # centers, so there is no separate defense population to center.
            return None
        if self.defense_context_side != "own" or self.defense_prediction_uses_team_mixture:
            raise ValueError("Per-side centering supports the own-context defense prediction only")
        kernel_result = self._run_prepared_historical_rating_kernel(prepared_input)
        sides = kernel_result.team_side_indices
        # A match's two sides are 2m and 2m + 1. Side s's offense slots are
        # team = off(s), opponent = def(other); its defense slots read
        # team = def(s) and opponent = off(other).
        side_off = np.full(int(sides.max()) + 2 if sides.size else 0, np.nan)
        side_opponent_def = side_off.copy()
        side_off[sides] = kernel_result.team_ratings
        side_opponent_def[sides] = kernel_result.opponent_ratings
        other = sides ^ 1
        team_def = side_opponent_def[other]
        opponent_off = side_off[other]
        own = team_def if self.shared_defense_credit else kernel_result.pre_def_ratings
        player_slot, team_slot, opponent_slot = (
            (
                opponent_off,
                opponent_off,
                self._league_centered(own, kernel_result.league_def_levels),
            )
            if self.defense_prediction_uses_opponent_role
            else (
                own,
                team_def,
                self._league_centered(opponent_off, kernel_result.league_off_levels),
            )
        )
        observed = bool(np.any(prepared_input.defense_performance_valid))
        features, _, targets, weights = build_prediction_sample_arrays(
            compiled_predictor=self._compiled_performance_predictor,
            player_ratings=player_slot,
            team_ratings=team_slot,
            opponent_ratings=opponent_slot,
            extra_values=prepared_input.extra_values,
            predictions=kernel_result.predicted_defense,
            targets=prepared_input.defense_performance,
            target_valid=(
                prepared_input.defense_performance_valid
                if observed
                else np.ones(sides.shape[0], dtype=np.bool_)
            ),
            weights=prepared_input.defense_weight,
        )
        return features, targets if observed else None, weights

    def _run_prepared_historical_rating_kernel(
        self,
        prepared_input: EncodedPredictionSampleInput,
    ) -> HistoricalRatingKernelResult:
        FeatureFutureExecution.require_historical()
        self._refresh_compiled_performance_predictor()
        self._ensure_compiled_performance_predictor()
        state = self._new_encoded_rating_state(prepared_input.n_players)
        reversion_state = self._new_period_reversion_state(prepared_input.n_players)
        kwargs = dict(
            compiled_predictor=self._compiled_performance_predictor,
            side_starts=prepared_input.spans.side_starts,
            side_lengths=prepared_input.spans.side_lengths,
            side_match_indices=prepared_input.spans.side_match_indices,
            match_day_numbers=prepared_input.spans.match_day_numbers,
            match_update_indices=prepared_input.spans.match_update_indices,
            player_indices=prepared_input.player_indices,
            player_league_indices=(
                np.full(prepared_input.n_players, -1, dtype=np.int64)
                if prepared_input.row_league_indices is not None
                else prepared_input.player_league_indices
            ),
            row_league_indices=prepared_input.row_league_indices,
            league_start_ratings=prepared_input.league_start_ratings,
            league_defense_start_ratings=prepared_input.league_defense_start_ratings,
            player_start_ratings=prepared_input.player_start_ratings,
            player_defense_start_ratings=prepared_input.player_defense_start_ratings,
            **self._start_prior_kwargs(
                prepared_input.player_start_priors,
                prepared_input.league_names,
                fresh=True,
            ),
            performance=prepared_input.performance,
            performance_valid=prepared_input.performance_valid,
            participation_weight=prepared_input.participation_weight,
            offense_update_prior_strength=prepared_input.offense_update_prior_strength,
            offense_update_prediction_exponent=prepared_input.offense_update_prediction_exponent,
            offense_update_only=prepared_input.offense_update_only,
            projected_participation_weight=prepared_input.projected_participation_weight,
            projected_defense_weight=prepared_input.projected_defense_weight,
            defense_weight=prepared_input.defense_weight,
            defense_performance=prepared_input.defense_performance,
            defense_performance_valid=prepared_input.defense_performance_valid,
            extra_values=prepared_input.extra_values,
            off_ratings=state.off_ratings,
            def_ratings=state.def_ratings,
            off_confidence=state.off_confidence,
            def_confidence=state.def_confidence,
            off_games=state.off_games,
            off_entry_weight=state.off_entry_weight,
            def_games=state.def_games,
            off_last_day=state.off_last_day,
            def_last_day=state.def_last_day,
            use_off_def_split=self.use_off_def_split,
            use_projected_participation_weight=bool(
                self.column_names.projected_participation_weight
            ),
            rating_change_multiplier_offense=self.rating_change_multiplier_offense,
            rating_change_multiplier_defense=self._defense_update_multiplier,
            min_rating_change_multiplier_ratio=self.min_rating_change_multiplier_ratio,
            arithmetic_log_step=self.arithmetic_log_step,
            start_newcomer_uncertainty=self.start_newcomer_uncertainty,
            confidence_value_denom=self.confidence_value_denom,
            confidence_weight=self.confidence_weight,
            confidence_max_days=float(self.confidence_max_days),
            confidence_days_ago_multiplier=float(self.confidence_days_ago_multiplier),
            confidence_max_sum=float(self.confidence_max_sum),
            **self._period_reversion_kernel_kwargs(
                reversion_state,
                prepared_input.rating_reversion_period,
                prepared_input.rating_reversion_count,
                prepared_input.rating_transition_code,
            ),
            **self._encoded_kernel_start_rating_kwargs(prepared_input.league_names, fresh=True),
            **self._rating_update_propagation_kwargs(),
            **self._league_propagation_inputs(
                prepared_input.side_leagues, (), state.off_ratings.shape[0]
            )[0],
            **self._defense_context_kernel_kwargs(prepared_input=prepared_input),
            team_entity=self._fresh_team_entity_arrays(prepared_input.spans.side_team_codes),
            defense_team_entity=self._fresh_team_entity_arrays(
                prepared_input.spans.side_team_codes, "defense"
            ),
            league_level=self._fresh_league_level_arrays(prepared_input.spans.side_team_codes),
        )
        return self._run_historical_rating_kernel(
            **kwargs,
            opponent_context_entity=self._scratch_opponent_context_entity(
                prepared_input.spans.side_team_codes
            )
            if self.opponent_context_entity
            else None,
            opponent_context_entity_2=self._scratch_opponent_context_entity_2(
                prepared_input.spans.side_team_codes
            )
            if self.opponent_context_entity_2
            else None,
        )

    def _unscaled_defense_context_weights(self, frame: pl.DataFrame) -> np.ndarray | None:
        if self.defense_context_side == "own":
            return None
        column = self.column_names.participation_weight
        if not column or column not in frame.columns:
            raise ValueError("Opponent context requires its declared observation exposure")
        values = frame[column].to_numpy().astype(np.float64, copy=False)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Opponent context exposure must be observed, finite and nonnegative")
        return values

    def _defense_context_kernel_kwargs(
        self,
        *,
        frame: pl.DataFrame | None = None,
        prepared_input: EncodedPredictionSampleInput | None = None,
    ) -> dict[str, Any]:
        if self.defense_context_side == "own":
            return {}
        if (frame is None) == (prepared_input is None):
            raise ValueError("Bind exactly one native defensive context source")
        values = (
            self._unscaled_defense_context_weights(frame)
            if frame is not None
            else prepared_input.defense_context_weight
        )
        result = {"defense_opponent_context": True, "defense_context_weight": values}
        if self.defense_prediction_uses_observed_team_mixture:
            result["defense_prediction_uses_observed_team_mixture"] = True
        return result

    def _projected_defense_weight_values(self, work_df: pl.DataFrame) -> np.ndarray | None:
        """The weights of a side's defense rating, or None when the offense
        projection weights both sides of it."""
        if not self.defense_weighted_team_rating:
            return None
        column = (
            _SCALED_PDPW
            if _SCALED_PDPW in work_df.columns
            else self.column_names.projected_defense_participation_weight
        )
        return work_df[column].to_numpy().astype(np.float64, copy=False)

    def _run_historical_rating_kernel(
        self,
        opponent_context_entity: tuple | None = None,
        opponent_context_entity_2: tuple | None = None,
        **kwargs: Any,
    ) -> HistoricalRatingKernelResult:
        owns_state = kwargs["off_ratings"] is self._array_player_state.off_rating
        off_start_values, def_start_values = self._kernel_start_values(
            kwargs["off_ratings"].shape[0], continuing=owns_state
        )
        self._resume_prior_label_sums(kwargs, continuing=owns_state)
        result = run_historical_rating_kernel(
            **kwargs,
            off_start_values=off_start_values,
            def_start_values=def_start_values,
            shared_defense_credit=self.shared_defense_credit,
            defense_prediction_uses_opponent_role=self.defense_prediction_uses_opponent_role,
            defense_prediction_uses_team_mixture=self.defense_prediction_uses_team_mixture,
            confidence_shock=self._confidence_shock(kwargs["extra_values"]),
            population_anchor=self._kernel_population_anchor(continuing=owns_state),
            teammate_feature_column=self._computed_feature_column(),
            teammate_population=self._kernel_teammate_population(continuing=owns_state),
            teammate_log=self._teammate_log_form(),
            teammate_rate=getattr(self, "teammate_rate", False),
            team_rate=getattr(self, "team_rate", False),
            team_budget_rate=getattr(self, "team_budget_rate", False),
            defense_team_entity_rating_scale=self.defense_team_entity_rating_scale,
            opponent_context_entity=opponent_context_entity,
            opponent_context_entity_2=opponent_context_entity_2,
            **self._opponent_context_secondary_kwargs(),
        )
        return result

    def _opponent_context_secondary_kwargs(self) -> dict:
        if self.opponent_context_entity_secondary_weight:
            return {
                "opponent_context_secondary_column": self._performance_features.index(
                    self.opponent_context_entity_secondary
                ),
                "opponent_context_secondary_weight": float(
                    self.opponent_context_entity_secondary_weight
                ),
            }
        return {}

    @property
    def _publishes_expected_performance(self) -> bool:
        requested = {
            *(self._features_out or []),
            *(self.non_predictor_features_out or []),
        }
        return self.PLAYER_EXPECTED_PERF_COL in requested

    def _kernel_population_anchor(self, *, continuing: bool) -> np.ndarray | None:
        """The anchor window the kernel mutates: the generator's own across fits, fresh for scratch states."""
        if not getattr(self, "_rating_mean_adjustment_enabled", False):
            return None
        if continuing:
            if getattr(self, "_population_anchor", None) is None:
                self._population_anchor = self._new_population_anchor()
            self._population_anchor = resumed_population_anchor(self._population_anchor)
            return self._population_anchor
        return self._new_population_anchor()

    def _new_population_anchor(self) -> np.ndarray:
        return new_population_anchor(
            self._rating_mean_adjustment_target,
            self._rating_mean_adjustment_check_frequency,
            self._rating_mean_adjustment_active_days,
            self.use_off_def_split,
        )

    def _computed_feature_column(self) -> int:
        """Where the kernels write the teammate term in the context values (-1: not used)."""
        features = self._performance_features
        computed = [f for f in features if f in COMPUTED_PERFORMANCE_FEATURES]
        if len(computed) > 1:
            raise ValueError(f"A rating reads one teammate term, not {computed}")
        return features.index(computed[0]) if computed else -1

    def _teammate_log_form(self) -> bool:
        """The teammate term is log_teammates_rating (log ratio), else teammates_rating (difference)."""
        return "log_teammates_rating" in self._performance_features

    def _with_computed_feature_columns(self, frame: pl.DataFrame) -> pl.DataFrame:
        """The context columns the kernels compute, as placeholders the kernel overwrites before reading."""
        if self.opponent_context_entity:
            frame = frame.with_columns(
                pl.lit(math.nan, dtype=pl.Float64).alias("opponent_context_state")
            )
        if self.opponent_context_entity_2:
            frame = frame.with_columns(
                pl.lit(math.nan, dtype=pl.Float64).alias("opponent_context_state_2")
            )
        computed = [f for f in self._performance_features if f in COMPUTED_PERFORMANCE_FEATURES]
        if not computed:
            return frame
        if not self.column_names.projected_participation_weight:
            raise ValueError(
                "A teammate term needs projected participation weights: realized playing time "
                "is not known before the match"
            )
        return frame.with_columns(pl.lit(math.nan, dtype=pl.Float64).alias(f) for f in computed)

    def _kernel_teammate_population(self, *, continuing: bool) -> np.ndarray | None:
        """The population level the kernel measures teammates against: the generator's own across fits, fresh otherwise."""
        if self._computed_feature_column() < 0:
            return None
        if continuing:
            if getattr(self, "_teammate_population", None) is None:
                self._teammate_population = new_teammate_population(
                    self._performance_predictor.reference_rating,
                    log_form=self._teammate_log_form(),
                )
            return self._teammate_population
        return new_teammate_population(
            self._performance_predictor.reference_rating,
            log_form=self._teammate_log_form(),
        )

    def _kernel_start_values(
        self, n_players: int, *, continuing: bool
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Each entity's own start on the coordinates whose start quantile is of
        earned ratings (None when off): the generator's own across fits, fresh
        for scratch states. Entities not yet started hold NaN."""
        enabled = (
            self.start_offense_earned_quantile,
            self.start_defense_earned_quantile,
        )
        if not any(enabled):
            return None, None
        saved = getattr(self, "_entity_start_values", None) if continuing else None
        arrays: list[np.ndarray | None] = []
        for side, on in enumerate(enabled):
            if not on:
                arrays.append(None)
                continue
            values = np.full(n_players, np.nan, dtype=np.float64)
            if saved is not None and saved[side] is not None:
                known = min(n_players, saved[side].shape[0])
                values[:known] = saved[side][:known]
            arrays.append(values)
        if continuing:
            self._entity_start_values = (arrays[0], arrays[1])
        return arrays[0], arrays[1]

    def _resume_prior_label_sums(self, kwargs: dict[str, Any], *, continuing: bool) -> None:
        """The implied-label sums the kernel adds to: the generator's own across
        fits, fresh for scratch states. An entity that started before its sums
        were kept holds NaN and never labels."""
        sums = kwargs.get("start_prior_label_sums")
        if sums is None or sums.shape[0] == 0:
            return
        if not continuing:
            return
        sums[:] = np.where(np.asarray(kwargs["off_last_day"]) < 0, 0.0, np.nan)[: sums.shape[0]]
        saved = getattr(self, "_prior_label_sums", None)
        if saved is not None:
            known = min(sums.shape[0], saved.shape[0])
            sums[:known] = saved[:known]
        self._prior_label_sums = sums[: len(self._array_player_state.ids)]

    def _reset_kernel_population_state(self) -> None:
        self._teammate_population = None
        self._population_anchor = None
        self._entity_start_values = None
        self._prior_label_sums = None

    def _confidence_shock(self, extra_values: np.ndarray) -> np.ndarray | None:
        """Per-row confidence reduction: each declared shock's size times its column."""
        shocks = self.confidence_shocks
        if not shocks:
            return None
        columns = [self._performance_features.index(column) for column in shocks]
        values = np.asarray(extra_values, dtype=np.float64)[:, columns]
        if not np.all(np.isfinite(values)) or np.any(values < 0.0):
            raise ValueError("Confidence shock columns must be finite and non-negative")
        sizes = np.asarray(list(shocks.values()), dtype=np.float64)
        if np.any(sizes < 0.0):
            raise ValueError("Confidence shock sizes must be non-negative")
        return values @ sizes

    def _predict_prepared_with_fixed_performance_predictor(
        self,
        prepared_input: EncodedPredictionSampleInput,
    ) -> dict[str, np.ndarray]:
        kernel_result = self._run_prepared_historical_rating_kernel(prepared_input)
        output_len = (
            int(np.max(prepared_input.row_indices)) + 1 if prepared_input.row_indices.size else 0
        )
        output_arrays = scatter_historical_outputs(
            row_indices=prepared_input.row_indices,
            side_team_codes=prepared_input.spans.side_team_codes,
            kernel_result=kernel_result,
            output_len=output_len,
            n_players=prepared_input.n_players,
        )
        return {
            self.PLAYER_PRED_PERF_COL: output_arrays.predicted_offense,
            self.PLAYER_PRED_DEF_PERF_COL: output_arrays.predicted_defense,
        }

    def _evaluate_weighted_mse_loss_with_fixed_performance_predictor(
        self,
        prepared_input: EncodedPredictionSampleInput,
        coefficient_values: np.ndarray,
        intercept: float,
    ) -> float:
        self._require_no_team_entity("the weighted MSE loss kernel")
        self._ensure_compiled_performance_predictor()
        state = self._new_encoded_rating_state(prepared_input.n_players)
        reversion_state = self._new_period_reversion_state(prepared_input.n_players)
        return run_weighted_mse_loss_kernel(
            shared_defense_credit=self.shared_defense_credit,
            defense_prediction_uses_opponent_role=self.defense_prediction_uses_opponent_role,
            defense_prediction_uses_team_mixture=self.defense_prediction_uses_team_mixture,
            compiled_predictor=self._compiled_performance_predictor,
            coefficient_values=coefficient_values,
            intercept=intercept,
            side_starts=prepared_input.spans.side_starts,
            side_lengths=prepared_input.spans.side_lengths,
            side_match_indices=prepared_input.spans.side_match_indices,
            match_day_numbers=prepared_input.spans.match_day_numbers,
            match_update_indices=prepared_input.spans.match_update_indices,
            player_indices=prepared_input.player_indices,
            player_league_indices=(
                np.full(prepared_input.n_players, -1, dtype=np.int64)
                if prepared_input.row_league_indices is not None
                else prepared_input.player_league_indices
            ),
            row_league_indices=prepared_input.row_league_indices,
            league_start_ratings=prepared_input.league_start_ratings,
            league_defense_start_ratings=prepared_input.league_defense_start_ratings,
            player_start_ratings=prepared_input.player_start_ratings,
            player_defense_start_ratings=prepared_input.player_defense_start_ratings,
            **self._start_prior_kwargs(
                prepared_input.player_start_priors,
                prepared_input.league_names,
                fresh=True,
            ),
            performance=prepared_input.performance,
            performance_valid=prepared_input.performance_valid,
            participation_weight=prepared_input.participation_weight,
            offense_update_prior_strength=prepared_input.offense_update_prior_strength,
            offense_update_prediction_exponent=prepared_input.offense_update_prediction_exponent,
            offense_update_only=prepared_input.offense_update_only,
            projected_participation_weight=prepared_input.projected_participation_weight,
            projected_defense_weight=prepared_input.projected_defense_weight,
            defense_weight=prepared_input.defense_weight,
            defense_performance=prepared_input.defense_performance,
            defense_performance_valid=prepared_input.defense_performance_valid,
            extra_values=prepared_input.extra_values,
            confidence_shock=self._confidence_shock(prepared_input.extra_values),
            off_ratings=state.off_ratings,
            def_ratings=state.def_ratings,
            off_confidence=state.off_confidence,
            def_confidence=state.def_confidence,
            off_games=state.off_games,
            off_entry_weight=state.off_entry_weight,
            def_games=state.def_games,
            off_last_day=state.off_last_day,
            def_last_day=state.def_last_day,
            use_off_def_split=self.use_off_def_split,
            use_projected_participation_weight=bool(
                self.column_names.projected_participation_weight
            ),
            rating_change_multiplier_offense=self.rating_change_multiplier_offense,
            rating_change_multiplier_defense=self._defense_update_multiplier,
            min_rating_change_multiplier_ratio=self.min_rating_change_multiplier_ratio,
            arithmetic_log_step=self.arithmetic_log_step,
            start_newcomer_uncertainty=self.start_newcomer_uncertainty,
            confidence_value_denom=self.confidence_value_denom,
            confidence_weight=self.confidence_weight,
            confidence_max_days=float(self.confidence_max_days),
            confidence_days_ago_multiplier=float(self.confidence_days_ago_multiplier),
            confidence_max_sum=float(self.confidence_max_sum),
            **self._period_reversion_kernel_kwargs(
                reversion_state,
                prepared_input.rating_reversion_period,
                prepared_input.rating_reversion_count,
                prepared_input.rating_transition_code,
            ),
            **self._encoded_kernel_start_rating_kwargs(prepared_input.league_names, fresh=True),
            **self._rating_update_propagation_kwargs(),
            **self._league_propagation_inputs(
                prepared_input.side_leagues, (), state.off_ratings.shape[0]
            )[0],
            population_anchor=self._kernel_population_anchor(continuing=False),
            teammate_feature_column=self._computed_feature_column(),
            teammate_population=self._kernel_teammate_population(continuing=False),
            teammate_log=self._teammate_log_form(),
            teammate_rate=getattr(self, "teammate_rate", False),
            team_rate=getattr(self, "team_rate", False),
            **dict(
                zip(
                    ("off_start_values", "def_start_values"),
                    self._kernel_start_values(state.off_ratings.shape[0], continuing=False),
                    strict=True,
                )
            ),
            **self._defense_context_kernel_kwargs(prepared_input=prepared_input),
        )

    def _build_replayed_loss_context(
        self,
        prepared_input: EncodedPredictionSampleInput,
        loss_name: str,
    ) -> ReplayedLossContext | None:
        """Build an immutable context for zero-allocation scalar-loss replays during optimization."""
        loss_ids = {
            "weighted_mse": LOSS_WEIGHTED_MSE,
            "binomial": LOSS_BINOMIAL,
            "poisson": LOSS_POISSON,
        }
        if loss_name not in loss_ids:
            return None
        FeatureFutureExecution.require_historical()
        self._refresh_compiled_performance_predictor()
        self._ensure_compiled_performance_predictor()
        compiled = self._compiled_performance_predictor
        predictor = self._performance_predictor

        weights = self._league_weight_values(
            prepared_input.participation_weight, prepared_input.offense_update_only
        )
        kept = prepared_input.performance_valid & np.isfinite(weights) & (weights > 0.0)
        if not bool(np.any(kept)):
            raise ValueError("No predicted performance samples were collected")
        kept_targets = prepared_input.performance[kept]
        if loss_name == "binomial" and bool(np.any((kept_targets < 0.0) | (kept_targets > 1.0))):
            raise ValueError("binomial loss requires target rates between 0 and 1")
        if loss_name == "poisson" and bool(np.any(kept_targets < 0.0)):
            raise ValueError("poisson loss requires non-negative targets")
        loss_weights = np.where(kept, weights, 0.0).astype(np.float64, copy=False)
        kept_weights = weights[kept]
        n_kept = int(kept_weights.shape[0])
        total_loss_weight = float(np.sum(kept_weights))

        state = self._new_encoded_rating_state(prepared_input.n_players)
        state_size = int(state.off_ratings.shape[0])
        reversion_state = self._new_period_reversion_state(prepared_input.n_players)
        reversion_kwargs = self._period_reversion_kernel_kwargs(
            reversion_state,
            prepared_input.rating_reversion_period,
            prepared_input.rating_reversion_count,
            prepared_input.rating_transition_code,
        )
        start_prior_kwargs = self._start_prior_kwargs(
            prepared_input.player_start_priors,
            prepared_input.league_names,
            fresh=True,
        )
        start_rating_kwargs = self._encoded_kernel_start_rating_kwargs(
            prepared_input.league_names, fresh=True
        )
        prop_kwargs = self._rating_update_propagation_kwargs()
        league_prop_kwargs = self._league_propagation_inputs(
            prepared_input.side_leagues, (), state_size
        )[0]
        side_leagues, init_current_leagues = _league_propagation_arrays(
            league_prop_kwargs.get("side_league_indices"),
            league_prop_kwargs.get("player_current_league"),
            state_size,
        )
        defense_ctx_kwargs = self._defense_context_kernel_kwargs(prepared_input=prepared_input)
        defense_opponent_context = bool(defense_ctx_kwargs.get("defense_opponent_context", False))
        defense_prediction_uses_observed_team_mixture = bool(
            defense_ctx_kwargs.get("defense_prediction_uses_observed_team_mixture", False)
        )
        if defense_prediction_uses_observed_team_mixture and (
            not defense_opponent_context
            or not self.use_off_def_split
            or self.defense_prediction_uses_opponent_role
            or self.defense_prediction_uses_team_mixture
        ):
            raise ValueError(
                "Observed team mixture requires split opponent observation context "
                "and is distinct from legacy role and projected mixture modes"
            )
        if defense_opponent_context and self.defense_prediction_uses_team_mixture:
            raise ValueError("Raw observed context and projected team mixture are distinct modes")
        if self.defense_prediction_uses_team_mixture and not (
            self.use_off_def_split
            and self.shared_defense_credit
            and self.defense_prediction_uses_opponent_role
        ):
            raise ValueError("Team-mixture prediction requires shared opponent-role defense")

        defense_context_weight = _defense_context_weight_array(
            defense_ctx_kwargs.get("defense_context_weight"),
            defense_opponent_context,
            prepared_input.extra_values.shape[0],
        )

        off_start_values, def_start_values = self._kernel_start_values(state_size, continuing=False)
        off_start_arr, def_start_arr = _start_value_arrays(off_start_values, def_start_values)

        teammate_col = int(self._computed_feature_column())
        init_teammate_pop = _teammate_population_array(
            self._kernel_teammate_population(continuing=False), teammate_col
        )
        init_pop_anchor = _population_anchor_array(self._kernel_population_anchor(continuing=False))

        team_entity = self._fresh_team_entity_arrays(prepared_input.spans.side_team_codes)
        (
            side_team_entity,
            team_entity_values,
            _,
            _,
            team_entity_prior_strength,
            team_entity_max_weight,
            team_entity_retention,
        ) = _team_entity_kernel_args(team_entity)

        def_team_entity = self._fresh_team_entity_arrays(
            prepared_input.spans.side_team_codes, "defense"
        )
        (
            defense_side_team_entity,
            defense_team_entity_values,
            _,
            _,
            defense_team_entity_prior_strength,
            defense_team_entity_max_weight,
            defense_team_entity_retention,
        ) = _team_entity_kernel_args(def_team_entity)

        league_level = self._fresh_league_level_arrays(prepared_input.spans.side_team_codes)
        league_side_team, league_off_values, _ = _league_level_kernel_args(league_level)

        opp_ctx_state_col = opp_ctx_col = -1
        opp_ctx_entity = (
            self._scratch_opponent_context_entity(prepared_input.spans.side_team_codes)
            if self.opponent_context_entity
            else None
        )
        opp_ctx_team_entity = None
        if opp_ctx_entity:
            opp_ctx_team_entity, opp_ctx_state_col, opp_ctx_col = opp_ctx_entity
        (
            opp_ctx_side_team,
            opp_ctx_values,
            _,
            _,
            opp_ctx_prior_strength,
            opp_ctx_max_weight,
            opp_ctx_retention,
        ) = _team_entity_kernel_args(opp_ctx_team_entity)

        sec_kwargs = self._opponent_context_secondary_kwargs()
        opp_ctx_sec_col = int(sec_kwargs.get("opponent_context_secondary_column", 0))
        opp_ctx_sec_weight = float(sec_kwargs.get("opponent_context_secondary_weight", 0.0))

        opp_ctx2 = (
            self._scratch_opponent_context_entity_2(prepared_input.spans.side_team_codes)
            if self.opponent_context_entity_2
            else None
        )
        if opp_ctx2 is not None:
            (
                opp_ctx2_side_team,
                opp_ctx2_values,
                _,
                _,
                opp_ctx2_prior_strength,
                opp_ctx2_max_weight,
                opp_ctx2_retention,
                opp_ctx2_state_col,
                opp_ctx2_col,
            ) = opp_ctx2
        else:
            opp_ctx2_side_team = np.empty(0, dtype=np.int64)
            opp_ctx2_values = np.empty(0, dtype=np.float64)
            opp_ctx2_prior_strength = math.nan
            opp_ctx2_max_weight = math.inf
            opp_ctx2_retention = 1.0
            opp_ctx2_state_col = -1
            opp_ctx2_col = -1

        centers = np.asarray(
            [predictor.feature_centers.get(feature, 0.0) for feature in predictor.coefficients],
            dtype=np.float64,
        )
        start_prior_label_sums = start_prior_kwargs["start_prior_label_sums"]
        entry_uncertainty = _entry_uncertainty(
            self.start_newcomer_uncertainty,
            float(start_prior_kwargs.get("start_prior_uncertainty", math.nan)),
            prepared_input.player_start_priors,
            state.off_entry_weight,
        )
        return ReplayedLossContext(
            feature_ids=compiled.feature_ids,
            feature_centers=centers,
            defense_center_gaps=compiled.defense_center_gaps,
            reference_rating=compiled.reference_rating,
            target_model_id=compiled.target_model_id,
            min_prediction=compiled.min_prediction,
            max_prediction=compiled.max_prediction,
            zero_inflated_probability=compiled.zero_inflated_probability,
            loss_id=loss_ids[loss_name],
            loss_weights=_read_only(loss_weights),
            total_loss_weight=total_loss_weight,
            n_kept=n_kept,
            n_players=prepared_input.n_players,
            state_size=state_size,
            reversion_lookback=self.rating_reversion_lookback_periods,
            offense_start_rating=float(self.start_rating_generator.default_start_rating),
            defense_start_rating=float(self.defense_start_rating_generator.default_start_rating),
            side_starts=prepared_input.spans.side_starts,
            side_lengths=prepared_input.spans.side_lengths,
            match_day_numbers=prepared_input.spans.match_day_numbers,
            match_update_indices=prepared_input.spans.match_update_indices,
            player_indices=prepared_input.player_indices,
            player_league_indices=prepared_input.player_league_indices,
            player_start_ratings=prepared_input.player_start_ratings,
            player_defense_start_ratings=prepared_input.player_defense_start_ratings,
            player_start_priors=prepared_input.player_start_priors,
            start_prior_gain_ratios=start_prior_kwargs["start_prior_gain_ratios"],
            init_start_prior_stats=np.asarray(
                start_prior_kwargs["start_prior_stats"], dtype=np.float64
            ).copy(),
            start_prior_label_games=int(start_prior_kwargs["start_prior_label_games"]),
            start_prior_label_sums_shape=tuple(start_prior_label_sums.shape),
            performance=_read_only(prepared_input.performance),
            performance_valid=_read_only(prepared_input.performance_valid),
            participation_weight=_read_only(prepared_input.participation_weight),
            offense_update_prior_strength=_read_only(prepared_input.offense_update_prior_strength),
            offense_update_prediction_exponent=_read_only(
                _prediction_exponents(
                    prepared_input.offense_update_prediction_exponent,
                    prepared_input.participation_weight,
                )
            ),
            projected_participation_weight=_read_only(
                prepared_input.projected_participation_weight
            ),
            projected_defense_weight=_read_only(
                prepared_input.projected_participation_weight
                if prepared_input.projected_defense_weight is None
                else prepared_input.projected_defense_weight
            ),
            defense_weight=_read_only(prepared_input.defense_weight),
            defense_performance=_read_only(prepared_input.defense_performance),
            defense_performance_valid=_read_only(prepared_input.defense_performance_valid),
            extra_values=_read_only(prepared_input.extra_values),
            confidence_shock=_confidence_shock_array(
                self._confidence_shock(prepared_input.extra_values),
                prepared_input.extra_values,
            ),
            rating_reversion_period=reversion_kwargs["rating_reversion_period"],
            rating_reversion_count=reversion_kwargs["rating_reversion_count"],
            rating_transition_code=reversion_kwargs["rating_transition_code"],
            rating_transition_off_shifts=reversion_kwargs["rating_transition_off_shifts"],
            rating_transition_def_shifts=reversion_kwargs["rating_transition_def_shifts"],
            rating_reversion_retention=float(reversion_kwargs["rating_reversion_retention"]),
            rating_reversion_defense_retention=float(
                reversion_kwargs["rating_reversion_defense_retention"]
            ),
            offense_game_retention=float(reversion_kwargs["offense_game_retention"]),
            offense_population_game_retention=float(
                reversion_kwargs["offense_population_game_retention"]
            ),
            offense_anchor_game_retention=float(reversion_kwargs["offense_anchor_game_retention"]),
            rating_reversion_min_periods=int(reversion_kwargs["rating_reversion_min_periods"]),
            rating_reversion_min_count=float(reversion_kwargs["rating_reversion_min_count"]),
            rating_reversion_population_anchor=int(
                reversion_kwargs["rating_reversion_population_anchor"]
            ),
            use_off_def_split=bool(self.use_off_def_split),
            shared_defense_credit=bool(self.shared_defense_credit),
            defense_prediction_uses_opponent_role=bool(self.defense_prediction_uses_opponent_role),
            defense_prediction_uses_team_mixture=bool(self.defense_prediction_uses_team_mixture),
            use_projected_participation_weight=bool(
                self.column_names.projected_participation_weight
            ),
            rating_change_multiplier_offense=float(self.rating_change_multiplier_offense),
            rating_change_multiplier_defense=float(self._defense_update_multiplier),
            min_rating_change_multiplier_ratio=float(self.min_rating_change_multiplier_ratio),
            arithmetic_log_step=_arithmetic_log_step(self.arithmetic_log_step, compiled),
            entry_uncertainty=entry_uncertainty,
            confidence_value_denom=float(self.confidence_value_denom),
            confidence_weight=float(self.confidence_weight),
            confidence_max_days=float(self.confidence_max_days),
            confidence_days_ago_multiplier=float(self.confidence_days_ago_multiplier),
            confidence_max_sum=float(self.confidence_max_sum),
            default_start_rating=float(start_rating_kwargs["default_start_rating"]),
            start_use_league_quantile=bool(start_rating_kwargs["start_use_league_quantile"]),
            start_league_quantile=float(start_rating_kwargs["start_league_quantile"]),
            start_mean_scale=float(start_rating_kwargs["start_mean_scale"]),
            init_start_population_first_days=np.asarray(
                start_rating_kwargs["start_population_first_days"], dtype=np.int64
            ).copy(),
            init_start_experience_offsets=np.asarray(
                start_rating_kwargs["start_experience_offsets"], dtype=np.float64
            ).copy(),
            start_max_days_ago_league_entities=int(
                start_rating_kwargs["start_max_days_ago_league_entities"]
            ),
            default_defense_start_rating=float(start_rating_kwargs["default_defense_start_rating"]),
            start_defense_use_league_quantile=bool(
                start_rating_kwargs["start_defense_use_league_quantile"]
            ),
            start_defense_league_quantile=float(
                start_rating_kwargs["start_defense_league_quantile"]
            ),
            start_defense_mean_scale=float(start_rating_kwargs["start_defense_mean_scale"]),
            init_start_defense_population_first_days=np.asarray(
                start_rating_kwargs["start_defense_population_first_days"], dtype=np.int64
            ).copy(),
            init_start_defense_experience_offsets=np.asarray(
                start_rating_kwargs["start_defense_experience_offsets"], dtype=np.float64
            ).copy(),
            start_defense_max_days_ago_league_entities=int(
                start_rating_kwargs["start_defense_max_days_ago_league_entities"]
            ),
            rating_update_propagation_strength=float(
                prop_kwargs["rating_update_propagation_strength"]
            ),
            rating_update_propagation_decay=float(prop_kwargs["rating_update_propagation_decay"]),
            rating_update_propagation_iterations=int(
                prop_kwargs["rating_update_propagation_iterations"]
            ),
            rating_update_relation_update_rate=float(
                prop_kwargs["rating_update_relation_update_rate"]
            ),
            rating_update_relation_mode_id=int(prop_kwargs["rating_update_relation_mode_id"]),
            rating_update_propagation_cross_weight_power=float(
                prop_kwargs["rating_update_propagation_cross_weight_power"]
            ),
            rating_update_schedule_direct_weight=float(
                prop_kwargs["rating_update_schedule_direct_weight"]
            ),
            rating_update_schedule_common_weight=float(
                prop_kwargs["rating_update_schedule_common_weight"]
            ),
            rating_update_schedule_score_scale=float(
                prop_kwargs["rating_update_schedule_score_scale"]
            ),
            rating_update_relation_decay_days=float(
                prop_kwargs["rating_update_relation_decay_days"]
            ),
            side_league_indices=side_leagues,
            init_player_current_league=init_current_leagues.copy(),
            init_population_anchor=init_pop_anchor.copy(),
            teammate_feature_column=teammate_col,
            init_teammate_population=init_teammate_pop.copy(),
            teammate_log=bool(self._teammate_log_form()),
            league_weight=_read_only(
                _league_weights(
                    prepared_input.offense_update_only, prepared_input.participation_weight
                )
            ),
            off_start_values_len=int(off_start_arr.shape[0]),
            def_start_values_len=int(def_start_arr.shape[0]),
            side_team_entity=side_team_entity,
            team_entity_len=int(team_entity_values.shape[0]),
            team_entity_prior_strength=float(team_entity_prior_strength),
            team_entity_max_weight=float(team_entity_max_weight),
            team_entity_retention=float(team_entity_retention),
            defense_side_team_entity=defense_side_team_entity,
            defense_team_entity_len=int(defense_team_entity_values.shape[0]),
            defense_team_entity_prior_strength=float(defense_team_entity_prior_strength),
            defense_team_entity_max_weight=float(defense_team_entity_max_weight),
            defense_team_entity_retention=float(defense_team_entity_retention),
            defense_opponent_context=defense_opponent_context,
            defense_context_weight=_read_only(defense_context_weight),
            defense_prediction_uses_observed_team_mixture=defense_prediction_uses_observed_team_mixture,
            league_side_team=league_side_team,
            league_values_len=int(league_off_values.shape[0]),
            teammate_rate=bool(getattr(self, "teammate_rate", False)),
            team_rate=bool(getattr(self, "team_rate", False)),
            team_budget_rate=bool(getattr(self, "team_budget_rate", False)),
            defense_team_entity_rating_scale_enabled=bool(self.defense_team_entity_rating_scale),
            opponent_context_side_team=opp_ctx_side_team,
            opponent_context_len=int(opp_ctx_values.shape[0]),
            opponent_context_prior_strength=float(opp_ctx_prior_strength),
            opponent_context_max_weight=float(opp_ctx_max_weight),
            opponent_context_retention=float(opp_ctx_retention),
            opponent_context_state_column=int(opp_ctx_state_col),
            opponent_context_column=int(opp_ctx_col),
            opponent_context_secondary_column=opp_ctx_sec_col,
            opponent_context_secondary_weight=opp_ctx_sec_weight,
            opponent_context2_side_team=opp_ctx2_side_team,
            opponent_context2_len=int(opp_ctx2_values.shape[0]),
            opponent_context2_prior_strength=float(opp_ctx2_prior_strength),
            opponent_context2_max_weight=float(opp_ctx2_max_weight),
            opponent_context2_retention=float(opp_ctx2_retention),
            opponent_context2_state_column=int(opp_ctx2_state_col),
            opponent_context2_column=int(opp_ctx2_col),
            rating_reversion_team_shrink=float(
                reversion_kwargs.get("rating_reversion_team_shrink", 0.0)
            ),
            start_experience_split=bool(start_rating_kwargs.get("start_experience_split", False)),
            row_league_indices=prepared_input.row_league_indices,
            league_start_ratings=prepared_input.league_start_ratings,
            league_defense_start_ratings=prepared_input.league_defense_start_ratings,
        )

    def _reset_rating_state(self) -> None:
        super()._reset_rating_state()
        self._array_player_state.reset(defense_state=self.use_off_def_split)
        self._array_period_reversion_state = None
        self._rating_reversion_period_codes = {}
        self._player_current_leagues = {}
        self._team_entity_index = {}
        self._team_entity_state = TeamEntityArrays.new_state(0)
        self._defense_team_entity_index = {}
        self._defense_team_entity_state = TeamEntityArrays.new_state(0)
        self._league_level_index = {}
        self._league_level_state = LeagueLevelArrays.new_state(0)

    @property
    def team_entity_enabled(self) -> bool:
        return getattr(self, "team_entity_prior_strength", None) is not None

    @property
    def defense_team_entity_enabled(self) -> bool:
        return getattr(self, "defense_team_entity_prior_strength", None) is not None

    def _team_entity_kind_enabled(self, kind: str) -> bool:
        return self.team_entity_enabled if kind == "offense" else self.defense_team_entity_enabled

    def _team_entity_prefix(self, kind: str) -> str:
        return "team_entity" if kind == "offense" else "defense_team_entity"

    def _validate_team_entity_config(self) -> None:
        for kind in ("offense", "defense"):
            prefix = self._team_entity_prefix(kind)
            prior_strength = getattr(self, f"{prefix}_prior_strength")
            max_weight = getattr(self, f"{prefix}_max_weight")
            retention = getattr(self, f"{prefix}_reversion_retention")
            if prior_strength is None:
                if max_weight is not None or retention != 1.0:
                    raise ValueError(
                        f"{prefix}_max_weight and {prefix}_reversion_retention need a team entity "
                        f"({prefix}_prior_strength)"
                    )
                continue
            if not (math.isfinite(prior_strength) and prior_strength > 0.0):
                raise ValueError(f"{prefix}_prior_strength must be finite and positive")
            if max_weight is not None and not max_weight > 0.0:
                raise ValueError(f"{prefix}_max_weight must be positive")
            if not 0.0 < retention <= 1.0:
                raise ValueError(f"{prefix}_reversion_retention must be in (0, 1]")
            if retention < 1.0 and not self.rating_reversion_configured:
                raise ValueError(
                    f"{prefix}_reversion_retention below 1 needs reversion periods "
                    "(rating_reversion_period_column or rating_reversion_period_start_month)"
                )
        if self.defense_team_entity_prior_strength is not None and not (
            self.use_off_def_split and self.shared_defense_credit
        ):
            raise ValueError(
                "The defense team entity is part of the side's shared defense rating: it needs "
                "use_off_def_split and shared_defense_credit"
            )

    def _team_entity_arrays(
        self, side_team_ids: Sequence[Any], kind: str = "offense"
    ) -> TeamEntityArrays | None:
        """The persistent team entity state, grown for new teams, with each side's index."""
        if not self._team_entity_kind_enabled(kind):
            return None
        prefix = "_" + self._team_entity_prefix(kind)
        index = getattr(self, f"{prefix}_index")
        side_team_entity = np.empty(len(side_team_ids), dtype=np.int64)
        for side, team_id in enumerate(side_team_ids):
            if team_id is None:
                side_team_entity[side] = -1
                continue
            key = str(team_id)
            if key not in index:
                index[key] = len(index)
            side_team_entity[side] = index[key]
        values, weights, periods = getattr(self, f"{prefix}_state")
        if values.shape[0] < len(index):
            new_values, new_weights, new_periods = TeamEntityArrays.new_state(len(index))
            new_values[: values.shape[0]] = values
            new_weights[: weights.shape[0]] = weights
            new_periods[: periods.shape[0]] = periods
            setattr(self, f"{prefix}_state", (new_values, new_weights, new_periods))
            values, weights, periods = getattr(self, f"{prefix}_state")
        return self._team_entity_kernel_input(side_team_entity, values, weights, periods, kind)

    def _fresh_path_team_entity_arrays(
        self, team_id_by_code: Sequence[str], side_team_codes: np.ndarray, kind: str = "offense"
    ) -> TeamEntityArrays | None:
        """A fresh historical pass: the team entity starts empty and is kept for what follows."""
        if not self._team_entity_kind_enabled(kind):
            return None
        prefix = "_" + self._team_entity_prefix(kind)
        setattr(self, f"{prefix}_index", {})
        setattr(self, f"{prefix}_state", TeamEntityArrays.new_state(0))
        return self._team_entity_arrays(
            [team_id_by_code[int(code)] for code in side_team_codes], kind
        )

    def _fresh_team_entity_arrays(
        self, side_team_codes: np.ndarray, kind: str = "offense"
    ) -> TeamEntityArrays | None:
        """A scratch team entity state for a replay that keeps no state (tuning, calibration)."""
        if not self._team_entity_kind_enabled(kind):
            return None
        codes = np.asarray(side_team_codes, dtype=np.int64)
        n_teams = int(codes.max()) + 1 if codes.size else 0
        return self._team_entity_kernel_input(codes, *TeamEntityArrays.new_state(n_teams), kind)

    def _team_entity_kernel_input(
        self,
        side_team_entity: np.ndarray,
        values: np.ndarray,
        weights: np.ndarray,
        periods: np.ndarray,
        kind: str = "offense",
    ) -> TeamEntityArrays:
        prefix = self._team_entity_prefix(kind)
        max_weight = getattr(self, f"{prefix}_max_weight")
        return TeamEntityArrays(
            side_team_entity=side_team_entity,
            values=values,
            weights=weights,
            periods=periods,
            prior_strength=float(getattr(self, f"{prefix}_prior_strength")),
            max_weight=math.inf if max_weight is None else float(max_weight),
            retention=float(getattr(self, f"{prefix}_reversion_retention")),
        )

    def _validate_opponent_context_entity(self) -> None:
        features = self._performance_features
        if "opponent_context_state" not in features:
            raise ValueError(
                "The opponent context entity needs its opponent_context_state predictor term"
            )
        if self.opponent_context_entity not in features:
            raise ValueError(
                f"opponent_context_entity {self.opponent_context_entity!r} must be declared as a predictor term"
            )
        if (
            self.opponent_context_entity_secondary
            and self.opponent_context_entity_secondary not in features
        ):
            raise ValueError(
                f"opponent_context_entity_secondary {self.opponent_context_entity_secondary!r} must be declared "
                "as a predictor term"
            )
        if self.opponent_context_entity_secondary_weight and not (
            self.opponent_context_entity_secondary
            and math.isfinite(self.opponent_context_entity_secondary_weight)
        ):
            raise ValueError(
                "opponent_context_entity_secondary_weight needs opponent_context_entity_secondary and must be finite"
            )
        if not self.column_names or not self.column_names.projected_participation_weight:
            raise ValueError(
                "The opponent context term needs projected participation weights: realized playing time "
                "is not known before the match"
            )
        prior_strength = self.opponent_context_entity_prior_strength
        if prior_strength is not None and not (
            math.isfinite(prior_strength) and prior_strength > 0.0
        ):
            raise ValueError("opponent_context_entity_prior_strength must be finite and positive")
        max_weight = self.opponent_context_entity_max_weight
        if max_weight is not None and not max_weight > 0.0:
            raise ValueError("opponent_context_entity_max_weight must be positive")
        retention = self.opponent_context_entity_reversion_retention
        if retention is not None:
            if not 0.0 < retention <= 1.0:
                raise ValueError("opponent_context_entity_reversion_retention must be in (0, 1]")
            if retention < 1.0 and not self.rating_reversion_configured:
                raise ValueError(
                    "opponent_context_entity_reversion_retention below 1 needs reversion periods "
                    "(rating_reversion_period_column or rating_reversion_period_start_month)"
                )

    def _opponent_context_kernel_input(
        self,
        side_team_entity: np.ndarray,
        values: np.ndarray,
        weights: np.ndarray,
        periods: np.ndarray,
    ) -> tuple:
        """What the kernel reads for the opponent context term: (the team state or None, where it writes the term
        in the context values, where it reads the context column). Without a prior strength nothing is learned
        and the term reads 0."""
        features = self._performance_features
        columns = (
            features.index("opponent_context_state"),
            features.index(self.opponent_context_entity),
        )
        prior_strength = self.opponent_context_entity_prior_strength
        if prior_strength is None:
            return None, *columns
        max_weight = self.opponent_context_entity_max_weight
        retention = self.opponent_context_entity_reversion_retention
        entity = TeamEntityArrays(
            side_team_entity=side_team_entity,
            values=values,
            weights=weights,
            periods=periods,
            prior_strength=float(prior_strength),
            max_weight=math.inf if max_weight is None else float(max_weight),
            retention=1.0 if retention is None else float(retention),
        )
        return entity, *columns

    def _opponent_context_entity_arrays(self, side_team_ids: Sequence[Any], fresh: bool) -> tuple:
        """The persistent opponent context state, grown for new teams, with each side's index (``fresh``: it starts
        empty and is kept for what follows)."""
        if fresh or self._opponent_context_entity_state is None:
            self._opponent_context_entity_state = ({}, *TeamEntityArrays.new_state(0))
        index, values, weights, periods = self._opponent_context_entity_state
        side_team_entity = np.empty(len(side_team_ids), dtype=np.int64)
        for side, team_id in enumerate(side_team_ids):
            if team_id is None:
                side_team_entity[side] = -1
                continue
            key = str(team_id)
            if key not in index:
                index[key] = len(index)
            side_team_entity[side] = index[key]
        if values.shape[0] < len(index):
            new_values, new_weights, new_periods = TeamEntityArrays.new_state(len(index))
            new_values[: values.shape[0]] = values
            new_weights[: weights.shape[0]] = weights
            new_periods[: periods.shape[0]] = periods
            values, weights, periods = new_values, new_weights, new_periods
            self._opponent_context_entity_state = (index, values, weights, periods)
        return self._opponent_context_kernel_input(side_team_entity, values, weights, periods)

    def _scratch_opponent_context_entity(self, side_team_codes: np.ndarray) -> tuple:
        """A scratch opponent context state for a replay that keeps no state (tuning, calibration)."""
        codes = np.asarray(side_team_codes, dtype=np.int64)
        n_teams = int(codes.max()) + 1 if codes.size else 0
        return self._opponent_context_kernel_input(codes, *TeamEntityArrays.new_state(n_teams))

    def _validate_opponent_context_entity_2(self) -> None:
        features = self._performance_features
        if "opponent_context_state_2" not in features:
            raise ValueError(
                "The second opponent context entity needs its opponent_context_state_2 predictor term"
            )
        if self.opponent_context_entity_2 not in features:
            raise ValueError(
                f"opponent_context_entity_2 {self.opponent_context_entity_2!r} must be declared as a predictor term"
            )
        if not self.column_names or not self.column_names.projected_participation_weight:
            raise ValueError(
                "The opponent context term needs projected participation weights: realized playing time "
                "is not known before the match"
            )
        prior_strength = self.opponent_context_entity_2_prior_strength
        if prior_strength is not None and not (
            math.isfinite(prior_strength) and prior_strength > 0.0
        ):
            raise ValueError("opponent_context_entity_2_prior_strength must be finite and positive")
        max_weight = self.opponent_context_entity_2_max_weight
        if max_weight is not None and not max_weight > 0.0:
            raise ValueError("opponent_context_entity_2_max_weight must be positive")
        retention = self.opponent_context_entity_2_reversion_retention
        if retention is not None:
            if not 0.0 < retention <= 1.0:
                raise ValueError("opponent_context_entity_2_reversion_retention must be in (0, 1]")
            if retention < 1.0 and not self.rating_reversion_configured:
                raise ValueError(
                    "opponent_context_entity_2_reversion_retention below 1 needs reversion periods "
                    "(rating_reversion_period_column or rating_reversion_period_start_month)"
                )

    def _opponent_context_entity_2_kernel_input(
        self,
        side_team_entity: np.ndarray,
        values: np.ndarray,
        weights: np.ndarray,
        periods: np.ndarray,
    ) -> tuple:
        """What the kernel reads for the second opponent context term: (side team, values, weights, periods, prior
        strength, max weight, retention, the term's column, the context column). Without a prior strength nothing
        is learned and the term reads 0 (no side has a team)."""
        features = self._performance_features
        prior_strength = self.opponent_context_entity_2_prior_strength
        max_weight = self.opponent_context_entity_2_max_weight
        retention = self.opponent_context_entity_2_reversion_retention
        if prior_strength is None:
            side_team_entity = np.empty(0, dtype=np.int64)
        return (
            np.asarray(side_team_entity, dtype=np.int64),
            values,
            weights,
            periods,
            math.nan if prior_strength is None else float(prior_strength),
            math.inf if max_weight is None else float(max_weight),
            1.0 if retention is None else float(retention),
            features.index("opponent_context_state_2"),
            features.index(self.opponent_context_entity_2),
        )

    def _opponent_context_entity_2_arrays(self, side_team_ids: Sequence[Any], fresh: bool) -> tuple:
        """The persistent second opponent context state, grown for new teams, with each side's index (``fresh``: it
        starts empty and is kept for what follows)."""
        if fresh or self._opponent_context_entity_2_state is None:
            self._opponent_context_entity_2_state = ({}, *TeamEntityArrays.new_state(0))
        index, values, weights, periods = self._opponent_context_entity_2_state
        side_team_entity = np.empty(len(side_team_ids), dtype=np.int64)
        for side, team_id in enumerate(side_team_ids):
            if team_id is None:
                side_team_entity[side] = -1
                continue
            key = str(team_id)
            if key not in index:
                index[key] = len(index)
            side_team_entity[side] = index[key]
        if values.shape[0] < len(index):
            new_values, new_weights, new_periods = TeamEntityArrays.new_state(len(index))
            new_values[: values.shape[0]] = values
            new_weights[: weights.shape[0]] = weights
            new_periods[: periods.shape[0]] = periods
            values, weights, periods = new_values, new_weights, new_periods
            self._opponent_context_entity_2_state = (index, values, weights, periods)
        return self._opponent_context_entity_2_kernel_input(
            side_team_entity, values, weights, periods
        )

    def _scratch_opponent_context_entity_2(self, side_team_codes: np.ndarray) -> tuple:
        """A scratch second opponent context state for a replay that keeps no state (tuning, calibration)."""
        codes = np.asarray(side_team_codes, dtype=np.int64)
        n_teams = int(codes.max()) + 1 if codes.size else 0
        return self._opponent_context_entity_2_kernel_input(
            codes, *TeamEntityArrays.new_state(n_teams)
        )

    def _require_no_team_entity(self, path: str) -> None:
        if self.opponent_context_entity_2:
            raise ValueError(f"The second opponent context entity is not supported by {path}")
        if self.opponent_context_entity:
            raise ValueError(f"The opponent context entity is not supported by {path}")
        if self.team_entity_enabled or self.defense_team_entity_enabled:
            raise ValueError(f"The team entity is not supported by {path}")
        self._require_no_league_centering(path)

    @property
    def league_centering_enabled(self) -> bool:
        return bool(getattr(self, "center_opponent_on_league", False))

    def _require_no_league_centering(self, path: str) -> None:
        if self.league_centering_enabled:
            raise ValueError(f"center_opponent_on_league is not supported by {path}")

    def _require_league_centering_mode(self) -> None:
        if (
            self.defense_prediction_uses_team_mixture
            or self.defense_prediction_uses_observed_team_mixture
            or self.defense_context_side != "own"
        ):
            raise ValueError(
                "center_opponent_on_league supports the own-context defense prediction only "
                "(no team-mixture or opponent-context defense)"
            )

    def _league_level_arrays(self, side_team_ids: Sequence[Any]) -> LeagueLevelArrays | None:
        """The persistent league level state, grown for new teams, with each side's index."""
        if not self.league_centering_enabled:
            return None
        self._require_league_centering_mode()
        index = self._league_level_index
        side_team = np.empty(len(side_team_ids), dtype=np.int64)
        for side, team_id in enumerate(side_team_ids):
            if team_id is None:
                side_team[side] = -1
                continue
            key = str(team_id)
            if key not in index:
                index[key] = len(index)
            side_team[side] = index[key]
        off_values, def_values = self._league_level_state
        if off_values.shape[0] < len(index):
            new_off, new_def = LeagueLevelArrays.new_state(len(index))
            new_off[: off_values.shape[0]] = off_values
            new_def[: def_values.shape[0]] = def_values
            self._league_level_state = (new_off, new_def)
            off_values, def_values = self._league_level_state
        return LeagueLevelArrays(side_team=side_team, off_values=off_values, def_values=def_values)

    def _fresh_path_league_level_arrays(
        self, team_id_by_code: Sequence[str], side_team_codes: np.ndarray
    ) -> LeagueLevelArrays | None:
        """A fresh historical pass: the league level starts empty and is kept for what follows."""
        if not self.league_centering_enabled:
            return None
        self._league_level_index = {}
        self._league_level_state = LeagueLevelArrays.new_state(0)
        return self._league_level_arrays([team_id_by_code[int(code)] for code in side_team_codes])

    def _fresh_league_level_arrays(self, side_team_codes: np.ndarray) -> LeagueLevelArrays | None:
        """A scratch league level state for a replay that keeps no state (tuning, calibration)."""
        if not self.league_centering_enabled:
            return None
        self._require_league_centering_mode()
        codes = np.asarray(side_team_codes, dtype=np.int64)
        n_teams = int(codes.max()) + 1 if codes.size else 0
        return LeagueLevelArrays(
            side_team=codes,
            off_values=LeagueLevelArrays.new_state(n_teams)[0],
            def_values=LeagueLevelArrays.new_state(n_teams)[1],
        )

    @staticmethod
    def _league_centered(ratings: np.ndarray, levels: np.ndarray | None) -> np.ndarray:
        """An opponent slot as the kernel's predictor reads it (levels are zeros when off)."""
        return ratings if levels is None else ratings - levels

    @property
    def _league_propagation_active(self) -> bool:
        return (
            self.rating_update_relation_mode == "league"
            and self.rating_update_propagation_strength > 0.0
        )

    def _side_leagues(
        self,
        row_leagues: Sequence[Any],
        side_starts: Sequence[int],
        side_lengths: Sequence[int],
    ) -> tuple[Any, ...]:
        """Each match side's league, for league relation mode (else empty)."""
        if not self._league_propagation_active:
            return ()
        if not self.column_names.league:
            raise ValueError("League rating propagation requires column_names.league")
        leagues = []
        for start, length in zip(side_starts, side_lengths, strict=True):
            values = set(row_leagues[int(start) : int(start) + int(length)])
            if len(values) != 1:
                raise ValueError(
                    "League rating propagation needs exactly one league per match side"
                )
            leagues.append(values.pop())
        return tuple(leagues)

    def _league_propagation_inputs(
        self, side_leagues: tuple[Any, ...], player_ids: Sequence[str], n_slots: int
    ) -> tuple[dict[str, np.ndarray], tuple[Any, ...]]:
        """Kernel inputs: side league codes and each state slot's current league."""
        if not self._league_propagation_active:
            return {}, ()
        current = [self._player_current_leagues.get(player_id) for player_id in player_ids]
        names = tuple(
            dict.fromkeys(value for value in (*current, *side_leagues) if value is not None)
        )
        codes = {name: index for index, name in enumerate(names)}
        player_current = np.full(n_slots, -1, dtype=np.int64)
        for index, league in enumerate(current):
            if league is not None:
                player_current[index] = codes[league]
        side_codes = np.asarray(
            [-1 if value is None else codes[value] for value in side_leagues],
            dtype=np.int64,
        )
        return {
            "side_league_indices": side_codes,
            "player_current_league": player_current,
        }, names

    def _store_player_current_leagues(
        self,
        player_ids: Sequence[str],
        league_kwargs: dict[str, np.ndarray],
        names: tuple[Any, ...],
    ) -> None:
        if not league_kwargs:
            return
        player_current = league_kwargs["player_current_league"]
        for index, player_id in enumerate(player_ids):
            code = int(player_current[index])
            if code >= 0:
                self._player_current_leagues[player_id] = names[code]

    @property
    def start_offense_use_league_quantile(self) -> bool:
        return bool(getattr(self, "_start_use_league_quantile", False))

    @start_offense_use_league_quantile.setter
    def start_offense_use_league_quantile(self, value: bool) -> None:
        enabled = bool(value)
        self._start_use_league_quantile = enabled
        if hasattr(self, "start_rating_generator"):
            self.start_rating_generator.use_league_quantile = enabled

    @property
    def start_offense_earned_quantile(self) -> bool:
        return bool(self.start_rating_generator.earned_quantile)

    @start_offense_earned_quantile.setter
    def start_offense_earned_quantile(self, value: bool) -> None:
        self.start_rating_generator.earned_quantile = bool(value)

    @property
    def start_defense_earned_quantile(self) -> bool:
        return bool(self.defense_start_rating_generator.earned_quantile)

    @start_defense_earned_quantile.setter
    def start_defense_earned_quantile(self, value: bool) -> None:
        self.defense_start_rating_generator.earned_quantile = bool(value)

    @property
    def start_defense_use_league_quantile(self) -> bool:
        return bool(getattr(self, "_start_defense_use_league_quantile", False))

    @start_defense_use_league_quantile.setter
    def start_defense_use_league_quantile(self, value: bool) -> None:
        enabled = bool(value)
        self._start_defense_use_league_quantile = enabled
        if hasattr(self, "defense_start_rating_generator"):
            self.defense_start_rating_generator.use_league_quantile = enabled

    def _historical_transform(self, df: pl.DataFrame) -> pl.DataFrame:
        df = self._with_computed_feature_columns(df)
        self._validate_compiled_historical_transform(df)
        df = self._scale_participation_weight_columns(
            self._with_start_population(df), realized=True
        )
        return self._historical_transform_encoded_direct(df)

    def _validate_compiled_historical_transform(self, df: pl.DataFrame) -> None:
        cn = self.column_names
        has_playing_time_maps = bool(
            cn.team_players_playing_time or cn.opponent_players_playing_time
        )
        has_row_level_projected_weights = bool(cn.projected_participation_weight)
        unsupported: list[str] = []
        if self.start_rating_generator.team_weight != 0:
            unsupported.append("start_team_weight")
        if has_playing_time_maps and not has_row_level_projected_weights:
            unsupported.append("playing-time maps without projected_participation_weight")
        if getattr(self, "extra_granularity", []):
            unsupported.append("extra_granularity")
        missing = [
            column
            for column in (cn.player_id, cn.team_id, cn.match_id, cn.start_date)
            if column not in df.columns
        ]
        if missing:
            unsupported.append(f"missing required columns: {', '.join(missing)}")
        if unsupported:
            raise ValueError(
                "PlayerPerformanceRatingGenerator only supports the compiled historical "
                f"engine; unsupported configuration: {'; '.join(unsupported)}"
            )

    def _historical_transform_encoded_direct(self, df: pl.DataFrame) -> pl.DataFrame:
        cn = self.column_names
        self._array_player_state.validate()
        self._ensure_compiled_performance_predictor()
        if not self._array_player_state.ids:
            return self._historical_transform_encoded_direct_fresh(df)

        row_index_col = "__spforge_row_index"
        work_df = self._add_day_number(
            df.with_row_index(row_index_col),
            cn.start_date,
            "__day_number",
        )
        if cn.update_match_id != cn.match_id:
            update_start_day_col = "__spforge_update_start_day"
            work_df = (
                work_df.with_columns(
                    pl.col("__day_number")
                    .min()
                    .over(cn.update_match_id)
                    .alias(update_start_day_col)
                )
                .sort(
                    [
                        update_start_day_col,
                        cn.update_match_id,
                        "__day_number",
                        cn.match_id,
                        cn.team_id,
                        cn.player_id,
                    ]
                )
                .drop(update_start_day_col)
            )
        else:
            work_df = work_df.sort(["__day_number", cn.match_id, cn.team_id, cn.player_id])
        columns = work_df.to_dict(as_series=False)
        row_indices = columns[row_index_col]
        player_values = columns[cn.player_id]
        team_values = columns[cn.team_id]
        match_values = columns[cn.match_id]
        update_values = columns[cn.update_match_id]
        day_values = columns["__day_number"]
        start_population = self._start_population_column
        league_values = (
            columns[start_population] if start_population and start_population in columns else None
        )
        performance_column = columns.get(self.performance_column)
        update_performance = (
            self._kernel_performance_values(work_df) if performance_column is not None else None
        )
        update_exponents = self._kernel_prediction_exponents(work_df)
        update_only = self._kernel_update_only_rows(work_df)
        participation_column = columns.get(_SCALED_PW) or (
            columns.get(cn.participation_weight) if cn.participation_weight else None
        )
        offense_prior_column = columns.get(_OFF_PRIOR)
        projected_participation_column = columns.get(_SCALED_PPW) or (
            columns.get(cn.projected_participation_weight)
            if cn.projected_participation_weight
            else None
        )
        defense_weight_column = columns.get(_SCALED_DPW) or (
            columns.get(cn.defense_participation_weight)
            if cn.defense_participation_weight
            else None
        )
        projected_defense_column = (
            columns.get(_SCALED_PDPW) or columns.get(cn.projected_defense_participation_weight)
            if self.defense_weighted_team_rating
            else None
        )
        defense_performance_column = (
            columns.get(self.defense_performance_column)
            if self.defense_performance_column
            else None
        )
        extra_columns = {feature: columns[feature] for feature in self._performance_features}
        prior_column = self._start_prior_column_name
        prior_values = columns[prior_column] if prior_column else None

        state = self._array_player_state
        # Arrays of the size one whole fit gives them; new entities follow the known ones in the
        # order they first appear, as they do there.
        n_players = len(state.id_to_index.keys() | set(map(canonical_player_id, player_values)))
        if n_players > state.capacity:
            state._grow(n_players)
        # What a whole fit gives an entity before its first update; its population's start is
        # the kernel's seed (_state_start_seed_kwargs).
        start_rating = float(self.start_rating_generator.default_start_rating)
        side_starts: list[int] = []
        side_lengths: list[int] = []
        side_match_indices: list[int] = []
        match_day_numbers: list[int] = []
        match_update_values: list[int] = []
        update_value_to_index: dict[Any, int] = {}
        side_team_ids: list[Any] = []

        n_rows = len(row_indices)
        occurrence_row_indices = np.empty(n_rows, dtype=np.int64)
        player_indices = np.empty(n_rows, dtype=np.int64)
        performance_values = np.empty(n_rows, dtype=np.float64)
        performance_valid_values = np.empty(n_rows, dtype=np.bool_)
        participation_values = np.empty(n_rows, dtype=np.float64)
        offense_prior_values = np.full(n_rows, math.nan, dtype=np.float64)
        exponent_values = np.zeros(n_rows, dtype=np.float64)
        update_only_values = np.zeros(n_rows, dtype=np.bool_)
        projected_participation_values = np.empty(n_rows, dtype=np.float64)
        projected_defense_values = np.empty(n_rows, dtype=np.float64)
        defense_weight_values = np.empty(n_rows, dtype=np.float64)
        defense_performance_values = np.empty(n_rows, dtype=np.float64)
        defense_performance_valid_values = np.empty(n_rows, dtype=np.bool_)
        extra_values = np.empty((n_rows, len(self._performance_features)), dtype=np.float64)
        row_pos = 0
        match_index = 0
        occurrence_position = 0
        occurrence_leagues: list[Any] = []
        occurrence_start_leagues: list[Any] = []
        track_current_league = self._current_league_start_population
        while row_pos < n_rows:
            match_id = match_values[row_pos]
            day_number = int(day_values[row_pos])
            match_start = row_pos
            while row_pos < n_rows and match_values[row_pos] == match_id:
                row_pos += 1
            match_end = row_pos
            teams = []
            team_start = match_start
            while team_start < match_end:
                team_id = team_values[team_start]
                team_end = team_start
                while team_end < match_end and team_values[team_end] == team_id:
                    team_end += 1
                teams.append((team_id, team_start, team_end))
                team_start = team_end
            if len(teams) != 2:
                raise ValueError("df needs exactly two different team ids per match")

            match_day_numbers.append(day_number)
            update_value = update_values[match_start]
            if update_value not in update_value_to_index:
                update_value_to_index[update_value] = len(update_value_to_index)
            match_update_values.append(update_value_to_index[update_value])
            for team_id, team_start, team_end in teams:
                side_starts.append(occurrence_position)
                side_lengths.append(team_end - team_start)
                side_match_indices.append(match_index)
                side_team_ids.append(team_id)
                for index in range(team_start, team_end):
                    pid = player_values[index]
                    league = league_values[index] if league_values is not None else None
                    state_index = state.player_index(pid)
                    if state_index is None:
                        state_index = state.ensure_player(
                            pid, start_rating, None if track_current_league else league
                        )
                        prior = prior_values[index] if prior_values is not None else None
                        if prior is not None and math.isfinite(float(prior)):
                            self.start_rating_generator.prior_values[pid] = float(prior)
                    elif (
                        not track_current_league
                        and state.leagues[state_index] is None
                        and league is not None
                    ):
                        state.leagues[state_index] = league
                    if track_current_league:
                        occurrence_start_leagues.append(league)
                    if self._league_propagation_active:
                        occurrence_leagues.append(columns[cn.league][index])
                    occurrence_row_indices[occurrence_position] = int(row_indices[index])
                    player_indices[occurrence_position] = state_index

                    perf = math.nan
                    perf_valid = False
                    if performance_column is not None and performance_column[index] is not None:
                        perf = float(update_performance[index])
                        perf_valid = math.isfinite(perf)
                    performance_values[occurrence_position] = perf
                    performance_valid_values[occurrence_position] = perf_valid

                    pw = (
                        1.0
                        if participation_column is None or participation_column[index] is None
                        else float(participation_column[index])
                    )
                    ppw = (
                        pw
                        if projected_participation_column is None
                        or projected_participation_column[index] is None
                        else float(projected_participation_column[index])
                    )
                    dpw = (
                        pw
                        if defense_weight_column is None or defense_weight_column[index] is None
                        else float(defense_weight_column[index])
                    )
                    participation_values[occurrence_position] = pw
                    if update_exponents is not None:
                        exponent_values[occurrence_position] = update_exponents[index]
                    if update_only is not None:
                        update_only_values[occurrence_position] = update_only[index]
                    if offense_prior_column is not None and offense_prior_column[index] is not None:
                        offense_prior_values[occurrence_position] = float(
                            offense_prior_column[index]
                        )
                    projected_participation_values[occurrence_position] = ppw
                    projected_defense_values[occurrence_position] = (
                        ppw
                        if projected_defense_column is None
                        or projected_defense_column[index] is None
                        else float(projected_defense_column[index])
                    )
                    defense_weight_values[occurrence_position] = dpw

                    def_perf = math.nan
                    def_perf_valid = False
                    if (
                        defense_performance_column is not None
                        and defense_performance_column[index] is not None
                    ):
                        def_perf = float(defense_performance_column[index])
                        def_perf_valid = math.isfinite(def_perf)
                    defense_performance_values[occurrence_position] = def_perf
                    defense_performance_valid_values[occurrence_position] = def_perf_valid
                    for feature_index, feature in enumerate(self._performance_features):
                        value = extra_columns[feature][index]
                        extra_values[occurrence_position, feature_index] = (
                            self._encoded_performance_feature_value(feature, value)
                        )
                    occurrence_position += 1
            match_index += 1

        reversion_state = self._ensure_array_period_reversion_state(state.off_rating.shape[0])
        rating_reversion_period, rating_reversion_count = self._encoded_rating_reversion_arrays(
            work_df
        )
        state_league_indices, row_league_indices, state_league_names, seed_kwargs = (
            self._resolve_state_league_seed_kwargs(
                state, occurrence_start_leagues, track_current_league
            )
        )
        start_kwargs = self._encoded_kernel_start_rating_kwargs(state_league_names, fresh=False)
        state_prior_kwargs = self._start_prior_kwargs(
            self._state_start_priors(state), state_league_names, fresh=False
        )
        start_pool = self._start_pool_arrays(
            state,
            state_league_names,
            state_prior_kwargs,
            start_kwargs,
            player_league_indices=state_league_indices if track_current_league else None,
        )
        league_kwargs, league_names_current = self._league_propagation_inputs(
            self._side_leagues(occurrence_leagues, side_starts, side_lengths),
            state.ids,
            state.off_rating.shape[0],
        )
        kernel_result = self._run_historical_rating_kernel(
            compiled_predictor=self._compiled_performance_predictor,
            start_pool=start_pool,
            side_starts=np.asarray(side_starts, dtype=np.int64),
            side_lengths=np.asarray(side_lengths, dtype=np.int64),
            side_match_indices=np.asarray(side_match_indices, dtype=np.int64),
            match_day_numbers=np.asarray(match_day_numbers, dtype=np.int64),
            match_update_indices=np.asarray(match_update_values, dtype=np.int64),
            player_indices=player_indices,
            player_league_indices=state_league_indices,
            **self._current_league_kernel_kwargs(row_league_indices, state_league_names),
            **seed_kwargs,
            **state_prior_kwargs,
            team_entity=self._team_entity_arrays(side_team_ids),
            defense_team_entity=self._team_entity_arrays(side_team_ids, "defense"),
            opponent_context_entity=self._opponent_context_entity_arrays(side_team_ids, False)
            if self.opponent_context_entity
            else None,
            opponent_context_entity_2=self._opponent_context_entity_2_arrays(side_team_ids, False)
            if self.opponent_context_entity_2
            else None,
            league_level=self._league_level_arrays(side_team_ids),
            performance=performance_values,
            performance_valid=performance_valid_values,
            participation_weight=participation_values,
            offense_update_prior_strength=offense_prior_values,
            offense_update_prediction_exponent=exponent_values,
            offense_update_only=update_only_values if update_only is not None else None,
            projected_participation_weight=projected_participation_values,
            projected_defense_weight=projected_defense_values,
            defense_weight=defense_weight_values,
            defense_performance=defense_performance_values,
            defense_performance_valid=defense_performance_valid_values,
            extra_values=extra_values,
            off_ratings=state.off_rating,
            def_ratings=state.def_rating,
            off_confidence=state.off_confidence,
            def_confidence=state.def_confidence,
            off_games=state.off_games,
            off_entry_weight=state.off_entry_weight,
            def_games=state.def_games,
            off_last_day=state.off_last_day,
            def_last_day=state.def_last_day,
            use_off_def_split=self.use_off_def_split,
            use_projected_participation_weight=bool(cn.projected_participation_weight),
            rating_change_multiplier_offense=self.rating_change_multiplier_offense,
            rating_change_multiplier_defense=self._defense_update_multiplier,
            min_rating_change_multiplier_ratio=self.min_rating_change_multiplier_ratio,
            arithmetic_log_step=self.arithmetic_log_step,
            start_newcomer_uncertainty=self.start_newcomer_uncertainty,
            confidence_value_denom=self.confidence_value_denom,
            confidence_weight=self.confidence_weight,
            confidence_max_days=float(self.confidence_max_days),
            confidence_days_ago_multiplier=float(self.confidence_days_ago_multiplier),
            confidence_max_sum=float(self.confidence_max_sum),
            **self._period_reversion_kernel_kwargs(
                reversion_state,
                rating_reversion_period,
                rating_reversion_count,
                self._encoded_rating_transition_codes(work_df),
            ),
            **start_kwargs,
            **self._rating_update_propagation_kwargs(),
            **league_kwargs,
            **self._defense_context_kernel_kwargs(frame=work_df),
        )
        if track_current_league:
            self._store_current_league_state(state, state_league_indices, state_league_names)
        self._store_player_current_leagues(state.ids, league_kwargs, league_names_current)
        self._store_population_first_days(state_league_names, start_kwargs)
        self._store_start_prior_stats(state_league_names, state_prior_kwargs)
        self._store_start_pool(state, state_league_names, start_pool)

        output_len = df.height
        off_out = np.empty(output_len, dtype=np.float64)
        def_out = np.empty(output_len, dtype=np.float64)
        pred_off_out = np.empty(output_len, dtype=np.float64)
        pred_def_out = np.empty(output_len, dtype=np.float64)
        rating_diff_out = np.empty(output_len, dtype=np.float64)
        off_confidence_out = np.empty(output_len, dtype=np.float64)
        for output_index, row_index in enumerate(occurrence_row_indices):
            side_index = int(kernel_result.team_side_indices[output_index])
            player_index = int(kernel_result.player_indices[output_index])
            state.most_recent_team_ids[player_index] = str(side_team_ids[side_index])
            off_out[row_index] = float(kernel_result.pre_off_ratings[output_index])
            off_confidence_out[row_index] = float(kernel_result.pre_off_confidence[output_index])
            def_out[row_index] = float(kernel_result.pre_def_ratings[output_index])
            pred_off_out[row_index] = float(kernel_result.predicted_offense[output_index])
            pred_def_out[row_index] = float(kernel_result.predicted_defense[output_index])
            rating_diff_out[row_index] = float(
                kernel_result.team_ratings[output_index]
                - kernel_result.opponent_ratings[output_index]
            )

        self._record_encoded_prediction_samples(
            kernel_result=kernel_result,
            performance=performance_values,
            performance_valid=performance_valid_values,
            participation_weight=self._league_weight_values(
                participation_values, update_only_values if update_only is not None else None
            ),
            extra_values=extra_values,
        )
        self._sync_array_ratings_to_public()
        self._sync_start_generator_from_array_state()
        direct_feature_cols = set(
            (self._features_out or []) + (self.non_predictor_features_out or [])
        )
        directly_available = {
            self.DIFF_PROJ_COL,
            self.PLAYER_OFF_CONFIDENCE_COL,
            self.PLAYER_OFF_RATING_COL,
            self.PLAYER_DEF_RATING_COL,
            self.PLAYER_PRED_OFF_PERF_COL,
            self.PLAYER_PRED_DEF_PERF_COL,
            self.PLAYER_RATING_COL,
            self.PLAYER_PRED_PERF_COL,
        }
        if direct_feature_cols <= directly_available:
            direct_series = self._direct_output_feature_series(
                requested_cols=direct_feature_cols,
                off_ratings=off_out,
                def_ratings=def_out,
                predicted_offense=pred_off_out,
                predicted_defense=pred_def_out,
                rating_difference=rating_diff_out,
                off_confidence=off_confidence_out,
            )
            result = df.with_columns(*direct_series) if direct_series else df
            result = self._readable_rating_outputs(result, direct_feature_cols)
            return self._remove_internal_scaled_columns(result)

        result = df.with_columns(
            pl.Series(self.PLAYER_OFF_RATING_COL, off_out),
            pl.Series(self.PLAYER_DEF_RATING_COL, def_out),
            pl.Series(self.PLAYER_PRED_OFF_PERF_COL, pred_off_out),
            pl.Series(self.PLAYER_PRED_DEF_PERF_COL, pred_def_out),
            pl.Series(self.PLAYER_RATING_COL, off_out),
            pl.Series(self.PLAYER_PRED_PERF_COL, pred_off_out),
            *self._requested_confidence_series(off_confidence_out),
        )
        result = self._add_rating_features(result)
        return self._remove_internal_scaled_columns(result)

    def _encoded_performance_feature_value(self, feature: str, value: Any) -> float:
        if value is None:
            raise ValueError(f"performance feature {feature!r} contains null values")
        return 1.0 if value is True else 0.0 if value is False else float(value)

    def _requested_output_columns(self) -> set[str]:
        return set((self._features_out or []) + (self.non_predictor_features_out or []))

    def _requested_confidence_series(
        self, off_confidence: np.ndarray, requested_cols: set[str] | None = None
    ) -> list[pl.Series]:
        """The pre-match offense confidence, only when the rating declares it as an output."""
        requested = self._requested_output_columns() if requested_cols is None else requested_cols
        if self.PLAYER_OFF_CONFIDENCE_COL not in requested:
            return []
        return [pl.Series(self.PLAYER_OFF_CONFIDENCE_COL, off_confidence)]

    def _direct_output_feature_series(
        self,
        *,
        requested_cols: set[str],
        off_ratings: np.ndarray,
        def_ratings: np.ndarray,
        predicted_offense: np.ndarray,
        predicted_defense: np.ndarray,
        rating_difference: np.ndarray,
        off_confidence: np.ndarray,
    ) -> list[pl.Series]:
        series = list(self._requested_confidence_series(off_confidence, requested_cols))
        if self.PLAYER_OFF_RATING_COL in requested_cols:
            series.append(pl.Series(self.PLAYER_OFF_RATING_COL, off_ratings))
        if self.PLAYER_DEF_RATING_COL in requested_cols:
            series.append(pl.Series(self.PLAYER_DEF_RATING_COL, def_ratings))
        if self.PLAYER_PRED_OFF_PERF_COL in requested_cols:
            series.append(pl.Series(self.PLAYER_PRED_OFF_PERF_COL, predicted_offense))
        if self.PLAYER_PRED_DEF_PERF_COL in requested_cols:
            series.append(pl.Series(self.PLAYER_PRED_DEF_PERF_COL, predicted_defense))
        if self.PLAYER_RATING_COL in requested_cols:
            series.append(pl.Series(self.PLAYER_RATING_COL, off_ratings))
        if self.PLAYER_PRED_PERF_COL in requested_cols:
            series.append(pl.Series(self.PLAYER_PRED_PERF_COL, predicted_offense))
        if self.DIFF_PROJ_COL in requested_cols:
            series.append(pl.Series(self.DIFF_PROJ_COL, rating_difference))
        return series

    def _build_encoded_prediction_sample_input(
        self,
        df: pl.DataFrame,
    ) -> EncodedPredictionSampleInput:
        cn = self.column_names
        row_index_col = "__spforge_row_index"
        player_code_col = "__spforge_player_code"
        match_code_col = "__spforge_match_code"
        team_code_col = "__spforge_team_code"
        update_code_col = "__spforge_update_code"
        work_df = self._add_day_number(
            df.with_row_index(row_index_col).with_columns(
                (pl.col(cn.player_id).rank("dense") - 1).cast(pl.Int64).alias(player_code_col),
                (pl.col(cn.match_id).rank("dense") - 1).cast(pl.Int64).alias(match_code_col),
                (pl.col(cn.team_id).rank("dense") - 1).cast(pl.Int64).alias(team_code_col),
                (pl.col(cn.update_match_id).rank("dense") - 1)
                .cast(pl.Int64)
                .alias(update_code_col),
            ),
            cn.start_date,
            "__day_number",
        )
        update_start_day_col = "__spforge_update_start_day"
        work_df = (
            work_df.with_columns(
                pl.col("__day_number").min().over(update_code_col).alias(update_start_day_col)
            )
            .sort(
                [
                    update_start_day_col,
                    update_code_col,
                    "__day_number",
                    match_code_col,
                    team_code_col,
                    player_code_col,
                ]
            )
            .drop(update_start_day_col)
        )
        player_indices = work_df[player_code_col].to_numpy().astype(np.int64, copy=False)
        row_indices = work_df[row_index_col].to_numpy().astype(np.int64, copy=False)
        match_codes = work_df[match_code_col].to_numpy().astype(np.int64, copy=False)
        team_codes = work_df[team_code_col].to_numpy().astype(np.int64, copy=False)
        update_codes = work_df[update_code_col].to_numpy().astype(np.int64, copy=False)
        day_values = work_df["__day_number"].to_numpy().astype(np.int64, copy=False)
        player_indices, n_players = densify_nonnegative_indices(player_indices)
        if self._current_league_start_population:
            start_population = self._start_population_column
            player_league_indices, row_league_indices, league_names = (
                self._encode_current_league_rows(work_df[start_population].to_list(), n_players)
            )
            league_off_starts, league_def_starts = self._current_league_population_arrays(
                league_names
            )
            player_start_ratings = np.empty(0, dtype=np.float64)
            player_defense_start_ratings = np.empty(0, dtype=np.float64)
        else:
            row_league_indices = None
            league_off_starts = None
            league_def_starts = None
            player_league_indices, league_names = self._encoded_player_league_indices(
                work_df, player_indices, n_players
            )
            player_start_ratings = self._encoded_player_start_ratings(
                player_league_indices,
                league_names,
                n_players,
                generator=self.start_rating_generator,
            )
            player_defense_start_ratings = self._encoded_player_start_ratings(
                player_league_indices,
                league_names,
                n_players,
                generator=self.defense_start_rating_generator,
            )

        performance_values = self._kernel_performance_values(work_df)
        performance_valid_values = np.isfinite(performance_values)
        offense_prior_values = (
            work_df[_OFF_PRIOR].to_numpy().astype(np.float64, copy=False)
            if _OFF_PRIOR in work_df.columns
            else np.full(work_df.height, math.nan, dtype=np.float64)
        )
        if _SCALED_PW in work_df.columns:
            participation_values = work_df[_SCALED_PW].to_numpy().astype(np.float64, copy=False)
        elif cn.participation_weight and cn.participation_weight in work_df.columns:
            participation_values = (
                work_df[cn.participation_weight].to_numpy().astype(np.float64, copy=False)
            )
        else:
            participation_values = np.ones(df.height, dtype=np.float64)

        if _SCALED_PPW in work_df.columns:
            projected_participation_values = (
                work_df[_SCALED_PPW].to_numpy().astype(np.float64, copy=False)
            )
        elif (
            cn.projected_participation_weight
            and cn.projected_participation_weight in work_df.columns
        ):
            projected_participation_values = (
                work_df[cn.projected_participation_weight].to_numpy().astype(np.float64, copy=False)
            )
        else:
            # No projected exposure was declared: the kernel's documented
            # aggregation is an intrinsic arithmetic mean, not estimated minutes.
            projected_participation_values = np.ones(df.height, dtype=np.float64)

        if _SCALED_DPW in work_df.columns:
            defense_weight_values = work_df[_SCALED_DPW].to_numpy().astype(np.float64, copy=False)
        elif cn.defense_participation_weight and cn.defense_participation_weight in work_df.columns:
            defense_weight_values = (
                work_df[cn.defense_participation_weight].to_numpy().astype(np.float64, copy=False)
            )
        else:
            defense_weight_values = participation_values

        if self.defense_performance_column and self.defense_performance_column in work_df.columns:
            defense_performance_values = (
                work_df[self.defense_performance_column].to_numpy().astype(np.float64, copy=False)
            )
            defense_performance_valid_values = np.isfinite(defense_performance_values)
        else:
            defense_performance_values = np.full(df.height, math.nan, dtype=np.float64)
            defense_performance_valid_values = np.zeros(df.height, dtype=np.bool_)

        if self._performance_features:
            extra_values = np.column_stack(
                [
                    work_df[feature].to_numpy().astype(np.float64, copy=False)
                    for feature in self._performance_features
                ]
            )
        else:
            extra_values = np.empty((df.height, 0), dtype=np.float64)

        if self.rating_reversion_configured:
            period_column = self.rating_reversion_period_column
            count_column = self.rating_reversion_count_column
            missing = [
                column for column in (period_column, count_column) if column not in work_df.columns
            ]
            if missing:
                raise ValueError(f"Missing rating reversion columns: {missing}")
            rating_reversion_period = (
                work_df.select((pl.col(period_column).rank("dense") - 1).cast(pl.Int64))
                .to_series()
                .to_numpy()
                .astype(np.int64, copy=False)
            )
            rating_reversion_count = work_df[count_column].to_numpy().astype(np.float64, copy=False)
        else:
            rating_reversion_period = np.zeros(df.height, dtype=np.int64)
            rating_reversion_count = np.zeros(df.height, dtype=np.float64)

        spans = build_match_side_spans(
            match_codes=match_codes,
            team_codes=team_codes,
            day_numbers=day_values,
            update_codes=update_codes,
        )
        return EncodedPredictionSampleInput(
            row_indices=row_indices,
            player_indices=player_indices,
            player_league_indices=player_league_indices,
            league_names=league_names,
            player_start_ratings=player_start_ratings,
            player_defense_start_ratings=player_defense_start_ratings,
            player_start_priors=self._encoded_player_start_priors(
                work_df, player_indices, n_players
            ),
            spans=spans,
            performance=performance_values,
            performance_valid=performance_valid_values,
            participation_weight=participation_values,
            offense_update_prior_strength=offense_prior_values,
            projected_participation_weight=projected_participation_values,
            defense_weight=defense_weight_values,
            defense_performance=defense_performance_values,
            defense_performance_valid=defense_performance_valid_values,
            extra_values=extra_values,
            rating_reversion_period=rating_reversion_period,
            rating_reversion_count=rating_reversion_count,
            rating_transition_code=self._encoded_rating_transition_codes(work_df),
            n_players=n_players,
            offense_update_prediction_exponent=self._kernel_prediction_exponents(work_df),
            offense_update_only=self._kernel_update_only_rows(work_df),
            side_leagues=self._side_leagues(
                work_df[cn.league].to_list() if self._league_propagation_active else (),
                spans.side_starts,
                spans.side_lengths,
            ),
            projected_defense_weight=self._projected_defense_weight_values(work_df),
            defense_context_weight=self._unscaled_defense_context_weights(work_df),
            row_league_indices=row_league_indices,
            league_start_ratings=league_off_starts,
            league_defense_start_ratings=league_def_starts,
        )

    @property
    def _current_league_start_population(self) -> bool:
        return bool(getattr(self, "start_population_follows_current_league", False))

    def _normalize_start_population(self, value: Any) -> Any:
        if value is None and self._current_league_start_population:
            return _MISSING_START_POPULATION
        return value

    def _current_league_population_arrays(
        self, league_names: tuple[Any, ...]
    ) -> tuple[np.ndarray, np.ndarray]:
        off_gen = self.start_rating_generator
        off_default = float(off_gen.default_start_rating)
        off_ratings = np.asarray(
            [float(off_gen.league_ratings.get(name, off_default)) for name in league_names],
            dtype=np.float64,
        )
        def_gen = self.defense_start_rating_generator
        def_default = float(def_gen.default_start_rating)
        def_ratings = np.asarray(
            [float(def_gen.league_ratings.get(name, def_default)) for name in league_names],
            dtype=np.float64,
        )
        return off_ratings, def_ratings

    def _resolve_state_league_seed_kwargs(
        self,
        state: ArrayPlayerRatingState,
        row_values: Sequence[Any],
        track_current_league: bool,
    ) -> tuple[np.ndarray, np.ndarray | None, tuple[Any, ...], dict[str, np.ndarray]]:
        if track_current_league:
            state_league_indices, row_league_indices, state_league_names = (
                self._encode_current_league_rows(row_values, state.off_rating.shape[0], state)
            )
            seed_kwargs = {
                "player_start_ratings": np.empty(0, dtype=np.float64),
                "player_defense_start_ratings": np.empty(0, dtype=np.float64),
            }
            return state_league_indices, row_league_indices, state_league_names, seed_kwargs
        state_league_indices, state_league_names = self._state_player_league_indices(state)
        seed_kwargs = self._state_start_seed_kwargs(state, state_league_indices, state_league_names)
        return state_league_indices, None, state_league_names, seed_kwargs

    def _encode_current_league_rows(
        self,
        row_values: Sequence[Any],
        state_size: int,
        state: ArrayPlayerRatingState | None = None,
    ) -> tuple[np.ndarray, np.ndarray, tuple[Any, ...]]:
        """Encode stored player leagues, frozen pool leagues, historical
        populations, and per-row populations into one contiguous index space."""
        codes: dict[Any, int] = {}
        player_league_indices = np.full(state_size, -1, dtype=np.int64)
        if state is not None:
            for player_index, league in enumerate(state.leagues):
                if league is not None:
                    norm = self._normalize_start_population(league)
                    player_league_indices[player_index] = codes.setdefault(norm, len(codes))
            snapshot: StartPoolSnapshot | None = getattr(self, "_start_pool_snapshot", None)
            if snapshot is not None and snapshot.leagues is not None:
                for league in snapshot.leagues:
                    if league is not None:
                        codes.setdefault(self._normalize_start_population(league), len(codes))
            for generator in (self.start_rating_generator, self.defense_start_rating_generator):
                for league in generator.experience_offsets:
                    if league is not None:
                        codes.setdefault(self._normalize_start_population(league), len(codes))
        row_league_indices = np.empty(len(row_values), dtype=np.int64)
        for pos, league in enumerate(row_values):
            norm = self._normalize_start_population(league)
            row_league_indices[pos] = codes.setdefault(norm, len(codes))
        return player_league_indices, row_league_indices, tuple(codes)

    def _current_league_kernel_kwargs(
        self,
        row_league_indices: np.ndarray | None,
        league_names: tuple[Any, ...],
    ) -> dict[str, Any]:
        if row_league_indices is None:
            return {}
        league_off_starts, league_def_starts = self._current_league_population_arrays(league_names)
        return {
            "row_league_indices": row_league_indices,
            "league_start_ratings": league_off_starts,
            "league_defense_start_ratings": league_def_starts,
        }

    @staticmethod
    def _store_current_league_state(
        state: ArrayPlayerRatingState,
        player_league_indices: np.ndarray,
        league_names: tuple[Any, ...],
    ) -> None:
        for player_index in range(len(state.ids)):
            league_index = int(player_league_indices[player_index])
            state.leagues[player_index] = league_names[league_index] if league_index >= 0 else None

    def _encoded_player_league_indices(
        self,
        df: pl.DataFrame,
        player_indices: np.ndarray,
        n_players: int,
    ) -> tuple[np.ndarray, tuple[Any, ...]]:
        player_league_indices = np.full(n_players, -1, dtype=np.int64)
        start_population = self._start_population_column
        if not start_population or start_population not in df.columns:
            return player_league_indices, ()

        league_to_index: dict[Any, int] = {}
        league_names: list[Any] = []
        league_values = df[start_population].to_list()
        for player_index, league in zip(player_indices, league_values, strict=True):
            # The first chronological occurrence owns only the cold-start
            # prior. A later transfer must retain the contributor's existing
            # state instead of resetting it or requiring a synthetic identity.
            if player_league_indices[player_index] >= 0:
                continue
            league_index = league_to_index.get(league)
            if league_index is None:
                league_index = len(league_names)
                league_to_index[league] = league_index
                league_names.append(league)
            player_league_indices[player_index] = league_index
        return player_league_indices, tuple(league_names)

    @staticmethod
    def _state_player_league_indices(
        state: ArrayPlayerRatingState,
    ) -> tuple[np.ndarray, tuple[Any, ...]]:
        """Each stored player's start population code (-1 without one) and the
        population named by each code."""
        codes: dict[Any, int] = {}
        indices = np.full(state.off_rating.shape[0], -1, dtype=np.int64)
        for player_index, league in enumerate(state.leagues):
            if league is not None:
                indices[player_index] = codes.setdefault(league, len(codes))
        return indices, tuple(codes)

    def _state_start_seed_kwargs(
        self,
        state: ArrayPlayerRatingState,
        state_league_indices: np.ndarray,
        state_league_names: tuple[Any, ...],
    ) -> dict[str, np.ndarray]:
        """Continued and future transforms seed every stored entity exactly as
        a fresh fit does: its population's league start. The kernel reads the
        seed only for an entity that was never updated (off_last_day < 0), so
        a stale stored start never becomes the population's day start."""
        n_players = state.off_rating.shape[0]
        return {
            "player_start_ratings": self._encoded_player_start_ratings(
                state_league_indices,
                state_league_names,
                n_players,
                generator=self.start_rating_generator,
            ),
            "player_defense_start_ratings": self._encoded_player_start_ratings(
                state_league_indices,
                state_league_names,
                n_players,
                generator=self.defense_start_rating_generator,
            ),
        }

    def _encoded_player_start_ratings(
        self,
        player_league_indices: np.ndarray,
        league_names: tuple[Any, ...],
        n_players: int,
        *,
        generator: StartRatingGenerator,
    ) -> np.ndarray:
        start_ratings = np.full(n_players, math.nan, dtype=np.float64)
        if not league_names or not generator.league_ratings:
            return start_ratings

        league_ratings = generator.league_ratings
        default_start_rating = float(generator.default_start_rating)
        for player_index, league_index in enumerate(player_league_indices):
            if league_index < 0:
                continue
            start_ratings[player_index] = float(
                league_ratings.get(league_names[int(league_index)], default_start_rating)
            )
        return start_ratings

    def _historical_transform_encoded_direct_fresh(self, df: pl.DataFrame) -> pl.DataFrame:
        self._reset_kernel_population_state()
        cn = self.column_names
        row_index_col = "__spforge_row_index"
        player_code_col = "__spforge_player_code"
        match_code_col = "__spforge_match_code"
        team_code_col = "__spforge_team_code"
        update_code_col = "__spforge_update_code"
        work_df = self._add_day_number(
            df.with_row_index(row_index_col).with_columns(
                (pl.col(cn.player_id).rank("dense") - 1).cast(pl.Int64).alias(player_code_col),
                (pl.col(cn.match_id).rank("dense") - 1).cast(pl.Int64).alias(match_code_col),
                (pl.col(cn.team_id).rank("dense") - 1).cast(pl.Int64).alias(team_code_col),
                (pl.col(cn.update_match_id).rank("dense") - 1)
                .cast(pl.Int64)
                .alias(update_code_col),
            ),
            cn.start_date,
            "__day_number",
        )
        update_start_day_col = "__spforge_update_start_day"
        work_df = (
            work_df.with_columns(
                pl.col("__day_number").min().over(update_code_col).alias(update_start_day_col)
            )
            .sort(
                [
                    update_start_day_col,
                    update_code_col,
                    "__day_number",
                    match_code_col,
                    team_code_col,
                    player_code_col,
                ]
            )
            .drop(update_start_day_col)
        )
        row_indices = work_df[row_index_col].to_numpy().astype(np.int64, copy=False)
        player_indices = work_df[player_code_col].to_numpy().astype(np.int64, copy=False)
        match_codes = work_df[match_code_col].to_numpy().astype(np.int64, copy=False)
        team_codes = work_df[team_code_col].to_numpy().astype(np.int64, copy=False)
        update_codes = work_df[update_code_col].to_numpy().astype(np.int64, copy=False)
        day_values = work_df["__day_number"].to_numpy().astype(np.int64, copy=False)
        player_indices, n_players = densify_nonnegative_indices(player_indices)
        n_teams = int(np.max(team_codes)) + 1 if team_codes.size else 0
        state = self._array_player_state
        state.reset(defense_state=self.use_off_def_split)
        state._grow(max(16, n_players))
        state.ids = [""] * n_players
        for player_index, player_id in zip(
            player_indices, work_df[cn.player_id].to_list(), strict=False
        ):
            if not state.ids[int(player_index)]:
                state.ids[int(player_index)] = str(player_id)
        state.id_to_index = {player_id: index for index, player_id in enumerate(state.ids)}
        state.most_recent_team_ids = [None] * n_players
        state.leagues = [None] * n_players
        start_rating = float(self.start_rating_generator.default_start_rating)
        state.off_rating[:n_players] = start_rating
        state.def_rating[:n_players] = start_rating
        state.off_confidence[:n_players] = 0.0
        state.def_confidence[:n_players] = 0.0
        state.off_games[:n_players] = 0.0
        state.def_games[:n_players] = 0.0
        state.off_last_day[:n_players] = -1
        state.def_last_day[:n_players] = -1
        state.off_entry_weight[:n_players] = 0.0

        team_id_by_code = [""] * n_teams
        for row in (
            work_df.select(team_code_col, cn.team_id)
            .unique(subset=[team_code_col], maintain_order=True)
            .iter_rows()
        ):
            team_id_by_code[int(row[0])] = str(row[1])

        performance_values = self._kernel_performance_values(work_df)
        performance_valid_values = np.isfinite(performance_values)
        offense_prior_values = (
            work_df[_OFF_PRIOR].to_numpy().astype(np.float64, copy=False)
            if _OFF_PRIOR in work_df.columns
            else np.full(work_df.height, math.nan, dtype=np.float64)
        )
        if _SCALED_PW in work_df.columns:
            participation_values = work_df[_SCALED_PW].to_numpy().astype(np.float64, copy=False)
        elif cn.participation_weight and cn.participation_weight in work_df.columns:
            participation_values = (
                work_df[cn.participation_weight].to_numpy().astype(np.float64, copy=False)
            )
        else:
            participation_values = np.ones(df.height, dtype=np.float64)

        if _SCALED_PPW in work_df.columns:
            projected_participation_values = (
                work_df[_SCALED_PPW].to_numpy().astype(np.float64, copy=False)
            )
        elif (
            cn.projected_participation_weight
            and cn.projected_participation_weight in work_df.columns
        ):
            projected_participation_values = (
                work_df[cn.projected_participation_weight].to_numpy().astype(np.float64, copy=False)
            )
        else:
            projected_participation_values = np.ones(df.height, dtype=np.float64)

        if _SCALED_DPW in work_df.columns:
            defense_weight_values = work_df[_SCALED_DPW].to_numpy().astype(np.float64, copy=False)
        elif cn.defense_participation_weight and cn.defense_participation_weight in work_df.columns:
            defense_weight_values = (
                work_df[cn.defense_participation_weight].to_numpy().astype(np.float64, copy=False)
            )
        else:
            defense_weight_values = participation_values

        if self.defense_performance_column and self.defense_performance_column in work_df.columns:
            defense_performance_values = (
                work_df[self.defense_performance_column].to_numpy().astype(np.float64, copy=False)
            )
            defense_performance_valid_values = np.isfinite(defense_performance_values)
        else:
            defense_performance_values = np.full(df.height, math.nan, dtype=np.float64)
            defense_performance_valid_values = np.zeros(df.height, dtype=np.bool_)

        if self._performance_features:
            extra_values = np.column_stack(
                [
                    work_df[feature].to_numpy().astype(np.float64, copy=False)
                    for feature in self._performance_features
                ]
            )
        else:
            extra_values = np.empty((df.height, 0), dtype=np.float64)

        spans = build_match_side_spans(
            match_codes=match_codes,
            team_codes=team_codes,
            day_numbers=day_values,
            update_codes=update_codes,
        )
        track_current_league = self._current_league_start_population
        if track_current_league:
            start_population = self._start_population_column
            player_league_indices, row_league_indices, league_names = (
                self._encode_current_league_rows(
                    work_df[start_population].to_list(),
                    state.off_rating.shape[0],
                )
            )
            player_start_ratings = np.empty(0, dtype=np.float64)
            player_defense_start_ratings = np.empty(0, dtype=np.float64)
        else:
            row_league_indices = None
            player_league_indices, league_names = self._encoded_player_league_indices(
                work_df, player_indices, n_players
            )
            # Persist each player's start population: incremental and future
            # inference draw a new player's start rating from the same per-league
            # population as this fit.
            for player_index, league_index in enumerate(player_league_indices[:n_players]):
                if league_index >= 0:
                    state.leagues[player_index] = league_names[int(league_index)]
            player_start_ratings = self._encoded_player_start_ratings(
                player_league_indices,
                league_names,
                n_players,
                generator=self.start_rating_generator,
            )
            player_defense_start_ratings = self._encoded_player_start_ratings(
                player_league_indices,
                league_names,
                n_players,
                generator=self.defense_start_rating_generator,
            )
        fresh_prior_values: dict[Any, float] = {}
        fresh_prior_kwargs = self._start_prior_kwargs(
            self._encoded_player_start_priors(
                work_df, player_indices, n_players, fresh_prior_values
            ),
            league_names,
            fresh=True,
        )
        self.start_rating_generator.prior_values = fresh_prior_values
        self.start_rating_generator.prior_stats = {}

        reversion_state = self._ensure_array_period_reversion_state(state.off_rating.shape[0])
        rating_reversion_period, rating_reversion_count = self._encoded_rating_reversion_arrays(
            work_df
        )
        start_kwargs = self._encoded_kernel_start_rating_kwargs(league_names, fresh=True)
        self._start_pool_snapshot = None
        start_pool = self._start_pool_arrays(
            state,
            league_names,
            fresh_prior_kwargs,
            start_kwargs,
            player_league_indices=player_league_indices if track_current_league else None,
        )
        self._player_current_leagues = {}
        league_kwargs, league_names_current = self._league_propagation_inputs(
            self._side_leagues(
                work_df[cn.league].to_list() if self._league_propagation_active else (),
                spans.side_starts,
                spans.side_lengths,
            ),
            state.ids,
            state.off_rating.shape[0],
        )
        kernel_result = self._run_historical_rating_kernel(
            compiled_predictor=self._compiled_performance_predictor,
            start_pool=start_pool,
            side_starts=spans.side_starts,
            side_lengths=spans.side_lengths,
            side_match_indices=spans.side_match_indices,
            match_day_numbers=spans.match_day_numbers,
            match_update_indices=spans.match_update_indices,
            player_indices=player_indices,
            player_league_indices=player_league_indices,
            **self._current_league_kernel_kwargs(row_league_indices, league_names),
            player_start_ratings=player_start_ratings,
            player_defense_start_ratings=player_defense_start_ratings,
            **fresh_prior_kwargs,
            team_entity=self._fresh_path_team_entity_arrays(team_id_by_code, spans.side_team_codes),
            defense_team_entity=self._fresh_path_team_entity_arrays(
                team_id_by_code, spans.side_team_codes, "defense"
            ),
            opponent_context_entity=self._opponent_context_entity_arrays(
                [team_id_by_code[int(code)] for code in spans.side_team_codes], True
            )
            if self.opponent_context_entity
            else None,
            opponent_context_entity_2=self._opponent_context_entity_2_arrays(
                [team_id_by_code[int(code)] for code in spans.side_team_codes], True
            )
            if self.opponent_context_entity_2
            else None,
            league_level=self._fresh_path_league_level_arrays(
                team_id_by_code, spans.side_team_codes
            ),
            performance=performance_values,
            performance_valid=performance_valid_values,
            participation_weight=participation_values,
            offense_update_prior_strength=offense_prior_values,
            offense_update_prediction_exponent=self._kernel_prediction_exponents(work_df),
            offense_update_only=self._kernel_update_only_rows(work_df),
            projected_participation_weight=projected_participation_values,
            projected_defense_weight=self._projected_defense_weight_values(work_df),
            defense_weight=defense_weight_values,
            defense_performance=defense_performance_values,
            defense_performance_valid=defense_performance_valid_values,
            extra_values=extra_values,
            off_ratings=state.off_rating,
            def_ratings=state.def_rating,
            off_confidence=state.off_confidence,
            def_confidence=state.def_confidence,
            off_games=state.off_games,
            off_entry_weight=state.off_entry_weight,
            def_games=state.def_games,
            off_last_day=state.off_last_day,
            def_last_day=state.def_last_day,
            use_off_def_split=self.use_off_def_split,
            use_projected_participation_weight=bool(cn.projected_participation_weight),
            rating_change_multiplier_offense=self.rating_change_multiplier_offense,
            rating_change_multiplier_defense=self._defense_update_multiplier,
            min_rating_change_multiplier_ratio=self.min_rating_change_multiplier_ratio,
            arithmetic_log_step=self.arithmetic_log_step,
            start_newcomer_uncertainty=self.start_newcomer_uncertainty,
            confidence_value_denom=self.confidence_value_denom,
            confidence_weight=self.confidence_weight,
            confidence_max_days=float(self.confidence_max_days),
            confidence_days_ago_multiplier=float(self.confidence_days_ago_multiplier),
            confidence_max_sum=float(self.confidence_max_sum),
            **self._period_reversion_kernel_kwargs(
                reversion_state,
                rating_reversion_period,
                rating_reversion_count,
                self._encoded_rating_transition_codes(work_df),
            ),
            **start_kwargs,
            **self._rating_update_propagation_kwargs(),
            **league_kwargs,
            **self._defense_context_kernel_kwargs(frame=work_df),
        )
        if track_current_league:
            self._store_current_league_state(state, player_league_indices, league_names)
        self._store_player_current_leagues(state.ids, league_kwargs, league_names_current)
        self._store_population_first_days(league_names, start_kwargs)
        self._store_start_prior_stats(league_names, fresh_prior_kwargs)
        self._store_start_pool(state, league_names, start_pool)

        output_arrays = scatter_historical_outputs(
            row_indices=row_indices,
            side_team_codes=spans.side_team_codes,
            kernel_result=kernel_result,
            output_len=df.height,
            n_players=n_players,
        )
        for player_index, team_code in enumerate(output_arrays.latest_team_codes):
            if team_code >= 0:
                state.most_recent_team_ids[player_index] = team_id_by_code[int(team_code)]
        self._record_encoded_prediction_samples(
            kernel_result=kernel_result,
            performance=performance_values,
            performance_valid=performance_valid_values,
            participation_weight=self._league_weight_values(
                participation_values, self._kernel_update_only_rows(work_df)
            ),
            extra_values=extra_values,
        )

        self._sync_array_ratings_to_public()
        self._sync_start_generator_from_array_state()
        direct_feature_cols = set(
            (self._features_out or []) + (self.non_predictor_features_out or [])
        )
        directly_available = {
            self.DIFF_PROJ_COL,
            self.PLAYER_OFF_CONFIDENCE_COL,
            self.PLAYER_OFF_RATING_COL,
            self.PLAYER_DEF_RATING_COL,
            self.PLAYER_PRED_OFF_PERF_COL,
            self.PLAYER_PRED_DEF_PERF_COL,
            self.PLAYER_RATING_COL,
            self.PLAYER_PRED_PERF_COL,
        }
        if direct_feature_cols <= directly_available:
            direct_series = self._direct_output_feature_series(
                requested_cols=direct_feature_cols,
                off_ratings=output_arrays.off_ratings,
                def_ratings=output_arrays.def_ratings,
                predicted_offense=output_arrays.predicted_offense,
                predicted_defense=output_arrays.predicted_defense,
                rating_difference=output_arrays.rating_difference,
                off_confidence=output_arrays.off_confidence,
            )
            result = df.with_columns(*direct_series) if direct_series else df
            result = self._readable_rating_outputs(result, direct_feature_cols)
            return self._remove_internal_scaled_columns(result)

        result = df.with_columns(
            pl.Series(self.PLAYER_OFF_RATING_COL, output_arrays.off_ratings),
            pl.Series(self.PLAYER_DEF_RATING_COL, output_arrays.def_ratings),
            pl.Series(self.PLAYER_PRED_OFF_PERF_COL, output_arrays.predicted_offense),
            pl.Series(self.PLAYER_PRED_DEF_PERF_COL, output_arrays.predicted_defense),
            pl.Series(self.PLAYER_RATING_COL, output_arrays.off_ratings),
            pl.Series(self.PLAYER_PRED_PERF_COL, output_arrays.predicted_offense),
            *self._requested_confidence_series(output_arrays.off_confidence),
        )
        result = self._add_rating_features(result)
        return self._remove_internal_scaled_columns(result)

    def _record_encoded_prediction_samples(
        self,
        *,
        kernel_result: HistoricalRatingKernelResult,
        performance: np.ndarray,
        performance_valid: np.ndarray,
        participation_weight: np.ndarray,
        extra_values: np.ndarray,
    ) -> None:
        if not self._collect_prediction_samples or self._prediction_sample_target != "offense":
            return
        feature_names = tuple(self._performance_predictor.coefficients)
        features, predictions, targets, weights = build_prediction_sample_arrays(
            compiled_predictor=self._compiled_performance_predictor,
            player_ratings=kernel_result.pre_off_ratings,
            team_ratings=kernel_result.team_ratings,
            opponent_ratings=self._league_centered(
                kernel_result.opponent_ratings, kernel_result.league_def_levels
            ),
            extra_values=extra_values,
            predictions=kernel_result.predicted_offense,
            targets=performance,
            target_valid=performance_valid,
            weights=participation_weight,
        )
        if self._collect_prediction_sample_batch:
            self._prediction_sample_batch = PredictedPerformanceSampleBatch(
                feature_names=feature_names,
                features=features,
                predictions=predictions,
                targets=targets,
                weights=weights,
            )
            return

        for output_index in range(features.shape[0]):
            self._record_prediction_sample(
                features={
                    feature: float(features[output_index, feature_index])
                    for feature_index, feature in enumerate(feature_names)
                },
                prediction=float(predictions[output_index]),
                target=float(targets[output_index]),
                weight=float(weights[output_index]),
            )

    def _future_side_players(self, match_df: pl.DataFrame) -> tuple[pl.DataFrame, np.ndarray]:
        """Every side's player stats in kernel order (per match row its team's list, then its opponent's, each in
        list order), one row per player, and each side's length."""
        team = match_df.get_column(PLAYER_STATS)
        opponent = match_df.get_column(f"{PLAYER_STATS}_opponent")
        side_lengths = np.empty(2 * match_df.height, dtype=np.int64)
        side_lengths[0::2] = team.list.len().to_numpy()
        side_lengths[1::2] = opponent.list.len().to_numpy()
        # ``explode`` gives each list's elements, and one null row for an empty list.
        blocks = np.maximum(side_lengths, 1)
        exploded_starts = np.empty_like(blocks)
        exploded_starts[0::2] = np.cumsum(blocks[0::2]) - blocks[0::2]
        exploded_starts[1::2] = blocks[0::2].sum() + np.cumsum(blocks[1::2]) - blocks[1::2]
        side_starts = np.cumsum(side_lengths) - side_lengths
        order = np.arange(int(side_lengths.sum()), dtype=np.int64) + np.repeat(
            exploded_starts - side_starts, side_lengths
        )
        exploded = pl.concat(
            [team.explode(empty_as_null=True), opponent.explode(empty_as_null=True)]
        ).struct.unnest()
        return exploded[order], side_lengths

    def _future_offense_update_prior(self, players: pl.DataFrame) -> np.ndarray:
        """Each future player's precision prior strength, from the rule history rows use."""
        if not players.height:
            return np.empty(0, dtype=np.float64)
        return np.asarray(
            self._with_offense_update_prior(players).get_column(_OFF_PRIOR).to_numpy(),
            dtype=np.float64,
        )

    @staticmethod
    def _future_float_values(players: pl.DataFrame, column: str) -> np.ndarray:
        """A player stats field as ``float(value)`` reads each value (null refused, as float() refuses None)."""
        series = players.get_column(column)
        if series.null_count():
            raise TypeError(f"{column} values cannot be null")
        return np.array(series.cast(pl.Float64).to_numpy(), dtype=np.float64)

    def _future_performance_context_values(self, players: pl.DataFrame) -> np.ndarray:
        """``_extract_performance_context_values`` of every player row, as one array."""
        features = self._performance_features
        n_players = players.height
        if not n_players:
            return np.asarray([], dtype=np.float64)
        if (
            type(self)._extract_performance_context_values
            is not PlayerPerformanceRatingGenerator._extract_performance_context_values
        ):
            # A subclass reads a row's context its own way: each row through it.
            return np.asarray(
                [
                    self._extract_performance_context_values(row)
                    for row in players.iter_rows(named=True)
                ],
                dtype=np.float64,
            )
        values = np.empty((n_players, len(features)), dtype=np.float64)
        for index, feature in enumerate(features):
            if (
                feature in COMPUTED_PERFORMANCE_FEATURES
                or (self.opponent_context_entity and feature == "opponent_context_state")
                or (self.opponent_context_entity_2 and feature == "opponent_context_state_2")
            ):
                # Written by the kernel from rating or opponent context state before it is read.
                values[:, index] = math.nan
                continue
            if feature not in players.columns:
                raise ValueError(f"Missing performance feature {feature!r}")
            series = players.get_column(feature)
            if series.null_count():
                raise ValueError(f"performance feature {feature!r} contains null values")
            column = series.cast(pl.Float64).to_numpy()
            if not np.isfinite(column).all():
                raise ValueError(f"performance feature {feature!r} must be finite")
            values[:, index] = column
        return values

    def _future_ratings_encoded(self, match_df: pl.DataFrame) -> pl.DataFrame:
        self._array_player_state.validate()
        self._ensure_compiled_performance_predictor()

        cn = self.column_names
        state = self._array_player_state
        players, side_lengths = self._future_side_players(match_df)
        n_players = players.height
        fields = set(players.columns)
        side_starts = np.cumsum(side_lengths) - side_lengths
        side_match_indices = np.repeat(np.arange(match_df.height, dtype=np.int64), 2)
        match_ids = match_df.get_column(cn.match_id).to_list()
        side_match_ids = [match_ids[index] for index in side_match_indices.tolist()]
        side_team_ids = [
            team_id
            for pair in zip(
                match_df.get_column(cn.team_id).to_list(),
                match_df.get_column(f"{cn.team_id}_opponent").to_list(),
                strict=True,
            )
            for team_id in pair
        ]
        match_day_numbers = [int(day) for day in match_df.get_column("__day_number").to_list()]
        update_id_to_index: dict[Any, int] = {}
        match_update_values: list[int] = []
        for update_value in match_df.get_column(cn.update_match_id).to_list():
            if update_value not in update_id_to_index:
                update_id_to_index[update_value] = len(update_id_to_index)
            match_update_values.append(update_id_to_index[update_value])

        player_values = players.get_column(cn.player_id).to_list()
        league_column = self._start_population_column
        league_values = (
            players.get_column(league_column).to_list()
            if league_column in fields
            else [None] * n_players
        )
        prior_column = self._start_prior_column_name
        prior_values = (
            players.get_column(prior_column).to_list()
            if prior_column and prior_column in fields
            else None
        )
        new_start_priors: dict[int, float] = {}
        player_indices = np.empty(n_players, dtype=np.int64)
        track_current_league = self._current_league_start_population
        for position, (pid, league) in enumerate(zip(player_values, league_values, strict=True)):
            state_index = state.player_index(pid)
            if state_index is None:
                norm_league = self._normalize_start_population(league)
                offense_start, defense_start = self._league_default_start_ratings(norm_league)
                state_index = state.ensure_player(
                    pid,
                    offense_start,
                    None if track_current_league else league,
                    defense_start_rating=defense_start,
                )
                if prior_column:
                    prior = prior_values[position] if prior_values is not None else None
                    if prior is not None and math.isfinite(float(prior)):
                        new_start_priors[state_index] = float(prior)
            elif (
                not track_current_league
                and state.leagues[state_index] is None
                and league is not None
            ):
                state.leagues[state_index] = league
            player_indices[position] = state_index

        # This kernel serves hypothetical future fixtures only. Caller-supplied
        # outcomes must never become observations, including updates affecting
        # later fixtures in this batch.
        performance_values = np.full(n_players, math.nan, dtype=np.float64)
        performance_valid_values = np.zeros(n_players, dtype=np.bool_)
        if _SCALED_PPW in fields:
            projected_participation_values = self._future_float_values(players, _SCALED_PPW)
        elif cn.projected_participation_weight:
            projected_participation_values = self._future_float_values(
                players, cn.projected_participation_weight
            )
        else:
            projected_participation_values = np.ones(n_players, dtype=np.float64)
        # Future fixtures have no observed participation. Even a typed null
        # realized-weight column must not be consulted.
        participation_values = projected_participation_values.copy()
        if _SCALED_PDPW in fields:
            defense_weight_values = self._future_float_values(players, _SCALED_PDPW)
        elif cn.projected_defense_participation_weight:
            defense_weight_values = self._future_float_values(
                players, cn.projected_defense_participation_weight
            )
        else:
            defense_weight_values = participation_values.copy()
        defense_performance_values = np.full(n_players, math.nan, dtype=np.float64)
        defense_performance_valid_values = np.zeros(n_players, dtype=np.bool_)
        extra_rows = self._future_performance_context_values(players)
        if self.rating_reversion_enabled and n_players:
            period_values = players.get_column(self.rating_reversion_period_column).to_list()
            count_column = self.rating_reversion_count_column
            # A realized reversion count is historical evidence; future
            # inference never reads it, present or not.
            if self._rating_reversion_future_inference:
                rating_reversion_count_values = np.zeros(n_players, dtype=np.float64)
            elif count_column not in fields:
                raise ValueError(f"Missing rating reversion column: {count_column}")
            else:
                rating_reversion_count_values = self._future_float_values(players, count_column)
            if any(value is None for value in period_values):
                raise ValueError("rating reversion period values cannot be null")
            if (
                not np.isfinite(rating_reversion_count_values).all()
                or (rating_reversion_count_values < 0.0).any()
            ):
                raise ValueError("rating reversion count values must be finite and non-negative")
            rating_reversion_period_values = [
                self._encode_rating_reversion_period(value) for value in period_values
            ]
        else:
            rating_reversion_period_values = [0] * n_players
            rating_reversion_count_values = np.zeros(n_players, dtype=np.float64)
        if self.rating_transition_shift_column is not None:
            if n_players and self.rating_transition_shift_column not in fields:
                raise ValueError(
                    f"Missing rating transition column: {self.rating_transition_shift_column}"
                )
            rating_transition_values = (
                players.get_column(self.rating_transition_shift_column).to_list()
                if n_players
                else []
            )
        else:
            rating_transition_values = [None] * n_players

        reversion_state = self._ensure_array_period_reversion_state(
            self._array_player_state.off_rating.shape[0]
        )

        state_league_indices, row_league_indices, state_league_names, seed_kwargs = (
            self._resolve_state_league_seed_kwargs(state, league_values, track_current_league)
        )
        start_kwargs = self._encoded_kernel_start_rating_kwargs(state_league_names, fresh=False)
        future_priors = self._state_start_priors(state)
        for state_index, prior in new_start_priors.items():
            future_priors[state_index] = prior
        future_prior_kwargs = self._start_prior_kwargs(
            future_priors, state_league_names, fresh=False
        )
        start_pool = self._start_pool_arrays(
            state,
            state_league_names,
            future_prior_kwargs,
            start_kwargs,
            player_league_indices=state_league_indices if track_current_league else None,
        )
        kernel_result: HistoricalRatingKernelResult = self._run_historical_rating_kernel(
            compiled_predictor=self._compiled_performance_predictor,
            start_pool=start_pool,
            side_starts=np.asarray(side_starts, dtype=np.int64),
            side_lengths=np.asarray(side_lengths, dtype=np.int64),
            side_match_indices=np.asarray(side_match_indices, dtype=np.int64),
            match_day_numbers=np.asarray(match_day_numbers, dtype=np.int64),
            match_update_indices=np.asarray(match_update_values, dtype=np.int64),
            player_indices=np.asarray(player_indices, dtype=np.int64),
            player_league_indices=state_league_indices,
            **self._current_league_kernel_kwargs(row_league_indices, state_league_names),
            **seed_kwargs,
            **future_prior_kwargs,
            team_entity=self._team_entity_arrays(side_team_ids),
            defense_team_entity=self._team_entity_arrays(side_team_ids, "defense"),
            opponent_context_entity=self._opponent_context_entity_arrays(side_team_ids, False)
            if self.opponent_context_entity
            else None,
            opponent_context_entity_2=self._opponent_context_entity_2_arrays(side_team_ids, False)
            if self.opponent_context_entity_2
            else None,
            league_level=self._league_level_arrays(side_team_ids),
            performance=np.asarray(performance_values, dtype=np.float64),
            performance_valid=np.asarray(performance_valid_values, dtype=np.bool_),
            participation_weight=np.asarray(participation_values, dtype=np.float64),
            # Future rows carry no performance, so no update runs; the prior
            # strength still sets the pre-game precision a retention or period
            # reversion leaves, as it does for the same history row.
            offense_update_prior_strength=self._future_offense_update_prior(players),
            projected_participation_weight=np.asarray(
                projected_participation_values, dtype=np.float64
            ),
            projected_defense_weight=(
                np.asarray(defense_weight_values, dtype=np.float64)
                if self.defense_weighted_team_rating
                else None
            ),
            defense_weight=np.asarray(defense_weight_values, dtype=np.float64),
            defense_performance=np.asarray(defense_performance_values, dtype=np.float64),
            defense_performance_valid=np.asarray(defense_performance_valid_values, dtype=np.bool_),
            extra_values=np.asarray(extra_rows, dtype=np.float64),
            off_ratings=state.off_rating,
            def_ratings=state.def_rating,
            off_confidence=state.off_confidence,
            def_confidence=state.def_confidence,
            off_games=state.off_games,
            off_entry_weight=state.off_entry_weight,
            def_games=state.def_games,
            off_last_day=state.off_last_day,
            def_last_day=state.def_last_day,
            use_off_def_split=self.use_off_def_split,
            use_projected_participation_weight=bool(cn.projected_participation_weight),
            rating_change_multiplier_offense=self.rating_change_multiplier_offense,
            rating_change_multiplier_defense=self._defense_update_multiplier,
            min_rating_change_multiplier_ratio=self.min_rating_change_multiplier_ratio,
            arithmetic_log_step=self.arithmetic_log_step,
            start_newcomer_uncertainty=self.start_newcomer_uncertainty,
            confidence_value_denom=self.confidence_value_denom,
            confidence_weight=self.confidence_weight,
            confidence_max_days=float(self.confidence_max_days),
            confidence_days_ago_multiplier=float(self.confidence_days_ago_multiplier),
            confidence_max_sum=float(self.confidence_max_sum),
            **self._period_reversion_kernel_kwargs(
                reversion_state,
                np.asarray(rating_reversion_period_values, dtype=np.int64),
                np.asarray(rating_reversion_count_values, dtype=np.float64),
                self._encode_rating_transition_codes(rating_transition_values),
            ),
            **start_kwargs,
            **self._rating_update_propagation_kwargs(),
        )

        n_out = len(kernel_result.player_indices)
        output_players = np.asarray(kernel_result.player_indices).tolist()
        output_sides = np.asarray(kernel_result.team_side_indices[:n_out]).tolist()
        output_teams = [side_team_ids[side] for side in output_sides]
        for player_index, team_id in zip(output_players, output_teams, strict=True):
            state.most_recent_team_ids[player_index] = team_id

        def floats(values: np.ndarray) -> list[float]:
            return np.asarray(values[:n_out]).tolist()

        pre_off = floats(kernel_result.pre_off_ratings)
        pred_off = floats(kernel_result.predicted_offense)
        out = {
            cn.player_id: [state.ids[index] for index in output_players],
            cn.match_id: [side_match_ids[side] for side in output_sides],
            cn.team_id: output_teams,
            self.PLAYER_OFF_RATING_COL: pre_off,
            self.PLAYER_DEF_RATING_COL: floats(kernel_result.pre_def_ratings),
            self.PLAYER_PRED_OFF_PERF_COL: pred_off,
            self.PLAYER_PRED_DEF_PERF_COL: floats(kernel_result.predicted_defense),
            self.PLAYER_RATING_COL: list(pre_off),
            self.PLAYER_PRED_PERF_COL: list(pred_off),
        }
        if self.PLAYER_OFF_CONFIDENCE_COL in self._requested_output_columns():
            out[self.PLAYER_OFF_CONFIDENCE_COL] = floats(kernel_result.pre_off_confidence)
        for col in getattr(self, "extra_granularity", []):
            if col in match_df.columns:
                match_values = match_df.get_column(col).to_list()
                out[col] = [match_values[side // 2] for side in output_sides]

        return pl.DataFrame(out, strict=False)

    def _sync_start_generator_from_array_state(self) -> None:
        self._sync_one_start_generator_from_array_state(
            self.start_rating_generator,
            ratings=self._array_player_state.off_rating,
            last_days=self._array_player_state.off_last_day,
        )
        self._sync_one_start_generator_from_array_state(
            self.defense_start_rating_generator,
            ratings=self._array_player_state.def_rating,
            last_days=self._array_player_state.def_last_day,
        )

    def _sync_one_start_generator_from_array_state(
        self,
        generator: StartRatingGenerator,
        *,
        ratings: np.ndarray,
        last_days: np.ndarray,
    ) -> None:
        generator._league_to_last_day_number = {}
        generator._league_to_player_ids = {}
        generator._league_player_ratings = {}
        generator._player_to_league = {}
        generator._league_to_player_index = {}
        generator._start_rating_cache = {}
        for index, player_id in enumerate(self._array_player_state.ids):
            league = self._array_player_state.leagues[index]
            last_day = int(last_days[index])
            if last_day < 0:
                continue
            league_ratings = generator._league_player_ratings.setdefault(league, [])
            league_ids = generator._league_to_player_ids.setdefault(league, [])
            league_days = generator._league_to_last_day_number.setdefault(league, [])
            league_index = generator._league_to_player_index.setdefault(league, {})
            league_index[player_id] = len(league_ids)
            league_ids.append(player_id)
            league_days.append(last_day)
            league_ratings.append(float(ratings[index]))
            generator._player_to_league[player_id] = league

    def _league_default_start_ratings(self, league: Any) -> tuple[float, float]:
        """A new entity's seed, exactly as a fresh fit encodes it: its
        population's calibrated league start. The kernel starts the entity
        from the day-start pool and keeps this seed only while that pool holds
        no entity of the population, so continued and future transforms start
        same-day newcomers identically to history."""
        return tuple(
            float(generator.league_ratings.get(league, generator.default_start_rating))
            for generator in (
                self.start_rating_generator,
                self.defense_start_rating_generator,
            )
        )

    def _sync_array_ratings_to_public(self) -> None:
        self._player_off_ratings, self._player_def_ratings = (  # type: ignore[assignment]
            ArrayRatingMapping(self._array_player_state, use_defense_rating=False),
            ArrayRatingMapping(self._array_player_state, use_defense_rating=True),
        )

    def known_player_ids(self) -> frozenset[str]:
        """Return fitted identifiers under the same canonical lookup contract as inference."""
        self._array_player_state.validate()
        if self._feature_history_end is not None and not self._array_player_state.ids:
            raise ValueError(
                "Persisted player rating state is missing its fitted historical population"
            )
        return self._array_player_state.known_player_ids()

    @to_polars
    @nw.narwhalify
    def _fit_transform(
        self,
        df: IntoFrameT,
        column_names: ColumnNames | None = None,
    ) -> DataFrame | IntoFrameT:
        return self._fit_history(
            df,
            column_names=column_names,
        )

    def _fit_history(
        self,
        df: IntoFrameT,
        *,
        column_names: ColumnNames | None,
    ) -> DataFrame | IntoFrameT:
        pl_df = self._as_polars(df)
        df = nw.from_native(pl_df)

        self.column_names = column_names if column_names else self.column_names
        self._require_calibration_state()
        self.validate_projected_exposure(pl_df)

        assert self.performance_column in df.columns, (
            f"{self.performance_column} not in df. PlayerPerformanceRatingGenerator expects "
            "raw performance values in performance_column."
        )

        if self.column_names.league:
            self.league_identifier = LeagueIdentifer2(column_names=self.column_names)

        self._validate_performance_features(
            df.to_native() if df.implementation.is_polars() else df.to_polars().to_native()
        )
        self._ensure_compiled_performance_predictor()

        pl_df = df.to_native() if df.implementation.is_polars() else df.to_polars().to_native()
        fresh_state = not self._array_player_state.ids
        pl_df = self._prepare_causal_flag_performance_mapping(pl_df, fresh_state=fresh_state)
        result = self._historical_transform(pl_df)
        self._record_flag_unflagged_games(pl_df)
        result = self._with_expectation_level_offset(result, learn=True, fresh=fresh_state)
        performance_output = self._suffix(str(RatingUnknownFeatures.PERFORMANCE))
        if performance_output in self.non_predictor_features_out:
            result = result.with_columns(pl.col(self.performance_column).alias(performance_output))
        result = self._with_calibration_evidence_flag(result, future=False)
        return result

    @to_polars
    @nw.narwhalify
    def _transform_future(self, df: IntoFrameT) -> IntoFrameT:
        pl_df = self._as_polars(df)
        self._require_calibration_state()
        if (
            first := _history_dates(pl_df, self.column_names.start_date).min()
        ) is not None and first <= self.history_admissibility.available_after_ns:
            raise FeatureEvidenceCutoffError(
                "Future requests must be strictly after learned calibration evidence and selected-model evidence"
            )
        self.validate_projected_exposure(pl_df)
        # Observations an unobserved future event cannot have are read as
        # missing, whatever a caller supplies; supplied values pass through.
        unobserved = self._future_unobserved_feature_columns()
        supplied = [column for column in unobserved if column in pl_df.columns]
        request = pl_df
        pl_df = self._with_computed_feature_columns(
            pl_df.with_columns(
                pl.lit(None, dtype=pl.Float64).alias(column) for column in unobserved
            )
        )
        self._validate_performance_features(pl_df)
        self.known_player_ids()
        self._ensure_compiled_performance_predictor()
        result = self._future_transform(pl_df)
        if added := [column for column in unobserved if column not in supplied]:
            result = result.drop(added)
        result = self._with_expectation_level_offset(result, learn=False, fresh=False)
        if supplied:
            if result.height != request.height:
                raise RuntimeError("Future rating output must keep one row per request row")
            result = result.with_columns(request.get_column(column) for column in supplied)
        result = self._with_calibration_evidence_flag(result, future=True)
        return result

    def _refresh_compiled_performance_predictor(self) -> None:
        self._compiled_performance_predictor = CompiledPerformancePredictor.from_predictor(
            self._performance_predictor,
            self._performance_features,
        )

    def _ensure_compiled_performance_predictor(self) -> None:
        if self._compiled_performance_predictor is None:
            raise ValueError(
                "Persisted rating state is missing its fitted compiled performance predictor; rebuild fitted state"
            )
        self._compiled_performance_predictor.validate(
            self._performance_predictor, self._performance_features
        )

    def _fixed_offset_terms(self) -> dict[str, float]:
        """Row-column terms of the predictor that calibration does not fit."""
        predictor = self._performance_predictor
        return {
            feature: coefficient
            for feature, coefficient in predictor.coefficients.items()
            if feature in self.context_feature_columns and feature not in predictor.fit_features
        }

    def _subtract_fixed_offsets(self, frame: pl.DataFrame) -> pl.DataFrame:
        terms = self._fixed_offset_terms()
        if not terms:
            raise ValueError(
                "calibrate_offset_residual needs a fixed context term in performance_coefficients"
            )
        if self._performance_predictor.target_model_name != "linear":
            raise ValueError(
                "calibrate_offset_residual is defined for the linear target model only"
            )
        offset = sum(
            (pl.col(feature) * coefficient for feature, coefficient in terms.items()),
            pl.lit(0.0),
        )
        return frame.with_columns(pl.col(self.performance_column) - offset)

    def _validate_predictor_target(self, df: nw.DataFrame) -> None:
        perf = df[self.performance_column]
        finite_perf = perf.filter(perf.is_finite())
        if len(finite_perf) == 0:
            return
        if (
            self.use_off_def_split
            and not self.defense_performance_column
            and self._performance_predictor.selected_target_model
            in ("log", "log1p", "zero_inflated_log1p")
        ):
            # The default defense target mirrors the opponent's performance as
            # 1 - performance: exact for a unit-interval target (logit(1 - p) =
            # -logit(p)), meaningless for a count or rate.
            raise ValueError(
                f"A {self._performance_predictor.selected_target_model} target with "
                "use_off_def_split needs a defense_performance_column (the performance "
                "the defense allows)"
            )
        log_rating_terms = sorted(
            feature for feature in self._performance_features if feature in _LOG_RATING_TERMS
        )
        if log_rating_terms and self._performance_predictor.selected_target_model != "linear":
            # A non-linear target's ratings already live on its score scale and
            # may be negative; their log is not a rate.
            raise ValueError(
                f"{log_rating_terms} take the log of ratings that a "
                f"{self._performance_predictor.selected_target_model} target learns on "
                "its score scale; use the plain rating terms"
            )
        if self._performance_predictor.sigmoid and (
            finite_perf.max() > 1.02 or finite_perf.min() < -0.02
        ):
            raise ValueError("logistic performance target model requires target between 0 and 1")
        if getattr(self._performance_predictor, "requires_centered_target_mean", False):
            mean_val = float(finite_perf.mean())
            if mean_val < 0.42 or mean_val > 0.58:
                raise ValueError(
                    f"Mean {self.performance_column} must be between 0.42 and 0.58. "
                    "Either transform it manually or use a non-logistic target model"
                )

    def _future_unobserved_feature_columns(self) -> tuple[str, ...]:
        """Performance feature columns an unobserved future event may omit (read as missing)."""
        return ()

    def _validate_performance_features(self, df: pl.DataFrame) -> None:
        # Computed terms are written by the kernels, never read from a column.
        columns = [f for f in self._performance_features if f not in COMPUTED_PERFORMANCE_FEATURES]
        if self.opponent_context_entity:
            columns = [f for f in columns if f != "opponent_context_state"]
        if self.opponent_context_entity_2:
            columns = [f for f in columns if f != "opponent_context_state_2"]
        missing = [feature for feature in columns if feature not in df.columns]
        if missing:
            raise ValueError(f"Missing performance coefficient feature columns: {missing}")
        for feature in columns:
            try:
                df.select(pl.col(feature).cast(pl.Float64, strict=True))
            except Exception as exc:
                raise ValueError(
                    f"performance coefficient feature column '{feature}' must be numeric or boolean"
                ) from exc

    def validate_projected_exposure(self, frame: pl.DataFrame) -> None:
        """Declared prediction-time exposure is factual context, never an outcome fallback."""
        for column in (
            self.column_names.projected_participation_weight,
            self.column_names.projected_defense_participation_weight,
        ):
            if not column:
                continue
            if column not in frame.columns:
                raise ValueError(
                    f"Declared projected exposure {column!r} is missing; supply actual pregame predictions"
                )
            try:
                values = frame[column].cast(pl.Float64, strict=True)
            except Exception as exc:
                raise ValueError(f"Declared projected exposure {column!r} must be numeric") from exc
            if values.null_count() or (~values.is_finite()).any() or (values < 0).any():
                raise ValueError(
                    f"Declared projected exposure {column!r} must be known, finite and non-negative"
                )

    def _extract_performance_context(self, source: Mapping[str, Any] | None) -> dict[str, float]:
        source = source or {}
        context: dict[str, float] = {}
        for feature in self._performance_features:
            if feature not in source:
                raise ValueError(f"Missing performance feature {feature!r}")
            value = source[feature]
            if value is None:
                raise ValueError(f"performance feature {feature!r} contains null values")
            if isinstance(value, bool):
                context[feature] = 1.0 if value else 0.0
                continue
            numeric_value = float(value)
            if not math.isfinite(numeric_value):
                raise ValueError(f"performance feature {feature!r} must be finite")
            context[feature] = numeric_value
        return context

    def _extract_performance_context_values(self, source: Mapping[str, Any] | None) -> np.ndarray:
        source = source or {}
        values = np.empty(len(self._performance_features), dtype=np.float64)
        for index, feature in enumerate(self._performance_features):
            if feature in COMPUTED_PERFORMANCE_FEATURES:
                # Written by the kernel from the rating state before it is read.
                values[index] = math.nan
                continue
            if self.opponent_context_entity and feature == "opponent_context_state":
                # Written by the kernel from the opponent context state before it is read.
                values[index] = math.nan
                continue
            if self.opponent_context_entity_2 and feature == "opponent_context_state_2":
                values[index] = math.nan
                continue
            if feature not in source:
                raise ValueError(f"Missing performance feature {feature!r}")
            value = source[feature]
            if value is None:
                raise ValueError(f"performance feature {feature!r} contains null values")
            if isinstance(value, bool):
                values[index] = 1.0 if value else 0.0
                continue
            numeric_value = float(value)
            if not math.isfinite(numeric_value):
                raise ValueError(f"performance feature {feature!r} must be finite")
            values[index] = numeric_value
        return values

    def _record_prediction_sample(
        self,
        *,
        features: dict[str, float],
        prediction: float,
        target: float | None,
        weight: float | None = 1.0,
    ) -> None:
        if not self._collect_prediction_samples or target is None:
            return
        target_value = float(target)
        sample_weight = 1.0 if weight is None else float(weight)
        if (
            not math.isfinite(target_value)
            or not math.isfinite(sample_weight)
            or sample_weight <= 0
        ):
            return
        self._prediction_samples.append(
            PredictedPerformanceSample(
                features=dict(features),
                prediction=float(prediction),
                target=target_value,
                weight=sample_weight,
            )
        )

    def _predict_performance_for_view(
        self,
        player: _PreMatchPlayerView,
        player_rating_value: float,
        opponent_team: _PreMatchTeamView,
        team: _PreMatchTeamView,
        record_sample: bool = False,
    ) -> float:
        should_record_sample = (
            record_sample
            and self._prediction_sample_target == "offense"
            and self._collect_prediction_samples
        )
        if not should_record_sample:
            if self._compiled_performance_predictor is None:
                raise ValueError(
                    "Persisted rating state is missing its fitted compiled performance predictor"
                )
            team_rating_value = self._weighted_team_rating(
                team,
                player.match_performance.team_players_playing_time,
            )
            opponent_rating_value = self._weighted_team_rating(
                opponent_team,
                player.match_performance.opponent_players_playing_time,
            )
            extra_values = self._extract_performance_context_values(player.other)
            return self._compiled_performance_predictor.predict(
                player_rating_value=float(player_rating_value),
                team_rating_value=float(team_rating_value),
                opponent_rating_value=float(opponent_rating_value),
                extra_values=extra_values,
            )

        features = self._build_performance_features(
            player=player,
            player_rating_value=player_rating_value,
            opponent_team=opponent_team,
            team=team,
        )
        prediction = float(self._performance_predictor.predict(features))
        if should_record_sample:
            self._record_prediction_sample(
                features=features,
                prediction=prediction,
                target=player.match_performance.performance_value,
                weight=player.match_performance.participation_weight,
            )
        return prediction

    def _build_performance_features(
        self,
        player: _PreMatchPlayerView,
        player_rating_value: float,
        opponent_team: _PreMatchTeamView,
        team: _PreMatchTeamView,
    ) -> dict[str, float]:
        team_rating_value = self._weighted_team_rating(
            team,
            player.match_performance.team_players_playing_time,
        )
        opponent_rating_value = self._weighted_team_rating(
            opponent_team,
            player.match_performance.opponent_players_playing_time,
        )
        rating_mean = 0.5 * player_rating_value + 0.5 * opponent_rating_value
        reference_rating = self._performance_predictor.reference_rating
        team_rating_diff = team_rating_value - opponent_rating_value

        features = {
            "player_rating": float(player_rating_value),
            "log_player_rating": _safe_log_rating(player_rating_value),
            "team_rating": float(team_rating_value),
            "log_team_rating": _safe_log_rating(team_rating_value),
            "opponent_team_rating": float(opponent_rating_value),
            "log_opponent_team_rating": _safe_log_rating(opponent_rating_value),
            "opponent_rating": float(opponent_rating_value),
            "log_opponent_rating": _safe_log_rating(opponent_rating_value),
            "rating_difference": float(player_rating_value - opponent_rating_value),
            "rating_diff_team_from_entity": float(team_rating_value - player_rating_value),
            "team_rating_diff": float(team_rating_diff),
            "team_rating_difference": float(team_rating_diff),
            "rating_mean": float(rating_mean),
            "log_rating_mean": _safe_log_rating(rating_mean),
            "rating_over_reference": float(player_rating_value - reference_rating),
            "rating_mean_over_reference": float(rating_mean - reference_rating),
        }
        features.update(self._extract_performance_context(player.other))
        if getattr(self, "opponent_context_terms", False):
            for name in self._performance_predictor.coefficients:
                if name.startswith("opponent_team_rating*"):
                    features[name] = (
                        float(opponent_rating_value)
                        * features[name[len("opponent_team_rating*") :]]
                    )
        return features

    @staticmethod
    def _weighted_team_rating(
        team: _PreMatchTeamView,
        playing_time: Mapping[str, float] | None,
    ) -> float:
        if not playing_time or not isinstance(playing_time, dict):
            return float(team.rating_value)

        weighted_rating = 0.0
        total_weight = 0.0
        for player in team.players:
            key = str(player.id)
            if key not in playing_time:
                continue
            weight = float(playing_time[key])
            weighted_rating += float(player.rating_value) * weight
            total_weight += weight
        if total_weight <= 0:
            return float(team.rating_value)
        return weighted_rating / total_weight

    def _prepare_rating_start_values(self, df: nw.DataFrame) -> None:
        if self.start_league_ratings or self.start_defense_league_ratings:
            self._set_explicit_default_start_reference()
            return

        pl_df = df.to_native() if df.implementation.is_polars() else df.to_polars().to_native()
        if self.performance_column not in pl_df.columns:
            return

        valid = pl_df.filter(pl.col(self.performance_column).is_finite())
        if valid.is_empty():
            return

        overall_mean = self._prepare_start_generator_values(
            valid,
            performance_column=self.performance_column,
            generator=self.start_rating_generator,
        )
        self._performance_predictor.reference_rating = overall_mean

        if self.use_off_def_split and self.defense_performance_column:
            self._prepare_start_generator_values(
                pl_df.filter(pl.col(self.defense_performance_column).is_finite()),
                performance_column=self.defense_performance_column,
                generator=self.defense_start_rating_generator,
            )
        else:
            self.defense_start_rating_generator.default_start_rating = overall_mean
            self.defense_start_rating_generator.league_ratings = dict(
                self.start_rating_generator.league_ratings
            )

    def _prepare_start_generator_values(
        self,
        valid: pl.DataFrame,
        *,
        performance_column: str,
        generator: StartRatingGenerator,
    ) -> float:
        if valid.is_empty():
            raise ValueError(
                f"Cannot fit start ratings without finite {performance_column!r} values"
            )
        # Ratings live on the score scale: a start is the target mean mapped
        # through the target model's link (identity for a linear target).
        overall_mean = self._start_score(
            float(np.mean(valid[performance_column].to_numpy())), valid.height
        )
        generator.default_start_rating = overall_mean
        start_population = self._start_population_column
        if start_population and start_population in valid.columns:
            # Polars' parallel reductions partition by its process-wide pool.
            # Reduce each canonically ordered population with NumPy instead.
            populations = valid.partition_by(start_population, maintain_order=True)
            generator.league_ratings = {
                self._normalize_start_population(
                    population[start_population][0]
                ): self._start_score(
                    float(np.mean(population[performance_column].to_numpy())), population.height
                )
                for population in populations
            }
        else:
            generator.league_ratings = {None: overall_mean}
        return overall_mean

    def _start_score(self, mean: float, rows: int) -> float:
        """The link of a population's target mean.

        A logit or log of a mean on the boundary (a population that never
        scores) is infinite; the mean is held half an observation inside it
        (the continuity correction 1 / (2 * rows)).
        """
        target_model = self._performance_predictor.selected_target_model
        half_observation = 0.5 / max(rows, 1)
        if target_model == "logistic":
            mean = min(max(mean, half_observation), 1.0 - half_observation)
        elif target_model == "log":
            mean = max(mean, half_observation)
        return self._performance_predictor.target_model.link(mean)

    def _set_explicit_default_start_reference(self) -> None:
        default_start = None
        if self.start_league_ratings:
            league_values = list(self.start_league_ratings.values())
            default_start = sum(league_values) / len(league_values)
        if default_start is None:
            return
        self.start_rating_generator.default_start_rating = float(default_start)
        self._performance_predictor.reference_rating = float(default_start)
        defense_default = None
        if self.start_defense_league_ratings:
            defense_values = list(self.start_defense_league_ratings.values())
            defense_default = sum(defense_values) / len(defense_values)
        if defense_default is None:
            defense_default = default_start
        self.defense_start_rating_generator.default_start_rating = float(defense_default)


class StagedPlayerPerformanceRatingGenerator(PlayerPerformanceRatingGenerator):
    """Update one player state from pre-match and post-match observations.

    The primary ``performance_column`` fits the unanchored pre-match predictor.
    After that prediction is emitted, ``anchor_performance_column`` projects the
    same contributor state to the nearest absolute-probability tolerance
    boundary.  The post-match player performance then applies the ordinary
    confidence-weighted update to that anchored state.  Historical hot-loop
    execution is entirely array based and Numba compiled.  ``future_transform``
    only emits the unobserved primary prediction and never mutates fitted state.
    """

    @property
    def history_validation_contract(self) -> FeatureHistoryContract | None:
        primary = super().history_validation_contract
        if primary is None:
            return None
        # Staged observations update history only after the primary prediction,
        # so they are not context for an unobserved future event. A staged
        # column the primary predictor also reads (e.g. a home indicator that is
        # both a market input and a prediction term) stays future-required.
        predictor_terms = set(self.performance_predictor.coefficients)
        staged = (
            self.anchor_performance_column,
            self.anchor_update_weight_column,
            *self.anchor_market_columns,
            self.post_match_performance_column,
            self.post_match_participation_weight_column,
        )
        completed = tuple(
            dict.fromkeys(
                (
                    *primary.historical_only_columns,
                    *(column for column in staged if column not in predictor_terms),
                )
            )
        )
        # The closing market is one joint fact: complete 1X2 and over/under
        # distributions with a positive total line.
        historical = set(completed)
        groups = tuple(
            group
            for group in (
                (
                    self.anchor_market_home_probability_column,
                    self.anchor_market_draw_probability_column,
                    self.anchor_market_away_probability_column,
                ),
                (
                    self.anchor_market_over_probability_column,
                    self.anchor_market_under_probability_column,
                ),
            )
            if all(column is not None and column in historical for column in group)
        )
        positive = tuple(
            column
            for column in (self.anchor_market_total_line_column,)
            if column is not None and column in historical
        )
        return replace(
            primary,
            historical_only_columns=completed,
            future_required_columns=tuple(
                column for column in primary.future_required_columns if column not in completed
            ),
            historical_probability_groups=groups,
            historical_positive_columns=positive,
        )

    def __init__(
        self,
        *,
        anchor_performance_column: str,
        anchor_update_weight_column: str,
        anchor_rating_change_multiplier: float = 1.0,
        anchor_probability_tolerance: float | None = None,
        anchor_tolerance: float | None = None,
        anchor_projection: Literal[
            "probability_difference",
            "linear_team_pair",
            "linear_entity",
            "linear_offense_defense_pair",
            "goal_market_offense_defense_pair",
        ] = "probability_difference",
        anchor_market_home_probability_column: str | None = None,
        anchor_market_draw_probability_column: str | None = None,
        anchor_market_away_probability_column: str | None = None,
        anchor_market_over_probability_column: str | None = None,
        anchor_market_under_probability_column: str | None = None,
        anchor_market_total_line_column: str | None = None,
        anchor_market_home_indicator_column: str | None = None,
        anchor_score_correlation: float = 0.0,
        post_match_performance_column: str,
        post_match_participation_weight_column: str,
        post_match_performance_predictor: (
            PerformancePredictor | Literal["difference", "mean", "ignore_opponent"] | None
        ) = None,
        post_match_performance_coefficients: Mapping[str, float] | None = None,
        post_match_intercept: float = 0.0,
        post_match_reference_rating: float = 0.5,
        post_match_target_model: str = "linear",
        post_match_sigmoid: bool = False,
        post_match_share_primary_predictor: bool = False,
        **kwargs: Any,
    ):
        if kwargs.get("arithmetic_log_step") or kwargs.get("start_newcomer_uncertainty"):
            raise ValueError(
                "The staged rating kernel does not support arithmetic_log_step "
                "or start_newcomer_uncertainty"
            )
        if kwargs.get("start_population_follows_current_league"):
            raise ValueError(
                "The staged rating kernel does not support start_population_follows_current_league"
            )
        if not anchor_performance_column:
            raise ValueError("anchor_performance_column is required")
        if not anchor_update_weight_column:
            raise ValueError("anchor_update_weight_column is required")
        if (
            not math.isfinite(anchor_rating_change_multiplier)
            or anchor_rating_change_multiplier < 0.0
        ):
            raise ValueError("anchor_rating_change_multiplier must be finite and non-negative")
        if (anchor_probability_tolerance is None) == (anchor_tolerance is None):
            raise ValueError(
                "Provide exactly one of anchor_probability_tolerance or anchor_tolerance"
            )
        if anchor_projection == "probability_difference":
            if anchor_probability_tolerance is None:
                raise ValueError(
                    "probability_difference anchors require anchor_probability_tolerance"
                )
            if not 0.0 <= anchor_probability_tolerance < 1.0:
                raise ValueError("anchor_probability_tolerance must be in [0, 1)")
            resolved_anchor_tolerance = float(anchor_probability_tolerance)
            anchor_projection_mode = 0
        elif anchor_projection == "linear_team_pair":
            if anchor_tolerance is None:
                raise ValueError("linear_team_pair anchors require anchor_tolerance")
            if anchor_tolerance < 0.0:
                raise ValueError("anchor_tolerance must be non-negative")
            resolved_anchor_tolerance = float(anchor_tolerance)
            anchor_projection_mode = 1
        elif anchor_projection == "linear_entity":
            if anchor_tolerance is None:
                raise ValueError("linear_entity anchors require anchor_tolerance")
            if anchor_tolerance < 0.0:
                raise ValueError("Linear anchor tolerance must be non-negative")
            resolved_anchor_tolerance = float(anchor_tolerance)
            anchor_projection_mode = 2
        elif anchor_projection == "linear_offense_defense_pair":
            if anchor_tolerance is None:
                raise ValueError("linear_offense_defense_pair anchors require anchor_tolerance")
            if anchor_tolerance < 0.0:
                raise ValueError("anchor_tolerance must be non-negative")
            resolved_anchor_tolerance = float(anchor_tolerance)
            anchor_projection_mode = 3
        elif anchor_projection == "goal_market_offense_defense_pair":
            if anchor_tolerance is None:
                raise ValueError(
                    "goal_market_offense_defense_pair anchors require anchor_tolerance"
                )
            if anchor_tolerance < 0.0:
                raise ValueError("anchor_tolerance must be non-negative")
            market_columns = (
                anchor_market_home_probability_column,
                anchor_market_draw_probability_column,
                anchor_market_away_probability_column,
                anchor_market_over_probability_column,
                anchor_market_under_probability_column,
                anchor_market_total_line_column,
                anchor_market_home_indicator_column,
            )
            if any(not column for column in market_columns):
                raise ValueError(
                    "goal_market_offense_defense_pair requires complete 1X2, O/U, line, and home-side columns"
                )
            if (
                not math.isfinite(anchor_score_correlation)
                or not -0.25 <= anchor_score_correlation <= 0.25
            ):
                raise ValueError("anchor_score_correlation must be finite and in [-0.25, 0.25]")
            resolved_anchor_tolerance = float(anchor_tolerance)
            anchor_projection_mode = 4
        else:
            raise ValueError(f"Unsupported anchor_projection: {anchor_projection!r}")
        if not post_match_performance_column:
            raise ValueError("post_match_performance_column is required")
        if not post_match_participation_weight_column:
            raise ValueError("post_match_participation_weight_column is required")
        self.anchor_performance_column = anchor_performance_column
        self.anchor_update_weight_column = anchor_update_weight_column
        self.anchor_rating_change_multiplier = float(anchor_rating_change_multiplier)
        self.anchor_probability_tolerance = anchor_probability_tolerance
        self.anchor_tolerance = resolved_anchor_tolerance
        self.anchor_projection = anchor_projection
        self._anchor_projection_mode = anchor_projection_mode
        self._anchor_updates_enabled = True
        self.anchor_market_home_probability_column = anchor_market_home_probability_column
        self.anchor_market_draw_probability_column = anchor_market_draw_probability_column
        self.anchor_market_away_probability_column = anchor_market_away_probability_column
        self.anchor_market_over_probability_column = anchor_market_over_probability_column
        self.anchor_market_under_probability_column = anchor_market_under_probability_column
        self.anchor_market_total_line_column = anchor_market_total_line_column
        self.anchor_market_columns = tuple(
            column
            for column in (
                anchor_market_home_probability_column,
                anchor_market_draw_probability_column,
                anchor_market_away_probability_column,
                anchor_market_over_probability_column,
                anchor_market_under_probability_column,
                anchor_market_total_line_column,
                anchor_market_home_indicator_column,
            )
            if column is not None
        )
        self.anchor_score_correlation = float(anchor_score_correlation)
        self.post_match_performance_column = post_match_performance_column
        self.post_match_participation_weight_column = post_match_participation_weight_column
        self.post_match_share_primary_predictor = bool(post_match_share_primary_predictor)
        self._post_match_performance_predictor = create_performance_predictor(
            post_match_performance_predictor,
            performance_coefficients=post_match_performance_coefficients,
            intercept=post_match_intercept,
            reference_rating=post_match_reference_rating,
            target_model=post_match_target_model,
            sigmoid=post_match_sigmoid,
            requires_centered_target_mean=False,
            fit_intercept=False,
        )
        self._compiled_post_match_performance_predictor: CompiledPerformancePredictor | None = None
        self._initializing_staged_predictor = True
        if kwargs.get("offense_update_prior_strength"):
            raise ValueError("Staged ratings apply the confidence-scheduled update only")
        if kwargs.get("rating_mean_adjustment_enabled"):
            raise ValueError("Staged ratings do not support the population-mean anchor")
        if set(kwargs.get("performance_coefficients") or {}) & COMPUTED_PERFORMANCE_FEATURES:
            raise ValueError("Staged ratings do not compute teammate terms")
        super().__init__(**kwargs)
        staged_features = [
            self.anchor_performance_column,
            self.anchor_update_weight_column,
            *self.anchor_market_columns,
            self.post_match_performance_column,
            self.post_match_participation_weight_column,
            *[
                feature
                for feature in self._post_match_performance_predictor.coefficients
                if feature not in _BUILT_IN_PERFORMANCE_FEATURES
            ],
        ]
        for feature in staged_features:
            if feature not in self._performance_features:
                self._performance_features.append(feature)
        self._initializing_staged_predictor = False
        self._refresh_compiled_performance_predictor()

    @property
    def anchor_probability_tolerance(self) -> float | None:
        return self._anchor_probability_tolerance

    @anchor_probability_tolerance.setter
    def anchor_probability_tolerance(self, value: float | None) -> None:
        if value is not None and not 0.0 <= value < 1.0:
            raise ValueError("anchor_probability_tolerance must be in [0, 1)")
        self._anchor_probability_tolerance = value
        if value is not None:
            self.anchor_tolerance = float(value)

    @property
    def validation_performance_column(self) -> str:
        return self.anchor_performance_column

    def coefficient_fit_generator(self) -> StagedPlayerPerformanceRatingGenerator:
        """Return an unanchored first-pass clone for predictor coefficient fitting."""
        generator = copy.deepcopy(self)
        generator._anchor_updates_enabled = False
        return generator

    def _replayed_defense_term_values(self, prepared_input: EncodedPredictionSampleInput) -> None:
        """The staged kernel scores both sides with one prediction: one population, no gap."""
        return None

    def _build_replayed_loss_context(
        self,
        prepared_input: EncodedPredictionSampleInput,
        loss_name: str,
    ) -> ReplayedLossContext | None:
        return None

    @to_polars
    @nw.narwhalify
    def anchored_future_transform(
        self,
        df: IntoFrameT,
        *,
        fit_anchor_score_correlation: bool = False,
    ) -> IntoFrameT:
        """Project fully to observed anchors without mutating fitted state.

        This is the pre-event serving counterpart to the staged historical
        transition. Outcome columns must be absent/null with zero post-match
        weight. The fitted transition multiplier controls how much settled
        evidence persists into future events; a request-local observed anchor
        is instead applied completely to the copied state.
        """

        df, was_lazy = collect_lazy_input(df)
        pl_df = self._as_polars(df)
        post_weight = self.post_match_participation_weight_column
        post_performance = self.post_match_performance_column
        if post_weight not in pl_df.columns or post_performance not in pl_df.columns:
            raise ValueError(
                "anchored_future_transform requires explicit null outcome and zero post-match weight"
            )
        invalid_outcome = pl_df.filter(
            pl.col(post_performance).is_not_null()
            | pl.col(post_weight).is_null()
            | (pl.col(post_weight) != 0.0)
        )
        if invalid_outcome.height:
            raise ValueError(
                "anchored_future_transform forbids outcomes and non-zero post-match weights"
            )
        anchored = copy.deepcopy(self)
        anchored.anchor_rating_change_multiplier = 1.0
        if fit_anchor_score_correlation:
            if anchored.anchor_projection != "goal_market_offense_defense_pair":
                raise ValueError("fit_anchor_score_correlation requires goal-market anchoring")
            anchored.anchor_score_correlation = math.nan
        anchored._validate_performance_features(pl_df)
        anchored._refresh_compiled_performance_predictor()
        anchored._historical_transform(pl_df)
        anchored._refresh_compiled_performance_predictor()
        result = anchored._future_transform(pl_df)
        return restore_lazy_output(result, was_lazy)

    def _refresh_compiled_performance_predictor(self) -> None:
        super()._refresh_compiled_performance_predictor()
        if hasattr(self, "_post_match_performance_predictor") and not getattr(
            self, "_initializing_staged_predictor", False
        ):
            if self.post_match_share_primary_predictor:
                self._post_match_performance_predictor = copy.deepcopy(self._performance_predictor)
            self._compiled_post_match_performance_predictor = (
                CompiledPerformancePredictor.from_predictor(
                    self._post_match_performance_predictor,
                    self._performance_features,
                )
            )

    def _future_unobserved_feature_columns(self) -> tuple[str, ...]:
        # Staged observations that are not pre-match predictor terms do not
        # exist yet for a future event; the kernel reads them as missing.
        contract = self.history_validation_contract
        return () if contract is None else tuple(contract.historical_only_columns)

    def _extract_performance_context_values(self, source: Mapping[str, Any] | None) -> np.ndarray:
        values = dict(source or {})
        if values.get(self.anchor_performance_column) is None:
            values[self.anchor_performance_column] = math.nan
        if values.get(self.anchor_update_weight_column) is None:
            values[self.anchor_update_weight_column] = 0.0
        if values.get(self.post_match_performance_column) is None:
            values[self.post_match_performance_column] = math.nan
        if values.get(self.post_match_participation_weight_column) is None:
            values[self.post_match_participation_weight_column] = 0.0
        for feature in self.anchor_market_columns:
            if values.get(feature) is None:
                values[feature] = math.nan
        result = np.empty(len(self._performance_features), dtype=np.float64)
        for index, feature in enumerate(self._performance_features):
            if feature not in values:
                raise ValueError(f"Missing performance feature {feature!r}")
            value = values[feature]
            if value is None:
                raise ValueError(f"performance feature {feature!r} contains null values")
            numeric = 1.0 if value is True else 0.0 if value is False else float(value)
            if not math.isfinite(numeric) and feature not in {
                self.anchor_performance_column,
                self.post_match_performance_column,
                *self.anchor_market_columns,
            }:
                raise ValueError(f"performance feature {feature!r} must be finite")
            result[index] = numeric
        return result

    def _encoded_performance_feature_value(self, feature: str, value: Any) -> float:
        if value is None:
            if feature in {
                self.anchor_performance_column,
                self.post_match_performance_column,
                *self.anchor_market_columns,
            }:
                return math.nan
            if feature in {
                self.anchor_update_weight_column,
                self.post_match_participation_weight_column,
            }:
                return 0.0
        return super()._encoded_performance_feature_value(feature, value)

    def _start_prior_uncertainty(self) -> float:
        if self.start_prior_evidence_gain:
            raise ValueError("The staged rating kernel does not support start_prior_evidence_gain")
        return math.nan

    def _require_start_prior_options_supported(self) -> None:
        raise ValueError(
            "The staged rating kernel does not support start_prior_implied_label, "
            "start_prior_debut_column or start_prior_keep_level"
        )

    def _run_historical_rating_kernel(self, **kwargs: Any) -> HistoricalRatingKernelResult:
        self._require_no_team_entity("the staged rating kernel")
        kwargs.pop("league_level", None)
        if (
            self.shared_defense_credit
            or self.defense_weighted_team_rating
            or self.defense_prediction_uses_opponent_role
            or self.defense_prediction_uses_team_mixture
            or self.defense_context_side != "own"
        ):
            raise ValueError(
                "The staged rating kernel does not support shared_defense_credit "
                "or defense_weighted_team_rating or defense_prediction_uses_opponent_role "
                "or defense_prediction_uses_team_mixture "
                "or opponent defensive context"
            )
        if self.start_offense_earned_quantile or self.start_defense_earned_quantile:
            raise ValueError("The staged rating kernel does not support earned-quantile starts")
        if getattr(self, "team_rate", False):
            raise ValueError("The staged rating kernel does not support team_rate")
        if getattr(self, "start_offense_target_scale_mean", False):
            raise ValueError(
                "The staged rating kernel does not support start_offense_target_scale_mean"
            )
        if getattr(self, "start_newcomer_experience_split", False):
            raise ValueError(
                "The staged rating kernel does not support start_newcomer_experience_split"
            )
        if self._current_league_start_population:
            raise ValueError(
                "The staged rating kernel does not support start_population_follows_current_league"
            )
        self._ensure_compiled_performance_predictor()
        if self._compiled_post_match_performance_predictor is None:
            raise RuntimeError("Post-match performance predictor was not compiled")
        extra_values = np.asarray(kwargs["extra_values"], dtype=np.float64)
        post_performance_index = self._performance_features.index(
            self.post_match_performance_column
        )
        post_weight_index = self._performance_features.index(
            self.post_match_participation_weight_column
        )
        anchor_performance_index = self._performance_features.index(self.anchor_performance_column)
        anchor_weight_index = self._performance_features.index(self.anchor_update_weight_column)
        anchor_performance = extra_values[:, anchor_performance_index]
        anchor_weight = extra_values[:, anchor_weight_index] * self.anchor_rating_change_multiplier
        if self._anchor_projection_mode == 4:
            anchor_market_values = np.column_stack(
                [
                    extra_values[:, self._performance_features.index(column)]
                    for column in self.anchor_market_columns
                ]
                + [
                    np.full(
                        extra_values.shape[0],
                        self.anchor_score_correlation,
                        dtype=np.float64,
                    )
                ]
            )
        else:
            anchor_market_values = np.empty((extra_values.shape[0], 0), dtype=np.float64)
        post_performance = extra_values[:, post_performance_index]
        post_weight = extra_values[:, post_weight_index]
        kwargs.pop("compiled_predictor", None)
        return run_staged_historical_rating_kernel(
            confidence_shock=self._confidence_shock(extra_values),
            compiled_predictor=self._compiled_performance_predictor,
            post_match_predictor=self._compiled_post_match_performance_predictor,
            anchor_performance=anchor_performance,
            anchor_performance_valid=np.isfinite(anchor_performance),
            anchor_update_weight=anchor_weight,
            anchor_market_values=anchor_market_values,
            anchor_tolerance=self.anchor_tolerance,
            anchor_projection_mode=self._anchor_projection_mode,
            anchor_updates_enabled=self._anchor_updates_enabled,
            post_match_performance=post_performance,
            post_match_performance_valid=np.isfinite(post_performance),
            post_match_participation_weight=post_weight,
            post_match_rating_change_multiplier=float(self.rating_change_multiplier_offense),
            post_match_rating_change_multiplier_defense=float(self._defense_update_multiplier),
            **kwargs,
        )
