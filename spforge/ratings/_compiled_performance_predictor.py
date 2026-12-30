from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit

from spforge.ratings.player_performance_predictor import PerformancePredictor

_FEATURE_IDS = {
    "player_rating": 0,
    "log_player_rating": 1,
    "team_rating": 2,
    "log_team_rating": 3,
    "opponent_team_rating": 4,
    "log_opponent_team_rating": 5,
    "opponent_rating": 6,
    "log_opponent_rating": 7,
    "rating_difference": 8,
    "rating_diff_team_from_entity": 9,
    "team_rating_diff": 10,
    "team_rating_difference": 11,
    "rating_mean": 12,
    "log_rating_mean": 13,
    "rating_over_reference": 14,
    "rating_mean_over_reference": 15,
}
_EXTRA_FEATURE_OFFSET = 10_000
# ``opponent_team_rating*<context>`` (off unless a predictor declares it): the opponent term's response to a
# declared context column, i.e. the opponent rating times that row's context value, with its own fitted
# coefficient. Its id is this offset plus the context column's extra index.
_OPPONENT_CONTEXT_OFFSET = 20_000
OPPONENT_CONTEXT_PREFIX = "opponent_team_rating*"


def opponent_context_column(feature: str) -> str | None:
    """The context column of an ``opponent_team_rating*<context>`` term; None for any other feature."""
    return (
        feature[len(OPPONENT_CONTEXT_PREFIX) :]
        if feature.startswith(OPPONENT_CONTEXT_PREFIX)
        else None
    )


def _feature_id(feature: str, extra_feature_ids: dict[str, int]) -> int | None:
    if feature in _FEATURE_IDS:
        return _FEATURE_IDS[feature]
    context = opponent_context_column(feature)
    if context is not None:
        if context not in extra_feature_ids:
            raise ValueError(
                f"{feature} needs its context column {context!r} declared as a predictor term"
            )
        return _OPPONENT_CONTEXT_OFFSET + extra_feature_ids[context] - _EXTRA_FEATURE_OFFSET
    return extra_feature_ids.get(feature)


_TARGET_MODEL_IDS = {
    "linear": 0,
    "logistic": 1,
    "log": 2,
    "log1p": 3,
    "zero_inflated_log1p": 4,
}

_RATING_UPDATE_RELATION_MODE_PROVENANCE = 0
_MIN_PRIOR_START_PAIRS = 3
_RATING_UPDATE_RELATION_MODE_SCHEDULE_OVERLAP = 1
_RATING_UPDATE_RELATION_MODE_LEAGUE = 2

_STAGED_ANCHOR_PROBABILITY_DIFFERENCE = 0
_STAGED_ANCHOR_LINEAR_TEAM_PAIR = 1
_STAGED_ANCHOR_LINEAR_ENTITY = 2
_STAGED_ANCHOR_LINEAR_OFFENSE_DEFENSE_PAIR = 3
_STAGED_ANCHOR_GOAL_MARKET_OFFENSE_DEFENSE_PAIR = 4


def kernel_input(array: np.ndarray) -> np.ndarray:
    """A read-only view of a kernel input array.

    Numba compiles one specialization per argument writability, and whether an
    array is writable depends on how it was produced (a zero-copy Polars column
    is read-only, a computed one is not). Passing every input read-only keeps
    one compiled (and cached) specialization per kernel.
    """
    view = np.asarray(array).view()
    view.flags.writeable = False
    return view


_EMPTY_FLOAT64 = kernel_input(np.empty(0, dtype=np.float64))


@njit(cache=True)
def _goal_market_probabilities(
    lambda_home: float,
    lambda_away: float,
    rho: float,
    total_line: float,
) -> tuple[float, float, float, float, float]:
    """Return Dixon-Coles 1X2 and conditional O/U probabilities without Python objects."""

    max_goals = 8
    home = np.empty(max_goals + 1, dtype=np.float64)
    away = np.empty(max_goals + 1, dtype=np.float64)
    home[0] = math.exp(-lambda_home)
    away[0] = math.exp(-lambda_away)
    for goal in range(1, max_goals + 1):
        home[goal] = home[goal - 1] * lambda_home / goal
        away[goal] = away[goal - 1] * lambda_away / goal
    home[max_goals] += max(0.0, 1.0 - np.sum(home))
    away[max_goals] += max(0.0, 1.0 - np.sum(away))

    normalizer = 0.0
    home_win = 0.0
    draw = 0.0
    away_win = 0.0
    over = 0.0
    under = 0.0
    for home_goals in range(max_goals + 1):
        for away_goals in range(max_goals + 1):
            probability = home[home_goals] * away[away_goals]
            if home_goals == 0 and away_goals == 0:
                probability *= max(1.0e-12, 1.0 - lambda_home * lambda_away * rho)
            elif home_goals == 0 and away_goals == 1:
                probability *= max(1.0e-12, 1.0 + lambda_home * rho)
            elif home_goals == 1 and away_goals == 0:
                probability *= max(1.0e-12, 1.0 + lambda_away * rho)
            elif home_goals == 1 and away_goals == 1:
                probability *= max(1.0e-12, 1.0 - rho)
            normalizer += probability
            if home_goals > away_goals:
                home_win += probability
            elif home_goals == away_goals:
                draw += probability
            else:
                away_win += probability
            if home_goals + away_goals > total_line:
                over += probability
            elif home_goals + away_goals < total_line:
                under += probability
    home_win /= normalizer
    draw /= normalizer
    away_win /= normalizer
    decisive_total = over + under
    if decisive_total <= 0.0:
        return home_win, draw, away_win, math.nan, math.nan
    return home_win, draw, away_win, over / decisive_total, under / decisive_total


@njit(cache=True)
def _goal_market_cross_entropy(
    log_total: float,
    logit_home_share: float,
    p_home: float,
    p_draw: float,
    p_away: float,
    p_over: float,
    p_under: float,
    total_line: float,
    rho: float,
) -> float:
    total = math.exp(min(max(log_total, math.log(0.2)), math.log(8.0)))
    share = 1.0 / (1.0 + math.exp(-min(max(logit_home_share, -4.0), 4.0)))
    model_home, model_draw, model_away, model_over, model_under = _goal_market_probabilities(
        total * share, total * (1.0 - share), rho, total_line
    )
    epsilon = 1.0e-12
    return -(
        p_home * math.log(max(model_home, epsilon))
        + p_draw * math.log(max(model_draw, epsilon))
        + p_away * math.log(max(model_away, epsilon))
        + p_over * math.log(max(model_over, epsilon))
        + p_under * math.log(max(model_under, epsilon))
    )


@njit(cache=True)
def _solve_goal_market_anchor(
    p_home: float,
    p_draw: float,
    p_away: float,
    p_over: float,
    p_under: float,
    total_line: float,
    rho: float,
) -> tuple[float, float]:
    """Fit two goal rates to a complete fair market in the Numba hot path."""

    fitted_home, fitted_away, _ = _solve_goal_market_distribution(
        p_home,
        p_draw,
        p_away,
        p_over,
        p_under,
        total_line,
        rho,
        not math.isfinite(rho),
    )
    return fitted_home, fitted_away


@njit(cache=True)
def _solve_goal_market_distribution(
    p_home: float,
    p_draw: float,
    p_away: float,
    p_over: float,
    p_under: float,
    total_line: float,
    rho: float,
    fit_rho: bool,
) -> tuple[float, float, float]:
    """Fit a coherent score distribution to one complete fair market."""

    log_total = math.log(min(max(total_line + 0.5, 0.2), 8.0))
    logit_home_share = math.log(
        (p_home + 0.5 * p_draw + 1.0e-12) / (p_away + 0.5 * p_draw + 1.0e-12)
    )
    fitted_rho = 0.0 if fit_rho else rho
    step_total = 0.35
    step_share = 0.35
    step_rho = 0.08 if fit_rho else 0.0
    best = _goal_market_cross_entropy(
        log_total,
        logit_home_share,
        p_home,
        p_draw,
        p_away,
        p_over,
        p_under,
        total_line,
        fitted_rho,
    )
    for _ in range(48):
        candidate_total = log_total
        candidate_share = logit_home_share
        candidate_rho = fitted_rho
        candidate_loss = best
        for total_direction in (-1.0, 0.0, 1.0):
            for share_direction in (-1.0, 0.0, 1.0):
                for rho_direction in (-1.0, 0.0, 1.0):
                    if total_direction == 0.0 and share_direction == 0.0 and rho_direction == 0.0:
                        continue
                    trial_total = min(
                        max(log_total + total_direction * step_total, math.log(0.2)),
                        math.log(8.0),
                    )
                    trial_share = min(
                        max(logit_home_share + share_direction * step_share, -4.0), 4.0
                    )
                    trial_rho = min(max(fitted_rho + rho_direction * step_rho, -0.25), 0.25)
                    loss = _goal_market_cross_entropy(
                        trial_total,
                        trial_share,
                        p_home,
                        p_draw,
                        p_away,
                        p_over,
                        p_under,
                        total_line,
                        trial_rho,
                    )
                    if loss < candidate_loss:
                        candidate_total = trial_total
                        candidate_share = trial_share
                        candidate_rho = trial_rho
                        candidate_loss = loss
        if candidate_loss < best:
            log_total = candidate_total
            logit_home_share = candidate_share
            fitted_rho = candidate_rho
            best = candidate_loss
        else:
            step_total *= 0.5
            step_share *= 0.5
            step_rho *= 0.5
    total = math.exp(log_total)
    share = 1.0 / (1.0 + math.exp(-logit_home_share))
    return total * share, total * (1.0 - share), fitted_rho


@dataclass(slots=True)
class CompiledPerformancePredictor:
    feature_ids: np.ndarray
    coefficients: np.ndarray
    extra_features: tuple[str, ...]
    intercept: float
    reference_rating: float
    target_model_id: int
    min_prediction: float
    max_prediction: float
    zero_inflated_probability: float
    signature: tuple
    # Per-coefficient gap center(offense rows) - center(defense rows) of a
    # split rating's rating-state terms; the defense side's intercept is
    # ``intercept + coefficients . gaps``. Absent (None) in caches saved
    # before per-side centering, where both sides share the intercept.
    defense_center_gaps: np.ndarray | None = None

    def defense_intercept_for(self, coefficients: np.ndarray, intercept: float) -> float:
        """The defense side's intercept for these coefficients and offense intercept."""
        gaps = getattr(self, "defense_center_gaps", None)
        if gaps is None or not gaps.size:
            return float(intercept)
        return float(intercept) + float(np.dot(coefficients, gaps))

    @property
    def defense_intercept(self) -> float:
        return self.defense_intercept_for(self.coefficients, self.intercept)

    @classmethod
    def from_predictor(
        cls,
        predictor: PerformancePredictor,
        extra_features: list[str],
    ) -> CompiledPerformancePredictor:
        predictor.validate_state()
        extra_feature_ids = {
            feature: _EXTRA_FEATURE_OFFSET + index for index, feature in enumerate(extra_features)
        }
        feature_ids = []
        coefficients = []
        for feature, coefficient in predictor.coefficients.items():
            feature_id = _feature_id(feature, extra_feature_ids)
            if feature_id is None:
                raise ValueError(f"Unsupported performance predictor feature {feature!r}")
            feature_ids.append(feature_id)
            coefficients.append(float(coefficient))

        target_model = predictor.target_model
        if target_model.name == "auto":
            target_model = target_model.selected_model
        target_model_name = target_model.name
        target_model_id = _TARGET_MODEL_IDS.get(target_model_name)
        if target_model_id is None:
            raise ValueError(
                f"Unsupported performance predictor target model {target_model_name!r}"
            )

        min_prediction = (
            math.nan if predictor.min_prediction is None else float(predictor.min_prediction)
        )
        max_prediction = (
            math.nan if predictor.max_prediction is None else float(predictor.max_prediction)
        )
        zero_inflated_probability = float(getattr(target_model, "nonzero_probability", 1.0))
        signature = compiled_predictor_signature(predictor, extra_features)
        gaps = _defense_center_gap_values(predictor)
        return cls(
            feature_ids=np.asarray(feature_ids, dtype=np.int64),
            coefficients=np.asarray(coefficients, dtype=np.float64),
            extra_features=tuple(extra_features),
            intercept=predictor.uncentered_intercept,
            reference_rating=float(predictor.reference_rating),
            target_model_id=int(target_model_id),
            min_prediction=min_prediction,
            max_prediction=max_prediction,
            zero_inflated_probability=zero_inflated_probability,
            signature=signature,
            defense_center_gaps=None if gaps is None else np.asarray(gaps, dtype=np.float64),
        )

    def readable_ratings(
        self,
        ratings: np.ndarray,
        *,
        opponent_rating: float,
        as_defense: bool,
        own_rating: float,
        as_team: bool = False,
    ) -> np.ndarray:
        """Expected performance on the target scale against an average opponent.

        An offense player rating plays on an average team (``own_rating``)
        against ``opponent_rating`` (the average defense) whenever the
        predictor reads the player's own rating directly, so a team term (such
        as a shared-budget ``team_rating = -1.0``) cannot shrink or cancel a
        player's readable rating. A team-level offense output (``as_team=True``)
        or a pure team-rating predictor sets ``team_rating`` to the rating
        itself. A defense rating is the opponent of ``own_rating`` (the average
        offense). Context features are neutral (zero).
        """
        return _readable_ratings(
            self.feature_ids,
            self.coefficients,
            self.intercept,
            self.reference_rating,
            self.target_model_id,
            self.min_prediction,
            self.max_prediction,
            self.zero_inflated_probability,
            kernel_input(np.asarray(ratings, dtype=np.float64)),
            float(opponent_rating),
            bool(as_defense),
            float(own_rating),
            len(self.extra_features),
            bool(as_team),
        )

    def inverse(self, scores: np.ndarray) -> np.ndarray:
        """Target-scale value of each score (the inverse link)."""
        return _inverse_scores(
            np.asarray(scores, dtype=np.float64),
            self.target_model_id,
            self.zero_inflated_probability,
        )

    def validate(self, predictor: PerformancePredictor, extra_features: list[str]) -> None:
        """Admit the saved numeric cache without compiling or repairing it."""
        predictor.validate_prediction_state()
        expected = compiled_predictor_signature(predictor, extra_features)
        feature_names = tuple(predictor.coefficients)
        extra_ids = {
            name: _EXTRA_FEATURE_OFFSET + index for index, name in enumerate(extra_features)
        }
        expected_ids = tuple(_feature_id(name, extra_ids) for name in feature_names)
        numeric_signature = (
            tuple(zip(feature_names, self.coefficients.tolist(), strict=False)),
            self.intercept,
            None if math.isnan(self.reference_rating) else self.reference_rating,
            next(
                (name for name, code in _TARGET_MODEL_IDS.items() if code == self.target_model_id),
                None,
            ),
            None if math.isnan(self.min_prediction) else self.min_prediction,
            None if math.isnan(self.max_prediction) else self.max_prediction,
            self.zero_inflated_probability,
            self.extra_features,
        )
        saved_gaps = getattr(self, "defense_center_gaps", None)
        if saved_gaps is not None:
            numeric_signature += (tuple(zip(feature_names, saved_gaps.tolist(), strict=True)),)
        if (
            self.signature != expected
            or numeric_signature != expected
            or self.feature_ids.ndim != 1
            or self.coefficients.ndim != 1
            or tuple(self.feature_ids.tolist()) != expected_ids
        ):
            raise ValueError(
                "Persisted rating state has mismatched compiled performance predictor; rebuild fitted state"
            )

    def predict(
        self,
        *,
        player_rating_value: float,
        team_rating_value: float,
        opponent_rating_value: float,
        extra_values: np.ndarray,
    ) -> float:
        return float(
            _predict_compiled_performance(
                self.feature_ids,
                self.coefficients,
                float(player_rating_value),
                float(team_rating_value),
                float(opponent_rating_value),
                extra_values,
                self.intercept,
                self.reference_rating,
                self.target_model_id,
                self.min_prediction,
                self.max_prediction,
                self.zero_inflated_probability,
            )
        )


@dataclass(slots=True)
class MatchPredictionResult:
    predicted_offense: np.ndarray
    predicted_defense: np.ndarray
    offense_changes: np.ndarray
    defense_changes: np.ndarray
    offense_confidence_weights: np.ndarray
    defense_confidence_weights: np.ndarray


@dataclass
class StartPoolArrays:
    """Start-relevant state as of the start of the latest fitted day.

    Newcomers on a day start from the state before that day's first update.
    The kernels mutate this in place; persisting it with the fitted state keeps
    a fit that ends mid-day identical to one uninterrupted fit.
    """

    day: np.ndarray
    off_ratings: np.ndarray
    def_ratings: np.ndarray
    off_last_day: np.ndarray
    def_last_day: np.ndarray
    prior_stats: np.ndarray
    experience_offsets: np.ndarray
    defense_experience_offsets: np.ndarray
    player_league_indices: np.ndarray

    @classmethod
    def from_current(
        cls,
        off_ratings: np.ndarray,
        def_ratings: np.ndarray,
        off_last_day: np.ndarray,
        def_last_day: np.ndarray,
        start_prior_stats: np.ndarray,
        start_experience_offsets: np.ndarray,
        start_defense_experience_offsets: np.ndarray,
        player_league_indices: np.ndarray | None = None,
    ) -> StartPoolArrays:
        return cls(
            day=np.full(1, -1, dtype=np.int64),
            off_ratings=off_ratings.copy(),
            def_ratings=def_ratings.copy(),
            off_last_day=off_last_day.copy(),
            def_last_day=def_last_day.copy(),
            prior_stats=start_prior_stats.copy(),
            experience_offsets=start_experience_offsets.copy(),
            defense_experience_offsets=start_defense_experience_offsets.copy(),
            player_league_indices=(
                np.empty(0, dtype=np.int64)
                if player_league_indices is None
                else player_league_indices.copy()
            ),
        )


def _current_league_kernel_arrays(
    row_league_indices: np.ndarray | None,
    league_start_ratings: np.ndarray | None,
    league_defense_start_ratings: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if row_league_indices is None or row_league_indices.size == 0:
        return None
    return (
        _read_only(np.asarray(row_league_indices, dtype=np.int64)),
        _EMPTY_FLOAT64
        if league_start_ratings is None
        else _read_only(np.asarray(league_start_ratings, dtype=np.float64)),
        _EMPTY_FLOAT64
        if league_defense_start_ratings is None
        else _read_only(np.asarray(league_defense_start_ratings, dtype=np.float64)),
    )


@dataclass(slots=True)
class HistoricalRatingKernelResult:
    player_indices: np.ndarray
    team_side_indices: np.ndarray
    pre_off_ratings: np.ndarray
    pre_def_ratings: np.ndarray
    predicted_offense: np.ndarray
    predicted_defense: np.ndarray
    team_ratings: np.ndarray
    opponent_ratings: np.ndarray
    # Offense confidence before each update: the decayed, capped participation
    # the rating's update speed reads (known before the match).
    pre_off_confidence: np.ndarray
    # center_opponent_on_league: each row's league offense and defense levels
    # (the mean of every team's latest committed pre-match side rating); zeros
    # with the switch off. Prediction slots read the opponent less its level.
    league_off_levels: np.ndarray | None = None
    league_def_levels: np.ndarray | None = None


def _start_value_arrays(
    off_start_values: np.ndarray | None, def_start_values: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """The kernels' per-entity start values; empty arrays switch the earned-quantile start off."""
    empty = np.empty(0, dtype=np.float64)
    return (
        empty if off_start_values is None else off_start_values,
        empty if def_start_values is None else def_start_values,
    )


# The team entity's "no period seen yet" marker (period codes are non-negative).
TEAM_ENTITY_NO_PERIOD = np.iinfo(np.int64).min


@dataclass(slots=True)
class LeagueLevelArrays:
    """center_opponent_on_league's state: each team's latest committed pre-match side ratings.

    ``side_team`` maps each match side to its team (-1: none); ``off_values``
    and ``def_values`` (NaN: not seen) are read before and updated after each
    update group, in place, so a later pass (serving) continues from them.
    """

    side_team: np.ndarray
    off_values: np.ndarray
    def_values: np.ndarray

    @staticmethod
    def new_state(n_teams: int) -> tuple[np.ndarray, np.ndarray]:
        return np.full(n_teams, np.nan), np.full(n_teams, np.nan)


def _league_level_kernel_args(
    league_level: LeagueLevelArrays | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if league_level is None:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    side_team = np.asarray(league_level.side_team, dtype=np.int64)
    if not side_team.size:
        raise ValueError("center_opponent_on_league needs each side's team")
    if league_level.off_values.shape != league_level.def_values.shape:
        raise ValueError("League level state arrays differ in length")
    if int(side_team.max()) >= league_level.off_values.shape[0]:
        raise ValueError("A side's team has no league level state")
    return side_team, league_level.off_values, league_level.def_values


@dataclass(slots=True)
class TeamEntityArrays:
    """A shared team component: one value per team, part of every player's rating on that team.

    ``side_team_entity`` maps each match side to its team entity (-1: none).
    ``values``, ``weights`` (accumulated participation, capped at
    ``max_weight``) and ``periods`` (last reversion period seen) are the
    state the kernel reads before and updates after each match.
    """

    side_team_entity: np.ndarray
    values: np.ndarray
    weights: np.ndarray
    periods: np.ndarray
    prior_strength: float
    max_weight: float
    retention: float

    @staticmethod
    def new_state(n_teams: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.zeros(n_teams, dtype=np.float64),
            np.zeros(n_teams, dtype=np.float64),
            np.full(n_teams, TEAM_ENTITY_NO_PERIOD, dtype=np.int64),
        )


def _team_entity_kernel_args(
    team_entity: TeamEntityArrays | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    if team_entity is None:
        values, weights, periods = TeamEntityArrays.new_state(0)
        return (np.empty(0, dtype=np.int64), values, weights, periods, math.nan, math.inf, 1.0)
    side_team_entity = np.asarray(team_entity.side_team_entity, dtype=np.int64)
    n_teams = team_entity.values.shape[0]
    if side_team_entity.size and int(side_team_entity.max()) >= n_teams:
        raise ValueError("A side's team entity has no state")
    if not (team_entity.weights.shape[0] == team_entity.periods.shape[0] == n_teams):
        raise ValueError("Team entity state arrays differ in length")
    if not (math.isfinite(team_entity.prior_strength) and team_entity.prior_strength > 0.0):
        raise ValueError("team_entity_prior_strength must be finite and positive")
    if not team_entity.max_weight > 0.0:
        raise ValueError("team_entity_max_weight must be positive")
    if not 0.0 < team_entity.retention <= 1.0:
        raise ValueError("team_entity_reversion_retention must be in (0, 1]")
    return (
        side_team_entity,
        team_entity.values,
        team_entity.weights,
        team_entity.periods,
        float(team_entity.prior_strength),
        float(team_entity.max_weight),
        float(team_entity.retention),
    )


@njit(cache=True)
def _team_entity_pre_match(
    side: int,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    side_team_entity: np.ndarray,
    rating_reversion_period: np.ndarray,
    values: np.ndarray,
    weights: np.ndarray,
    periods: np.ndarray,
    retention: float,
) -> float:
    """The side's team component before the match.

    The first match of a new reversion period first keeps ``retention`` of
    the component and of its accumulated participation (1.0: no reversion).
    """
    if side_team_entity.shape[0] == 0:
        return 0.0
    team = side_team_entity[side]
    if team < 0:
        return 0.0
    if side_lengths[side] > 0 and rating_reversion_period.shape[0] > 0:
        period = rating_reversion_period[side_starts[side]]
        if periods[team] != period:
            if periods[team] != TEAM_ENTITY_NO_PERIOD:
                values[team] *= retention
                weights[team] *= retention
            periods[team] = period
    return values[team]


@njit(cache=True)
def _team_entity_side_change(
    side: int,
    output_start: int,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    side_team_entity: np.ndarray,
    performance: np.ndarray,
    performance_valid: np.ndarray,
    participation_weight: np.ndarray,
    out_pred_off: np.ndarray,
    target_model_id: int,
    zero_inflated_probability: float,
    weights: np.ndarray,
    prior_strength: float,
) -> tuple[int, float, float]:
    """The team component's precision step from its players' participation-weighted working residual.

    A match of total participation W moves the component W / (accumulated
    participation + prior_strength + W) of the way along the players' mean
    residual: a running shrunk mean of what the team's players do beyond
    their own ratings. Returns (team, change, W); team -1 when nothing is learned.
    """
    if side_team_entity.shape[0] == 0 or math.isnan(prior_strength):
        return -1, 0.0, 0.0
    team = side_team_entity[side]
    if team < 0:
        return -1, 0.0, 0.0
    start = side_starts[side]
    residual_sum = 0.0
    weight_sum = 0.0
    for item in range(side_lengths[side]):
        occurrence = start + item
        weight = participation_weight[occurrence]
        if performance_valid[occurrence] and math.isfinite(weight) and weight > 0.0:
            residual_sum += weight * _working_residual(
                performance[occurrence],
                out_pred_off[output_start + item],
                target_model_id,
                zero_inflated_probability,
            )
            weight_sum += weight
    if weight_sum <= 0.0:
        return -1, 0.0, 0.0
    step = weight_sum / (weights[team] + prior_strength + weight_sum)
    return team, step * residual_sum / weight_sum, weight_sum


def _defense_team_entity_rating_scale(compiled_predictor: CompiledPerformancePredictor) -> float:
    """The prediction score's slope (either sign) in the defending rating, the unit of a defense team component
    stepped in that rating's units (``defense_team_entity_rating_scale``); 0.0 (target units) when the slope is zero
    (the neutral seed before the optimizer fits it: no prediction reads the component, so every unit gives the same
    output). Only the linear ``opponent_team_rating`` term may read the defending rating."""
    feature_ids = np.asarray(compiled_predictor.feature_ids)
    coefficients = np.asarray(compiled_predictor.coefficients, dtype=np.float64)
    other_readers = [
        _FEATURE_IDS[name]
        for name in (
            "log_opponent_team_rating",
            "opponent_rating",
            "log_opponent_rating",
            "rating_difference",
            "team_rating_diff",
            "team_rating_difference",
        )
    ]
    reads_opponent = np.isin(feature_ids, other_readers) | (feature_ids >= _OPPONENT_CONTEXT_OFFSET)
    if bool(np.any(reads_opponent & (coefficients != 0.0))):
        raise ValueError(
            "defense_team_entity_rating_scale needs the defending rating read only by opponent_team_rating"
        )
    scale = float(coefficients[feature_ids == _FEATURE_IDS["opponent_team_rating"]].sum())
    if not math.isfinite(scale):
        raise ValueError(
            "defense_team_entity_rating_scale needs a finite opponent_team_rating coefficient"
        )
    return scale


@njit(cache=True)
def _defense_team_entity_side_change(
    side: int,
    output_start: int,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    side_team_entity: np.ndarray,
    defense_performance: np.ndarray,
    defense_performance_valid: np.ndarray,
    defense_weight: np.ndarray,
    team_defense_performance: float,
    team_mean_defense_performance: float,
    out_pred_def: np.ndarray,
    target_model_id: int,
    zero_inflated_probability: float,
    weights: np.ndarray,
    prior_strength: float,
    defense_team_entity_rating_scale: float = 0.0,
) -> tuple[int, float, float]:
    """The defense team component's precision step from its defenders' weighted working residual.

    Each defender's observation is the one his own defense step reads (the
    side's defense performance plus his deviation from the side's mean),
    against the defense prediction that already holds the component. A match
    of total defense weight W moves the component W / (accumulated weight +
    prior_strength + W) of the way along the mean residual. Returns (team,
    change, W); team -1 when nothing is learned.
    """
    if side_team_entity.shape[0] == 0 or math.isnan(prior_strength):
        return -1, 0.0, 0.0
    team = side_team_entity[side]
    if team < 0 or math.isnan(team_defense_performance):
        return -1, 0.0, 0.0
    start = side_starts[side]
    residual_sum = 0.0
    weight_sum = 0.0
    for item in range(side_lengths[side]):
        occurrence = start + item
        weight = defense_weight[occurrence]
        if not (math.isfinite(weight) and weight > 0.0):
            continue
        prediction = out_pred_def[output_start + item]
        if not math.isfinite(prediction):
            continue
        observed = team_defense_performance
        if defense_performance_valid[occurrence] and not math.isnan(team_mean_defense_performance):
            observed = team_defense_performance + (
                defense_performance[occurrence] - team_mean_defense_performance
            )
        residual_sum += weight * _working_residual(
            observed, prediction, target_model_id, zero_inflated_probability
        )
        weight_sum += weight
    if weight_sum <= 0.0:
        return -1, 0.0, 0.0
    step = weight_sum / (weights[team] + prior_strength + weight_sum)
    if defense_team_entity_rating_scale:
        # In the defending rating's units: the step over the prediction's slope in that rating.
        return team, step * residual_sum / weight_sum / defense_team_entity_rating_scale, weight_sum
    return team, step * residual_sum / weight_sum, weight_sum


@njit(cache=True)
def _apply_team_entity_updates(
    values: np.ndarray,
    weights: np.ndarray,
    pending_teams: np.ndarray,
    pending_changes: np.ndarray,
    pending_weights: np.ndarray,
    count: int,
    max_weight: float,
) -> None:
    for index in range(count):
        team = pending_teams[index]
        values[team] += pending_changes[index]
        weights[team] = min(weights[team] + pending_weights[index], max_weight)


@njit(cache=True)
def _working_weight(prediction: float, target_model_id: int, zero_probability: float) -> float:
    """The IRLS weight factor that goes with ``_working_residual``: the prediction's slope in the score
    for a log-family target (the residual's denominator), 1.0 for linear and logistic targets."""
    if target_model_id == 2:
        return prediction
    if target_model_id == 3:
        return prediction + 1.0
    if target_model_id == 4:
        return prediction + zero_probability
    return 1.0


@njit(cache=True)
def _fill_opponent_context_feature(
    side: int,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    projected_participation_weight: np.ndarray,
    extra_values: np.ndarray,
    state_column: int,
    context_column: int,
    opponent_value: float,
    opponent_context_secondary_column: int = 0,
    opponent_context_secondary_weight: float = 0.0,
) -> None:
    """Each attacker's ``opponent_context_state`` term: the defending team's opponent context state times his
    context value centered on his side (projected-participation-weighted mean), so the term only moves the
    side's prediction between its players. Pre-match state and projected weights only: the same in history
    and serving. A missing context value reads 0 (the side's mean)."""
    start = side_starts[side]
    end = start + side_lengths[side]
    weighted_sum = 0.0
    weight_sum = 0.0
    for occurrence in range(start, end):
        weight = projected_participation_weight[occurrence]
        context = extra_values[occurrence, context_column]
        if opponent_context_secondary_weight:
            context += (
                opponent_context_secondary_weight
                * extra_values[occurrence, opponent_context_secondary_column]
            )
        if weight > 0.0 and math.isfinite(context):
            weighted_sum += weight * context
            weight_sum += weight
    mean = weighted_sum / weight_sum if weight_sum > 0.0 else 0.0
    for occurrence in range(start, end):
        context = extra_values[occurrence, context_column]
        if opponent_context_secondary_weight:
            context += (
                opponent_context_secondary_weight
                * extra_values[occurrence, opponent_context_secondary_column]
            )
        extra_values[occurrence, state_column] = (
            opponent_value * (context - mean) if math.isfinite(context) else 0.0
        )


@njit(cache=True)
def _opponent_context_side_change(
    side: int,
    opponent_side: int,
    output_start: int,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    side_team_entity: np.ndarray,
    performance: np.ndarray,
    performance_valid: np.ndarray,
    participation_weight: np.ndarray,
    extra_values: np.ndarray,
    context_column: int,
    out_pred_off: np.ndarray,
    target_model_id: int,
    zero_inflated_probability: float,
    weights: np.ndarray,
    prior_strength: float,
    opponent_context_secondary_column: int = 0,
    opponent_context_secondary_weight: float = 0.0,
) -> tuple[int, float, float]:
    """The defending team's opponent context state: its precision step from the attackers it faced.

    The state is how far the attackers' working residuals tilt along their context value (centered on
    the side) when they face this team: the weighted slope num / info with num = sum w r c and
    info = sum w c**2, w the participation weight times the IRLS weight. The residuals are against
    predictions that already hold the state's term, so a match of information I moves the state
    I / (accumulated information + prior_strength + I) of the way along that slope: a running shrunk
    mean. Returns (team, change, I); team -1 when nothing is learned.
    """
    if side_team_entity.shape[0] == 0 or math.isnan(prior_strength):
        return -1, 0.0, 0.0
    team = side_team_entity[opponent_side]
    if team < 0:
        return -1, 0.0, 0.0
    start = side_starts[side]
    weighted_sum = 0.0
    weight_sum = 0.0
    for item in range(side_lengths[side]):
        occurrence = start + item
        weight = participation_weight[occurrence]
        context = extra_values[occurrence, context_column]
        if opponent_context_secondary_weight:
            context += (
                opponent_context_secondary_weight
                * extra_values[occurrence, opponent_context_secondary_column]
            )
        if (
            performance_valid[occurrence]
            and math.isfinite(weight)
            and weight > 0.0
            and math.isfinite(context)
        ):
            weight *= _working_weight(
                out_pred_off[output_start + item], target_model_id, zero_inflated_probability
            )
            weighted_sum += weight * context
            weight_sum += weight
    if weight_sum <= 0.0:
        return -1, 0.0, 0.0
    mean = weighted_sum / weight_sum
    slope_sum = 0.0
    information = 0.0
    for item in range(side_lengths[side]):
        occurrence = start + item
        weight = participation_weight[occurrence]
        context = extra_values[occurrence, context_column]
        if opponent_context_secondary_weight:
            context += (
                opponent_context_secondary_weight
                * extra_values[occurrence, opponent_context_secondary_column]
            )
        if (
            performance_valid[occurrence]
            and math.isfinite(weight)
            and weight > 0.0
            and math.isfinite(context)
        ):
            prediction = out_pred_off[output_start + item]
            weight *= _working_weight(prediction, target_model_id, zero_inflated_probability)
            centered = context - mean
            slope_sum += (
                weight
                * centered
                * _working_residual(
                    performance[occurrence], prediction, target_model_id, zero_inflated_probability
                )
            )
            information += weight * centered * centered
    if information <= 0.0:
        return -1, 0.0, 0.0
    step = information / (weights[team] + prior_strength + information)
    return team, step * slope_sum / information, information


def run_staged_historical_rating_kernel(
    *,
    compiled_predictor: CompiledPerformancePredictor,
    post_match_predictor: CompiledPerformancePredictor,
    anchor_performance: np.ndarray,
    anchor_performance_valid: np.ndarray,
    anchor_update_weight: np.ndarray,
    anchor_market_values: np.ndarray,
    anchor_tolerance: float,
    anchor_projection_mode: int,
    anchor_updates_enabled: bool,
    post_match_performance: np.ndarray,
    post_match_performance_valid: np.ndarray,
    post_match_participation_weight: np.ndarray,
    post_match_rating_change_multiplier: float,
    post_match_rating_change_multiplier_defense: float,
    **kwargs: object,
) -> HistoricalRatingKernelResult:
    """Run a pre-match anchor followed by a post-match performance update.

    The returned predictions and ratings are from immediately before the
    current pre-match observation.  Both observations mutate one rating array
    in chronological order; the pre-match target can therefore never leak into
    its own prediction.
    """
    if anchor_projection_mode == _STAGED_ANCHOR_PROBABILITY_DIFFERENCE:
        if compiled_predictor.target_model_id != _TARGET_MODEL_IDS["logistic"]:
            raise ValueError(
                "Probability-difference staged anchors require a logistic target model"
            )
        if not 0.0 <= anchor_tolerance < 1.0:
            raise ValueError("Probability anchor tolerance must be in [0, 1)")
    elif anchor_projection_mode in {
        _STAGED_ANCHOR_LINEAR_TEAM_PAIR,
        _STAGED_ANCHOR_LINEAR_OFFENSE_DEFENSE_PAIR,
        _STAGED_ANCHOR_GOAL_MARKET_OFFENSE_DEFENSE_PAIR,
    }:
        if anchor_projection_mode == _STAGED_ANCHOR_LINEAR_TEAM_PAIR:
            if compiled_predictor.target_model_id != _TARGET_MODEL_IDS["linear"]:
                raise ValueError("Linear team-pair staged anchors require a linear target model")
        elif compiled_predictor.target_model_id not in {
            _TARGET_MODEL_IDS["linear"],
            _TARGET_MODEL_IDS["log"],
        }:
            raise ValueError(
                "Offense/defense-pair staged anchors require a linear or log target model"
            )
        if compiled_predictor.target_model_id == _TARGET_MODEL_IDS["log"] and not (
            math.isnan(compiled_predictor.min_prediction)
            and math.isnan(compiled_predictor.max_prediction)
        ):
            raise ValueError(
                "Log-link offense/defense-pair anchors project on the score scale; "
                "min_prediction/max_prediction clamps would break that projection"
            )
        if anchor_tolerance < 0.0:
            raise ValueError("Linear anchor tolerance must be non-negative")
        allowed_rating_feature_ids = {2, 4, 6, 10, 11}
        unsupported = {
            int(feature_id)
            for feature_id in compiled_predictor.feature_ids
            if feature_id < _EXTRA_FEATURE_OFFSET
            and int(feature_id) not in allowed_rating_feature_ids
        }
        if unsupported:
            raise ValueError(
                "Linear paired staged anchors only support team, opponent, "
                f"and team-difference rating terms; got feature ids {sorted(unsupported)}"
            )
    elif anchor_projection_mode == _STAGED_ANCHOR_LINEAR_ENTITY:
        if compiled_predictor.target_model_id != _TARGET_MODEL_IDS["linear"]:
            raise ValueError("Linear-entity staged anchors require a linear target model")
        if anchor_tolerance < 0.0:
            raise ValueError("Linear anchor tolerance must be non-negative")
        unsupported = {
            int(feature_id)
            for feature_id in compiled_predictor.feature_ids
            if feature_id < _EXTRA_FEATURE_OFFSET and int(feature_id) != 0
        }
        if unsupported:
            raise ValueError(
                "Linear-entity staged anchors only support player_rating and "
                f"non-rating context terms; got feature ids {sorted(unsupported)}"
            )
        entity_coefficient = sum(
            float(coefficient)
            for feature_id, coefficient in zip(
                compiled_predictor.feature_ids,
                compiled_predictor.coefficients,
                strict=False,
            )
            if int(feature_id) == 0
        )
        if abs(entity_coefficient) <= 1.0e-12:
            raise ValueError("Linear-entity staged anchors require a non-zero player_rating term")
    else:
        raise ValueError(f"Unknown staged anchor projection mode: {anchor_projection_mode}")
    start_pool = kwargs.pop("start_pool", None)
    required = {
        "side_starts",
        "side_lengths",
        "side_match_indices",
        "match_day_numbers",
        "match_update_indices",
        "player_indices",
        "player_league_indices",
        "player_start_ratings",
        "player_defense_start_ratings",
        "player_start_priors",
        "start_prior_gain_ratios",
        "start_prior_stats",
        "start_prior_label_games",
        "performance",
        "performance_valid",
        "participation_weight",
        "projected_participation_weight",
        "extra_values",
        "off_ratings",
        "def_ratings",
        "off_confidence",
        "def_confidence",
        "off_games",
        "def_games",
        "off_last_day",
        "def_last_day",
        "use_projected_participation_weight",
        "min_rating_change_multiplier_ratio",
        "confidence_value_denom",
        "confidence_weight",
        "confidence_max_days",
        "confidence_days_ago_multiplier",
        "confidence_max_sum",
        "default_start_rating",
        "start_use_league_quantile",
        "start_league_quantile",
        "start_population_first_days",
        "start_experience_offsets",
        "start_max_days_ago_league_entities",
        "default_defense_start_rating",
        "start_defense_use_league_quantile",
        "start_defense_league_quantile",
        "start_defense_population_first_days",
        "start_defense_experience_offsets",
        "start_defense_max_days_ago_league_entities",
    }
    missing = sorted(required - set(kwargs))
    if missing:
        raise TypeError(f"Missing staged rating-kernel arguments: {missing}")
    use_off_def_split = bool(kwargs.get("use_off_def_split", False))
    paired_offense_defense = anchor_projection_mode in {
        _STAGED_ANCHOR_LINEAR_OFFENSE_DEFENSE_PAIR,
        _STAGED_ANCHOR_GOAL_MARKET_OFFENSE_DEFENSE_PAIR,
    }
    if use_off_def_split != paired_offense_defense:
        raise ValueError(
            "Offense/defense staged ratings require "
            "an offense/defense-pair anchor projection, and those projections "
            "requires use_off_def_split=True"
        )
    if anchor_projection_mode == _STAGED_ANCHOR_GOAL_MARKET_OFFENSE_DEFENSE_PAIR:
        market_values = np.asarray(anchor_market_values, dtype=np.float64)
        if market_values.ndim != 2 or market_values.shape != (
            anchor_performance.shape[0],
            8,
        ):
            raise ValueError("Goal-market staged anchors require eight market values per row")

    pool = (
        start_pool
        if start_pool is not None
        else StartPoolArrays.from_current(
            np.asarray(kwargs["off_ratings"], dtype=np.float64),
            np.asarray(kwargs["def_ratings"], dtype=np.float64),
            np.asarray(kwargs["off_last_day"], dtype=np.int64),
            np.asarray(kwargs["def_last_day"], dtype=np.int64),
            np.asarray(kwargs["start_prior_stats"], dtype=np.float64),
            np.asarray(kwargs["start_experience_offsets"], dtype=np.float64),
            np.asarray(kwargs["start_defense_experience_offsets"], dtype=np.float64),
        )
    )

    result = _run_staged_historical_rating_kernel(
        compiled_predictor.feature_ids,
        compiled_predictor.coefficients,
        compiled_predictor.intercept,
        compiled_predictor.reference_rating,
        compiled_predictor.target_model_id,
        compiled_predictor.min_prediction,
        compiled_predictor.max_prediction,
        compiled_predictor.zero_inflated_probability,
        post_match_predictor.feature_ids,
        post_match_predictor.coefficients,
        post_match_predictor.intercept,
        post_match_predictor.reference_rating,
        post_match_predictor.target_model_id,
        post_match_predictor.min_prediction,
        post_match_predictor.max_prediction,
        post_match_predictor.zero_inflated_probability,
        np.asarray(kwargs["side_starts"], dtype=np.int64),
        np.asarray(kwargs["side_lengths"], dtype=np.int64),
        np.asarray(kwargs["match_day_numbers"], dtype=np.int64),
        np.asarray(kwargs["match_update_indices"], dtype=np.int64),
        np.asarray(kwargs["player_indices"], dtype=np.int64),
        np.asarray(kwargs["player_league_indices"], dtype=np.int64),
        np.asarray(kwargs["player_start_ratings"], dtype=np.float64),
        np.asarray(kwargs["player_defense_start_ratings"], dtype=np.float64),
        np.asarray(kwargs["player_start_priors"], dtype=np.float64),
        np.asarray(kwargs["start_prior_gain_ratios"], dtype=np.float64),
        np.asarray(kwargs["start_prior_stats"], dtype=np.float64),
        int(kwargs["start_prior_label_games"]),
        np.asarray(kwargs["performance"], dtype=np.float64),
        np.asarray(kwargs["performance_valid"], dtype=np.bool_),
        np.asarray(kwargs["participation_weight"], dtype=np.float64),
        np.asarray(kwargs["projected_participation_weight"], dtype=np.float64),
        np.asarray(anchor_performance, dtype=np.float64),
        np.asarray(anchor_performance_valid, dtype=np.bool_),
        np.asarray(anchor_update_weight, dtype=np.float64),
        np.asarray(anchor_market_values, dtype=np.float64),
        np.asarray(post_match_performance, dtype=np.float64),
        np.asarray(post_match_performance_valid, dtype=np.bool_),
        np.asarray(post_match_participation_weight, dtype=np.float64),
        np.asarray(kwargs["extra_values"], dtype=np.float64),
        _confidence_shock_array(kwargs.get("confidence_shock"), kwargs["extra_values"]),
        np.asarray(kwargs["off_ratings"], dtype=np.float64),
        np.asarray(kwargs["def_ratings"], dtype=np.float64),
        np.asarray(kwargs["off_confidence"], dtype=np.float64),
        np.asarray(kwargs["def_confidence"], dtype=np.float64),
        np.asarray(kwargs["off_games"], dtype=np.float64),
        np.zeros(np.asarray(kwargs["off_games"]).shape[0], dtype=np.float64),
        np.asarray(kwargs["def_games"], dtype=np.float64),
        np.asarray(kwargs["off_last_day"], dtype=np.int64),
        np.asarray(kwargs["def_last_day"], dtype=np.int64),
        use_off_def_split,
        bool(kwargs["use_projected_participation_weight"]),
        float(anchor_tolerance),
        int(anchor_projection_mode),
        bool(anchor_updates_enabled),
        float(post_match_rating_change_multiplier),
        float(post_match_rating_change_multiplier_defense),
        float(kwargs["min_rating_change_multiplier_ratio"]),
        float(kwargs["confidence_value_denom"]),
        float(kwargs["confidence_weight"]),
        float(kwargs["confidence_max_days"]),
        float(kwargs["confidence_days_ago_multiplier"]),
        float(kwargs["confidence_max_sum"]),
        float(kwargs["default_start_rating"]),
        bool(kwargs["start_use_league_quantile"]),
        float(kwargs["start_league_quantile"]),
        float(kwargs.get("start_mean_scale", 0.0)),
        np.asarray(kwargs["start_population_first_days"], dtype=np.int64),
        np.asarray(kwargs["start_experience_offsets"], dtype=np.float64),
        int(kwargs["start_max_days_ago_league_entities"]),
        float(kwargs["default_defense_start_rating"]),
        bool(kwargs["start_defense_use_league_quantile"]),
        float(kwargs["start_defense_league_quantile"]),
        float(kwargs.get("start_defense_mean_scale", 0.0)),
        np.asarray(kwargs["start_defense_population_first_days"], dtype=np.int64),
        np.asarray(kwargs["start_defense_experience_offsets"], dtype=np.float64),
        int(kwargs["start_defense_max_days_ago_league_entities"]),
        pool.day,
        pool.off_ratings,
        pool.def_ratings,
        pool.off_last_day,
        pool.def_last_day,
        pool.prior_stats,
        pool.experience_offsets,
        pool.defense_experience_offsets,
        *_start_value_arrays(kwargs.get("off_start_values"), kwargs.get("def_start_values")),
    )
    return HistoricalRatingKernelResult(
        player_indices=result[0],
        team_side_indices=result[1],
        pre_off_ratings=result[2],
        pre_def_ratings=result[3],
        predicted_offense=result[4],
        predicted_defense=result[5],
        team_ratings=result[6],
        opponent_ratings=result[7],
        pre_off_confidence=result[8],
    )


def _confidence_shock_array(
    confidence_shock: np.ndarray | None, extra_values: np.ndarray
) -> np.ndarray:
    """Per-row confidence reduction; no declared shocks is zero on every row."""
    n_rows = int(np.asarray(extra_values).shape[0])
    if confidence_shock is None:
        return np.zeros(n_rows, dtype=np.float64)
    shock = np.asarray(confidence_shock, dtype=np.float64)
    if shock.shape != (n_rows,) or not np.all(np.isfinite(shock)) or np.any(shock < 0.0):
        raise ValueError("confidence_shock must be one finite, non-negative value per row")
    return shock


@dataclass(slots=True)
class MatchSideSpans:
    side_starts: np.ndarray
    side_lengths: np.ndarray
    side_match_indices: np.ndarray
    side_team_codes: np.ndarray
    match_day_numbers: np.ndarray
    match_update_indices: np.ndarray


@dataclass(slots=True)
class HistoricalOutputArrays:
    off_ratings: np.ndarray
    def_ratings: np.ndarray
    predicted_offense: np.ndarray
    predicted_defense: np.ndarray
    rating_difference: np.ndarray
    latest_team_codes: np.ndarray
    off_confidence: np.ndarray


def build_match_side_spans(
    *,
    match_codes: np.ndarray,
    team_codes: np.ndarray,
    day_numbers: np.ndarray,
    update_codes: np.ndarray | None = None,
) -> MatchSideSpans:
    if update_codes is None:
        update_codes = match_codes
    (
        side_starts,
        side_lengths,
        side_match_indices,
        side_team_codes,
        match_day_numbers,
        match_update_indices,
        invalid_match_index,
    ) = _build_match_side_spans(match_codes, team_codes, day_numbers, update_codes)
    if invalid_match_index >= 0:
        raise ValueError("df needs exactly two different team ids per match")
    return MatchSideSpans(
        side_starts=side_starts,
        side_lengths=side_lengths,
        side_match_indices=side_match_indices,
        side_team_codes=side_team_codes,
        match_day_numbers=match_day_numbers,
        match_update_indices=match_update_indices,
    )


def scatter_historical_outputs(
    *,
    row_indices: np.ndarray,
    side_team_codes: np.ndarray,
    kernel_result: HistoricalRatingKernelResult,
    output_len: int,
    n_players: int,
) -> HistoricalOutputArrays:
    (
        off_ratings,
        def_ratings,
        predicted_offense,
        predicted_defense,
        rating_difference,
        latest_team_codes,
        off_confidence,
    ) = _scatter_historical_outputs(
        row_indices,
        side_team_codes,
        kernel_result.player_indices,
        kernel_result.team_side_indices,
        kernel_result.pre_off_ratings,
        kernel_result.pre_def_ratings,
        kernel_result.predicted_offense,
        kernel_result.predicted_defense,
        kernel_result.team_ratings,
        kernel_result.opponent_ratings,
        kernel_result.pre_off_confidence,
        int(output_len),
        int(n_players),
    )
    return HistoricalOutputArrays(
        off_ratings=off_ratings,
        def_ratings=def_ratings,
        predicted_offense=predicted_offense,
        predicted_defense=predicted_defense,
        rating_difference=rating_difference,
        latest_team_codes=latest_team_codes,
        off_confidence=off_confidence,
    )


def is_sorted_by_day_match_team(
    *,
    day_numbers: np.ndarray,
    match_codes: np.ndarray,
    team_codes: np.ndarray,
) -> bool:
    return bool(_is_sorted_by_day_match_team(day_numbers, match_codes, team_codes))


def densify_nonnegative_indices(indices: np.ndarray) -> tuple[np.ndarray, int]:
    return _densify_nonnegative_indices(indices)


def build_prediction_sample_arrays(
    *,
    compiled_predictor: CompiledPerformancePredictor,
    player_ratings: np.ndarray,
    team_ratings: np.ndarray,
    opponent_ratings: np.ndarray,
    extra_values: np.ndarray,
    predictions: np.ndarray,
    targets: np.ndarray,
    target_valid: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return _build_prediction_sample_arrays(
        compiled_predictor.feature_ids,
        compiled_predictor.reference_rating,
        _read_only(player_ratings),
        _read_only(team_ratings),
        _read_only(opponent_ratings),
        _read_only(extra_values),
        _read_only(predictions),
        _read_only(targets),
        _read_only(target_valid),
        _read_only(weights),
    )


def _defense_context_weight_array(values, enabled: bool, rows: int) -> np.ndarray:
    if not enabled:
        return np.empty(0, dtype=np.float64)
    if values is None:
        raise ValueError("Opponent defense context requires unscaled observation exposure")
    weights = np.asarray(values, dtype=np.float64)
    if weights.shape != (rows,) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Opponent context exposure must be finite, nonnegative and row-aligned")
    return weights


@njit(cache=True)
def _opponent_context_performance(
    feature_ids,
    coefficients,
    player_rating,
    team_rating,
    opponent_rating,
    extra_values,
    weights,
    start,
    length,
    intercept,
    reference_rating,
    target_model_id,
    min_prediction,
    max_prediction,
    zero_inflated_probability,
):
    """Average native responses over the opposing offensive observation population."""
    numerator = 0.0
    denominator = 0.0
    for row in range(start, start + length):
        weight = weights[row]
        if weight > 0.0:
            prediction = _predict_compiled_performance(
                feature_ids,
                coefficients,
                player_rating,
                team_rating,
                opponent_rating,
                extra_values[row],
                intercept,
                reference_rating,
                target_model_id,
                min_prediction,
                max_prediction,
                zero_inflated_probability,
            )
            if not math.isfinite(prediction):
                raise NonFiniteRatingStateError(
                    "Opponent context response must be finite for positive exposure"
                )
            numerator += weight * prediction
            denominator += weight
    if denominator <= 0.0:
        # No observed opposing population: no defensive response or learning.
        # This is unavailable evidence, never a fabricated zero or a different
        # context population. Historical zero-exposure counterfactuals are valid.
        return math.nan
    if not math.isfinite(numerator) or not math.isfinite(denominator):
        raise NonFiniteRatingStateError("Opponent context weighted response must be finite")
    return numerator / denominator


@njit(cache=True)
def _opponent_observed_response_performance(
    feature_ids,
    coefficients,
    off_ratings,
    player_indices,
    attacking_team_rating,
    defending_rating,
    extra_values,
    weights,
    start,
    length,
    intercept,
    reference_rating,
    target_model_id,
    min_prediction,
    max_prediction,
    zero_inflated_probability,
):
    """The forward attacking response at a defender's state, on observed exposure."""
    numerator = 0.0
    denominator = 0.0
    for row in range(start, start + length):
        weight = weights[row]
        if weight > 0.0:
            prediction = _predict_compiled_performance(
                feature_ids,
                coefficients,
                off_ratings[player_indices[row]],
                attacking_team_rating,
                defending_rating,
                extra_values[row],
                intercept,
                reference_rating,
                target_model_id,
                min_prediction,
                max_prediction,
                zero_inflated_probability,
            )
            if not math.isfinite(prediction):
                raise NonFiniteRatingStateError(
                    "Observed attacking response must be finite for positive exposure"
                )
            numerator += weight * prediction
            denominator += weight
    if denominator <= 0.0:
        return math.nan
    if not math.isfinite(numerator) or not math.isfinite(denominator):
        raise NonFiniteRatingStateError("Observed attacking weighted response must be finite")
    return numerator / denominator


def _arithmetic_log_step(enabled: object, compiled_predictor: object) -> bool:
    """Whether updates take the target-space step (log and logistic targets only)."""
    if not enabled:
        return False
    if compiled_predictor.target_model_id not in (
        _TARGET_MODEL_IDS["log"],
        _TARGET_MODEL_IDS["logistic"],
    ):
        raise ValueError("arithmetic_log_step requires the log or logistic target model")
    return True


def _start_mean_scale(enabled: object, compiled_predictor: object) -> float:
    """Scale of the target-scale start mean: the rating's coefficient in a log
    predictor; 0 keeps the link-scale mean."""
    if not enabled:
        return 0.0
    if compiled_predictor is None:
        raise RuntimeError("start_offense_target_scale_mean needs the compiled predictor")
    if compiled_predictor.target_model_id != _TARGET_MODEL_IDS["log"]:
        raise ValueError("start_offense_target_scale_mean requires the log target model")
    rating_terms = compiled_predictor.feature_ids == 0
    if not rating_terms.any():
        raise ValueError("start_offense_target_scale_mean requires a player_rating coefficient")
    scale = float(compiled_predictor.coefficients[rating_terms].sum())
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(
            "start_offense_target_scale_mean requires a positive player_rating coefficient"
        )
    return scale


def _entry_uncertainty(
    newcomer_uncertainty: object,
    prior_uncertainty: object,
    player_start_priors: np.ndarray,
    off_entry_weight: np.ndarray,
) -> np.ndarray:
    """Initial excess uncertainty of each entity's offense rating (0: off).

    Every entity starts with ``newcomer_uncertainty``; with a finite
    ``prior_uncertainty`` (``start_prior_evidence_gain``) an entity started
    from a prior starts with that instead, so its prior wears off with the
    evidence it accumulates rather than with its games.
    """
    value = float(newcomer_uncertainty)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("start_newcomer_uncertainty must be finite and nonnegative")
    entry_weight = np.asarray(off_entry_weight, dtype=np.float64)
    uncertainty = np.full(entry_weight.shape[0], value, dtype=np.float64)
    prior_value = float(prior_uncertainty)
    if not math.isnan(prior_value):
        if not math.isfinite(prior_value) or prior_value <= -1.0:
            raise ValueError("start_prior_uncertainty must be finite and above -1")
        priors = np.asarray(player_start_priors, dtype=np.float64)
        n_priors = min(priors.shape[0], uncertainty.shape[0])
        uncertainty[:n_priors][np.isfinite(priors[:n_priors])] = prior_value
    if (uncertainty != 0.0).any() and np.isnan(entry_weight).any():
        raise ValueError(
            "start_newcomer_uncertainty and start_prior_evidence_gain need each entity's "
            "entry evidence, which this rating state was saved without; refit the history"
        )
    return uncertainty


def _read_only(values: np.ndarray) -> np.ndarray:
    """A read-only view of an observation input the kernels only read (no copy).

    Numba types a read-only array apart from a writable one and compiles the kernel once per
    combination; callers pass these inputs both ways (a polars column's view is read-only, a computed
    array is not), so the same kernel compiled up to four times (~30 s each). One type per argument
    keeps each kernel to one compiled specialization.
    """
    view = values.view()
    view.flags.writeable = False
    return view


def _league_weights(
    offense_update_only: np.ndarray | None, participation_weight: np.ndarray
) -> np.ndarray:
    """Each row's weight as a league game: its participation weight, 0 on an update-only row
    (offense_update_flag_column: it moves the entity's rating, it is not a league game). It
    weights the row in the teammate population and in the coefficient fit's replay loss.
    None given: every row's participation weight (unchanged)."""
    weights = np.asarray(participation_weight, dtype=np.float64)
    if offense_update_only is None:
        return weights
    mask = np.asarray(offense_update_only, dtype=np.bool_)
    if mask.shape != weights.shape:
        raise ValueError("offense_update_only needs one value per row")
    return np.where(mask, 0.0, weights)


def _prediction_exponents(values: np.ndarray | None, like: np.ndarray) -> np.ndarray:
    """Each row's offense_update_prediction_exponent; none given: 0 on every row (unchanged)."""
    if values is None:
        return np.zeros(like.shape[0], dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (like.shape[0],) or not np.isfinite(values).all():
        raise ValueError("offense_update_prediction_exponent needs one finite value per row")
    return values


def run_weighted_mse_loss_kernel(
    *,
    compiled_predictor: CompiledPerformancePredictor,
    coefficient_values: np.ndarray,
    intercept: float,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    side_match_indices: np.ndarray,
    match_day_numbers: np.ndarray,
    match_update_indices: np.ndarray,
    player_indices: np.ndarray,
    player_league_indices: np.ndarray,
    player_start_ratings: np.ndarray,
    player_defense_start_ratings: np.ndarray,
    player_start_priors: np.ndarray,
    start_prior_gain_ratios: np.ndarray,
    start_prior_stats: np.ndarray,
    start_prior_label_games: int,
    start_prior_label_sums: np.ndarray,
    performance: np.ndarray,
    performance_valid: np.ndarray,
    participation_weight: np.ndarray,
    offense_update_prior_strength: np.ndarray,
    offense_update_prediction_exponent: np.ndarray | None = None,
    projected_participation_weight: np.ndarray,
    defense_weight: np.ndarray,
    defense_performance: np.ndarray,
    defense_performance_valid: np.ndarray,
    extra_values: np.ndarray,
    confidence_shock: np.ndarray | None = None,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    off_confidence: np.ndarray,
    def_confidence: np.ndarray,
    off_games: np.ndarray,
    off_entry_weight: np.ndarray,
    def_games: np.ndarray,
    off_last_day: np.ndarray,
    def_last_day: np.ndarray,
    rating_reversion_period: np.ndarray,
    rating_reversion_count: np.ndarray,
    rating_transition_code: np.ndarray,
    rating_transition_off_shifts: np.ndarray,
    rating_transition_def_shifts: np.ndarray,
    reversion_current_period: np.ndarray,
    reversion_current_period_count: np.ndarray,
    reversion_current_period_off_rating_sum: np.ndarray,
    reversion_current_period_def_rating_sum: np.ndarray,
    reversion_completed_period_count: np.ndarray,
    reversion_history_cursor: np.ndarray,
    reversion_history_off_rating: np.ndarray,
    reversion_history_def_rating: np.ndarray,
    reversion_history_count: np.ndarray,
    rating_reversion_retention: float,
    rating_reversion_defense_retention: float,
    offense_game_retention: float,
    offense_population_game_retention: float,
    offense_anchor_game_retention: float,
    rating_reversion_min_periods: int,
    rating_reversion_min_count: float,
    rating_reversion_population_anchor: int,
    use_off_def_split: bool,
    use_projected_participation_weight: bool,
    rating_change_multiplier_offense: float,
    rating_change_multiplier_defense: float,
    min_rating_change_multiplier_ratio: float,
    arithmetic_log_step: bool,
    start_newcomer_uncertainty: float,
    start_prior_uncertainty: float = math.nan,
    confidence_value_denom: float,
    confidence_weight: float,
    confidence_max_days: float,
    confidence_days_ago_multiplier: float,
    confidence_max_sum: float,
    default_start_rating: float,
    start_use_league_quantile: bool,
    start_league_quantile: float,
    start_mean_scale: float,
    start_population_first_days: np.ndarray,
    start_experience_offsets: np.ndarray,
    start_max_days_ago_league_entities: int,
    default_defense_start_rating: float,
    start_defense_use_league_quantile: bool,
    start_defense_league_quantile: float,
    start_defense_mean_scale: float,
    start_defense_population_first_days: np.ndarray,
    start_defense_experience_offsets: np.ndarray,
    start_defense_max_days_ago_league_entities: int,
    rating_update_propagation_strength: float = 0.0,
    rating_update_propagation_decay: float = 0.5,
    rating_update_propagation_iterations: int = 1,
    rating_update_relation_update_rate: float = 0.05,
    rating_update_relation_mode_id: int = _RATING_UPDATE_RELATION_MODE_PROVENANCE,
    rating_update_propagation_cross_weight_power: float = 0.0,
    rating_update_schedule_direct_weight: float = 1.0,
    rating_update_schedule_common_weight: float = 1.0,
    rating_update_schedule_score_scale: float = 1.0,
    rating_update_relation_decay_days: float = 0.0,
    side_league_indices: np.ndarray | None = None,
    player_current_league: np.ndarray | None = None,
    population_anchor: np.ndarray | None = None,
    teammate_feature_column: int = -1,
    teammate_population: np.ndarray | None = None,
    teammate_log: bool = True,
    offense_update_only: np.ndarray | None = None,
    shared_defense_credit: bool = False,
    defense_prediction_uses_opponent_role: bool = False,
    defense_prediction_uses_team_mixture: bool = False,
    projected_defense_weight: np.ndarray | None = None,
    off_start_values: np.ndarray | None = None,
    def_start_values: np.ndarray | None = None,
    defense_opponent_context: bool = False,
    defense_context_weight: np.ndarray | None = None,
    defense_prediction_uses_observed_team_mixture: bool = False,
    teammate_rate: bool = False,
    team_rate: bool = False,
    rating_reversion_team_shrink: float = 0.0,
    start_experience_split: bool = False,
    row_league_indices: np.ndarray | None = None,
    league_start_ratings: np.ndarray | None = None,
    league_defense_start_ratings: np.ndarray | None = None,
) -> float:
    if defense_prediction_uses_observed_team_mixture and (
        not defense_opponent_context
        or not use_off_def_split
        or defense_prediction_uses_opponent_role
        or defense_prediction_uses_team_mixture
    ):
        raise ValueError(
            "Observed team mixture requires split opponent observation context "
            "and is distinct from legacy role and projected mixture modes"
        )
    if defense_opponent_context and defense_prediction_uses_team_mixture:
        raise ValueError("Raw observed context and projected team mixture are distinct modes")
    if defense_prediction_uses_team_mixture and not (
        use_off_def_split and shared_defense_credit and defense_prediction_uses_opponent_role
    ):
        raise ValueError("Team-mixture prediction requires shared opponent-role defense")
    side_leagues, current_leagues = _league_propagation_arrays(
        side_league_indices, player_current_league, off_ratings.shape[0]
    )
    current_league_arrays = _current_league_kernel_arrays(
        row_league_indices,
        league_start_ratings,
        league_defense_start_ratings,
    )
    current_league_pool = (
        None
        if current_league_arrays is None
        else (*current_league_arrays, player_league_indices.copy())
    )
    return _run_weighted_mse_loss_kernel(
        compiled_predictor.feature_ids,
        coefficient_values,
        float(intercept),
        compiled_predictor.defense_intercept_for(coefficient_values, float(intercept)),
        compiled_predictor.reference_rating,
        compiled_predictor.target_model_id,
        compiled_predictor.min_prediction,
        compiled_predictor.max_prediction,
        compiled_predictor.zero_inflated_probability,
        side_starts,
        side_lengths,
        side_match_indices,
        match_day_numbers,
        match_update_indices,
        player_indices,
        player_league_indices,
        player_start_ratings,
        player_defense_start_ratings,
        player_start_priors,
        start_prior_gain_ratios,
        start_prior_stats,
        start_prior_label_games,
        start_prior_label_sums,
        _read_only(performance),
        _read_only(performance_valid),
        _read_only(participation_weight),
        _read_only(offense_update_prior_strength),
        _read_only(_prediction_exponents(offense_update_prediction_exponent, participation_weight)),
        _read_only(projected_participation_weight),
        _read_only(
            projected_participation_weight
            if projected_defense_weight is None
            else projected_defense_weight
        ),
        _read_only(defense_weight),
        _read_only(defense_performance),
        _read_only(defense_performance_valid),
        extra_values,
        _confidence_shock_array(confidence_shock, extra_values),
        off_ratings,
        def_ratings,
        off_confidence,
        def_confidence,
        off_games,
        off_entry_weight,
        def_games,
        off_last_day,
        def_last_day,
        rating_reversion_period,
        rating_reversion_count,
        rating_transition_code,
        rating_transition_off_shifts,
        rating_transition_def_shifts,
        reversion_current_period,
        reversion_current_period_count,
        reversion_current_period_off_rating_sum,
        reversion_current_period_def_rating_sum,
        reversion_completed_period_count,
        reversion_history_cursor,
        reversion_history_off_rating,
        reversion_history_def_rating,
        reversion_history_count,
        rating_reversion_retention,
        rating_reversion_defense_retention,
        offense_game_retention,
        offense_population_game_retention,
        offense_anchor_game_retention,
        rating_reversion_min_periods,
        rating_reversion_min_count,
        rating_reversion_population_anchor,
        use_off_def_split,
        shared_defense_credit,
        defense_prediction_uses_opponent_role,
        defense_prediction_uses_team_mixture,
        use_projected_participation_weight,
        rating_change_multiplier_offense,
        rating_change_multiplier_defense,
        min_rating_change_multiplier_ratio,
        _arithmetic_log_step(arithmetic_log_step, compiled_predictor),
        _entry_uncertainty(
            start_newcomer_uncertainty,
            start_prior_uncertainty,
            player_start_priors,
            off_entry_weight,
        ),
        confidence_value_denom,
        confidence_weight,
        confidence_max_days,
        confidence_days_ago_multiplier,
        confidence_max_sum,
        default_start_rating,
        start_use_league_quantile,
        start_league_quantile,
        start_mean_scale,
        start_population_first_days,
        start_experience_offsets,
        start_max_days_ago_league_entities,
        default_defense_start_rating,
        start_defense_use_league_quantile,
        start_defense_league_quantile,
        start_defense_mean_scale,
        start_defense_population_first_days,
        start_defense_experience_offsets,
        start_defense_max_days_ago_league_entities,
        rating_update_propagation_strength,
        rating_update_propagation_decay,
        rating_update_propagation_iterations,
        rating_update_relation_update_rate,
        rating_update_relation_mode_id,
        rating_update_propagation_cross_weight_power,
        rating_update_schedule_direct_weight,
        rating_update_schedule_common_weight,
        rating_update_schedule_score_scale,
        rating_update_relation_decay_days,
        side_leagues,
        current_leagues,
        _population_anchor_array(population_anchor),
        int(teammate_feature_column),
        _teammate_population_array(teammate_population, teammate_feature_column),
        bool(teammate_log),
        _read_only(_league_weights(offense_update_only, participation_weight)),
        *_start_value_arrays(off_start_values, def_start_values),
        bool(defense_opponent_context),
        _defense_context_weight_array(
            defense_context_weight, defense_opponent_context, extra_values.shape[0]
        ),
        bool(defense_prediction_uses_observed_team_mixture),
        teammate_rate=bool(teammate_rate),
        team_rate=bool(team_rate),
        rating_reversion_team_shrink=rating_reversion_team_shrink,
        start_experience_split=bool(start_experience_split),
        current_league_pool=current_league_pool,
    )


def run_historical_rating_kernel(
    *,
    compiled_predictor: CompiledPerformancePredictor,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    side_match_indices: np.ndarray,
    match_day_numbers: np.ndarray,
    match_update_indices: np.ndarray,
    player_indices: np.ndarray,
    player_league_indices: np.ndarray,
    player_start_ratings: np.ndarray,
    player_defense_start_ratings: np.ndarray,
    player_start_priors: np.ndarray,
    start_prior_gain_ratios: np.ndarray,
    start_prior_stats: np.ndarray,
    start_prior_label_games: int,
    start_prior_label_sums: np.ndarray,
    performance: np.ndarray,
    performance_valid: np.ndarray,
    participation_weight: np.ndarray,
    offense_update_prior_strength: np.ndarray,
    offense_update_prediction_exponent: np.ndarray | None = None,
    projected_participation_weight: np.ndarray,
    defense_weight: np.ndarray,
    defense_performance: np.ndarray,
    defense_performance_valid: np.ndarray,
    extra_values: np.ndarray,
    confidence_shock: np.ndarray | None = None,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    off_confidence: np.ndarray,
    def_confidence: np.ndarray,
    off_games: np.ndarray,
    off_entry_weight: np.ndarray,
    def_games: np.ndarray,
    off_last_day: np.ndarray,
    def_last_day: np.ndarray,
    rating_reversion_period: np.ndarray,
    rating_reversion_count: np.ndarray,
    rating_transition_code: np.ndarray,
    rating_transition_off_shifts: np.ndarray,
    rating_transition_def_shifts: np.ndarray,
    reversion_current_period: np.ndarray,
    reversion_current_period_count: np.ndarray,
    reversion_current_period_off_rating_sum: np.ndarray,
    reversion_current_period_def_rating_sum: np.ndarray,
    reversion_completed_period_count: np.ndarray,
    reversion_history_cursor: np.ndarray,
    reversion_history_off_rating: np.ndarray,
    reversion_history_def_rating: np.ndarray,
    reversion_history_count: np.ndarray,
    rating_reversion_retention: float,
    rating_reversion_defense_retention: float,
    offense_game_retention: float,
    offense_population_game_retention: float,
    offense_anchor_game_retention: float,
    rating_reversion_min_periods: int,
    rating_reversion_min_count: float,
    rating_reversion_population_anchor: int,
    use_off_def_split: bool,
    use_projected_participation_weight: bool,
    rating_change_multiplier_offense: float,
    rating_change_multiplier_defense: float,
    min_rating_change_multiplier_ratio: float,
    arithmetic_log_step: bool,
    start_newcomer_uncertainty: float,
    start_prior_uncertainty: float = math.nan,
    confidence_value_denom: float,
    confidence_weight: float,
    confidence_max_days: float,
    confidence_days_ago_multiplier: float,
    confidence_max_sum: float,
    default_start_rating: float,
    start_use_league_quantile: bool,
    start_league_quantile: float,
    start_mean_scale: float,
    start_population_first_days: np.ndarray,
    start_experience_offsets: np.ndarray,
    start_max_days_ago_league_entities: int,
    default_defense_start_rating: float,
    start_defense_use_league_quantile: bool,
    start_defense_league_quantile: float,
    start_defense_mean_scale: float,
    start_defense_population_first_days: np.ndarray,
    start_defense_experience_offsets: np.ndarray,
    start_defense_max_days_ago_league_entities: int,
    rating_update_propagation_strength: float = 0.0,
    rating_update_propagation_decay: float = 0.5,
    rating_update_propagation_iterations: int = 1,
    rating_update_relation_update_rate: float = 0.05,
    rating_update_relation_mode_id: int = _RATING_UPDATE_RELATION_MODE_PROVENANCE,
    rating_update_propagation_cross_weight_power: float = 0.0,
    rating_update_schedule_direct_weight: float = 1.0,
    rating_update_schedule_common_weight: float = 1.0,
    rating_update_schedule_score_scale: float = 1.0,
    rating_update_relation_decay_days: float = 0.0,
    start_pool: StartPoolArrays | None = None,
    side_league_indices: np.ndarray | None = None,
    player_current_league: np.ndarray | None = None,
    population_anchor: np.ndarray | None = None,
    teammate_feature_column: int = -1,
    teammate_population: np.ndarray | None = None,
    teammate_log: bool = True,
    offense_update_only: np.ndarray | None = None,
    shared_defense_credit: bool = False,
    defense_prediction_uses_opponent_role: bool = False,
    defense_prediction_uses_team_mixture: bool = False,
    projected_defense_weight: np.ndarray | None = None,
    off_start_values: np.ndarray | None = None,
    def_start_values: np.ndarray | None = None,
    defense_opponent_context: bool = False,
    defense_context_weight: np.ndarray | None = None,
    defense_prediction_uses_observed_team_mixture: bool = False,
    team_entity: TeamEntityArrays | None = None,
    league_level: LeagueLevelArrays | None = None,
    teammate_rate: bool = False,
    team_rate: bool = False,
    defense_team_entity: TeamEntityArrays | None = None,
    defense_team_entity_rating_scale: bool = False,
    opponent_context_entity: tuple[TeamEntityArrays | None, int, int] | None = None,
    opponent_context_secondary_column: int = 0,
    opponent_context_secondary_weight: float = 0.0,
    opponent_context_entity_2: tuple | None = None,
    rating_reversion_team_shrink: float = 0.0,
    start_experience_split: bool = False,
    team_budget_rate: bool = False,
    row_league_indices: np.ndarray | None = None,
    league_start_ratings: np.ndarray | None = None,
    league_defense_start_ratings: np.ndarray | None = None,
) -> HistoricalRatingKernelResult:
    # The opponent context term (off: None): the team state (None: it learns nothing and the term reads 0), where
    # the term is written in the context values and where its context column is read.
    # A secondary context column (off: weight 0) adds its weight times that column to each context value read.
    opponent_context_state_column = opponent_context_column = -1
    opponent_context_team_entity = None
    if opponent_context_entity:
        opponent_context_team_entity, opponent_context_state_column, opponent_context_column = (
            opponent_context_entity
        )
    if defense_team_entity_rating_scale:
        defense_team_entity_rating_scale = _defense_team_entity_rating_scale(compiled_predictor)
    if defense_prediction_uses_observed_team_mixture and (
        not defense_opponent_context
        or not use_off_def_split
        or defense_prediction_uses_opponent_role
        or defense_prediction_uses_team_mixture
    ):
        raise ValueError(
            "Observed team mixture requires split opponent observation context "
            "and is distinct from legacy role and projected mixture modes"
        )
    if defense_opponent_context and defense_prediction_uses_team_mixture:
        raise ValueError("Raw observed context and projected team mixture are distinct modes")
    if defense_prediction_uses_team_mixture and not (
        use_off_def_split and shared_defense_credit and defense_prediction_uses_opponent_role
    ):
        raise ValueError("Team-mixture prediction requires shared opponent-role defense")
    side_leagues, current_leagues = _league_propagation_arrays(
        side_league_indices, player_current_league, off_ratings.shape[0]
    )
    current_league_arrays = _current_league_kernel_arrays(
        row_league_indices,
        league_start_ratings,
        league_defense_start_ratings,
    )
    pool = (
        start_pool
        if start_pool is not None
        else StartPoolArrays.from_current(
            off_ratings,
            def_ratings,
            off_last_day,
            def_last_day,
            start_prior_stats,
            start_experience_offsets,
            start_defense_experience_offsets,
            player_league_indices if current_league_arrays is not None else None,
        )
    )
    current_league_pool = (
        None
        if current_league_arrays is None
        else (*current_league_arrays, pool.player_league_indices)
    )
    (
        out_player_indices,
        out_team_side_indices,
        pre_off,
        pre_def,
        pred_off,
        pred_def,
        team_ratings,
        opponent_ratings,
        pre_off_confidence,
        league_off_levels,
        league_def_levels,
    ) = _run_historical_rating_kernel(
        compiled_predictor.feature_ids,
        compiled_predictor.coefficients,
        compiled_predictor.intercept,
        compiled_predictor.defense_intercept,
        compiled_predictor.reference_rating,
        compiled_predictor.target_model_id,
        compiled_predictor.min_prediction,
        compiled_predictor.max_prediction,
        compiled_predictor.zero_inflated_probability,
        side_starts,
        side_lengths,
        side_match_indices,
        match_day_numbers,
        match_update_indices,
        player_indices,
        player_league_indices,
        player_start_ratings,
        player_defense_start_ratings,
        player_start_priors,
        start_prior_gain_ratios,
        start_prior_stats,
        start_prior_label_games,
        start_prior_label_sums,
        _read_only(performance),
        _read_only(performance_valid),
        _read_only(participation_weight),
        _read_only(offense_update_prior_strength),
        _read_only(_prediction_exponents(offense_update_prediction_exponent, participation_weight)),
        _read_only(projected_participation_weight),
        _read_only(
            projected_participation_weight
            if projected_defense_weight is None
            else projected_defense_weight
        ),
        _read_only(defense_weight),
        _read_only(defense_performance),
        _read_only(defense_performance_valid),
        extra_values,
        _confidence_shock_array(confidence_shock, extra_values),
        off_ratings,
        def_ratings,
        off_confidence,
        def_confidence,
        off_games,
        off_entry_weight,
        def_games,
        off_last_day,
        def_last_day,
        rating_reversion_period,
        rating_reversion_count,
        rating_transition_code,
        rating_transition_off_shifts,
        rating_transition_def_shifts,
        reversion_current_period,
        reversion_current_period_count,
        reversion_current_period_off_rating_sum,
        reversion_current_period_def_rating_sum,
        reversion_completed_period_count,
        reversion_history_cursor,
        reversion_history_off_rating,
        reversion_history_def_rating,
        reversion_history_count,
        rating_reversion_retention,
        rating_reversion_defense_retention,
        offense_game_retention,
        offense_population_game_retention,
        offense_anchor_game_retention,
        rating_reversion_min_periods,
        rating_reversion_min_count,
        rating_reversion_population_anchor,
        bool(use_off_def_split),
        bool(shared_defense_credit),
        bool(defense_prediction_uses_opponent_role),
        bool(defense_prediction_uses_team_mixture),
        bool(use_projected_participation_weight),
        float(rating_change_multiplier_offense),
        float(rating_change_multiplier_defense),
        float(min_rating_change_multiplier_ratio),
        _arithmetic_log_step(arithmetic_log_step, compiled_predictor),
        _entry_uncertainty(
            start_newcomer_uncertainty,
            start_prior_uncertainty,
            player_start_priors,
            off_entry_weight,
        ),
        float(confidence_value_denom),
        float(confidence_weight),
        float(confidence_max_days),
        float(confidence_days_ago_multiplier),
        float(confidence_max_sum),
        float(default_start_rating),
        bool(start_use_league_quantile),
        float(start_league_quantile),
        float(start_mean_scale),
        np.asarray(start_population_first_days, dtype=np.int64),
        np.asarray(start_experience_offsets, dtype=np.float64),
        int(start_max_days_ago_league_entities),
        float(default_defense_start_rating),
        bool(start_defense_use_league_quantile),
        float(start_defense_league_quantile),
        float(start_defense_mean_scale),
        np.asarray(start_defense_population_first_days, dtype=np.int64),
        np.asarray(start_defense_experience_offsets, dtype=np.float64),
        int(start_defense_max_days_ago_league_entities),
        float(rating_update_propagation_strength),
        float(rating_update_propagation_decay),
        int(rating_update_propagation_iterations),
        float(rating_update_relation_update_rate),
        int(rating_update_relation_mode_id),
        float(rating_update_propagation_cross_weight_power),
        float(rating_update_schedule_direct_weight),
        float(rating_update_schedule_common_weight),
        float(rating_update_schedule_score_scale),
        float(rating_update_relation_decay_days),
        pool.day,
        pool.off_ratings,
        pool.def_ratings,
        pool.off_last_day,
        pool.def_last_day,
        pool.prior_stats,
        pool.experience_offsets,
        pool.defense_experience_offsets,
        side_leagues,
        current_leagues,
        _population_anchor_array(population_anchor),
        int(teammate_feature_column),
        _teammate_population_array(teammate_population, teammate_feature_column),
        bool(teammate_log),
        _read_only(_league_weights(offense_update_only, participation_weight)),
        *_start_value_arrays(off_start_values, def_start_values),
        *_team_entity_kernel_args(team_entity),
        *_team_entity_kernel_args(defense_team_entity),
        bool(defense_opponent_context),
        _read_only(
            _defense_context_weight_array(
                defense_context_weight, defense_opponent_context, extra_values.shape[0]
            )
        ),
        bool(defense_prediction_uses_observed_team_mixture),
        *_league_level_kernel_args(league_level),
        teammate_rate=bool(teammate_rate),
        team_rate=bool(team_rate),
        defense_team_entity_rating_scale=defense_team_entity_rating_scale,
        opponent_context_args=_team_entity_kernel_args(opponent_context_team_entity),
        opponent_context_state_column=int(opponent_context_state_column),
        opponent_context_column=int(opponent_context_column),
        opponent_context_secondary_column=opponent_context_secondary_column,
        opponent_context_secondary_weight=opponent_context_secondary_weight,
        opponent_context_entity_2=opponent_context_entity_2,
        rating_reversion_team_shrink=rating_reversion_team_shrink,
        start_experience_split=bool(start_experience_split),
        team_budget_rate=bool(team_budget_rate),
        current_league_pool=current_league_pool,
    )
    return HistoricalRatingKernelResult(
        player_indices=out_player_indices,
        team_side_indices=out_team_side_indices,
        pre_off_ratings=pre_off,
        pre_def_ratings=pre_def,
        predicted_offense=pred_off,
        predicted_defense=pred_def,
        team_ratings=team_ratings,
        opponent_ratings=opponent_ratings,
        pre_off_confidence=pre_off_confidence,
        league_off_levels=league_off_levels,
        league_def_levels=league_def_levels,
    )


def predict_match_player_changes(
    *,
    compiled_predictor: CompiledPerformancePredictor,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    off_confidence: np.ndarray,
    def_confidence: np.ndarray,
    performance: np.ndarray,
    performance_valid: np.ndarray,
    participation_weight: np.ndarray,
    offense_update_prior_strength: np.ndarray,
    offense_update_prediction_exponent: np.ndarray | None = None,
    defense_weight: np.ndarray,
    defense_performance: np.ndarray,
    defense_performance_valid: np.ndarray,
    extra_values: np.ndarray,
    confidence_shock: np.ndarray | None = None,
    off_team_rating: np.ndarray,
    off_opponent_rating: np.ndarray,
    def_team_rating: np.ndarray,
    def_opponent_rating: np.ndarray,
    team_defense_performance: float,
    team_mean_defense_performance: float,
    use_off_def_split: bool,
    defense_prediction_uses_opponent_role: bool = False,
    defense_prediction_uses_team_mixture: bool = False,
    rating_change_multiplier_offense: float,
    rating_change_multiplier_defense: float,
    min_rating_change_multiplier_ratio: float,
    arithmetic_log_step: bool,
    confidence_value_denom: float,
    confidence_weight: float,
) -> MatchPredictionResult:
    if defense_prediction_uses_team_mixture:
        raise ValueError(
            "Team-mixture defense prediction requires the paired opponent roster; "
            "use the historical rating kernel"
        )
    pred_off, pred_def, off_changes, def_changes = _predict_match_player_changes(
        compiled_predictor.feature_ids,
        compiled_predictor.coefficients,
        compiled_predictor.intercept,
        compiled_predictor.defense_intercept,
        compiled_predictor.reference_rating,
        compiled_predictor.target_model_id,
        compiled_predictor.min_prediction,
        compiled_predictor.max_prediction,
        compiled_predictor.zero_inflated_probability,
        off_ratings,
        def_ratings,
        off_confidence,
        def_confidence,
        performance,
        performance_valid,
        participation_weight,
        offense_update_prior_strength,
        _prediction_exponents(offense_update_prediction_exponent, participation_weight),
        defense_weight,
        defense_performance,
        defense_performance_valid,
        extra_values,
        _confidence_shock_array(confidence_shock, extra_values),
        off_team_rating,
        off_opponent_rating,
        def_team_rating,
        def_opponent_rating,
        float(team_defense_performance),
        float(team_mean_defense_performance),
        bool(use_off_def_split),
        bool(defense_prediction_uses_opponent_role),
        bool(defense_prediction_uses_team_mixture),
        float(rating_change_multiplier_offense),
        float(rating_change_multiplier_defense),
        float(min_rating_change_multiplier_ratio),
        _arithmetic_log_step(arithmetic_log_step, compiled_predictor),
        float(confidence_value_denom),
        float(confidence_weight),
    )
    return MatchPredictionResult(
        predicted_offense=pred_off,
        predicted_defense=pred_def,
        offense_changes=off_changes,
        defense_changes=def_changes,
        offense_confidence_weights=np.where(
            performance_valid & np.isfinite(participation_weight) & (participation_weight > 0.0),
            participation_weight,
            0.0,
        ),
        defense_confidence_weights=np.where(
            np.isfinite(defense_weight)
            & (defense_weight > 0.0)
            & np.isfinite(team_defense_performance)
            & (use_off_def_split | performance_valid),
            defense_weight,
            0.0,
        ),
    )


def compiled_predictor_signature(
    predictor: PerformancePredictor,
    extra_features: list[str],
) -> tuple:
    """Return a stable semantic signature, without constructing numeric state."""
    predictor.validate_state()
    target_model = predictor.target_model
    if target_model.name == "auto":
        target_model = target_model.selected_model
    signature = (
        tuple((str(k), float(v)) for k, v in predictor.coefficients.items()),
        predictor.uncentered_intercept,
        None if math.isnan(predictor.reference_rating) else float(predictor.reference_rating),
        target_model.name,
        None if predictor.min_prediction is None else float(predictor.min_prediction),
        None if predictor.max_prediction is None else float(predictor.max_prediction),
        float(getattr(target_model, "nonzero_probability", 1.0)),
        tuple(extra_features),
    )
    gaps = _defense_center_gap_values(predictor)
    if gaps is None:
        return signature
    return (*signature, tuple(zip(predictor.coefficients, gaps, strict=True)))


def _defense_center_gap_values(predictor: PerformancePredictor) -> list[float] | None:
    """Per-coefficient defense center gaps, or None when every gap is zero (a shared intercept)."""
    gaps = getattr(predictor, "defense_center_gaps", None) or {}
    values = [float(gaps.get(feature, 0.0)) for feature in predictor.coefficients]
    return values if any(value != 0.0 for value in values) else None


@njit(cache=True, nogil=True)
def _build_prediction_sample_arrays(
    feature_ids: np.ndarray,
    reference_rating: float,
    player_ratings: np.ndarray,
    team_ratings: np.ndarray,
    opponent_ratings: np.ndarray,
    extra_values: np.ndarray,
    predictions: np.ndarray,
    targets: np.ndarray,
    target_valid: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_valid = 0
    for index in range(predictions.shape[0]):
        if target_valid[index] and math.isfinite(weights[index]) and weights[index] > 0.0:
            n_valid += 1

    sample_features = np.empty((n_valid, feature_ids.shape[0]), dtype=np.float64)
    sample_predictions = np.empty(n_valid, dtype=np.float64)
    sample_targets = np.empty(n_valid, dtype=np.float64)
    sample_weights = np.empty(n_valid, dtype=np.float64)
    sample_index = 0
    for index in range(predictions.shape[0]):
        if not (target_valid[index] and math.isfinite(weights[index]) and weights[index] > 0.0):
            continue
        player_rating = player_ratings[index]
        team_rating = team_ratings[index]
        opponent_rating = opponent_ratings[index]
        rating_mean = 0.5 * player_rating + 0.5 * opponent_rating
        team_rating_diff = team_rating - opponent_rating
        for feature_index in range(feature_ids.shape[0]):
            sample_features[sample_index, feature_index] = _feature_value(
                feature_ids[feature_index],
                player_rating,
                team_rating,
                opponent_rating,
                rating_mean,
                team_rating_diff,
                reference_rating,
                extra_values[index],
            )
        sample_predictions[sample_index] = predictions[index]
        sample_targets[sample_index] = targets[index]
        sample_weights[sample_index] = weights[index]
        sample_index += 1

    return sample_features, sample_predictions, sample_targets, sample_weights


@njit(cache=True, nogil=True)
def _run_weighted_mse_direct_kernel(
    feature_ids: np.ndarray,
    coefficients: np.ndarray,
    intercept: float,
    defense_intercept: float,
    reference_rating: float,
    target_model_id: int,
    min_prediction: float,
    max_prediction: float,
    zero_inflated_probability: float,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    side_match_indices: np.ndarray,
    match_day_numbers: np.ndarray,
    match_update_indices: np.ndarray,
    player_indices: np.ndarray,
    player_league_indices: np.ndarray,
    player_start_ratings: np.ndarray,
    player_defense_start_ratings: np.ndarray,
    player_start_priors: np.ndarray,
    start_prior_gain_ratios: np.ndarray,
    start_prior_stats: np.ndarray,
    start_prior_label_games: int,
    start_prior_label_sums: np.ndarray,
    performance: np.ndarray,
    performance_valid: np.ndarray,
    participation_weight: np.ndarray,
    offense_update_prior_strength: np.ndarray,
    offense_update_prediction_exponent: np.ndarray,
    projected_participation_weight: np.ndarray,
    projected_defense_weight: np.ndarray,
    defense_weight: np.ndarray,
    defense_performance: np.ndarray,
    defense_performance_valid: np.ndarray,
    extra_values: np.ndarray,
    confidence_shock: np.ndarray,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    off_confidence: np.ndarray,
    def_confidence: np.ndarray,
    off_games: np.ndarray,
    off_entry_weight: np.ndarray,
    def_games: np.ndarray,
    off_last_day: np.ndarray,
    def_last_day: np.ndarray,
    rating_reversion_period: np.ndarray,
    rating_reversion_count: np.ndarray,
    rating_transition_code: np.ndarray,
    rating_transition_off_shifts: np.ndarray,
    rating_transition_def_shifts: np.ndarray,
    reversion_current_period: np.ndarray,
    reversion_current_period_count: np.ndarray,
    reversion_current_period_off_rating_sum: np.ndarray,
    reversion_current_period_def_rating_sum: np.ndarray,
    reversion_completed_period_count: np.ndarray,
    reversion_history_cursor: np.ndarray,
    reversion_history_off_rating: np.ndarray,
    reversion_history_def_rating: np.ndarray,
    reversion_history_count: np.ndarray,
    rating_reversion_retention: float,
    rating_reversion_defense_retention: float,
    offense_game_retention: float,
    offense_population_game_retention: float,
    offense_anchor_game_retention: float,
    rating_reversion_min_periods: int,
    rating_reversion_min_count: float,
    rating_reversion_population_anchor: int,
    use_off_def_split: bool,
    shared_defense_credit: bool,
    defense_prediction_uses_opponent_role: bool,
    defense_prediction_uses_team_mixture: bool,
    use_projected_participation_weight: bool,
    rating_change_multiplier_offense: float,
    rating_change_multiplier_defense: float,
    min_rating_change_multiplier_ratio: float,
    arithmetic_log_step: bool,
    entry_uncertainty: np.ndarray,
    confidence_value_denom: float,
    confidence_weight: float,
    confidence_max_days: float,
    confidence_days_ago_multiplier: float,
    confidence_max_sum: float,
    default_start_rating: float,
    start_use_league_quantile: bool,
    start_league_quantile: float,
    start_mean_scale: float,
    start_population_first_days: np.ndarray,
    start_experience_offsets: np.ndarray,
    start_max_days_ago_league_entities: int,
    default_defense_start_rating: float,
    start_defense_use_league_quantile: bool,
    start_defense_league_quantile: float,
    start_defense_mean_scale: float,
    start_defense_population_first_days: np.ndarray,
    start_defense_experience_offsets: np.ndarray,
    start_defense_max_days_ago_league_entities: int,
    rating_update_propagation_strength: float,
    rating_update_propagation_decay: float,
    rating_update_propagation_iterations: int,
    rating_update_relation_update_rate: float,
    rating_update_relation_mode_id: int,
    rating_update_propagation_cross_weight_power: float,
    rating_update_schedule_direct_weight: float,
    rating_update_schedule_common_weight: float,
    rating_update_schedule_score_scale: float,
    rating_update_relation_decay_days: float,
    compute_gradient: bool,
    side_league_indices: np.ndarray,
    player_current_league: np.ndarray,
    population_anchor: np.ndarray,
    teammate_feature_column: int,
    teammate_population: np.ndarray,
    teammate_log: bool,
    league_weight: np.ndarray,
    off_start_values: np.ndarray,
    def_start_values: np.ndarray,
    defense_opponent_context: bool = False,
    defense_context_weight: np.ndarray | None = None,
    defense_prediction_uses_observed_team_mixture: bool = False,
    teammate_rate: bool = False,
    team_rate: bool = False,
    rating_reversion_team_shrink: float = 0.0,
    start_experience_split: bool = False,
    team_budget_rate: bool = False,
    current_league_pool: tuple | None = None,
) -> tuple[float, np.ndarray, float]:
    n_occurrences = player_indices.shape[0]
    n_matches = match_day_numbers.shape[0]
    if current_league_pool is not None:
        (
            row_league_indices,
            _league_start_ratings,
            _league_defense_start_ratings,
            frozen_player_league_indices,
        ) = current_league_pool
    pending_player_indices = np.empty(n_occurrences, dtype=np.int64)
    pending_pre_off = np.empty(n_occurrences, dtype=np.float64)
    pending_off_changes = np.empty(n_occurrences, dtype=np.float64)
    pending_def_changes = np.empty(n_occurrences, dtype=np.float64)
    pending_off_steps = np.zeros(n_occurrences, dtype=np.float64)
    pending_def_steps = np.zeros(n_occurrences, dtype=np.float64)
    pending_off_confidence_weights = np.empty(n_occurrences, dtype=np.float64)
    pending_def_confidence_weights = np.empty(n_occurrences, dtype=np.float64)
    pending_day_numbers = np.empty(n_occurrences, dtype=np.int64)
    pending_side_indices = np.empty(n_occurrences, dtype=np.int64)
    rating_update_graph = _new_rating_update_graph(
        off_ratings.shape[0],
        rating_update_propagation_strength,
        rating_update_relation_mode_id,
    )
    pending_position = 0
    pending_occ_start = 0
    last_update_index = -1
    league_cache_size = _league_slot_count(player_league_indices, start_population_first_days)
    cached_offense_start_ratings = np.full(league_cache_size, math.nan)
    cached_defense_start_ratings = np.full(league_cache_size, math.nan)
    population_off_sums = np.zeros(league_cache_size)
    population_off_counts = np.full(league_cache_size, -1, dtype=np.int64)
    population_def_sums = np.zeros(league_cache_size)
    population_def_counts = np.full(league_cache_size, -1, dtype=np.int64)
    cached_start_day = -1
    frozen_off_ratings = off_ratings.copy()
    frozen_def_ratings = def_ratings.copy()
    frozen_off_last_day = off_last_day.copy()
    frozen_def_last_day = def_last_day.copy()
    frozen_prior_stats = start_prior_stats.copy()
    frozen_experience_offsets = start_experience_offsets.copy()
    frozen_defense_experience_offsets = start_defense_experience_offsets.copy()
    start_pool_day = -1
    no_leagues = np.empty(0, dtype=np.int64)
    if current_league_pool is not None:
        frozen_player_league_indices[:] = player_league_indices
        pool_members = _new_league_members(
            player_league_indices,
            player_league_indices,
            side_starts,
            side_lengths,
            player_indices,
            no_leagues,
            row_league_indices,
        )
    else:
        pool_members = _new_league_members(
            player_league_indices,
            player_league_indices,
            side_starts,
            side_lengths,
            player_indices,
            no_leagues,
            no_leagues,
        )
    # ``pool_members`` holds the leagues of every row before this one's players.
    pool_synced_row = 0
    active_rate_memo = _new_active_rate_memo(
        pool_members, off_ratings.shape[0], offense_population_game_retention < 1.0
    )
    propagation_members = _new_league_members(
        player_current_league,
        player_current_league,
        side_starts,
        side_lengths,
        player_indices,
        side_league_indices,
        no_leagues,
    )

    gradient = np.zeros(feature_ids.shape[0], dtype=np.float64)
    intercept_gradient_sum = 0.0
    weighted_error_sum = 0.0
    weight_sum = 0.0

    for match_index in range(n_matches):
        update_index = match_update_indices[match_index]
        if last_update_index != -1 and update_index != last_update_index:
            if (
                match_day_numbers[match_index] == cached_start_day
                and start_pool_day != cached_start_day
            ):
                _freeze_day_start_pool(
                    off_ratings,
                    def_ratings,
                    off_last_day,
                    def_last_day,
                    start_prior_stats,
                    start_experience_offsets,
                    start_defense_experience_offsets,
                    frozen_off_ratings,
                    frozen_def_ratings,
                    frozen_off_last_day,
                    frozen_def_last_day,
                    frozen_prior_stats,
                    frozen_experience_offsets,
                    frozen_defense_experience_offsets,
                )
                start_pool_day = cached_start_day
            _apply_league_rating_update_propagation(
                off_ratings,
                def_ratings,
                pending_player_indices[:pending_position],
                pending_side_indices[:pending_position],
                pending_off_changes[:pending_position],
                pending_def_changes[:pending_position],
                side_league_indices,
                player_current_league,
                propagation_members,
                rating_update_propagation_strength,
                rating_update_relation_mode_id,
                use_off_def_split,
            )
            settled_label_games = (
                0 if start_prior_label_sums.shape[0] > 0 else start_prior_label_games
            )
            _apply_player_rating_updates(
                off_ratings,
                def_ratings,
                off_confidence,
                def_confidence,
                off_games,
                off_entry_weight,
                def_games,
                off_last_day,
                def_last_day,
                pending_player_indices[:pending_position],
                pending_pre_off[:pending_position],
                pending_off_changes[:pending_position],
                pending_def_changes[:pending_position],
                pending_off_confidence_weights[:pending_position],
                pending_def_confidence_weights[:pending_position],
                pending_day_numbers[:pending_position],
                confidence_max_days,
                confidence_days_ago_multiplier,
                confidence_max_sum,
                rating_update_graph,
                rating_update_propagation_strength,
                rating_update_propagation_decay,
                rating_update_propagation_iterations,
                rating_update_relation_update_rate,
                rating_update_relation_mode_id,
                rating_update_propagation_cross_weight_power,
                rating_update_schedule_direct_weight,
                rating_update_schedule_common_weight,
                rating_update_schedule_score_scale,
                rating_update_relation_decay_days,
                player_league_indices,
                start_experience_offsets,
                start_defense_experience_offsets,
                player_start_priors,
                start_prior_gain_ratios,
                start_prior_stats,
                settled_label_games,
                use_off_def_split,
                pending_off_steps[:pending_position],
                pending_def_steps[:pending_position],
                start_experience_split,
                current_league_pool,
                pending_occ_start,
                start_population_first_days,
                start_defense_population_first_days,
            )
            _record_implied_prior_labels(
                pending_player_indices[:pending_position],
                player_league_indices,
                off_games,
                off_entry_weight,
                player_start_priors,
                start_prior_stats,
                start_prior_label_games,
                start_prior_label_sums,
            )
            if match_day_numbers[match_index] != cached_start_day:
                _apply_population_anchor(
                    population_anchor,
                    match_day_numbers[match_index],
                    off_ratings,
                    off_last_day,
                    def_ratings,
                    def_last_day,
                )
            pending_position = 0
            last_update_index = update_index

        side1 = match_index * 2
        side2 = side1 + 1
        day_number = match_day_numbers[match_index]
        if cached_start_day != day_number:
            cached_offense_start_ratings[:] = math.nan
            cached_defense_start_ratings[:] = math.nan
            population_off_counts[:] = -1
            population_def_counts[:] = -1
            if current_league_pool is not None and start_pool_day != day_number:
                _freeze_day_start_pool(
                    off_ratings,
                    def_ratings,
                    off_last_day,
                    def_last_day,
                    start_prior_stats,
                    start_experience_offsets,
                    start_defense_experience_offsets,
                    frozen_off_ratings,
                    frozen_def_ratings,
                    frozen_off_last_day,
                    frozen_def_last_day,
                    frozen_prior_stats,
                    frozen_experience_offsets,
                    frozen_defense_experience_offsets,
                )
                _sync_league_members(
                    pool_members,
                    frozen_player_league_indices,
                    player_league_indices,
                    player_indices,
                    pool_synced_row,
                    side_starts[side1],
                )
                pool_synced_row = pending_occ_start if pending_position > 0 else side_starts[side1]
                start_pool_day = day_number
            cached_start_day = day_number
        if start_pool_day == day_number:
            pool_off_ratings = frozen_off_ratings
            pool_def_ratings = frozen_def_ratings
            pool_off_last_day = frozen_off_last_day
            pool_def_last_day = frozen_def_last_day
            pool_prior_stats = frozen_prior_stats
            pool_experience_offsets = frozen_experience_offsets
            pool_defense_experience_offsets = frozen_defense_experience_offsets
        else:
            pool_off_ratings = off_ratings
            pool_def_ratings = def_ratings
            pool_off_last_day = off_last_day
            pool_def_last_day = def_last_day
            pool_prior_stats = start_prior_stats
            pool_experience_offsets = start_experience_offsets
            pool_defense_experience_offsets = start_defense_experience_offsets

        _initialize_side_start_ratings(
            side1,
            day_number,
            side_starts,
            side_lengths,
            player_indices,
            player_league_indices,
            player_start_ratings,
            player_defense_start_ratings,
            player_start_priors,
            pool_prior_stats,
            off_ratings,
            def_ratings,
            off_last_day,
            def_last_day,
            pool_off_ratings,
            pool_def_ratings,
            pool_off_last_day,
            pool_def_last_day,
            default_start_rating,
            start_use_league_quantile,
            start_league_quantile,
            start_mean_scale,
            start_population_first_days,
            pool_experience_offsets,
            start_max_days_ago_league_entities,
            default_defense_start_rating,
            start_defense_use_league_quantile,
            start_defense_league_quantile,
            start_defense_mean_scale,
            start_defense_population_first_days,
            pool_defense_experience_offsets,
            start_defense_max_days_ago_league_entities,
            cached_offense_start_ratings,
            cached_defense_start_ratings,
            use_off_def_split,
            off_start_values,
            def_start_values,
            pool_members,
            current_league_pool,
        )
        _initialize_side_start_ratings(
            side2,
            day_number,
            side_starts,
            side_lengths,
            player_indices,
            player_league_indices,
            player_start_ratings,
            player_defense_start_ratings,
            player_start_priors,
            pool_prior_stats,
            off_ratings,
            def_ratings,
            off_last_day,
            def_last_day,
            pool_off_ratings,
            pool_def_ratings,
            pool_off_last_day,
            pool_def_last_day,
            default_start_rating,
            start_use_league_quantile,
            start_league_quantile,
            start_mean_scale,
            start_population_first_days,
            pool_experience_offsets,
            start_max_days_ago_league_entities,
            default_defense_start_rating,
            start_defense_use_league_quantile,
            start_defense_league_quantile,
            start_defense_mean_scale,
            start_defense_population_first_days,
            pool_defense_experience_offsets,
            start_defense_max_days_ago_league_entities,
            cached_offense_start_ratings,
            cached_defense_start_ratings,
            use_off_def_split,
            off_start_values,
            def_start_values,
            pool_members,
            current_league_pool,
        )
        _apply_period_reversion_for_side(
            side1,
            side_starts,
            side_lengths,
            player_indices,
            rating_reversion_period,
            rating_reversion_count,
            rating_transition_code,
            rating_transition_off_shifts,
            rating_transition_def_shifts,
            off_ratings,
            def_ratings,
            reversion_current_period,
            reversion_current_period_count,
            reversion_current_period_off_rating_sum,
            reversion_current_period_def_rating_sum,
            reversion_completed_period_count,
            reversion_history_cursor,
            reversion_history_off_rating,
            reversion_history_def_rating,
            reversion_history_count,
            rating_reversion_retention,
            rating_reversion_defense_retention,
            offense_game_retention,
            offense_population_game_retention,
            offense_anchor_game_retention,
            rating_reversion_min_periods,
            rating_reversion_min_count,
            rating_reversion_population_anchor,
            day_number,
            player_league_indices,
            pool_off_ratings,
            pool_def_ratings,
            pool_off_last_day,
            pool_def_last_day,
            start_max_days_ago_league_entities,
            start_defense_max_days_ago_league_entities,
            off_confidence,
            offense_update_prior_strength,
            use_off_def_split,
            start_pool_day != day_number,
            population_off_sums,
            population_off_counts,
            population_def_sums,
            population_def_counts,
            active_rate_memo,
            pool_members,
            rating_reversion_team_shrink=rating_reversion_team_shrink,
            current_league_pool=current_league_pool,
        )
        _apply_period_reversion_for_side(
            side2,
            side_starts,
            side_lengths,
            player_indices,
            rating_reversion_period,
            rating_reversion_count,
            rating_transition_code,
            rating_transition_off_shifts,
            rating_transition_def_shifts,
            off_ratings,
            def_ratings,
            reversion_current_period,
            reversion_current_period_count,
            reversion_current_period_off_rating_sum,
            reversion_current_period_def_rating_sum,
            reversion_completed_period_count,
            reversion_history_cursor,
            reversion_history_off_rating,
            reversion_history_def_rating,
            reversion_history_count,
            rating_reversion_retention,
            rating_reversion_defense_retention,
            offense_game_retention,
            offense_population_game_retention,
            offense_anchor_game_retention,
            rating_reversion_min_periods,
            rating_reversion_min_count,
            rating_reversion_population_anchor,
            day_number,
            player_league_indices,
            pool_off_ratings,
            pool_def_ratings,
            pool_off_last_day,
            pool_def_last_day,
            start_max_days_ago_league_entities,
            start_defense_max_days_ago_league_entities,
            off_confidence,
            offense_update_prior_strength,
            use_off_def_split,
            start_pool_day != day_number,
            population_off_sums,
            population_off_counts,
            population_def_sums,
            population_def_counts,
            active_rate_memo,
            pool_members,
            rating_reversion_team_shrink=rating_reversion_team_shrink,
            current_league_pool=current_league_pool,
        )

        for teammate_side in (side1, side2):
            if teammate_feature_column < 0:
                break
            _fill_teammate_feature(
                teammate_side,
                day_number,
                side_starts,
                side_lengths,
                player_indices,
                participation_weight,
                projected_participation_weight,
                off_ratings,
                extra_values,
                teammate_feature_column,
                teammate_population,
                teammate_log,
                league_weight,
                teammate_rate=teammate_rate,
            )
        side1_off_rating, side1_def_rating = _side_team_rating(
            side1,
            side_starts,
            side_lengths,
            player_indices,
            projected_participation_weight,
            projected_defense_weight,
            off_ratings,
            def_ratings,
            use_off_def_split,
            use_projected_participation_weight,
            team_rate=team_rate,
        )
        side2_off_rating, side2_def_rating = _side_team_rating(
            side2,
            side_starts,
            side_lengths,
            player_indices,
            projected_participation_weight,
            projected_defense_weight,
            off_ratings,
            def_ratings,
            use_off_def_split,
            use_projected_participation_weight,
            team_rate=team_rate,
        )
        _accumulate_population_anchor(
            side1,
            side_starts,
            side_lengths,
            player_indices,
            participation_weight,
            off_ratings,
            def_ratings,
            population_anchor,
        )
        side1_off_perf = _side_weighted_performance(
            side1,
            side_starts,
            side_lengths,
            performance,
            performance_valid,
            participation_weight,
        )
        side2_off_perf = _side_weighted_performance(
            side2,
            side_starts,
            side_lengths,
            performance,
            performance_valid,
            participation_weight,
        )
        side1_def_mean = _side_weighted_performance(
            side1,
            side_starts,
            side_lengths,
            defense_performance,
            defense_performance_valid,
            defense_weight,
        )
        side2_def_mean = _side_weighted_performance(
            side2,
            side_starts,
            side_lengths,
            defense_performance,
            defense_performance_valid,
            defense_weight,
        )

        if use_off_def_split:
            side1_complete_def = _side_has_complete_valid_values(
                side1,
                side_starts,
                side_lengths,
                defense_performance_valid,
                defense_weight,
            )
            side2_complete_def = _side_has_complete_valid_values(
                side2,
                side_starts,
                side_lengths,
                defense_performance_valid,
                defense_weight,
            )
            side1_def_perf = (
                side1_def_mean
                if side1_complete_def and not math.isnan(side1_def_mean)
                else 1.0 - side2_off_perf
            )
            side2_def_perf = (
                side2_def_mean
                if side2_complete_def and not math.isnan(side2_def_mean)
                else 1.0 - side1_off_perf
            )
        else:
            side1_def_perf = side1_off_perf
            side2_def_perf = side2_off_perf

        side1_pending_start = pending_position
        if current_league_pool is not None and pending_position == 0:
            pending_occ_start = side_starts[side1]
        (
            pending_position,
            weighted_error_sum,
            weight_sum,
            intercept_gradient_sum,
        ) = _accumulate_side_weighted_mse(
            side1,
            pending_position,
            feature_ids,
            coefficients,
            intercept,
            defense_intercept,
            reference_rating,
            target_model_id,
            min_prediction,
            max_prediction,
            zero_inflated_probability,
            side_starts,
            side_lengths,
            player_indices,
            performance,
            performance_valid,
            participation_weight,
            league_weight,
            offense_update_prior_strength,
            offense_update_prediction_exponent,
            projected_participation_weight,
            defense_weight,
            defense_performance,
            defense_performance_valid,
            extra_values,
            confidence_shock,
            off_ratings,
            def_ratings,
            off_confidence,
            def_confidence,
            side1_off_rating,
            side1_def_rating,
            side2_off_rating,
            side2_def_rating,
            side1_def_perf,
            side1_def_mean,
            use_off_def_split,
            shared_defense_credit,
            defense_prediction_uses_opponent_role,
            defense_prediction_uses_team_mixture,
            rating_change_multiplier_offense,
            rating_change_multiplier_defense,
            min_rating_change_multiplier_ratio,
            arithmetic_log_step,
            entry_uncertainty,
            off_entry_weight,
            player_start_priors,
            start_prior_label_sums,
            confidence_value_denom,
            confidence_weight,
            pending_player_indices,
            pending_pre_off,
            pending_off_changes,
            pending_def_changes,
            pending_off_steps,
            pending_def_steps,
            pending_off_confidence_weights,
            pending_def_confidence_weights,
            pending_day_numbers,
            day_number,
            gradient,
            weighted_error_sum,
            weight_sum,
            intercept_gradient_sum,
            compute_gradient,
            defense_opponent_context,
            defense_context_weight,
            side2,
            defense_prediction_uses_observed_team_mixture,
        )
        side2_pending_start = pending_position
        (
            pending_position,
            weighted_error_sum,
            weight_sum,
            intercept_gradient_sum,
        ) = _accumulate_side_weighted_mse(
            side2,
            pending_position,
            feature_ids,
            coefficients,
            intercept,
            defense_intercept,
            reference_rating,
            target_model_id,
            min_prediction,
            max_prediction,
            zero_inflated_probability,
            side_starts,
            side_lengths,
            player_indices,
            performance,
            performance_valid,
            participation_weight,
            league_weight,
            offense_update_prior_strength,
            offense_update_prediction_exponent,
            projected_participation_weight,
            defense_weight,
            defense_performance,
            defense_performance_valid,
            extra_values,
            confidence_shock,
            off_ratings,
            def_ratings,
            off_confidence,
            def_confidence,
            side2_off_rating,
            side2_def_rating,
            side1_off_rating,
            side1_def_rating,
            side2_def_perf,
            side2_def_mean,
            use_off_def_split,
            shared_defense_credit,
            defense_prediction_uses_opponent_role,
            defense_prediction_uses_team_mixture,
            rating_change_multiplier_offense,
            rating_change_multiplier_defense,
            min_rating_change_multiplier_ratio,
            arithmetic_log_step,
            entry_uncertainty,
            off_entry_weight,
            player_start_priors,
            start_prior_label_sums,
            confidence_value_denom,
            confidence_weight,
            pending_player_indices,
            pending_pre_off,
            pending_off_changes,
            pending_def_changes,
            pending_off_steps,
            pending_def_steps,
            pending_off_confidence_weights,
            pending_def_confidence_weights,
            pending_day_numbers,
            day_number,
            gradient,
            weighted_error_sum,
            weight_sum,
            intercept_gradient_sum,
            compute_gradient,
            defense_opponent_context,
            defense_context_weight,
            side1,
            defense_prediction_uses_observed_team_mixture,
        )
        pending_side_indices[side1_pending_start:side2_pending_start] = side1
        pending_side_indices[side2_pending_start:pending_position] = side2
        if last_update_index == -1:
            last_update_index = update_index

    if pending_position > 0:
        _apply_league_rating_update_propagation(
            off_ratings,
            def_ratings,
            pending_player_indices[:pending_position],
            pending_side_indices[:pending_position],
            pending_off_changes[:pending_position],
            pending_def_changes[:pending_position],
            side_league_indices,
            player_current_league,
            propagation_members,
            rating_update_propagation_strength,
            rating_update_relation_mode_id,
            use_off_def_split,
        )
        settled_label_games = 0 if start_prior_label_sums.shape[0] > 0 else start_prior_label_games
        _apply_player_rating_updates(
            off_ratings,
            def_ratings,
            off_confidence,
            def_confidence,
            off_games,
            off_entry_weight,
            def_games,
            off_last_day,
            def_last_day,
            pending_player_indices[:pending_position],
            pending_pre_off[:pending_position],
            pending_off_changes[:pending_position],
            pending_def_changes[:pending_position],
            pending_off_confidence_weights[:pending_position],
            pending_def_confidence_weights[:pending_position],
            pending_day_numbers[:pending_position],
            confidence_max_days,
            confidence_days_ago_multiplier,
            confidence_max_sum,
            rating_update_graph,
            rating_update_propagation_strength,
            rating_update_propagation_decay,
            rating_update_propagation_iterations,
            rating_update_relation_update_rate,
            rating_update_relation_mode_id,
            rating_update_propagation_cross_weight_power,
            rating_update_schedule_direct_weight,
            rating_update_schedule_common_weight,
            rating_update_schedule_score_scale,
            rating_update_relation_decay_days,
            player_league_indices,
            start_experience_offsets,
            start_defense_experience_offsets,
            player_start_priors,
            start_prior_gain_ratios,
            start_prior_stats,
            settled_label_games,
            use_off_def_split,
            pending_off_steps[:pending_position],
            pending_def_steps[:pending_position],
            start_experience_split,
            current_league_pool,
            pending_occ_start,
            start_population_first_days,
            start_defense_population_first_days,
        )
        _record_implied_prior_labels(
            pending_player_indices[:pending_position],
            player_league_indices,
            off_games,
            off_entry_weight,
            player_start_priors,
            start_prior_stats,
            start_prior_label_games,
            start_prior_label_sums,
        )
        _apply_population_anchor(
            population_anchor,
            cached_start_day,
            off_ratings,
            off_last_day,
            def_ratings,
            def_last_day,
        )

    if weight_sum <= 0.0:
        return math.inf, gradient, 0.0

    for feature_index in range(gradient.shape[0]):
        gradient[feature_index] /= weight_sum
    return (
        weighted_error_sum / weight_sum,
        gradient,
        intercept_gradient_sum / weight_sum,
    )


@njit(cache=True)
def _opponent_side_prediction_mixture(
    side_index: int,
    feature_ids: np.ndarray,
    coefficients: np.ndarray,
    intercept: float,
    reference_rating: float,
    target_model_id: int,
    min_prediction: float,
    max_prediction: float,
    zero_inflated_probability: float,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    player_indices: np.ndarray,
    projected_participation_weight: np.ndarray,
    extra_values: np.ndarray,
    off_ratings: np.ndarray,
    opponent_off_rating: float,
    team_def_rating: float,
) -> float:
    """Shared allowed outcome: mean opposing forecast, on the outcome scale."""
    if (
        side_starts.shape[0] % 2 != 0
        or side_lengths.shape[0] != side_starts.shape[0]
        or side_index < 0
        or side_index >= side_starts.shape[0]
    ):
        raise ValueError("Team-mixture defense prediction requires paired sides")
    opponent_side = side_index ^ 1
    start = side_starts[opponent_side]
    weighted_prediction = 0.0
    total_weight = 0.0
    for item in range(side_lengths[opponent_side]):
        occurrence = start + item
        weight = projected_participation_weight[occurrence]
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError("Team-mixture projection weights must be finite and non-negative")
        if weight == 0.0:
            continue
        prediction = _predict_compiled_performance(
            feature_ids,
            coefficients,
            off_ratings[player_indices[occurrence]],
            opponent_off_rating,
            team_def_rating,
            extra_values[occurrence],
            intercept,
            reference_rating,
            target_model_id,
            min_prediction,
            max_prediction,
            zero_inflated_probability,
        )
        if not math.isfinite(prediction):
            raise NonFiniteRatingStateError("Team-mixture forecast must be finite")
        weighted_prediction += weight * prediction
        total_weight += weight
    if total_weight <= 0.0:
        raise ValueError("Team-mixture opponent must have positive projected exposure")
    return weighted_prediction / total_weight


@njit(cache=True)
def _accumulate_side_weighted_mse(
    side_index: int,
    pending_position: int,
    feature_ids: np.ndarray,
    coefficients: np.ndarray,
    intercept: float,
    defense_intercept: float,
    reference_rating: float,
    target_model_id: int,
    min_prediction: float,
    max_prediction: float,
    zero_inflated_probability: float,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    player_indices: np.ndarray,
    performance: np.ndarray,
    performance_valid: np.ndarray,
    participation_weight: np.ndarray,
    league_weight: np.ndarray,
    offense_update_prior_strength: np.ndarray,
    offense_update_prediction_exponent: np.ndarray,
    projected_participation_weight: np.ndarray,
    defense_weight: np.ndarray,
    defense_performance: np.ndarray,
    defense_performance_valid: np.ndarray,
    extra_values: np.ndarray,
    confidence_shock: np.ndarray,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    off_confidence: np.ndarray,
    def_confidence: np.ndarray,
    team_off_rating: float,
    team_def_rating: float,
    opponent_off_rating: float,
    opponent_def_rating: float,
    team_defense_performance: float,
    team_mean_defense_performance: float,
    use_off_def_split: bool,
    shared_defense_credit: bool,
    defense_prediction_uses_opponent_role: bool,
    defense_prediction_uses_team_mixture: bool,
    rating_change_multiplier_offense: float,
    rating_change_multiplier_defense: float,
    min_rating_change_multiplier_ratio: float,
    arithmetic_log_step: bool,
    entry_uncertainty: np.ndarray,
    off_entry_weight: np.ndarray,
    player_start_priors: np.ndarray,
    start_prior_label_sums: np.ndarray,
    confidence_value_denom: float,
    confidence_weight: float,
    pending_player_indices: np.ndarray,
    pending_pre_off: np.ndarray,
    pending_off_changes: np.ndarray,
    pending_def_changes: np.ndarray,
    pending_off_steps: np.ndarray,
    pending_def_steps: np.ndarray,
    pending_off_confidence_weights: np.ndarray,
    pending_def_confidence_weights: np.ndarray,
    pending_day_numbers: np.ndarray,
    day_number: int,
    gradient: np.ndarray,
    weighted_error_sum: float,
    weight_sum: float,
    intercept_gradient_sum: float,
    compute_gradient: bool,
    defense_opponent_context: bool = False,
    defense_context_weight: np.ndarray | None = None,
    defense_context_side_index: int = -1,
    defense_prediction_uses_observed_team_mixture: bool = False,
) -> tuple[int, float, float, float]:
    start = side_starts[side_index]
    length = side_lengths[side_index]
    feature_values = np.empty(feature_ids.shape[0], dtype=np.float64)
    shared_prediction = math.nan
    if defense_prediction_uses_team_mixture:
        shared_prediction = _opponent_side_prediction_mixture(
            side_index,
            feature_ids,
            coefficients,
            defense_intercept,
            reference_rating,
            target_model_id,
            min_prediction,
            max_prediction,
            zero_inflated_probability,
            side_starts,
            side_lengths,
            player_indices,
            projected_participation_weight,
            extra_values,
            off_ratings,
            opponent_off_rating,
            team_def_rating,
        )
    for item in range(length):
        occurrence_index = start + item
        player_index = player_indices[occurrence_index]
        _apply_confidence_shock_numba(
            off_confidence,
            def_confidence,
            player_index,
            confidence_shock[occurrence_index],
            use_off_def_split,
        )
        off_pre = off_ratings[player_index]
        def_pre = def_ratings[player_index]
        # The prediction and the step's log-odds share one score evaluation.
        pred_off_score = _score_compiled_performance(
            feature_ids,
            coefficients,
            off_pre,
            team_off_rating,
            opponent_def_rating,
            extra_values[occurrence_index],
            intercept,
            reference_rating,
        )
        pred_off = _prediction_from_score(
            pred_off_score,
            target_model_id,
            min_prediction,
            max_prediction,
            zero_inflated_probability,
        )
        off_score = (
            pred_off_score
            if arithmetic_log_step
            and target_model_id == 1
            and math.isnan(min_prediction)
            and math.isnan(max_prediction)
            else math.nan
        )
        # Shared credit: every defender on the floor is judged against his
        # side's defense, so the shots allowed are shared, not his alone.
        if defense_prediction_uses_observed_team_mixture:
            if defense_context_weight is None or defense_context_side_index < 0:
                raise ValueError("Observed team mixture requires its source population")
            pred_def = _opponent_observed_response_performance(
                feature_ids,
                coefficients,
                off_ratings,
                player_indices,
                opponent_off_rating,
                team_def_rating if shared_defense_credit else def_pre,
                extra_values,
                defense_context_weight,
                side_starts[defense_context_side_index],
                side_lengths[defense_context_side_index],
                defense_intercept,
                reference_rating,
                target_model_id,
                min_prediction,
                max_prediction,
                zero_inflated_probability,
            )
        elif defense_opponent_context:
            if defense_context_weight is None or defense_context_side_index < 0:
                raise ValueError("Opponent defense context requires its source population")
            pred_def = _opponent_context_performance(
                feature_ids,
                coefficients,
                opponent_off_rating
                if defense_prediction_uses_opponent_role
                else (team_def_rating if shared_defense_credit else def_pre),
                opponent_off_rating if defense_prediction_uses_opponent_role else team_def_rating,
                (team_def_rating if shared_defense_credit else def_pre)
                if defense_prediction_uses_opponent_role
                else opponent_off_rating,
                extra_values,
                defense_context_weight,
                side_starts[defense_context_side_index],
                side_lengths[defense_context_side_index],
                defense_intercept,
                reference_rating,
                target_model_id,
                min_prediction,
                max_prediction,
                zero_inflated_probability,
            )
        elif defense_prediction_uses_team_mixture:
            pred_def = shared_prediction
        else:
            pred_def = _predict_compiled_performance(
                feature_ids,
                coefficients,
                opponent_off_rating
                if defense_prediction_uses_opponent_role
                else (team_def_rating if shared_defense_credit else def_pre),
                opponent_off_rating if defense_prediction_uses_opponent_role else team_def_rating,
                (team_def_rating if shared_defense_credit else def_pre)
                if defense_prediction_uses_opponent_role
                else opponent_off_rating,
                extra_values[occurrence_index],
                defense_intercept,
                reference_rating,
                target_model_id,
                min_prediction,
                max_prediction,
                zero_inflated_probability,
            )

        if (
            performance_valid[occurrence_index]
            and math.isfinite(league_weight[occurrence_index])
            and league_weight[occurrence_index] > 0.0
        ):
            sample_weight = league_weight[occurrence_index]
            error = pred_off - performance[occurrence_index]
            weighted_error_sum += sample_weight * error * error
            weight_sum += sample_weight
            if compute_gradient:
                rating_mean = 0.5 * off_pre + 0.5 * opponent_def_rating
                team_rating_diff = team_off_rating - opponent_def_rating
                score = intercept
                for feature_index in range(feature_ids.shape[0]):
                    feature_value = _feature_value(
                        feature_ids[feature_index],
                        off_pre,
                        team_off_rating,
                        opponent_def_rating,
                        rating_mean,
                        team_rating_diff,
                        reference_rating,
                        extra_values[occurrence_index],
                    )
                    feature_values[feature_index] = feature_value
                    score += coefficients[feature_index] * feature_value
                derivative = _prediction_derivative_from_score(
                    score,
                    pred_off,
                    target_model_id,
                    zero_inflated_probability,
                )
                weighted_gradient = sample_weight * 2.0 * error * derivative
                intercept_gradient_sum += weighted_gradient
                for feature_index in range(feature_ids.shape[0]):
                    gradient[feature_index] += weighted_gradient * feature_values[feature_index]

        off_change = 0.0
        off_step = 0.0
        off_confidence_weight = 0.0
        if performance_valid[occurrence_index]:
            mult_off = _offense_update_multiplier_numba(
                off_confidence[player_index],
                offense_update_prior_strength[occurrence_index],
                rating_change_multiplier_offense,
                min_rating_change_multiplier_ratio,
                confidence_value_denom,
                confidence_weight,
            )
            off_change = _rating_step(
                _update_target(
                    performance[occurrence_index],
                    pred_off,
                    offense_update_prediction_exponent[occurrence_index],
                ),
                pred_off,
                target_model_id,
                zero_inflated_probability,
                _newcomer_step(
                    _offense_step_numba(
                        mult_off,
                        participation_weight[occurrence_index],
                        off_confidence[player_index],
                        offense_update_prior_strength[occurrence_index],
                        arithmetic_log_step,
                    ),
                    entry_uncertainty[player_index],
                    rating_change_multiplier_offense * off_entry_weight[player_index],
                ),
                arithmetic_log_step,
                off_score,
            )
            off_step = _newcomer_step(
                _offense_step_numba(
                    mult_off,
                    participation_weight[occurrence_index],
                    off_confidence[player_index],
                    offense_update_prior_strength[occurrence_index],
                    arithmetic_log_step,
                ),
                entry_uncertainty[player_index],
                rating_change_multiplier_offense * off_entry_weight[player_index],
            )
            if (
                math.isfinite(participation_weight[occurrence_index])
                and participation_weight[occurrence_index] > 0.0
            ):
                off_confidence_weight = participation_weight[occurrence_index]
            _add_prior_label_evidence(
                start_prior_label_sums,
                player_start_priors,
                player_index,
                off_pre,
                performance[occurrence_index],
                pred_off,
                pred_off_score,
                target_model_id,
                zero_inflated_probability,
                off_confidence_weight,
            )

        def_change = 0.0
        def_step = 0.0
        def_confidence_weight = 0.0
        if (
            not math.isnan(team_defense_performance)
            and (use_off_def_split or performance_valid[occurrence_index])
            and (not defense_opponent_context or math.isfinite(pred_def))
        ):
            if use_off_def_split:
                def_perf = team_defense_performance
                if defense_performance_valid[occurrence_index] and not math.isnan(
                    team_mean_defense_performance
                ):
                    def_perf = team_defense_performance + (
                        defense_performance[occurrence_index] - team_mean_defense_performance
                    )
            else:
                pred_def = pred_off
                def_perf = performance[occurrence_index]

            if math.isfinite(defense_weight[occurrence_index]):
                mult_def = _applied_multiplier_numba(
                    def_confidence[player_index],
                    rating_change_multiplier_defense,
                    min_rating_change_multiplier_ratio,
                    confidence_value_denom,
                    confidence_weight,
                )
                def_change = _rating_step(
                    def_perf,
                    pred_def,
                    target_model_id,
                    zero_inflated_probability,
                    _bounded_step_numba(mult_def, defense_weight[occurrence_index]),
                    arithmetic_log_step,
                    math.nan if use_off_def_split else off_score,
                )
                def_step = _bounded_step_numba(mult_def, defense_weight[occurrence_index])
                if defense_weight[occurrence_index] > 0.0:
                    def_confidence_weight = defense_weight[occurrence_index]

        pending_player_indices[pending_position] = player_index
        pending_pre_off[pending_position] = off_pre
        pending_off_changes[pending_position] = off_change
        pending_def_changes[pending_position] = def_change
        pending_off_steps[pending_position] = off_step
        pending_def_steps[pending_position] = def_step
        pending_off_confidence_weights[pending_position] = off_confidence_weight
        pending_def_confidence_weights[pending_position] = def_confidence_weight
        pending_day_numbers[pending_position] = day_number
        pending_position += 1

    return pending_position, weighted_error_sum, weight_sum, intercept_gradient_sum


@njit(cache=True, nogil=True)
def _run_weighted_mse_loss_kernel(
    feature_ids: np.ndarray,
    coefficients: np.ndarray,
    intercept: float,
    defense_intercept: float,
    reference_rating: float,
    target_model_id: int,
    min_prediction: float,
    max_prediction: float,
    zero_inflated_probability: float,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    side_match_indices: np.ndarray,
    match_day_numbers: np.ndarray,
    match_update_indices: np.ndarray,
    player_indices: np.ndarray,
    player_league_indices: np.ndarray,
    player_start_ratings: np.ndarray,
    player_defense_start_ratings: np.ndarray,
    player_start_priors: np.ndarray,
    start_prior_gain_ratios: np.ndarray,
    start_prior_stats: np.ndarray,
    start_prior_label_games: int,
    start_prior_label_sums: np.ndarray,
    performance: np.ndarray,
    performance_valid: np.ndarray,
    participation_weight: np.ndarray,
    offense_update_prior_strength: np.ndarray,
    offense_update_prediction_exponent: np.ndarray,
    projected_participation_weight: np.ndarray,
    projected_defense_weight: np.ndarray,
    defense_weight: np.ndarray,
    defense_performance: np.ndarray,
    defense_performance_valid: np.ndarray,
    extra_values: np.ndarray,
    confidence_shock: np.ndarray,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    off_confidence: np.ndarray,
    def_confidence: np.ndarray,
    off_games: np.ndarray,
    off_entry_weight: np.ndarray,
    def_games: np.ndarray,
    off_last_day: np.ndarray,
    def_last_day: np.ndarray,
    rating_reversion_period: np.ndarray,
    rating_reversion_count: np.ndarray,
    rating_transition_code: np.ndarray,
    rating_transition_off_shifts: np.ndarray,
    rating_transition_def_shifts: np.ndarray,
    reversion_current_period: np.ndarray,
    reversion_current_period_count: np.ndarray,
    reversion_current_period_off_rating_sum: np.ndarray,
    reversion_current_period_def_rating_sum: np.ndarray,
    reversion_completed_period_count: np.ndarray,
    reversion_history_cursor: np.ndarray,
    reversion_history_off_rating: np.ndarray,
    reversion_history_def_rating: np.ndarray,
    reversion_history_count: np.ndarray,
    rating_reversion_retention: float,
    rating_reversion_defense_retention: float,
    offense_game_retention: float,
    offense_population_game_retention: float,
    offense_anchor_game_retention: float,
    rating_reversion_min_periods: int,
    rating_reversion_min_count: float,
    rating_reversion_population_anchor: int,
    use_off_def_split: bool,
    shared_defense_credit: bool,
    defense_prediction_uses_opponent_role: bool,
    defense_prediction_uses_team_mixture: bool,
    use_projected_participation_weight: bool,
    rating_change_multiplier_offense: float,
    rating_change_multiplier_defense: float,
    min_rating_change_multiplier_ratio: float,
    arithmetic_log_step: bool,
    entry_uncertainty: np.ndarray,
    confidence_value_denom: float,
    confidence_weight: float,
    confidence_max_days: float,
    confidence_days_ago_multiplier: float,
    confidence_max_sum: float,
    default_start_rating: float,
    start_use_league_quantile: bool,
    start_league_quantile: float,
    start_mean_scale: float,
    start_population_first_days: np.ndarray,
    start_experience_offsets: np.ndarray,
    start_max_days_ago_league_entities: int,
    default_defense_start_rating: float,
    start_defense_use_league_quantile: bool,
    start_defense_league_quantile: float,
    start_defense_mean_scale: float,
    start_defense_population_first_days: np.ndarray,
    start_defense_experience_offsets: np.ndarray,
    start_defense_max_days_ago_league_entities: int,
    rating_update_propagation_strength: float,
    rating_update_propagation_decay: float,
    rating_update_propagation_iterations: int,
    rating_update_relation_update_rate: float,
    rating_update_relation_mode_id: int,
    rating_update_propagation_cross_weight_power: float,
    rating_update_schedule_direct_weight: float,
    rating_update_schedule_common_weight: float,
    rating_update_schedule_score_scale: float,
    rating_update_relation_decay_days: float,
    side_league_indices: np.ndarray,
    player_current_league: np.ndarray,
    population_anchor: np.ndarray,
    teammate_feature_column: int,
    teammate_population: np.ndarray,
    teammate_log: bool,
    league_weight: np.ndarray,
    off_start_values: np.ndarray,
    def_start_values: np.ndarray,
    defense_opponent_context: bool = False,
    defense_context_weight: np.ndarray | None = None,
    defense_prediction_uses_observed_team_mixture: bool = False,
    teammate_rate: bool = False,
    team_rate: bool = False,
    rating_reversion_team_shrink: float = 0.0,
    start_experience_split: bool = False,
    current_league_pool: tuple | None = None,
) -> float:
    loss, _, _ = _run_weighted_mse_direct_kernel(
        feature_ids,
        coefficients,
        intercept,
        defense_intercept,
        reference_rating,
        target_model_id,
        min_prediction,
        max_prediction,
        zero_inflated_probability,
        side_starts,
        side_lengths,
        side_match_indices,
        match_day_numbers,
        match_update_indices,
        player_indices,
        player_league_indices,
        player_start_ratings,
        player_defense_start_ratings,
        player_start_priors,
        start_prior_gain_ratios,
        start_prior_stats,
        start_prior_label_games,
        start_prior_label_sums,
        performance,
        performance_valid,
        participation_weight,
        offense_update_prior_strength,
        offense_update_prediction_exponent,
        projected_participation_weight,
        projected_defense_weight,
        defense_weight,
        defense_performance,
        defense_performance_valid,
        extra_values,
        confidence_shock,
        off_ratings,
        def_ratings,
        off_confidence,
        def_confidence,
        off_games,
        off_entry_weight,
        def_games,
        off_last_day,
        def_last_day,
        rating_reversion_period,
        rating_reversion_count,
        rating_transition_code,
        rating_transition_off_shifts,
        rating_transition_def_shifts,
        reversion_current_period,
        reversion_current_period_count,
        reversion_current_period_off_rating_sum,
        reversion_current_period_def_rating_sum,
        reversion_completed_period_count,
        reversion_history_cursor,
        reversion_history_off_rating,
        reversion_history_def_rating,
        reversion_history_count,
        rating_reversion_retention,
        rating_reversion_defense_retention,
        offense_game_retention,
        offense_population_game_retention,
        offense_anchor_game_retention,
        rating_reversion_min_periods,
        rating_reversion_min_count,
        rating_reversion_population_anchor,
        use_off_def_split,
        shared_defense_credit,
        defense_prediction_uses_opponent_role,
        defense_prediction_uses_team_mixture,
        use_projected_participation_weight,
        rating_change_multiplier_offense,
        rating_change_multiplier_defense,
        min_rating_change_multiplier_ratio,
        arithmetic_log_step,
        entry_uncertainty,
        confidence_value_denom,
        confidence_weight,
        confidence_max_days,
        confidence_days_ago_multiplier,
        confidence_max_sum,
        default_start_rating,
        start_use_league_quantile,
        start_league_quantile,
        start_mean_scale,
        start_population_first_days,
        start_experience_offsets,
        start_max_days_ago_league_entities,
        default_defense_start_rating,
        start_defense_use_league_quantile,
        start_defense_league_quantile,
        start_defense_mean_scale,
        start_defense_population_first_days,
        start_defense_experience_offsets,
        start_defense_max_days_ago_league_entities,
        rating_update_propagation_strength,
        rating_update_propagation_decay,
        rating_update_propagation_iterations,
        rating_update_relation_update_rate,
        rating_update_relation_mode_id,
        rating_update_propagation_cross_weight_power,
        rating_update_schedule_direct_weight,
        rating_update_schedule_common_weight,
        rating_update_schedule_score_scale,
        rating_update_relation_decay_days,
        False,
        side_league_indices,
        player_current_league,
        population_anchor,
        teammate_feature_column,
        teammate_population,
        teammate_log,
        league_weight,
        off_start_values,
        def_start_values,
        defense_opponent_context,
        defense_context_weight,
        defense_prediction_uses_observed_team_mixture,
        teammate_rate=teammate_rate,
        team_rate=team_rate,
        rating_reversion_team_shrink=rating_reversion_team_shrink,
        start_experience_split=bool(start_experience_split),
        current_league_pool=current_league_pool,
    )
    return loss


@njit(cache=True)
def _densify_nonnegative_indices(indices: np.ndarray) -> tuple[np.ndarray, int]:
    n_indices = indices.shape[0]
    remapped = np.empty(n_indices, dtype=np.int64)
    if n_indices == 0:
        return remapped, 0

    max_index = 0
    for index in range(n_indices):
        if indices[index] > max_index:
            max_index = indices[index]

    mapping = np.full(max_index + 1, -1, dtype=np.int64)
    n_unique = 0
    for index in range(n_indices):
        raw_index = indices[index]
        dense_index = mapping[raw_index]
        if dense_index < 0:
            dense_index = n_unique
            mapping[raw_index] = dense_index
            n_unique += 1
        remapped[index] = dense_index
    return remapped, n_unique


@njit(cache=True)
def _is_sorted_by_day_match_team(
    day_numbers: np.ndarray,
    match_codes: np.ndarray,
    team_codes: np.ndarray,
) -> bool:
    for index in range(1, day_numbers.shape[0]):
        prev_day = day_numbers[index - 1]
        day = day_numbers[index]
        if day < prev_day:
            return False
        if day == prev_day:
            prev_match = match_codes[index - 1]
            match = match_codes[index]
            if match < prev_match:
                return False
            if match == prev_match and team_codes[index] < team_codes[index - 1]:
                return False
    return True


@njit(cache=True)
def _build_match_side_spans(
    match_codes: np.ndarray,
    team_codes: np.ndarray,
    day_numbers: np.ndarray,
    update_codes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    n_rows = match_codes.shape[0]
    side_starts = np.empty(n_rows, dtype=np.int64)
    side_lengths = np.empty(n_rows, dtype=np.int64)
    side_match_indices = np.empty(n_rows, dtype=np.int64)
    side_team_codes = np.empty(n_rows, dtype=np.int64)
    match_day_numbers = np.empty(n_rows, dtype=np.int64)
    match_update_indices = np.empty(n_rows, dtype=np.int64)

    row_pos = 0
    side_index = 0
    match_index = 0
    invalid_match_index = -1

    while row_pos < n_rows:
        match_code = match_codes[row_pos]
        match_start = row_pos
        while row_pos < n_rows and match_codes[row_pos] == match_code:
            row_pos += 1
        match_end = row_pos

        match_day_numbers[match_index] = day_numbers[match_start]
        match_update_indices[match_index] = update_codes[match_start]

        team_start = match_start
        side_count = 0
        while team_start < match_end:
            team_code = team_codes[team_start]
            team_end = team_start
            while team_end < match_end and team_codes[team_end] == team_code:
                team_end += 1

            side_starts[side_index] = team_start
            side_lengths[side_index] = team_end - team_start
            side_match_indices[side_index] = match_index
            side_team_codes[side_index] = team_code
            side_index += 1
            side_count += 1
            team_start = team_end

        if side_count != 2 and invalid_match_index < 0:
            invalid_match_index = match_index

        match_index += 1

    return (
        side_starts[:side_index],
        side_lengths[:side_index],
        side_match_indices[:side_index],
        side_team_codes[:side_index],
        match_day_numbers[:match_index],
        match_update_indices[:match_index],
        invalid_match_index,
    )


@njit(cache=True)
def _scatter_historical_outputs(
    row_indices: np.ndarray,
    side_team_codes: np.ndarray,
    player_indices: np.ndarray,
    team_side_indices: np.ndarray,
    pre_off_ratings: np.ndarray,
    pre_def_ratings: np.ndarray,
    predicted_offense: np.ndarray,
    predicted_defense: np.ndarray,
    team_ratings: np.ndarray,
    opponent_ratings: np.ndarray,
    pre_off_confidence: np.ndarray,
    output_len: int,
    n_players: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    off_out = np.empty(output_len, dtype=np.float64)
    off_confidence_out = np.empty(output_len, dtype=np.float64)
    def_out = np.empty(output_len, dtype=np.float64)
    pred_off_out = np.empty(output_len, dtype=np.float64)
    pred_def_out = np.empty(output_len, dtype=np.float64)
    diff_out = np.empty(output_len, dtype=np.float64)
    latest_team_codes = np.full(n_players, -1, dtype=np.int64)

    for output_index in range(row_indices.shape[0]):
        row_index = row_indices[output_index]
        side_index = team_side_indices[output_index]
        player_index = player_indices[output_index]
        latest_team_codes[player_index] = side_team_codes[side_index]
        off_out[row_index] = pre_off_ratings[output_index]
        off_confidence_out[row_index] = pre_off_confidence[output_index]
        def_out[row_index] = pre_def_ratings[output_index]
        pred_off_out[row_index] = predicted_offense[output_index]
        pred_def_out[row_index] = predicted_defense[output_index]
        diff_out[row_index] = team_ratings[output_index] - opponent_ratings[output_index]

    return (
        off_out,
        def_out,
        pred_off_out,
        pred_def_out,
        diff_out,
        latest_team_codes,
        off_confidence_out,
    )


# Each league's entities in index order: league ``g`` holds
# ``entities[starts[g] : starts[g] + counts[g]]``.
#
# The state arrays hold every entity ever seen, so a scan of them inside the
# match loop costs entities times matches, which grows with the square of the
# history. Whatever reads or moves one league's entities walks this list.
LeagueMembers = tuple[np.ndarray, np.ndarray, np.ndarray]


@njit(cache=True)
def _league_slot_count(entity_leagues: np.ndarray, start_population_first_days: np.ndarray) -> int:
    """Slots of a per-league cache: slot 0 is every entity, slot ``league + 1`` a league."""
    slots = max(2, start_population_first_days.shape[0])
    for entity in range(entity_leagues.shape[0]):
        slots = max(slots, entity_leagues[entity] + 2)
    return slots


@njit(cache=True)
def _new_league_members(
    entity_leagues: np.ndarray,
    current_leagues: np.ndarray,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    player_indices: np.ndarray,
    side_leagues: np.ndarray,
    row_leagues: np.ndarray,
) -> LeagueMembers:
    """Each league's entities by ``entity_leagues`` (-1: in no league).

    Entities may later move to ``current_leagues`` and then, in row order, to
    the league of a row (``row_leagues``) or of its side (``side_leagues``);
    both empty: nobody moves. Every league has room for all its joins.
    """
    n_entities = entity_leagues.shape[0]
    by_row = row_leagues.shape[0] > 0
    moving = by_row or side_leagues.shape[0] > 0
    n_leagues = 0
    for entity in range(n_entities):
        n_leagues = max(n_leagues, entity_leagues[entity] + 1, current_leagues[entity] + 1)
    for index in range(row_leagues.shape[0]):
        n_leagues = max(n_leagues, row_leagues[index] + 1)
    for index in range(side_leagues.shape[0]):
        n_leagues = max(n_leagues, side_leagues[index] + 1)
    room = np.zeros(n_leagues, dtype=np.int64)
    for entity in range(n_entities):
        league = entity_leagues[entity]
        if league >= 0:
            room[league] += 1
        if current_leagues[entity] >= 0 and current_leagues[entity] != league:
            room[current_leagues[entity]] += 1
    if moving:
        latest = current_leagues.copy()
        for side in range(side_starts.shape[0]):
            for row in range(side_starts[side], side_starts[side] + side_lengths[side]):
                league = row_leagues[row] if by_row else side_leagues[side]
                entity = player_indices[row]
                if league >= 0 and latest[entity] != league:
                    latest[entity] = league
                    room[league] += 1
    starts = np.zeros(n_leagues, dtype=np.int64)
    for league in range(1, n_leagues):
        starts[league] = starts[league - 1] + room[league - 1]
    counts = np.zeros(n_leagues, dtype=np.int64)
    entities = np.empty(room.sum(), dtype=np.int64)
    for entity in range(n_entities):
        league = entity_leagues[entity]
        if league >= 0:
            entities[starts[league] + counts[league]] = entity
            counts[league] += 1
    return starts, counts, entities


@njit(cache=True)
def _move_league_member(
    members: LeagueMembers, entity: int, old_league: int, new_league: int
) -> None:
    """Move one entity between leagues (-1: none), keeping both in index order."""
    starts, counts, entities = members
    if old_league >= 0:
        last = starts[old_league] + counts[old_league] - 1
        position = last
        while entities[position] != entity:
            position -= 1
        for index in range(position, last):
            entities[index] = entities[index + 1]
        counts[old_league] -= 1
    if new_league >= 0:
        start = starts[new_league]
        position = start + counts[new_league]
        while position > start and entities[position - 1] > entity:
            entities[position] = entities[position - 1]
            position -= 1
        entities[position] = entity
        counts[new_league] += 1


@njit(cache=True)
def _sync_league_members(
    members: LeagueMembers,
    member_leagues: np.ndarray,
    current_leagues: np.ndarray,
    player_indices: np.ndarray,
    first_row: int,
    stop_row: int,
) -> None:
    """Bring ``members`` and its ``member_leagues`` to ``current_leagues``, which may
    differ only for the entities of the rows since the last call (``first_row`` -1:
    for any entity)."""
    every = first_row < 0
    for index in range(0 if every else first_row, member_leagues.shape[0] if every else stop_row):
        entity = index if every else player_indices[index]
        league = current_leagues[entity]
        if member_leagues[entity] != league:
            _move_league_member(members, entity, member_leagues[entity], league)
            member_leagues[entity] = league


@njit(cache=True)
def _active_population_entities(
    current_day: int,
    league_index: int,
    members: LeagueMembers,
    last_days: np.ndarray,
    max_days_ago_league_entities: int,
) -> np.ndarray:
    """A population's active entities in index order (``league_index`` -1: of every entity).

    State arrays may be longer than the entities they hold; the rest never have a day.
    """
    starts, counts, entities = members
    whole = league_index < 0
    start = 0 if whole else starts[league_index]
    size = last_days.shape[0] if whole else counts[league_index]
    active = np.empty(size, dtype=np.int64)
    count = 0
    for position in range(start, start + size):
        entity = position if whole else entities[position]
        last_day = last_days[entity]
        if last_day >= 0 and current_day - last_day <= max_days_ago_league_entities:
            active[count] = entity
            count += 1
    return active[:count]


@njit(cache=True)
def _league_start_rating_numba(
    current_day: int,
    league_index: int,
    members: LeagueMembers,
    off_ratings: np.ndarray,
    off_last_day: np.ndarray,
    default_start_rating: float,
    start_use_league_quantile: bool,
    start_league_quantile: float,
    start_mean_scale: float,
    population_first_days: np.ndarray,
    start_max_days_ago_league_entities: int,
    start_values: np.ndarray,
) -> float:
    """Where a new entity of a population starts.

    Once the population has been observed for a full active window, entities
    appearing in it are genuine newcomers and start at the population quantile.
    Before that, entities appear only because the history begins, so they start
    at the active mean.

    With ``start_values`` (each entity's own start; empty when off) the
    quantile is of what the active entities earned since they started, placed
    around the active mean. Quantiles of the ratings themselves are mostly
    earlier starts when updates are slow, so each newcomer class would enter
    above (or below) the last and the population would drift without evidence.

    ``start_mean_scale`` c > 0 takes that mean on the target scale of a log
    link, log(mean(exp(c * rating))) / c with c the rating's coefficient: the
    rating whose expectation is the active entities' mean expectation. The
    link-scale mean (c = 0) is their geometric mean, below the mean by about
    half the pool's rating variance.
    """
    active = _active_population_entities(
        current_day, league_index, members, off_last_day, start_max_days_ago_league_entities
    )
    count = active.shape[0]
    if count == 0:
        # Only before any entity of the population has a rating.
        return default_start_rating
    if start_mean_scale > 0.0:
        mean = _target_scale_mean(off_ratings, active, start_mean_scale)
    else:
        total = 0.0
        for position in range(count):
            total += off_ratings[active[position]]
        mean = total / count
    first_day = population_first_days[league_index + 1]
    if (
        not start_use_league_quantile
        or first_day < 0
        or current_day - first_day < start_max_days_ago_league_entities
    ):
        return mean

    values = np.empty(count, dtype=np.float64)
    for position in range(count):
        values[position] = off_ratings[active[position]]
    earned = start_values.shape[0] > 0
    earned_total = 0.0
    if earned:
        for position in range(count):
            entity_start = start_values[active[position]]
            if not math.isfinite(entity_start):
                raise ValueError("An active rating entity has no recorded start rating")
            values[position] -= entity_start
            earned_total += values[position]
    position = start_league_quantile * (count - 1)
    lower_index = int(math.floor(position))
    upper_index = int(math.ceil(position))
    lower_value, upper_value = _sorted_pair(values, lower_index, upper_index)
    if lower_index == upper_index:
        quantile = lower_value
    else:
        upper_weight = position - lower_index
        quantile = lower_value * (1.0 - upper_weight) + upper_value * upper_weight
    if earned:
        return mean + quantile - earned_total / count
    return quantile


@njit(cache=True)
def _target_scale_mean(off_ratings: np.ndarray, active: np.ndarray, scale: float) -> float:
    """log(mean(exp(scale * rating))) / scale over the active entities."""
    largest = -math.inf
    for position in range(active.shape[0]):
        largest = max(largest, scale * off_ratings[active[position]])
    total = 0.0
    for position in range(active.shape[0]):
        total += math.exp(scale * off_ratings[active[position]] - largest)
    return (largest + math.log(total / active.shape[0])) / scale


@njit(cache=True)
def _match_starts_or_reverts(
    match_index: int,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    player_indices: np.ndarray,
    rating_reversion_period: np.ndarray,
    current_period: np.ndarray,
    off_last_day: np.ndarray,
    def_last_day: np.ndarray,
    has_defense_state: bool,
) -> bool:
    """Whether ``_initialize_side_start_ratings`` has an entity to start or
    ``_apply_period_reversion_for_side`` one entering a period.

    Most matches have neither and only ``_count_period_ratings``. Calling both
    anyway counts references to every array they take, atomically and per match."""
    for side in range(2 * match_index, 2 * match_index + 2):
        for row in range(side_starts[side], side_starts[side] + side_lengths[side]):
            player = player_indices[row]
            if (
                off_last_day[player] < 0
                or (has_defense_state and def_last_day[player] < 0)
                or current_period[player] != rating_reversion_period[row]
            ):
                return True
    return False


@njit(cache=True)
def _day_pool_entities(
    first_match: int,
    match_day_numbers: np.ndarray,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    player_indices: np.ndarray,
    row_league_indices: np.ndarray,
    player_league_indices: np.ndarray,
    members: LeagueMembers,
    off_last_day: np.ndarray,
    def_last_day: np.ndarray,
    has_defense_state: bool,
    every_row_reads: bool,
    reads_every_entity: bool,
) -> np.ndarray:
    """The entities whose day-start state the day's rows from ``first_match`` may read.

    A row reads its league's pool (``row_league_indices``; empty: its player's
    league) to start a new entity, and with ``every_row_reads`` to revert or pull
    any other. A league none of them is in keeps an older day's state, unread.
    """
    n_entities = off_last_day.shape[0]
    if reads_every_entity:
        return np.arange(n_entities)
    starts, counts, entities = members
    is_read = np.zeros(starts.shape[0], dtype=np.bool_)
    size = 0
    match_index = first_match
    while (
        match_index < match_day_numbers.shape[0]
        and match_day_numbers[match_index] == match_day_numbers[first_match]
    ):
        for side in range(2 * match_index, 2 * match_index + 2):
            for row in range(side_starts[side], side_starts[side] + side_lengths[side]):
                player = player_indices[row]
                if not (
                    every_row_reads
                    or off_last_day[player] < 0
                    or (has_defense_state and def_last_day[player] < 0)
                ):
                    continue
                league = (
                    row_league_indices[row]
                    if row_league_indices.shape[0] > 0
                    else player_league_indices[player]
                )
                if league < 0:
                    return np.arange(n_entities)
                if not is_read[league]:
                    is_read[league] = True
                    size += counts[league]
        match_index += 1
    read = np.empty(size, dtype=np.int64)
    position = 0
    for league in range(starts.shape[0]):
        if is_read[league]:
            read[position : position + counts[league]] = entities[
                starts[league] : starts[league] + counts[league]
            ]
            position += counts[league]
    return read


@njit(cache=True)
def _freeze_day_pool_ratings(
    entities: np.ndarray,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    off_last_day: np.ndarray,
    def_last_day: np.ndarray,
    has_defense_state: bool,
    frozen_off_ratings: np.ndarray,
    frozen_def_ratings: np.ndarray,
    frozen_off_last_day: np.ndarray,
    frozen_def_last_day: np.ndarray,
) -> None:
    """``_freeze_day_start_pool`` of the ratings of ``_day_pool_entities`` alone."""
    for entity in entities:
        frozen_off_ratings[entity] = off_ratings[entity]
        frozen_off_last_day[entity] = off_last_day[entity]
    if has_defense_state:
        for entity in entities:
            frozen_def_ratings[entity] = def_ratings[entity]
            frozen_def_last_day[entity] = def_last_day[entity]


@njit(cache=True)
def _sorted_pair(values: np.ndarray, lower: int, upper: int) -> tuple[float, float]:
    """``np.sort(values)`` at ``lower`` and ``upper`` (``lower`` or the next), without the sort."""
    parted = np.partition(values, lower)
    if upper == lower:
        return parted[lower], parted[lower]
    return parted[lower], parted[upper:].min()


@njit(cache=True)
def _freeze_day_start_pool(
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    off_last_day: np.ndarray,
    def_last_day: np.ndarray,
    start_prior_stats: np.ndarray,
    start_experience_offsets: np.ndarray,
    start_defense_experience_offsets: np.ndarray,
    frozen_off_ratings: np.ndarray,
    frozen_def_ratings: np.ndarray,
    frozen_off_last_day: np.ndarray,
    frozen_def_last_day: np.ndarray,
    frozen_prior_stats: np.ndarray,
    frozen_experience_offsets: np.ndarray,
    frozen_defense_experience_offsets: np.ndarray,
) -> None:
    """Keep the start-relevant state as of the start of the day before an
    update inside the day changes it."""
    frozen_off_ratings[:] = off_ratings
    frozen_def_ratings[:] = def_ratings
    frozen_off_last_day[:] = off_last_day
    frozen_def_last_day[:] = def_last_day
    frozen_prior_stats[:] = start_prior_stats
    frozen_experience_offsets[:] = start_experience_offsets
    frozen_defense_experience_offsets[:] = start_defense_experience_offsets


@njit(cache=True)
def _initialize_side_start_ratings(
    side_index: int,
    current_day: int,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    player_indices: np.ndarray,
    player_league_indices: np.ndarray,
    player_start_ratings: np.ndarray,
    player_defense_start_ratings: np.ndarray,
    player_start_priors: np.ndarray,
    start_prior_stats: np.ndarray,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    off_last_day: np.ndarray,
    def_last_day: np.ndarray,
    pool_off_ratings: np.ndarray,
    pool_def_ratings: np.ndarray,
    pool_off_last_day: np.ndarray,
    pool_def_last_day: np.ndarray,
    default_start_rating: float,
    start_use_league_quantile: bool,
    start_league_quantile: float,
    start_mean_scale: float,
    start_population_first_days: np.ndarray,
    start_experience_offsets: np.ndarray,
    start_max_days_ago_league_entities: int,
    default_defense_start_rating: float,
    start_defense_use_league_quantile: bool,
    start_defense_league_quantile: float,
    start_defense_mean_scale: float,
    start_defense_population_first_days: np.ndarray,
    start_defense_experience_offsets: np.ndarray,
    start_defense_max_days_ago_league_entities: int,
    cached_offense_start_ratings: np.ndarray,
    cached_defense_start_ratings: np.ndarray,
    has_defense_state: bool,
    off_start_values: np.ndarray,
    def_start_values: np.ndarray,
    pool_members: LeagueMembers,
    current_league_pool: tuple | None = None,
) -> None:
    """Start the side's new entities. Starts read the pool arrays, the
    population state as of the start of the day, so every newcomer of a day
    starts where a future prediction for that day would. A side's start
    values (empty when off) record where each entity started."""
    start = side_starts[side_index]
    length = side_lengths[side_index]
    if current_league_pool is not None:
        (
            row_league_indices,
            league_start_ratings,
            league_defense_start_ratings,
            _pool_player_league_indices,
        ) = current_league_pool
    for item in range(length):
        occurrence_index = start + item
        player_index = player_indices[occurrence_index]
        initialize_offense = off_last_day[player_index] < 0
        # Without a defense state the defense arrays are the offense arrays.
        initialize_defense = has_defense_state and def_last_day[player_index] < 0
        if not initialize_offense and not initialize_defense:
            continue
        if current_league_pool is not None:
            league_index = row_league_indices[occurrence_index]
            if (
                initialize_offense
                and (not has_defense_state or initialize_defense)
                and league_index >= 0
            ):
                player_league_indices[player_index] = league_index
        else:
            league_index = player_league_indices[player_index]
        cache_index = league_index + 1
        if initialize_offense:
            if start_population_first_days[cache_index] < 0:
                start_population_first_days[cache_index] = current_day
            if current_league_pool is not None:
                player_start_rating = (
                    league_start_ratings[league_index] if league_index >= 0 else math.nan
                )
            else:
                player_start_rating = player_start_ratings[player_index]
            if not math.isfinite(cached_offense_start_ratings[cache_index]):
                league_default_start_rating = (
                    player_start_rating
                    if math.isfinite(player_start_rating)
                    else default_start_rating
                )
                cached_offense_start_ratings[cache_index] = _league_start_rating_numba(
                    current_day,
                    league_index,
                    pool_members,
                    pool_off_ratings,
                    pool_off_last_day,
                    league_default_start_rating,
                    start_use_league_quantile,
                    start_league_quantile,
                    start_mean_scale,
                    start_population_first_days,
                    start_max_days_ago_league_entities,
                    off_start_values,
                )
            offense_start_rating = cached_offense_start_ratings[cache_index]
            prior_start = _learned_prior_start(
                start_prior_stats, cache_index, player_start_priors[player_index]
            )
            if _start_prior_keeps_level(start_prior_stats):
                prior_start = offense_start_rating + _learned_prior_shift(
                    start_prior_stats, cache_index, player_start_priors[player_index]
                )
            if math.isfinite(prior_start):
                offense_start_rating = prior_start
            if start_experience_offsets.shape[1] > 0:
                offense_start_rating += start_experience_offsets[cache_index, 0]
            off_ratings[player_index] = offense_start_rating
            if off_start_values.shape[0] > 0:
                off_start_values[player_index] = offense_start_rating
        if initialize_defense:
            if start_defense_population_first_days[cache_index] < 0:
                start_defense_population_first_days[cache_index] = current_day
            if current_league_pool is not None:
                player_defense_start_rating = (
                    league_defense_start_ratings[league_index] if league_index >= 0 else math.nan
                )
            else:
                player_defense_start_rating = player_defense_start_ratings[player_index]
            if not math.isfinite(cached_defense_start_ratings[cache_index]):
                league_default_defense_start_rating = (
                    player_defense_start_rating
                    if math.isfinite(player_defense_start_rating)
                    else default_defense_start_rating
                )
                cached_defense_start_ratings[cache_index] = _league_start_rating_numba(
                    current_day,
                    league_index,
                    pool_members,
                    pool_def_ratings,
                    pool_def_last_day,
                    league_default_defense_start_rating,
                    start_defense_use_league_quantile,
                    start_defense_league_quantile,
                    start_defense_mean_scale,
                    start_defense_population_first_days,
                    start_defense_max_days_ago_league_entities,
                    def_start_values,
                )
            defense_start_rating = cached_defense_start_ratings[cache_index]
            if start_defense_experience_offsets.shape[1] > 0:
                defense_start_rating += start_defense_experience_offsets[cache_index, 0]
            def_ratings[player_index] = defense_start_rating
            if def_start_values.shape[0] > 0:
                def_start_values[player_index] = defense_start_rating


ActiveRateMemo = tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]


@njit(cache=True)
def _new_active_rate_memo(members: LeagueMembers, n_entities: int, enabled: bool) -> ActiveRateMemo:
    """Working memory of ``_active_population_log_rates`` for one replay (empty when
    nothing reads it): each population's active entities on its latest day (slot 0
    is every entity, slot ``league_index + 1`` a league, placed as in ``members``)
    and each entity's exponentials at its latest rating."""
    starts, _counts, entities = members
    size = n_entities if enabled else 0
    n_slots = starts.shape[0] + 1 if enabled else 0
    return (
        np.empty(size + entities.shape[0] if enabled else 0, dtype=np.int64),
        np.zeros(n_slots, dtype=np.int64),
        np.full(n_slots, -1, dtype=np.int64),
        np.full(size, math.nan),
        np.empty(size, dtype=np.float64),
        np.empty(size, dtype=np.float64),
    )


@njit(cache=True)
def _active_population_log_rates(
    current_day: int,
    league_index: int,
    ratings: np.ndarray,
    last_days: np.ndarray,
    max_days_ago_league_entities: int,
    default: float,
    power: float,
    memo: ActiveRateMemo,
    members: LeagueMembers,
) -> tuple[float, float]:
    """The population's log(mean active exp(rating)) and log(mean active exp(power * rating)).

    A population's active entities are found once per day (a day's rating pool
    keeps its members), and an entity's exponentials are taken again only when
    its rating moved. Both sums run over the members in index order, so the
    values equal a fresh scan of the whole pool bit for bit.
    """
    (
        active_entities,
        active_counts,
        active_days,
        seen_ratings,
        rates,
        powered_rates,
    ) = memo
    slot = league_index + 1 if league_index >= 0 else 0
    start = 0 if slot == 0 else seen_ratings.shape[0] + members[0][league_index]
    if active_days[slot] != current_day:
        active = _active_population_entities(
            current_day, league_index, members, last_days, max_days_ago_league_entities
        )
        active_entities[start : start + active.shape[0]] = active
        active_counts[slot] = active.shape[0]
        active_days[slot] = current_day
    count = active_counts[slot]
    if count == 0:
        return default, power * default
    total = 0.0
    powered_total = 0.0
    for position in range(start, start + count):
        index = active_entities[position]
        rating = ratings[index]
        if rating != seen_ratings[index]:
            seen_ratings[index] = rating
            rates[index] = math.exp(rating)
            powered_rates[index] = math.exp(power * rating)
        total += rates[index]
        powered_total += powered_rates[index]
    return math.log(total / count), power * (math.log(powered_total / count) / power)


@njit(cache=True)
def _cached_active_population_mean(
    current_day: int,
    league_index: int,
    members: LeagueMembers,
    ratings: np.ndarray,
    last_days: np.ndarray,
    max_days_ago_league_entities: int,
    default: float,
    population_sums: np.ndarray,
    population_counts: np.ndarray,
) -> float:
    """The mean rating of a population's active entities, from a per-day running sum.

    The scan runs once per day and population (slot ``league_index + 1``; slot
    0 is every entity). Later rating changes inside the day reach the sum
    through ``_shift_active_population_sum``, so the value equals a fresh scan
    up to floating-point summation order.
    """
    slot = league_index + 1
    if population_counts[slot] < 0:
        active = _active_population_entities(
            current_day, league_index, members, last_days, max_days_ago_league_entities
        )
        total = 0.0
        for position in range(active.shape[0]):
            total += ratings[active[position]]
        population_counts[slot] = active.shape[0]
        population_sums[slot] = total
    if population_counts[slot] == 0:
        return default
    return population_sums[slot] / population_counts[slot]


@njit(cache=True)
def _shift_active_population_sum(
    player_index: int,
    change: float,
    current_day: int,
    player_league_indices: np.ndarray,
    last_days: np.ndarray,
    max_days_ago_league_entities: int,
    population_sums: np.ndarray,
    population_counts: np.ndarray,
) -> None:
    """Carry one entity's rating change into the day's population sums."""
    last_day = last_days[player_index]
    if last_day < 0 or current_day - last_day > max_days_ago_league_entities:
        return
    if population_counts[0] >= 0:
        population_sums[0] += change
    league_index = player_league_indices[player_index]
    if league_index >= 0 and population_counts[league_index + 1] >= 0:
        population_sums[league_index + 1] += change


@njit(cache=True)
def _count_period_ratings(
    side_index: int,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    player_indices: np.ndarray,
    rating_reversion_count: np.ndarray,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    current_period_count: np.ndarray,
    current_period_off_rating_sum: np.ndarray,
    current_period_def_rating_sum: np.ndarray,
) -> None:
    """Add the side's pregame ratings to its entities' levels of this period."""
    start = side_starts[side_index]
    for occurrence_index in range(start, start + side_lengths[side_index]):
        player_index = player_indices[occurrence_index]
        occurrence_count = rating_reversion_count[occurrence_index]
        if math.isfinite(occurrence_count) and occurrence_count > 0.0:
            current_period_count[player_index] += occurrence_count
            current_period_off_rating_sum[player_index] += (
                off_ratings[player_index] * occurrence_count
            )
            current_period_def_rating_sum[player_index] += (
                def_ratings[player_index] * occurrence_count
            )


@njit(cache=True)
def _apply_period_reversion_for_side(
    side_index: int,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    player_indices: np.ndarray,
    rating_reversion_period: np.ndarray,
    rating_reversion_count: np.ndarray,
    rating_transition_code: np.ndarray,
    rating_transition_off_shifts: np.ndarray,
    rating_transition_def_shifts: np.ndarray,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    current_period: np.ndarray,
    current_period_count: np.ndarray,
    current_period_off_rating_sum: np.ndarray,
    current_period_def_rating_sum: np.ndarray,
    completed_period_count: np.ndarray,
    history_cursor: np.ndarray,
    history_off_rating: np.ndarray,
    history_def_rating: np.ndarray,
    history_count: np.ndarray,
    retention: float,
    defense_retention: float,
    offense_game_retention: float,
    offense_population_game_retention: float,
    offense_anchor_game_retention: float,
    min_periods: int,
    min_count: float,
    population_anchor: int,
    current_day: int,
    player_league_indices: np.ndarray,
    pool_off_ratings: np.ndarray,
    pool_def_ratings: np.ndarray,
    pool_off_last_day: np.ndarray,
    pool_def_last_day: np.ndarray,
    max_days_ago_league_entities: int,
    defense_max_days_ago_league_entities: int,
    off_confidence: np.ndarray,
    offense_update_prior_strength: np.ndarray,
    has_defense_state: bool,
    pool_is_live: bool,
    population_off_sums: np.ndarray,
    population_off_counts: np.ndarray,
    population_def_sums: np.ndarray,
    population_def_counts: np.ndarray,
    active_rate_memo: ActiveRateMemo,
    pool_members: LeagueMembers,
    rating_reversion_team_shrink: float = 0.0,
    current_league_pool: tuple | None = None,
) -> None:
    start = side_starts[side_index]
    length = side_lengths[side_index]
    lookback = history_count.shape[1]
    if current_league_pool is not None:
        row_league_indices = current_league_pool[0]
        pool_player_league_indices = current_league_pool[3]
    else:
        pool_player_league_indices = player_league_indices
    if rating_reversion_team_shrink > 0.0:
        # rating_reversion_team_shrink k (0: off, today's output): the players
        # of a side entering a new period in this match (a season's opening
        # roster) carry in a shared part, the team context they played in last
        # period; before each one's own reversion, that shared deviation from
        # the active population mean loses k of itself.
        entering = np.empty(length, dtype=np.int64)
        n_entering = 0
        for item in range(length):
            occurrence_index = start + item
            player_index = player_indices[occurrence_index]
            previous_period = current_period[player_index]
            if (
                previous_period >= 0
                and rating_reversion_period[occurrence_index] != previous_period
            ):
                entering[n_entering] = occurrence_index
                n_entering += 1
        if n_entering >= 2:
            if current_league_pool is not None:
                shared = 0.0
                for entering_item in range(n_entering):
                    occurrence_index = entering[entering_item]
                    player_index = player_indices[occurrence_index]
                    ent_league = row_league_indices[occurrence_index]
                    ent_mean = _cached_active_population_mean(
                        current_day,
                        ent_league,
                        pool_members,
                        pool_off_ratings,
                        pool_off_last_day,
                        max_days_ago_league_entities,
                        off_ratings[player_index],
                        population_off_sums,
                        population_off_counts,
                    )
                    shared += off_ratings[player_index] - ent_mean
            else:
                population_mean = _cached_active_population_mean(
                    current_day,
                    -1,
                    pool_members,
                    pool_off_ratings,
                    pool_off_last_day,
                    max_days_ago_league_entities,
                    0.0,
                    population_off_sums,
                    population_off_counts,
                )
                shared = 0.0
                for entering_item in range(n_entering):
                    player_index = player_indices[entering[entering_item]]
                    shared += off_ratings[player_index] - population_mean
            change = -rating_reversion_team_shrink * shared / n_entering
            for entering_item in range(n_entering):
                player_index = player_indices[entering[entering_item]]
                off_ratings[player_index] += change
                if pool_is_live:
                    _shift_active_population_sum(
                        player_index,
                        change,
                        current_day,
                        pool_player_league_indices,
                        pool_off_last_day,
                        max_days_ago_league_entities,
                        population_off_sums,
                        population_off_counts,
                    )
    for item in range(length):
        occurrence_index = start + item
        player_index = player_indices[occurrence_index]
        period = rating_reversion_period[occurrence_index]
        previous_period = current_period[player_index]

        if previous_period < 0:
            current_period[player_index] = period
        elif period != previous_period:
            period_count = current_period_count[player_index]
            if period_count > 0.0:
                cursor = history_cursor[player_index]
                history_off_rating[player_index, cursor] = (
                    current_period_off_rating_sum[player_index] / period_count
                )
                history_def_rating[player_index, cursor] = (
                    current_period_def_rating_sum[player_index] / period_count
                )
                history_count[player_index, cursor] = period_count
                history_cursor[player_index] = (cursor + 1) % lookback
                completed_period_count[player_index] += 1

                completed_in_window = 0
                count_sum = 0.0
                off_sum = 0.0
                def_sum = 0.0
                for history_index in range(lookback):
                    weight = history_count[player_index, history_index]
                    if weight > 0.0:
                        completed_in_window += 1
                        count_sum += weight
                        off_sum += history_off_rating[player_index, history_index] * weight
                        def_sum += history_def_rating[player_index, history_index] * weight
                if completed_in_window >= min_periods and count_sum >= min_count:
                    off_anchor = off_sum / count_sum
                    def_anchor = def_sum / count_sum
                    if population_anchor == _REVERSION_ANCHOR_ZERO:
                        # The zero rating: no deviation from what the
                        # expectation's other terms (e.g. fitted contexts)
                        # already predict, so the level reverts to them.
                        off_anchor = 0.0
                        def_anchor = 0.0
                    elif population_anchor == _REVERSION_ANCHOR_POPULATION:
                        # The active mean of the entity's start population: a
                        # mean-reverting level returns toward its population.
                        if current_league_pool is not None:
                            league_index = row_league_indices[occurrence_index]
                        else:
                            league_index = player_league_indices[player_index]
                        off_anchor = _cached_active_population_mean(
                            current_day,
                            league_index,
                            pool_members,
                            pool_off_ratings,
                            pool_off_last_day,
                            max_days_ago_league_entities,
                            off_ratings[player_index],
                            population_off_sums,
                            population_off_counts,
                        )
                        if has_defense_state:
                            def_anchor = _cached_active_population_mean(
                                current_day,
                                league_index,
                                pool_members,
                                pool_def_ratings,
                                pool_def_last_day,
                                defense_max_days_ago_league_entities,
                                def_ratings[player_index],
                                population_def_sums,
                                population_def_counts,
                            )
                    if population_anchor != _REVERSION_ANCHOR_HISTORY:
                        prior_strength = offense_update_prior_strength[occurrence_index]
                        if not math.isnan(prior_strength):
                            # Precision update: the reverted level is less
                            # certain. Its precision (prior_strength +
                            # confidence, in observations) follows the variance
                            # of a stationary AR(1) level whose population
                            # variance corresponds to prior_strength.
                            variance = (
                                retention
                                * retention
                                / (prior_strength + off_confidence[player_index])
                                + (1.0 - retention * retention) / prior_strength
                            )
                            off_confidence[player_index] = max(0.0, 1.0 / variance - prior_strength)
                    previous_off = off_ratings[player_index]
                    off_ratings[player_index] = (
                        retention * previous_off + (1.0 - retention) * off_anchor
                    )
                    if pool_is_live:
                        _shift_active_population_sum(
                            player_index,
                            off_ratings[player_index] - previous_off,
                            current_day,
                            pool_player_league_indices,
                            pool_off_last_day,
                            max_days_ago_league_entities,
                            population_off_sums,
                            population_off_counts,
                        )
                    if has_defense_state:
                        previous_def = def_ratings[player_index]
                        def_ratings[player_index] = (
                            defense_retention * previous_def
                            + (1.0 - defense_retention) * def_anchor
                        )
                        if pool_is_live:
                            _shift_active_population_sum(
                                player_index,
                                def_ratings[player_index] - previous_def,
                                current_day,
                                pool_player_league_indices,
                                pool_def_last_day,
                                defense_max_days_ago_league_entities,
                                population_def_sums,
                                population_def_counts,
                            )
            # Entering a new period moves the rating by the tuned shift of the
            # occurrence's declared transition bucket (code -1: no bucket).
            transition_code = rating_transition_code[occurrence_index]
            if transition_code >= 0:
                off_ratings[player_index] += rating_transition_off_shifts[transition_code]
                if pool_is_live:
                    _shift_active_population_sum(
                        player_index,
                        rating_transition_off_shifts[transition_code],
                        current_day,
                        pool_player_league_indices,
                        pool_off_last_day,
                        max_days_ago_league_entities,
                        population_off_sums,
                        population_off_counts,
                    )
                if has_defense_state:
                    def_ratings[player_index] += rating_transition_def_shifts[transition_code]
                    if pool_is_live:
                        _shift_active_population_sum(
                            player_index,
                            rating_transition_def_shifts[transition_code],
                            current_day,
                            pool_player_league_indices,
                            pool_def_last_day,
                            defense_max_days_ago_league_entities,
                            population_def_sums,
                            population_def_counts,
                        )

            current_period[player_index] = period
            current_period_count[player_index] = 0.0
            current_period_off_rating_sum[player_index] = 0.0
            current_period_def_rating_sum[player_index] = 0.0

        if (
            offense_population_game_retention < 1.0
            and previous_period >= 0
            and population_anchor == _REVERSION_ANCHOR_POPULATION
        ):
            # offense_population_game_retention g: before each game the offense
            # rating keeps g of its log deviation from its active population and
            # is re-centred so the population's mean active rate is unchanged
            # (were every member pulled at once, mean exp(r') = mean exp(r)):
            # r' = g r + log mean exp(r) - log mean exp(g r). It shrinks the
            # cross-section without a level parameter; only g is fitted. Under a
            # precision update the precision follows the variance of that AR(1)
            # level, as the period reversion does (1: no pull, today's update).
            previous_off = off_ratings[player_index]
            if current_league_pool is not None:
                league_index = row_league_indices[occurrence_index]
            else:
                league_index = player_league_indices[player_index]
            mean_log_rate, shrunk_mean_log_rate = _active_population_log_rates(
                current_day,
                league_index,
                pool_off_ratings,
                pool_off_last_day,
                max_days_ago_league_entities,
                previous_off,
                offense_population_game_retention,
                active_rate_memo,
                pool_members,
            )
            off_ratings[player_index] = (
                offense_population_game_retention * previous_off
                + mean_log_rate
                - shrunk_mean_log_rate
            )
            if pool_is_live:
                _shift_active_population_sum(
                    player_index,
                    off_ratings[player_index] - previous_off,
                    current_day,
                    pool_player_league_indices,
                    pool_off_last_day,
                    max_days_ago_league_entities,
                    population_off_sums,
                    population_off_counts,
                )
            prior_strength = offense_update_prior_strength[occurrence_index]
            if not math.isnan(prior_strength):
                variance = (
                    offense_population_game_retention
                    * offense_population_game_retention
                    / (prior_strength + off_confidence[player_index])
                    + (1.0 - offense_population_game_retention * offense_population_game_retention)
                    / prior_strength
                )
                off_confidence[player_index] = max(0.0, 1.0 / variance - prior_strength)
        if offense_anchor_game_retention < 1.0 and previous_period >= 0:
            # offense_anchor_game_retention g: before each game the offense
            # rating keeps g of its deviation from its period anchor, the level
            # the period reversion returns to: the zero rating (no deviation
            # from what the expectation's other terms predict), the active
            # population mean, or its own history (the count-weighted mean of
            # its completed periods in the lookback; the zero rating until it
            # has min_periods of them). Under a precision update the precision
            # follows the variance of that AR(1) level, as the period reversion
            # does, so the rating both shrinks and speeds up as its evidence
            # ages: its shrinkage is the evidence it holds, not its update
            # speed (1: no pull, today's update).
            previous_off = off_ratings[player_index]
            game_anchor = 0.0
            if population_anchor == _REVERSION_ANCHOR_POPULATION:
                if current_league_pool is not None:
                    league_index = row_league_indices[occurrence_index]
                else:
                    league_index = player_league_indices[player_index]
                game_anchor = _cached_active_population_mean(
                    current_day,
                    league_index,
                    pool_members,
                    pool_off_ratings,
                    pool_off_last_day,
                    max_days_ago_league_entities,
                    previous_off,
                    population_off_sums,
                    population_off_counts,
                )
            elif population_anchor == _REVERSION_ANCHOR_HISTORY:
                completed_in_window = 0
                count_sum = 0.0
                off_sum = 0.0
                for history_index in range(lookback):
                    weight = history_count[player_index, history_index]
                    if weight > 0.0:
                        completed_in_window += 1
                        count_sum += weight
                        off_sum += history_off_rating[player_index, history_index] * weight
                if completed_in_window >= min_periods and count_sum >= min_count:
                    game_anchor = off_sum / count_sum
            off_ratings[player_index] = (
                offense_anchor_game_retention * previous_off
                + (1.0 - offense_anchor_game_retention) * game_anchor
            )
            if pool_is_live:
                _shift_active_population_sum(
                    player_index,
                    off_ratings[player_index] - previous_off,
                    current_day,
                    pool_player_league_indices,
                    pool_off_last_day,
                    max_days_ago_league_entities,
                    population_off_sums,
                    population_off_counts,
                )
            prior_strength = offense_update_prior_strength[occurrence_index]
            if not math.isnan(prior_strength):
                variance = (
                    offense_anchor_game_retention
                    * offense_anchor_game_retention
                    / (prior_strength + off_confidence[player_index])
                    + (1.0 - offense_anchor_game_retention * offense_anchor_game_retention)
                    / prior_strength
                )
                off_confidence[player_index] = max(0.0, 1.0 / variance - prior_strength)
        if offense_game_retention < 1.0 and previous_period >= 0:
            # offense_game_retention g: before each game the offense rating keeps
            # g of its deviation from the player's own level this period, the
            # count-weighted mean of its pregame ratings so far (no pull before
            # its first counted game of the period). Shifting every rating
            # shifts every target equally, so the pull damps in-season movement
            # without moving the rating scale. Under a precision update the
            # precision follows the variance of that AR(1) level, as the period
            # reversion does (1: no per-game pull, today's update).
            own_count = current_period_count[player_index]
            if own_count > 0.0:
                previous_off = off_ratings[player_index]
                own_level = current_period_off_rating_sum[player_index] / own_count
                off_ratings[player_index] = (
                    offense_game_retention * previous_off
                    + (1.0 - offense_game_retention) * own_level
                )
                if pool_is_live:
                    _shift_active_population_sum(
                        player_index,
                        off_ratings[player_index] - previous_off,
                        current_day,
                        pool_player_league_indices,
                        pool_off_last_day,
                        max_days_ago_league_entities,
                        population_off_sums,
                        population_off_counts,
                    )
            prior_strength = offense_update_prior_strength[occurrence_index]
            if not math.isnan(prior_strength):
                variance = (
                    offense_game_retention
                    * offense_game_retention
                    / (prior_strength + off_confidence[player_index])
                    + (1.0 - offense_game_retention * offense_game_retention) / prior_strength
                )
                off_confidence[player_index] = max(0.0, 1.0 / variance - prior_strength)

    _count_period_ratings(
        side_index,
        side_starts,
        side_lengths,
        player_indices,
        rating_reversion_count,
        off_ratings,
        def_ratings,
        current_period_count,
        current_period_off_rating_sum,
        current_period_def_rating_sum,
    )


@njit(cache=True)
def _side_team_rating(
    side_index: int,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    player_indices: np.ndarray,
    projected_participation_weight: np.ndarray,
    projected_defense_weight: np.ndarray,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    use_off_def_split: bool,
    use_projected_participation_weight: bool,
    team_rate: bool = False,
) -> tuple[float, float]:
    start = side_starts[side_index]
    length = side_lengths[side_index]
    off_sum = 0.0
    def_sum = 0.0
    weight_sum = 0.0
    def_weight_sum = 0.0
    for item in range(length):
        occurrence_index = start + item
        player_index = player_indices[occurrence_index]
        weight = 1.0
        def_weight = 1.0
        if use_projected_participation_weight:
            weight = projected_participation_weight[occurrence_index]
            def_weight = projected_defense_weight[occurrence_index]
        if team_rate:
            # team_rate (off by default; a log-target rating): the side's
            # rating is the mean of the rates exp(rating) its ratings stand
            # for, in logs. Rates, not ratings, add up on an opportunity the
            # side's players share (any defender on court can block a shot).
            off_sum += math.exp(off_ratings[player_index]) * weight
            weight_sum += weight
            if use_off_def_split:
                def_sum += math.exp(def_ratings[player_index]) * def_weight
                def_weight_sum += def_weight
            else:
                def_sum += math.exp(off_ratings[player_index]) * weight
                def_weight_sum += weight
            continue
        off_sum += off_ratings[player_index] * weight
        weight_sum += weight
        if use_off_def_split:
            def_sum += def_ratings[player_index] * def_weight
            def_weight_sum += def_weight
        else:
            def_sum += off_ratings[player_index] * weight
            def_weight_sum += weight
    off_rating = off_sum / weight_sum if weight_sum > 0.0 else 0.0
    def_rating = def_sum / def_weight_sum if def_weight_sum > 0.0 else 0.0
    if team_rate:
        off_rating = math.log(off_rating) if off_rating > 0.0 else 0.0
        def_rating = math.log(def_rating) if def_rating > 0.0 else 0.0
    return off_rating, def_rating


@njit(cache=True)
def _side_weighted_performance(
    side_index: int,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    values: np.ndarray,
    valid: np.ndarray,
    weights: np.ndarray,
) -> float:
    start = side_starts[side_index]
    length = side_lengths[side_index]
    value_sum = 0.0
    weight_sum = 0.0
    for item in range(length):
        occurrence_index = start + item
        if valid[occurrence_index]:
            weight = weights[occurrence_index]
            value_sum += values[occurrence_index] * weight
            weight_sum += weight
    if weight_sum <= 0.0:
        return math.nan
    return value_sum / weight_sum


@njit(cache=True)
def _side_has_complete_valid_values(
    side_index: int,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    valid: np.ndarray,
    weights: np.ndarray,
) -> bool:
    """Every participating (positive-weight) row of the side has a valid value.

    Rows that did not participate (zero weight, e.g. an inactive candidate)
    carry no evidence and never make a declared target incomplete.
    """
    start = side_starts[side_index]
    length = side_lengths[side_index]
    participating = False
    for item in range(length):
        occurrence_index = start + item
        weight = weights[occurrence_index]
        if not (math.isfinite(weight) and weight > 0.0):
            continue
        participating = True
        if not valid[occurrence_index]:
            return False
    return participating


@njit(cache=True)
def _queue_side_updates(
    side_index: int,
    output_position: int,
    pending_position: int,
    feature_ids: np.ndarray,
    coefficients: np.ndarray,
    intercept: float,
    defense_intercept: float,
    reference_rating: float,
    target_model_id: int,
    min_prediction: float,
    max_prediction: float,
    zero_inflated_probability: float,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    player_indices: np.ndarray,
    performance: np.ndarray,
    performance_valid: np.ndarray,
    participation_weight: np.ndarray,
    offense_update_prior_strength: np.ndarray,
    offense_update_prediction_exponent: np.ndarray,
    projected_participation_weight: np.ndarray,
    defense_weight: np.ndarray,
    defense_performance: np.ndarray,
    defense_performance_valid: np.ndarray,
    extra_values: np.ndarray,
    confidence_shock: np.ndarray,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    off_confidence: np.ndarray,
    def_confidence: np.ndarray,
    team_off_rating: float,
    team_def_rating: float,
    opponent_off_rating: float,
    opponent_def_rating: float,
    team_defense_performance: float,
    team_mean_defense_performance: float,
    use_off_def_split: bool,
    shared_defense_credit: bool,
    defense_prediction_uses_opponent_role: bool,
    defense_prediction_uses_team_mixture: bool,
    rating_change_multiplier_offense: float,
    rating_change_multiplier_defense: float,
    min_rating_change_multiplier_ratio: float,
    arithmetic_log_step: bool,
    entry_uncertainty: np.ndarray,
    off_entry_weight: np.ndarray,
    player_start_priors: np.ndarray,
    start_prior_label_sums: np.ndarray,
    confidence_value_denom: float,
    confidence_weight: float,
    pending_player_indices: np.ndarray,
    pending_pre_off: np.ndarray,
    pending_off_changes: np.ndarray,
    pending_def_changes: np.ndarray,
    pending_off_steps: np.ndarray,
    pending_def_steps: np.ndarray,
    pending_off_confidence_weights: np.ndarray,
    pending_def_confidence_weights: np.ndarray,
    pending_day_numbers: np.ndarray,
    day_number: int,
    out_player_indices: np.ndarray,
    out_team_side_indices: np.ndarray,
    out_pre_off: np.ndarray,
    out_pre_def: np.ndarray,
    out_pred_off: np.ndarray,
    out_pred_def: np.ndarray,
    out_team_ratings: np.ndarray,
    out_opponent_ratings: np.ndarray,
    out_pre_off_confidence: np.ndarray,
    defense_opponent_context: bool = False,
    defense_context_weight: np.ndarray | None = None,
    defense_context_side_index: int = -1,
    defense_prediction_uses_observed_team_mixture: bool = False,
    team_entity_value: float = 0.0,
    league_off_level: float = 0.0,
    league_def_level: float = 0.0,
) -> tuple[int, int]:
    start = side_starts[side_index]
    length = side_lengths[side_index]
    shared_prediction = math.nan
    if defense_prediction_uses_team_mixture:
        shared_prediction = _opponent_side_prediction_mixture(
            side_index,
            feature_ids,
            coefficients,
            defense_intercept,
            reference_rating,
            target_model_id,
            min_prediction,
            max_prediction,
            zero_inflated_probability,
            side_starts,
            side_lengths,
            player_indices,
            projected_participation_weight,
            extra_values,
            off_ratings,
            opponent_off_rating,
            team_def_rating,
        )
    for item in range(length):
        occurrence_index = start + item
        player_index = player_indices[occurrence_index]
        _apply_confidence_shock_numba(
            off_confidence,
            def_confidence,
            player_index,
            confidence_shock[occurrence_index],
            use_off_def_split,
        )
        off_pre = off_ratings[player_index]
        def_pre = def_ratings[player_index]
        # The prediction and the step's log-odds share one score evaluation.
        pred_off_score = _score_compiled_performance(
            feature_ids,
            coefficients,
            off_pre + team_entity_value,
            team_off_rating,
            # The opponent slot reads the opponent relative to its league's level
            # (0.0 without center_opponent_on_league: the raw rating).
            opponent_def_rating - league_def_level,
            extra_values[occurrence_index],
            intercept,
            reference_rating,
        )
        pred_off = _prediction_from_score(
            pred_off_score,
            target_model_id,
            min_prediction,
            max_prediction,
            zero_inflated_probability,
        )
        off_score = (
            pred_off_score
            if arithmetic_log_step
            and target_model_id == 1
            and math.isnan(min_prediction)
            and math.isnan(max_prediction)
            else math.nan
        )
        # Shared credit: every defender on the floor is judged against his
        # side's defense, so the shots allowed are shared, not his alone.
        if defense_prediction_uses_observed_team_mixture:
            if defense_context_weight is None or defense_context_side_index < 0:
                raise ValueError("Observed team mixture requires its source population")
            pred_def = _opponent_observed_response_performance(
                feature_ids,
                coefficients,
                off_ratings,
                player_indices,
                opponent_off_rating,
                team_def_rating if shared_defense_credit else def_pre,
                extra_values,
                defense_context_weight,
                side_starts[defense_context_side_index],
                side_lengths[defense_context_side_index],
                defense_intercept,
                reference_rating,
                target_model_id,
                min_prediction,
                max_prediction,
                zero_inflated_probability,
            )
        elif defense_opponent_context:
            if defense_context_weight is None or defense_context_side_index < 0:
                raise ValueError("Opponent defense context requires its source population")
            pred_def = _opponent_context_performance(
                feature_ids,
                coefficients,
                opponent_off_rating
                if defense_prediction_uses_opponent_role
                else (team_def_rating if shared_defense_credit else def_pre),
                opponent_off_rating if defense_prediction_uses_opponent_role else team_def_rating,
                (team_def_rating if shared_defense_credit else def_pre)
                if defense_prediction_uses_opponent_role
                else opponent_off_rating,
                extra_values,
                defense_context_weight,
                side_starts[defense_context_side_index],
                side_lengths[defense_context_side_index],
                defense_intercept,
                reference_rating,
                target_model_id,
                min_prediction,
                max_prediction,
                zero_inflated_probability,
            )
        elif defense_prediction_uses_team_mixture:
            pred_def = shared_prediction
        elif (
            not use_off_def_split
            and not math.isnan(team_defense_performance)
            and performance_valid[occurrence_index]
        ):
            # The unsplit defense step below reuses the offense prediction.
            pred_def = pred_off
        else:
            pred_def = _predict_compiled_performance(
                feature_ids,
                coefficients,
                opponent_off_rating
                if defense_prediction_uses_opponent_role
                else (team_def_rating if shared_defense_credit else def_pre),
                opponent_off_rating if defense_prediction_uses_opponent_role else team_def_rating,
                ((team_def_rating if shared_defense_credit else def_pre) - league_def_level)
                if defense_prediction_uses_opponent_role
                else opponent_off_rating - league_off_level,
                extra_values[occurrence_index],
                defense_intercept,
                reference_rating,
                target_model_id,
                min_prediction,
                max_prediction,
                zero_inflated_probability,
            )

        off_change = 0.0
        off_step = 0.0
        off_confidence_weight = 0.0
        if performance_valid[occurrence_index]:
            mult_off = _offense_update_multiplier_numba(
                off_confidence[player_index],
                offense_update_prior_strength[occurrence_index],
                rating_change_multiplier_offense,
                min_rating_change_multiplier_ratio,
                confidence_value_denom,
                confidence_weight,
            )
            off_change = _rating_step(
                _update_target(
                    performance[occurrence_index],
                    pred_off,
                    offense_update_prediction_exponent[occurrence_index],
                ),
                pred_off,
                target_model_id,
                zero_inflated_probability,
                _newcomer_step(
                    _offense_step_numba(
                        mult_off,
                        participation_weight[occurrence_index],
                        off_confidence[player_index],
                        offense_update_prior_strength[occurrence_index],
                        arithmetic_log_step,
                    ),
                    entry_uncertainty[player_index],
                    rating_change_multiplier_offense * off_entry_weight[player_index],
                ),
                arithmetic_log_step,
                off_score,
            )
            off_step = _newcomer_step(
                _offense_step_numba(
                    mult_off,
                    participation_weight[occurrence_index],
                    off_confidence[player_index],
                    offense_update_prior_strength[occurrence_index],
                    arithmetic_log_step,
                ),
                entry_uncertainty[player_index],
                rating_change_multiplier_offense * off_entry_weight[player_index],
            )
            if (
                math.isfinite(participation_weight[occurrence_index])
                and participation_weight[occurrence_index] > 0.0
            ):
                off_confidence_weight = participation_weight[occurrence_index]
            _add_prior_label_evidence(
                start_prior_label_sums,
                player_start_priors,
                player_index,
                off_pre,
                performance[occurrence_index],
                pred_off,
                pred_off_score,
                target_model_id,
                zero_inflated_probability,
                off_confidence_weight,
            )

        def_change = 0.0
        def_step = 0.0
        def_confidence_weight = 0.0
        if (
            not math.isnan(team_defense_performance)
            and (use_off_def_split or performance_valid[occurrence_index])
            and (not defense_opponent_context or math.isfinite(pred_def))
        ):
            if use_off_def_split:
                def_perf = team_defense_performance
                if defense_performance_valid[occurrence_index] and not math.isnan(
                    team_mean_defense_performance
                ):
                    def_perf = team_defense_performance + (
                        defense_performance[occurrence_index] - team_mean_defense_performance
                    )
            else:
                pred_def = pred_off
                def_perf = performance[occurrence_index]

            if math.isfinite(defense_weight[occurrence_index]):
                mult_def = _applied_multiplier_numba(
                    def_confidence[player_index],
                    rating_change_multiplier_defense,
                    min_rating_change_multiplier_ratio,
                    confidence_value_denom,
                    confidence_weight,
                )
                def_change = _rating_step(
                    def_perf,
                    pred_def,
                    target_model_id,
                    zero_inflated_probability,
                    _bounded_step_numba(mult_def, defense_weight[occurrence_index]),
                    arithmetic_log_step,
                    math.nan if use_off_def_split else off_score,
                )
                def_step = _bounded_step_numba(mult_def, defense_weight[occurrence_index])
                if defense_weight[occurrence_index] > 0.0:
                    def_confidence_weight = defense_weight[occurrence_index]

        out_player_indices[output_position] = player_index
        out_team_side_indices[output_position] = side_index
        # The rating the prediction used: the player's own plus his team's component.
        out_pre_off[output_position] = off_pre + team_entity_value
        out_pre_off_confidence[output_position] = off_confidence[player_index]
        out_pre_def[output_position] = def_pre
        out_pred_off[output_position] = pred_off
        out_pred_def[output_position] = pred_def
        out_team_ratings[output_position] = team_off_rating
        out_opponent_ratings[output_position] = opponent_def_rating
        output_position += 1

        pending_player_indices[pending_position] = player_index
        pending_pre_off[pending_position] = off_pre
        pending_off_changes[pending_position] = off_change
        pending_def_changes[pending_position] = def_change
        pending_off_steps[pending_position] = off_step
        pending_def_steps[pending_position] = def_step
        pending_off_confidence_weights[pending_position] = off_confidence_weight
        pending_def_confidence_weights[pending_position] = def_confidence_weight
        pending_day_numbers[pending_position] = day_number
        pending_position += 1

    return output_position, pending_position


@njit(cache=True)
def _staged_side_prediction(
    side: int,
    feature_ids: np.ndarray,
    coefficients: np.ndarray,
    intercept: float,
    reference_rating: float,
    target_model_id: int,
    min_prediction: float,
    max_prediction: float,
    zero_inflated_probability: float,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    player_indices: np.ndarray,
    extra_values: np.ndarray,
    off_ratings: np.ndarray,
    team_rating: float,
    opponent_rating: float,
) -> float:
    start = side_starts[side]
    end = start + side_lengths[side]
    if start >= end:
        return math.nan
    return _predict_compiled_performance(
        feature_ids,
        coefficients,
        off_ratings[player_indices[start]],
        team_rating,
        opponent_rating,
        extra_values[start],
        intercept,
        reference_rating,
        target_model_id,
        min_prediction,
        max_prediction,
        zero_inflated_probability,
    )


@njit(cache=True)
def _staged_side_target(
    side: int,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    target: np.ndarray,
    target_valid: np.ndarray,
) -> float:
    start = side_starts[side]
    end = start + side_lengths[side]
    total = 0.0
    count = 0
    for position in range(start, end):
        if target_valid[position] and math.isfinite(target[position]):
            total += target[position]
            count += 1
    if count == 0:
        return math.nan
    return total / count


@njit(cache=True)
def _staged_team_difference_coefficient(
    feature_ids: np.ndarray,
    coefficients: np.ndarray,
) -> float:
    coefficient = 0.0
    for index in range(feature_ids.shape[0]):
        if feature_ids[index] == 10 or feature_ids[index] == 11:
            coefficient += coefficients[index]
    return coefficient


@njit(cache=True)
def _staged_linear_team_pair_coefficients(
    feature_ids: np.ndarray,
    coefficients: np.ndarray,
) -> tuple[float, float]:
    team_coefficient = 0.0
    opponent_coefficient = 0.0
    for index in range(feature_ids.shape[0]):
        feature_id = feature_ids[index]
        coefficient = coefficients[index]
        if feature_id == 2:
            team_coefficient += coefficient
        elif feature_id == 4 or feature_id == 6:
            opponent_coefficient += coefficient
        elif feature_id == 10 or feature_id == 11:
            team_coefficient += coefficient
            opponent_coefficient -= coefficient
    return team_coefficient, opponent_coefficient


@njit(cache=True)
def _staged_linear_entity_coefficient(
    feature_ids: np.ndarray,
    coefficients: np.ndarray,
) -> float:
    coefficient = 0.0
    for index in range(feature_ids.shape[0]):
        if feature_ids[index] == 0:
            coefficient += coefficients[index]
    return coefficient


@njit(cache=True)
def _apply_staged_side_anchor(
    side: int,
    change: float,
    day_number: int,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    player_indices: np.ndarray,
    update_weight: np.ndarray,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    off_last_day: np.ndarray,
    def_last_day: np.ndarray,
    has_defense_state: bool,
) -> None:
    start = side_starts[side]
    end = start + side_lengths[side]
    for position in range(start, end):
        weight = update_weight[position]
        if math.isfinite(weight) and weight > 0.0:
            player_index = player_indices[position]
            player_change = change * weight
            off_ratings[player_index] += player_change
            off_last_day[player_index] = day_number
            if has_defense_state:
                def_ratings[player_index] += player_change
                def_last_day[player_index] = day_number


@njit(cache=True)
def _apply_staged_side_anchor_component(
    side: int,
    change: float,
    day_number: int,
    update_offense: bool,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    player_indices: np.ndarray,
    update_weight: np.ndarray,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    off_last_day: np.ndarray,
    def_last_day: np.ndarray,
    has_defense_state: bool,
) -> None:
    start = side_starts[side]
    end = start + side_lengths[side]
    for position in range(start, end):
        weight = update_weight[position]
        if math.isfinite(weight) and weight > 0.0:
            player_index = player_indices[position]
            player_change = change * weight
            if update_offense:
                off_ratings[player_index] += player_change
                off_last_day[player_index] = day_number
            elif has_defense_state:
                def_ratings[player_index] += player_change
                def_last_day[player_index] = day_number


class NonPositiveLogPredictionError(ValueError):
    """A log-link prediction underflowed to zero: the coefficients are infeasible."""


class UnboundedLogitStepError(ValueError):
    """A target-space logistic step reached a share of 0 or 1 (an infinite log-odds)."""


class NonFiniteRatingStateError(ValueError):
    """A prediction from the rating state is not finite: the replayed ratings diverged.

    Coefficients whose replay feeds itself (a fitted term that lowers a side's
    expectation as its own ratings rise) drive ratings without bound until a
    prediction overflows; they are infeasible, like a log-link underflow.
    """


@njit(cache=True)
def _working_residual(
    target: float, prediction: float, target_model_id: int, zero_probability: float
) -> float:
    """Residual on the score scale for one rating update.

    A log-family target's curvature grows with its prediction, so the raw
    residual overshoots on large rates and diverges; dividing by the
    prediction's slope in the score (the IRLS working residual) keeps every
    step on the log scale and bounds a downward step by the step size. Linear
    and logistic targets keep the raw residual (logistic curvature is <= 1/4).
    """
    if target_model_id == 2:
        if not prediction > 0.0:
            raise NonPositiveLogPredictionError(
                "Log-link rating update needs a positive prediction"
            )
        return (target - prediction) / prediction
    if target_model_id == 3:
        return (target - prediction) / (prediction + 1.0)
    if target_model_id == 4:
        return (target - prediction) / (prediction + zero_probability)
    return target - prediction


@njit(cache=True)
def _softplus(x: float) -> float:
    return max(x, 0.0) + math.log1p(math.exp(-abs(x)))


@njit(cache=True)
def _log_add(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    high = max(a, b)
    return high + math.log1p(math.exp(min(a, b) - high))


@njit(cache=True)
def _logistic_share_step(target: float, score: float, step: float) -> float:
    """``logit(p + step (y - p)) - score`` for ``p = sigmoid(score)``, on the log scale.

    The new share and its complement are ``p (1 - step) + step y`` and
    ``(1 - p)(1 - step) + step (1 - y)``; their logs are summed from the logs
    of ``p`` and ``1 - p`` taken from the score, so a share within float
    precision of 0 or 1 still moves by its exact log-odds.
    """
    if not math.isfinite(score):
        raise UnboundedLogitStepError("A target-space logistic step needs a finite score")
    log_keep = math.log1p(-step) if step < 1.0 else -math.inf
    log_share = _log_add(
        -_softplus(-score) + log_keep, math.log(step * target) if target > 0.0 else -math.inf
    )
    log_complement = _log_add(
        -_softplus(score) + log_keep,
        math.log(step * (1.0 - target)) if target < 1.0 else -math.inf,
    )
    if log_share == -math.inf or log_complement == -math.inf:
        raise UnboundedLogitStepError(
            "A target-space logistic step of 1 cannot move a rating to a share of 0 or 1"
        )
    return log_share - log_complement - score


@njit(cache=True)
def _update_target(target: float, prediction: float, exponent: float) -> float:
    """The target an update moves toward: ``target * prediction ** exponent``.

    A row of another kind of game (``offense_update_flag_column``) carries the
    exponent ``k`` of its fitted level, ``E**(1 - k)`` for a regular expectation
    ``E``: moving the log rating toward ``target * E**k`` from ``E`` is moving
    it toward ``target`` from that level. Every other row carries 0: unchanged.
    """
    if exponent == 0.0:
        return target
    return target * prediction**exponent


@njit(cache=True)
def _rating_step(
    target: float,
    prediction: float,
    target_model_id: int,
    zero_probability: float,
    step: float,
    arithmetic_log_step: bool,
    score: float,
) -> float:
    """One update's move on the score scale.

    ``step`` (at most 1) scales the working residual. A rating moves at most
    to its observed value: a log-family move toward a target above the
    prediction stops at the target's score (the working residual overshoots
    it, without bound as the prediction shrinks). Below the prediction the
    working residual never passes the target's score.

    ``arithmetic_log_step`` (log target only) moves the expected rate a share
    ``step`` of the way to the observed rate, ``log(1 + step * (y - p) / p)``,
    instead of the working-residual step ``step * (y - p) / p``. The working
    step's fixed point calibrates ``y / p`` on average (a harmonic mean), so
    every noisy rating's expectation sits above the mean outcome by about
    its own state variance; the rate-space step's fixed point is the mean
    outcome. Both agree to first order in ``step``; at ``step`` 1 the
    rate-space step lands on the observation, as the upward cap does.

    For a logistic target the same option moves the expected share a share
    ``step`` of the way to the observed share,
    ``logit(p + step * (y - p)) - logit(p)``, instead of the raw ``step *
    (y - p)`` on the log-odds scale, which barely moves a share near 0 or 1
    (its log-odds slope is ``1 / (p (1 - p))``). Its fixed point is the mean
    outcome and it agrees with the working (Fisher) step ``step * (y - p) /
    (p (1 - p))`` to first order. A step that lands on a share of 0 or 1 has
    an infinite log-odds and fails explicitly. ``score`` is the prediction's
    log-odds (NaN when only the share is known, e.g. a mixture prediction):
    the step is taken on it, so a share within float precision of 0 or 1
    still moves exactly.
    """
    if arithmetic_log_step and target_model_id == 1:
        if math.isnan(score):
            if not 0.0 < prediction < 1.0:
                raise UnboundedLogitStepError(
                    "A target-space logistic step needs a prediction strictly between 0 and 1"
                )
            score = math.log(prediction) - math.log1p(-prediction)
        return _logistic_share_step(target, score, step)
    if arithmetic_log_step and target_model_id == 2:
        scaled = _working_residual(target, prediction, target_model_id, zero_probability) * step
        if not scaled > -1.0:
            raise NonPositiveLogPredictionError(
                "An arithmetic log-rate step of 1 cannot move a rating to a zero observation"
            )
        return math.log1p(scaled)
    move = _working_residual(target, prediction, target_model_id, zero_probability) * step
    if target > prediction:
        if target_model_id == 2:
            return min(move, math.log(target / prediction))
        if target_model_id == 3:
            return min(move, math.log((target + 1.0) / (prediction + 1.0)))
        if target_model_id == 4:
            return min(
                move,
                math.log((target + zero_probability) / (prediction + zero_probability)),
            )
    return move


@njit(cache=True)
def _newcomer_step(step: float, initial_uncertainty: float, information: float) -> float:
    """A new entity's offense step under its remaining entry uncertainty.

    The rating's steady step ``a`` is the Kalman gain of a state whose
    uncertainty has settled. A new entity starts with ``initial_uncertainty``
    times that settled uncertainty in excess; each step's worth of evidence
    shrinks the excess r as dr/dA = -(2r + r^2) (the continuous Riccati
    recursion whose fixed point is the steady step), so after accumulated
    evidence A (its offense multiplier times its participation weight since
    entry) r = 1 / ((1/r0 + 1/2) exp(2A) - 1/2). The step is the Kalman gain
    of uncertainty (1 + r) times the settled one, a (1 + r) / (1 + a r): it is
    a at r = 0 and stays below 1 while a < 1, so the excess never makes a full
    step. With ``initial_uncertainty`` 0 the steady step is unchanged. A
    negative r0 above -1 (a start surer than the settled state) rises to 0 the
    same way, its step below a.
    """
    if initial_uncertainty == 0.0:
        return step
    excess = 1.0 / ((1.0 / initial_uncertainty + 0.5) * math.exp(2.0 * information) - 0.5)
    return step * (1.0 + excess) / (1.0 + step * excess)


@njit(cache=True)
def _coefficient_sign(coefficient: float) -> float:
    if coefficient > 0.0:
        return 1.0
    if coefficient < 0.0:
        return -1.0
    return 0.0


@njit(cache=True)
def _staged_link_residual(target: float, prediction: float, target_model_id: int) -> float:
    if target_model_id == 2:
        if target <= 0.0 or prediction <= 0.0:
            raise ValueError("Log-link staged anchors require positive targets and predictions")
        return math.log(target) - math.log(prediction)
    return target - prediction


@njit(cache=True)
def _staged_tolerance_target(
    prediction: float,
    target: float,
    tolerance: float,
) -> float:
    if prediction < target - tolerance:
        return target - tolerance
    if prediction > target + tolerance:
        return target + tolerance
    return prediction


@njit(cache=True, nogil=True)
def _run_staged_historical_rating_kernel(
    feature_ids: np.ndarray,
    coefficients: np.ndarray,
    intercept: float,
    reference_rating: float,
    target_model_id: int,
    min_prediction: float,
    max_prediction: float,
    zero_inflated_probability: float,
    post_feature_ids: np.ndarray,
    post_coefficients: np.ndarray,
    post_intercept: float,
    post_reference_rating: float,
    post_target_model_id: int,
    post_min_prediction: float,
    post_max_prediction: float,
    post_zero_inflated_probability: float,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    match_day_numbers: np.ndarray,
    match_update_indices: np.ndarray,
    player_indices: np.ndarray,
    player_league_indices: np.ndarray,
    player_start_ratings: np.ndarray,
    player_defense_start_ratings: np.ndarray,
    player_start_priors: np.ndarray,
    start_prior_gain_ratios: np.ndarray,
    start_prior_stats: np.ndarray,
    start_prior_label_games: int,
    performance: np.ndarray,
    performance_valid: np.ndarray,
    participation_weight: np.ndarray,
    projected_participation_weight: np.ndarray,
    anchor_performance: np.ndarray,
    anchor_performance_valid: np.ndarray,
    anchor_update_weight: np.ndarray,
    anchor_market_values: np.ndarray,
    post_match_performance: np.ndarray,
    post_match_performance_valid: np.ndarray,
    post_match_participation_weight: np.ndarray,
    extra_values: np.ndarray,
    confidence_shock: np.ndarray,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    off_confidence: np.ndarray,
    def_confidence: np.ndarray,
    off_games: np.ndarray,
    off_entry_weight: np.ndarray,
    def_games: np.ndarray,
    off_last_day: np.ndarray,
    def_last_day: np.ndarray,
    use_off_def_split: bool,
    use_projected_participation_weight: bool,
    anchor_tolerance: float,
    anchor_projection_mode: int,
    anchor_updates_enabled: bool,
    post_rating_change_multiplier: float,
    post_rating_change_multiplier_defense: float,
    min_rating_change_multiplier_ratio: float,
    confidence_value_denom: float,
    confidence_weight: float,
    confidence_max_days: float,
    confidence_days_ago_multiplier: float,
    confidence_max_sum: float,
    default_start_rating: float,
    start_use_league_quantile: bool,
    start_league_quantile: float,
    start_mean_scale: float,
    start_population_first_days: np.ndarray,
    start_experience_offsets: np.ndarray,
    start_max_days_ago_league_entities: int,
    default_defense_start_rating: float,
    start_defense_use_league_quantile: bool,
    start_defense_league_quantile: float,
    start_defense_mean_scale: float,
    start_defense_population_first_days: np.ndarray,
    start_defense_experience_offsets: np.ndarray,
    start_defense_max_days_ago_league_entities: int,
    persisted_pool_day: np.ndarray,
    persisted_pool_off_ratings: np.ndarray,
    persisted_pool_def_ratings: np.ndarray,
    persisted_pool_off_last_day: np.ndarray,
    persisted_pool_def_last_day: np.ndarray,
    persisted_pool_prior_stats: np.ndarray,
    persisted_pool_experience_offsets: np.ndarray,
    persisted_pool_defense_experience_offsets: np.ndarray,
    off_start_values: np.ndarray,
    def_start_values: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    n_occurrences = player_indices.shape[0]
    n_matches = match_day_numbers.shape[0]
    out_player_indices = np.empty(n_occurrences, dtype=np.int64)
    out_team_side_indices = np.empty(n_occurrences, dtype=np.int64)
    out_pre_off = np.empty(n_occurrences, dtype=np.float64)
    out_pre_def = np.empty(n_occurrences, dtype=np.float64)
    out_pred_off = np.empty(n_occurrences, dtype=np.float64)
    out_pred_def = np.empty(n_occurrences, dtype=np.float64)
    out_team_ratings = np.empty(n_occurrences, dtype=np.float64)
    out_opponent_ratings = np.empty(n_occurrences, dtype=np.float64)
    out_pre_off_confidence = np.empty(n_occurrences, dtype=np.float64)

    pending_indices = np.empty(n_occurrences, dtype=np.int64)
    pending_pre_off = np.empty(n_occurrences, dtype=np.float64)
    pending_off_changes = np.empty(n_occurrences, dtype=np.float64)
    pending_def_changes = np.empty(n_occurrences, dtype=np.float64)
    pending_off_confidence = np.empty(n_occurrences, dtype=np.float64)
    pending_def_confidence = np.empty(n_occurrences, dtype=np.float64)
    pending_days = np.empty(n_occurrences, dtype=np.int64)
    pending_position = 0
    output_position = 0
    last_update_index = -1
    league_cache_size = _league_slot_count(player_league_indices, start_population_first_days)
    cached_offense_start_ratings = np.full(league_cache_size, math.nan)
    cached_defense_start_ratings = np.full(league_cache_size, math.nan)
    cached_start_day = -1
    frozen_off_ratings = persisted_pool_off_ratings
    frozen_def_ratings = persisted_pool_def_ratings
    frozen_off_last_day = persisted_pool_off_last_day
    frozen_def_last_day = persisted_pool_def_last_day
    frozen_prior_stats = persisted_pool_prior_stats
    frozen_experience_offsets = persisted_pool_experience_offsets
    frozen_defense_experience_offsets = persisted_pool_defense_experience_offsets
    start_pool_day = persisted_pool_day[0]
    no_leagues = np.empty(0, dtype=np.int64)
    pool_members = _new_league_members(
        player_league_indices,
        player_league_indices,
        side_starts,
        side_lengths,
        player_indices,
        no_leagues,
        no_leagues,
    )
    empty_graph = np.empty((0, 0), dtype=np.float64)
    beta = _staged_team_difference_coefficient(feature_ids, coefficients)
    linear_team_coefficient, linear_opponent_coefficient = _staged_linear_team_pair_coefficients(
        feature_ids, coefficients
    )
    linear_entity_coefficient = _staged_linear_entity_coefficient(feature_ids, coefficients)
    # Paired offense/defense post-match updates descend the residual along the
    # sign of each rating's coefficient; a negative opponent coefficient means
    # a higher defense rating lowers the opponent's prediction.
    post_offense_direction = 1.0
    post_defense_direction = 1.0
    if anchor_projection_mode in (
        _STAGED_ANCHOR_LINEAR_OFFENSE_DEFENSE_PAIR,
        _STAGED_ANCHOR_GOAL_MARKET_OFFENSE_DEFENSE_PAIR,
    ):
        post_team_coefficient, post_opponent_coefficient = _staged_linear_team_pair_coefficients(
            post_feature_ids, post_coefficients
        )
        post_offense_direction = _coefficient_sign(post_team_coefficient)
        post_defense_direction = _coefficient_sign(post_opponent_coefficient)
    occurrence_predictions = np.empty(n_occurrences, dtype=np.float64)

    for match_index in range(n_matches):
        update_index = match_update_indices[match_index]
        if last_update_index != -1 and update_index != last_update_index:
            if (
                match_day_numbers[match_index] == cached_start_day
                and start_pool_day != cached_start_day
            ):
                _freeze_day_start_pool(
                    off_ratings,
                    def_ratings,
                    off_last_day,
                    def_last_day,
                    start_prior_stats,
                    start_experience_offsets,
                    start_defense_experience_offsets,
                    frozen_off_ratings,
                    frozen_def_ratings,
                    frozen_off_last_day,
                    frozen_def_last_day,
                    frozen_prior_stats,
                    frozen_experience_offsets,
                    frozen_defense_experience_offsets,
                )
                start_pool_day = cached_start_day
            _apply_player_rating_updates(
                off_ratings,
                def_ratings,
                off_confidence,
                def_confidence,
                off_games,
                off_entry_weight,
                def_games,
                off_last_day,
                def_last_day,
                pending_indices[:pending_position],
                pending_pre_off[:pending_position],
                pending_off_changes[:pending_position],
                pending_def_changes[:pending_position],
                pending_off_confidence[:pending_position],
                pending_def_confidence[:pending_position],
                pending_days[:pending_position],
                confidence_max_days,
                confidence_days_ago_multiplier,
                confidence_max_sum,
                empty_graph,
                0.0,
                0.5,
                1,
                0.05,
                _RATING_UPDATE_RELATION_MODE_PROVENANCE,
                0.0,
                1.0,
                1.0,
                1.0,
                0.0,
                player_league_indices,
                start_experience_offsets,
                start_defense_experience_offsets,
                player_start_priors,
                start_prior_gain_ratios,
                start_prior_stats,
                start_prior_label_games,
                use_off_def_split,
                pending_off_changes[:pending_position],
                pending_def_changes[:pending_position],
                False,
            )
            pending_position = 0
        last_update_index = update_index

        side1 = match_index * 2
        side2 = side1 + 1
        day_number = match_day_numbers[match_index]
        if cached_start_day != day_number:
            cached_offense_start_ratings[:] = math.nan
            cached_defense_start_ratings[:] = math.nan
            cached_start_day = day_number
        if start_pool_day == day_number:
            pool_off_ratings = frozen_off_ratings
            pool_def_ratings = frozen_def_ratings
            pool_off_last_day = frozen_off_last_day
            pool_def_last_day = frozen_def_last_day
            pool_prior_stats = frozen_prior_stats
            pool_experience_offsets = frozen_experience_offsets
            pool_defense_experience_offsets = frozen_defense_experience_offsets
        else:
            pool_off_ratings = off_ratings
            pool_def_ratings = def_ratings
            pool_off_last_day = off_last_day
            pool_def_last_day = def_last_day
            pool_prior_stats = start_prior_stats
            pool_experience_offsets = start_experience_offsets
            pool_defense_experience_offsets = start_defense_experience_offsets
        for side in (side1, side2):
            _initialize_side_start_ratings(
                side,
                day_number,
                side_starts,
                side_lengths,
                player_indices,
                player_league_indices,
                player_start_ratings,
                player_defense_start_ratings,
                player_start_priors,
                pool_prior_stats,
                off_ratings,
                def_ratings,
                off_last_day,
                def_last_day,
                pool_off_ratings,
                pool_def_ratings,
                pool_off_last_day,
                pool_def_last_day,
                default_start_rating,
                start_use_league_quantile,
                start_league_quantile,
                start_mean_scale,
                start_population_first_days,
                pool_experience_offsets,
                start_max_days_ago_league_entities,
                default_defense_start_rating,
                start_defense_use_league_quantile,
                start_defense_league_quantile,
                start_defense_mean_scale,
                start_defense_population_first_days,
                pool_defense_experience_offsets,
                start_defense_max_days_ago_league_entities,
                cached_offense_start_ratings,
                cached_defense_start_ratings,
                use_off_def_split,
                off_start_values,
                def_start_values,
                pool_members,
            )

        side1_rating, side1_def_rating = _side_team_rating(
            side1,
            side_starts,
            side_lengths,
            player_indices,
            projected_participation_weight,
            projected_participation_weight,
            off_ratings,
            def_ratings,
            use_off_def_split,
            use_projected_participation_weight,
        )
        side2_rating, side2_def_rating = _side_team_rating(
            side2,
            side_starts,
            side_lengths,
            player_indices,
            projected_participation_weight,
            projected_participation_weight,
            off_ratings,
            def_ratings,
            use_off_def_split,
            use_projected_participation_weight,
        )
        side1_prediction = math.nan
        side2_prediction = math.nan
        if anchor_projection_mode != _STAGED_ANCHOR_LINEAR_ENTITY:
            side1_prediction = _staged_side_prediction(
                side1,
                feature_ids,
                coefficients,
                intercept,
                reference_rating,
                target_model_id,
                min_prediction,
                max_prediction,
                zero_inflated_probability,
                side_starts,
                side_lengths,
                player_indices,
                extra_values,
                off_ratings,
                side1_rating,
                side2_def_rating,
            )
            side2_prediction = _staged_side_prediction(
                side2,
                feature_ids,
                coefficients,
                intercept,
                reference_rating,
                target_model_id,
                min_prediction,
                max_prediction,
                zero_inflated_probability,
                side_starts,
                side_lengths,
                player_indices,
                extra_values,
                off_ratings,
                side2_rating,
                side1_def_rating,
            )

        for side, prediction, team_rating, opponent_rating in (
            (side1, side1_prediction, side1_rating, side2_def_rating),
            (side2, side2_prediction, side2_rating, side1_def_rating),
        ):
            start = side_starts[side]
            end = start + side_lengths[side]
            for position in range(start, end):
                player_index = player_indices[position]
                _apply_confidence_shock_numba(
                    off_confidence,
                    def_confidence,
                    player_index,
                    confidence_shock[position],
                    use_off_def_split,
                )
                player_prediction = prediction
                if anchor_projection_mode == _STAGED_ANCHOR_LINEAR_ENTITY:
                    player_prediction = _predict_compiled_performance(
                        feature_ids,
                        coefficients,
                        off_ratings[player_index],
                        team_rating,
                        opponent_rating,
                        extra_values[position],
                        intercept,
                        reference_rating,
                        target_model_id,
                        min_prediction,
                        max_prediction,
                        zero_inflated_probability,
                    )
                occurrence_predictions[position] = player_prediction
                out_player_indices[output_position] = player_index
                out_team_side_indices[output_position] = side
                out_pre_off[output_position] = off_ratings[player_index]
                out_pre_off_confidence[output_position] = off_confidence[player_index]
                out_pre_def[output_position] = def_ratings[player_index]
                out_pred_off[output_position] = player_prediction
                out_pred_def[output_position] = player_prediction
                out_team_ratings[output_position] = team_rating
                out_opponent_ratings[output_position] = opponent_rating
                output_position += 1

        if anchor_projection_mode == _STAGED_ANCHOR_LINEAR_ENTITY:
            if anchor_updates_enabled and abs(linear_entity_coefficient) > 1.0e-12:
                for side in (side1, side2):
                    start = side_starts[side]
                    end = start + side_lengths[side]
                    for position in range(start, end):
                        weight = anchor_update_weight[position]
                        prediction = occurrence_predictions[position]
                        if (
                            anchor_performance_valid[position]
                            and math.isfinite(anchor_performance[position])
                            and math.isfinite(prediction)
                            and math.isfinite(weight)
                            and weight > 0.0
                        ):
                            adjusted_target = _staged_tolerance_target(
                                prediction,
                                anchor_performance[position],
                                anchor_tolerance,
                            )
                            player_change = (
                                (adjusted_target - prediction) / linear_entity_coefficient * weight
                            )
                            player_index = player_indices[position]
                            off_ratings[player_index] += player_change
                            off_last_day[player_index] = day_number
                            if use_off_def_split:
                                def_ratings[player_index] += player_change
                                def_last_day[player_index] = day_number
        else:
            if anchor_projection_mode == _STAGED_ANCHOR_GOAL_MARKET_OFFENSE_DEFENSE_PAIR:
                market_anchor_active = False
                if anchor_updates_enabled:
                    for side in (side1, side2):
                        start = side_starts[side]
                        end = start + side_lengths[side]
                        for position in range(start, end):
                            weight = anchor_update_weight[position]
                            if math.isfinite(weight) and weight > 0.0:
                                market_anchor_active = True
                                break
                        if market_anchor_active:
                            break
                if market_anchor_active:
                    market_position1 = side_starts[side1]
                    market_position2 = side_starts[side2]
                    if market_position1 >= n_occurrences or market_position2 >= n_occurrences:
                        raise ValueError("Goal-market staged anchor has an empty match side")
                    for market_index in range(6):
                        value1 = anchor_market_values[market_position1, market_index]
                        value2 = anchor_market_values[market_position2, market_index]
                        if (
                            not math.isfinite(value1)
                            or not math.isfinite(value2)
                            or abs(value1 - value2) > 1.0e-12
                        ):
                            raise ValueError(
                                "Goal-market staged anchor values must be finite and identical for both sides"
                            )
                    market_home = anchor_market_values[market_position1, 0]
                    market_draw = anchor_market_values[market_position1, 1]
                    market_away = anchor_market_values[market_position1, 2]
                    market_over = anchor_market_values[market_position1, 3]
                    market_under = anchor_market_values[market_position1, 4]
                    market_line = anchor_market_values[market_position1, 5]
                    home_indicator1 = anchor_market_values[market_position1, 6]
                    home_indicator2 = anchor_market_values[market_position2, 6]
                    market_rho = anchor_market_values[market_position1, 7]
                    if (
                        market_home <= 0.0
                        or market_draw <= 0.0
                        or market_away <= 0.0
                        or market_over <= 0.0
                        or market_under <= 0.0
                        or abs(market_home + market_draw + market_away - 1.0) > 1.0e-8
                        or abs(market_over + market_under - 1.0) > 1.0e-8
                        or market_line <= 0.0
                        or (home_indicator1 != -1.0 and home_indicator1 != 1.0)
                        or home_indicator2 != -home_indicator1
                        or abs(market_rho - anchor_market_values[market_position2, 7]) > 1.0e-12
                    ):
                        raise ValueError(
                            "Goal-market staged anchor requires complete fair probabilities"
                        )
                    market_home_goals, market_away_goals = _solve_goal_market_anchor(
                        market_home,
                        market_draw,
                        market_away,
                        market_over,
                        market_under,
                        market_line,
                        market_rho,
                    )
                    if home_indicator1 == 1.0:
                        target1 = market_home_goals
                        target2 = market_away_goals
                    else:
                        target1 = market_away_goals
                        target2 = market_home_goals
                else:
                    target1 = math.nan
                    target2 = math.nan
            else:
                target1 = _staged_side_target(
                    side1,
                    side_starts,
                    side_lengths,
                    anchor_performance,
                    anchor_performance_valid,
                )
                target2 = _staged_side_target(
                    side2,
                    side_starts,
                    side_lengths,
                    anchor_performance,
                    anchor_performance_valid,
                )
            if (
                anchor_updates_enabled
                and math.isfinite(target1)
                and math.isfinite(target2)
                and math.isfinite(side1_prediction)
                and math.isfinite(side2_prediction)
            ):
                if (
                    anchor_projection_mode == _STAGED_ANCHOR_PROBABILITY_DIFFERENCE
                    and abs(beta) > 1.0e-12
                ):
                    bounded_pred1 = min(max(side1_prediction, 1.0e-12), 1.0 - 1.0e-12)
                    bounded_pred2 = min(max(side2_prediction, 1.0e-12), 1.0 - 1.0e-12)
                    bounded_target1 = min(
                        max(
                            _staged_tolerance_target(
                                bounded_pred1,
                                target1,
                                anchor_tolerance,
                            ),
                            1.0e-12,
                        ),
                        1.0 - 1.0e-12,
                    )
                    bounded_target2 = min(
                        max(
                            _staged_tolerance_target(
                                bounded_pred2,
                                target2,
                                anchor_tolerance,
                            ),
                            1.0e-12,
                        ),
                        1.0 - 1.0e-12,
                    )
                    residual1 = (
                        math.log(bounded_target1 / (1.0 - bounded_target1))
                        - math.log(bounded_pred1 / (1.0 - bounded_pred1))
                    ) / beta
                    residual2 = (
                        math.log(bounded_target2 / (1.0 - bounded_target2))
                        - math.log(bounded_pred2 / (1.0 - bounded_pred2))
                    ) / beta
                    difference_change = 0.5 * (residual1 - residual2)
                    _apply_staged_side_anchor(
                        side1,
                        0.5 * difference_change,
                        day_number,
                        side_starts,
                        side_lengths,
                        player_indices,
                        anchor_update_weight,
                        off_ratings,
                        def_ratings,
                        off_last_day,
                        def_last_day,
                        use_off_def_split,
                    )
                    _apply_staged_side_anchor(
                        side2,
                        -0.5 * difference_change,
                        day_number,
                        side_starts,
                        side_lengths,
                        player_indices,
                        anchor_update_weight,
                        off_ratings,
                        def_ratings,
                        off_last_day,
                        def_last_day,
                        use_off_def_split,
                    )
                elif anchor_projection_mode == _STAGED_ANCHOR_LINEAR_TEAM_PAIR:
                    adjusted_target1 = _staged_tolerance_target(
                        side1_prediction,
                        target1,
                        anchor_tolerance,
                    )
                    adjusted_target2 = _staged_tolerance_target(
                        side2_prediction,
                        target2,
                        anchor_tolerance,
                    )
                    residual1 = adjusted_target1 - side1_prediction
                    residual2 = adjusted_target2 - side2_prediction
                    common_coefficient = linear_team_coefficient + linear_opponent_coefficient
                    difference_coefficient = linear_team_coefficient - linear_opponent_coefficient
                    common_change = 0.0
                    difference_change = 0.0
                    if abs(common_coefficient) > 1.0e-12:
                        common_change = 0.5 * (residual1 + residual2) / common_coefficient
                    if abs(difference_coefficient) > 1.0e-12:
                        difference_change = 0.5 * (residual1 - residual2) / difference_coefficient
                    _apply_staged_side_anchor(
                        side1,
                        common_change + difference_change,
                        day_number,
                        side_starts,
                        side_lengths,
                        player_indices,
                        anchor_update_weight,
                        off_ratings,
                        def_ratings,
                        off_last_day,
                        def_last_day,
                        use_off_def_split,
                    )
                    _apply_staged_side_anchor(
                        side2,
                        common_change - difference_change,
                        day_number,
                        side_starts,
                        side_lengths,
                        player_indices,
                        anchor_update_weight,
                        off_ratings,
                        def_ratings,
                        off_last_day,
                        def_last_day,
                        use_off_def_split,
                    )
                elif anchor_projection_mode in (
                    _STAGED_ANCHOR_LINEAR_OFFENSE_DEFENSE_PAIR,
                    _STAGED_ANCHOR_GOAL_MARKET_OFFENSE_DEFENSE_PAIR,
                ):
                    adjusted_target1 = _staged_tolerance_target(
                        side1_prediction,
                        target1,
                        anchor_tolerance,
                    )
                    adjusted_target2 = _staged_tolerance_target(
                        side2_prediction,
                        target2,
                        anchor_tolerance,
                    )
                    # The projection is linear in the score, so log-link targets
                    # are compared on the log scale (identity for linear).
                    residual1 = _staged_link_residual(
                        adjusted_target1, side1_prediction, target_model_id
                    )
                    residual2 = _staged_link_residual(
                        adjusted_target2, side2_prediction, target_model_id
                    )
                    denominator = (
                        linear_team_coefficient * linear_team_coefficient
                        + linear_opponent_coefficient * linear_opponent_coefficient
                    )
                    if denominator > 1.0e-24:
                        _apply_staged_side_anchor_component(
                            side1,
                            residual1 * linear_team_coefficient / denominator,
                            day_number,
                            True,
                            side_starts,
                            side_lengths,
                            player_indices,
                            anchor_update_weight,
                            off_ratings,
                            def_ratings,
                            off_last_day,
                            def_last_day,
                            use_off_def_split,
                        )
                        _apply_staged_side_anchor_component(
                            side2,
                            residual1 * linear_opponent_coefficient / denominator,
                            day_number,
                            False,
                            side_starts,
                            side_lengths,
                            player_indices,
                            anchor_update_weight,
                            off_ratings,
                            def_ratings,
                            off_last_day,
                            def_last_day,
                            use_off_def_split,
                        )
                        _apply_staged_side_anchor_component(
                            side2,
                            residual2 * linear_team_coefficient / denominator,
                            day_number,
                            True,
                            side_starts,
                            side_lengths,
                            player_indices,
                            anchor_update_weight,
                            off_ratings,
                            def_ratings,
                            off_last_day,
                            def_last_day,
                            use_off_def_split,
                        )
                        _apply_staged_side_anchor_component(
                            side1,
                            residual2 * linear_opponent_coefficient / denominator,
                            day_number,
                            False,
                            side_starts,
                            side_lengths,
                            player_indices,
                            anchor_update_weight,
                            off_ratings,
                            def_ratings,
                            off_last_day,
                            def_last_day,
                            use_off_def_split,
                        )

        side1_rating, side1_def_rating = _side_team_rating(
            side1,
            side_starts,
            side_lengths,
            player_indices,
            projected_participation_weight,
            projected_participation_weight,
            off_ratings,
            def_ratings,
            use_off_def_split,
            use_projected_participation_weight,
        )
        side2_rating, side2_def_rating = _side_team_rating(
            side2,
            side_starts,
            side_lengths,
            player_indices,
            projected_participation_weight,
            projected_participation_weight,
            off_ratings,
            def_ratings,
            use_off_def_split,
            use_projected_participation_weight,
        )
        post_prediction1 = _staged_side_prediction(
            side1,
            post_feature_ids,
            post_coefficients,
            post_intercept,
            post_reference_rating,
            post_target_model_id,
            post_min_prediction,
            post_max_prediction,
            post_zero_inflated_probability,
            side_starts,
            side_lengths,
            player_indices,
            extra_values,
            off_ratings,
            side1_rating,
            side2_def_rating,
        )
        post_prediction2 = _staged_side_prediction(
            side2,
            post_feature_ids,
            post_coefficients,
            post_intercept,
            post_reference_rating,
            post_target_model_id,
            post_min_prediction,
            post_max_prediction,
            post_zero_inflated_probability,
            side_starts,
            side_lengths,
            player_indices,
            extra_values,
            off_ratings,
            side2_rating,
            side1_def_rating,
        )
        post_target1 = _staged_side_target(
            side1,
            side_starts,
            side_lengths,
            post_match_performance,
            post_match_performance_valid,
        )
        post_target2 = _staged_side_target(
            side2,
            side_starts,
            side_lengths,
            post_match_performance,
            post_match_performance_valid,
        )
        for (
            side,
            opponent_rating,
            post_prediction,
            post_target,
            defense_prediction,
            defense_target,
        ) in (
            (
                side1,
                side2_def_rating,
                post_prediction1,
                post_target1,
                post_prediction2,
                post_target2,
            ),
            (
                side2,
                side1_def_rating,
                post_prediction2,
                post_target2,
                post_prediction1,
                post_target1,
            ),
        ):
            start = side_starts[side]
            end = start + side_lengths[side]
            for position in range(start, end):
                player_index = player_indices[position]
                if anchor_projection_mode in (
                    _STAGED_ANCHOR_LINEAR_OFFENSE_DEFENSE_PAIR,
                    _STAGED_ANCHOR_GOAL_MARKET_OFFENSE_DEFENSE_PAIR,
                ):
                    predicted = post_prediction
                    target = post_target
                else:
                    predicted = _predict_compiled_performance(
                        post_feature_ids,
                        post_coefficients,
                        off_ratings[player_index],
                        side1_rating if side == side1 else side2_rating,
                        opponent_rating,
                        extra_values[position],
                        post_intercept,
                        post_reference_rating,
                        post_target_model_id,
                        post_min_prediction,
                        post_max_prediction,
                        post_zero_inflated_probability,
                    )
                    target = post_match_performance[position]
                off_change = 0.0
                def_change = 0.0
                off_confidence_value = 0.0
                def_confidence_value = 0.0
                if post_match_performance_valid[position]:
                    multiplier = _applied_multiplier_numba(
                        off_confidence[player_index],
                        post_rating_change_multiplier,
                        min_rating_change_multiplier_ratio,
                        confidence_value_denom,
                        confidence_weight,
                    )
                    off_confidence_value = post_match_participation_weight[position]
                    off_change = post_offense_direction * _rating_step(
                        target,
                        predicted,
                        post_target_model_id,
                        post_zero_inflated_probability,
                        _bounded_step_numba(multiplier, off_confidence_value),
                        False,
                        math.nan,
                    )
                    if use_off_def_split and math.isfinite(defense_target):
                        defense_multiplier = _applied_multiplier_numba(
                            def_confidence[player_index],
                            post_rating_change_multiplier_defense,
                            min_rating_change_multiplier_ratio,
                            confidence_value_denom,
                            confidence_weight,
                        )
                        def_confidence_value = post_match_participation_weight[position]
                        def_change = post_defense_direction * _rating_step(
                            defense_target,
                            defense_prediction,
                            post_target_model_id,
                            post_zero_inflated_probability,
                            _bounded_step_numba(defense_multiplier, def_confidence_value),
                            False,
                            math.nan,
                        )
                pending_indices[pending_position] = player_index
                pending_pre_off[pending_position] = off_ratings[player_index]
                pending_off_changes[pending_position] = off_change
                pending_def_changes[pending_position] = def_change
                pending_off_confidence[pending_position] = off_confidence_value
                pending_def_confidence[pending_position] = def_confidence_value
                pending_days[pending_position] = day_number
                pending_position += 1

    if pending_position > 0:
        if cached_start_day >= 0 and start_pool_day != cached_start_day:
            # The day's first update is about to land: the next run on this
            # day must still start newcomers from the day-start state.
            _freeze_day_start_pool(
                off_ratings,
                def_ratings,
                off_last_day,
                def_last_day,
                start_prior_stats,
                start_experience_offsets,
                start_defense_experience_offsets,
                frozen_off_ratings,
                frozen_def_ratings,
                frozen_off_last_day,
                frozen_def_last_day,
                frozen_prior_stats,
                frozen_experience_offsets,
                frozen_defense_experience_offsets,
            )
            start_pool_day = cached_start_day
        _apply_player_rating_updates(
            off_ratings,
            def_ratings,
            off_confidence,
            def_confidence,
            off_games,
            off_entry_weight,
            def_games,
            off_last_day,
            def_last_day,
            pending_indices[:pending_position],
            pending_pre_off[:pending_position],
            pending_off_changes[:pending_position],
            pending_def_changes[:pending_position],
            pending_off_confidence[:pending_position],
            pending_def_confidence[:pending_position],
            pending_days[:pending_position],
            confidence_max_days,
            confidence_days_ago_multiplier,
            confidence_max_sum,
            empty_graph,
            0.0,
            0.5,
            1,
            0.05,
            _RATING_UPDATE_RELATION_MODE_PROVENANCE,
            0.0,
            1.0,
            1.0,
            1.0,
            0.0,
            player_league_indices,
            start_experience_offsets,
            start_defense_experience_offsets,
            player_start_priors,
            start_prior_gain_ratios,
            start_prior_stats,
            start_prior_label_games,
            use_off_def_split,
            pending_off_changes[:pending_position],
            pending_def_changes[:pending_position],
            False,
        )
    persisted_pool_day[0] = start_pool_day

    return (
        out_player_indices,
        out_team_side_indices,
        out_pre_off,
        out_pre_def,
        out_pred_off,
        out_pred_def,
        out_team_ratings,
        out_opponent_ratings,
        out_pre_off_confidence,
    )


@njit(cache=True, nogil=True)
def _run_historical_rating_kernel(
    feature_ids: np.ndarray,
    coefficients: np.ndarray,
    intercept: float,
    defense_intercept: float,
    reference_rating: float,
    target_model_id: int,
    min_prediction: float,
    max_prediction: float,
    zero_inflated_probability: float,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    side_match_indices: np.ndarray,
    match_day_numbers: np.ndarray,
    match_update_indices: np.ndarray,
    player_indices: np.ndarray,
    player_league_indices: np.ndarray,
    player_start_ratings: np.ndarray,
    player_defense_start_ratings: np.ndarray,
    player_start_priors: np.ndarray,
    start_prior_gain_ratios: np.ndarray,
    start_prior_stats: np.ndarray,
    start_prior_label_games: int,
    start_prior_label_sums: np.ndarray,
    performance: np.ndarray,
    performance_valid: np.ndarray,
    participation_weight: np.ndarray,
    offense_update_prior_strength: np.ndarray,
    offense_update_prediction_exponent: np.ndarray,
    projected_participation_weight: np.ndarray,
    projected_defense_weight: np.ndarray,
    defense_weight: np.ndarray,
    defense_performance: np.ndarray,
    defense_performance_valid: np.ndarray,
    extra_values: np.ndarray,
    confidence_shock: np.ndarray,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    off_confidence: np.ndarray,
    def_confidence: np.ndarray,
    off_games: np.ndarray,
    off_entry_weight: np.ndarray,
    def_games: np.ndarray,
    off_last_day: np.ndarray,
    def_last_day: np.ndarray,
    rating_reversion_period: np.ndarray,
    rating_reversion_count: np.ndarray,
    rating_transition_code: np.ndarray,
    rating_transition_off_shifts: np.ndarray,
    rating_transition_def_shifts: np.ndarray,
    reversion_current_period: np.ndarray,
    reversion_current_period_count: np.ndarray,
    reversion_current_period_off_rating_sum: np.ndarray,
    reversion_current_period_def_rating_sum: np.ndarray,
    reversion_completed_period_count: np.ndarray,
    reversion_history_cursor: np.ndarray,
    reversion_history_off_rating: np.ndarray,
    reversion_history_def_rating: np.ndarray,
    reversion_history_count: np.ndarray,
    rating_reversion_retention: float,
    rating_reversion_defense_retention: float,
    offense_game_retention: float,
    offense_population_game_retention: float,
    offense_anchor_game_retention: float,
    rating_reversion_min_periods: int,
    rating_reversion_min_count: float,
    rating_reversion_population_anchor: int,
    use_off_def_split: bool,
    shared_defense_credit: bool,
    defense_prediction_uses_opponent_role: bool,
    defense_prediction_uses_team_mixture: bool,
    use_projected_participation_weight: bool,
    rating_change_multiplier_offense: float,
    rating_change_multiplier_defense: float,
    min_rating_change_multiplier_ratio: float,
    arithmetic_log_step: bool,
    entry_uncertainty: np.ndarray,
    confidence_value_denom: float,
    confidence_weight: float,
    confidence_max_days: float,
    confidence_days_ago_multiplier: float,
    confidence_max_sum: float,
    default_start_rating: float,
    start_use_league_quantile: bool,
    start_league_quantile: float,
    start_mean_scale: float,
    start_population_first_days: np.ndarray,
    start_experience_offsets: np.ndarray,
    start_max_days_ago_league_entities: int,
    default_defense_start_rating: float,
    start_defense_use_league_quantile: bool,
    start_defense_league_quantile: float,
    start_defense_mean_scale: float,
    start_defense_population_first_days: np.ndarray,
    start_defense_experience_offsets: np.ndarray,
    start_defense_max_days_ago_league_entities: int,
    rating_update_propagation_strength: float,
    rating_update_propagation_decay: float,
    rating_update_propagation_iterations: int,
    rating_update_relation_update_rate: float,
    rating_update_relation_mode_id: int,
    rating_update_propagation_cross_weight_power: float,
    rating_update_schedule_direct_weight: float,
    rating_update_schedule_common_weight: float,
    rating_update_schedule_score_scale: float,
    rating_update_relation_decay_days: float,
    persisted_pool_day: np.ndarray,
    persisted_pool_off_ratings: np.ndarray,
    persisted_pool_def_ratings: np.ndarray,
    persisted_pool_off_last_day: np.ndarray,
    persisted_pool_def_last_day: np.ndarray,
    persisted_pool_prior_stats: np.ndarray,
    persisted_pool_experience_offsets: np.ndarray,
    persisted_pool_defense_experience_offsets: np.ndarray,
    side_league_indices: np.ndarray,
    player_current_league: np.ndarray,
    population_anchor: np.ndarray,
    teammate_feature_column: int,
    teammate_population: np.ndarray,
    teammate_log: bool,
    league_weight: np.ndarray,
    off_start_values: np.ndarray,
    def_start_values: np.ndarray,
    side_team_entity: np.ndarray,
    team_entity_values: np.ndarray,
    team_entity_weights: np.ndarray,
    team_entity_periods: np.ndarray,
    team_entity_prior_strength: float,
    team_entity_max_weight: float,
    team_entity_retention: float,
    defense_side_team_entity: np.ndarray,
    defense_team_entity_values: np.ndarray,
    defense_team_entity_weights: np.ndarray,
    defense_team_entity_periods: np.ndarray,
    defense_team_entity_prior_strength: float,
    defense_team_entity_max_weight: float,
    defense_team_entity_retention: float,
    defense_opponent_context: bool = False,
    defense_context_weight: np.ndarray | None = None,
    defense_prediction_uses_observed_team_mixture: bool = False,
    league_side_team: np.ndarray | None = None,
    league_off_values: np.ndarray | None = None,
    league_def_values: np.ndarray | None = None,
    teammate_rate: bool = False,
    team_rate: bool = False,
    defense_team_entity_rating_scale: float = 0.0,
    opponent_context_args: tuple | None = None,
    opponent_context_state_column: int = -1,
    opponent_context_column: int = -1,
    opponent_context_secondary_column: int = 0,
    opponent_context_secondary_weight: float = 0.0,
    opponent_context_entity_2: tuple | None = None,
    rating_reversion_team_shrink: float = 0.0,
    start_experience_split: bool = False,
    team_budget_rate: bool = False,
    current_league_pool: tuple | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    # A second opponent context state (off: None): its own team state on its own context column, read and learned
    # as the first (no secondary column). (side team, values, weights, periods, prior strength, max weight,
    # retention, the term's column, the context column).
    if opponent_context_entity_2 is not None:
        (
            opponent_context2_side_team,
            opponent_context2_values,
            opponent_context2_weights,
            opponent_context2_periods,
            opponent_context2_prior_strength,
            opponent_context2_max_weight,
            opponent_context2_retention,
            opponent_context2_state_column,
            opponent_context2_column,
        ) = opponent_context_entity_2
    (
        opponent_context_side_team,
        opponent_context_values,
        opponent_context_weights,
        opponent_context_periods,
        opponent_context_prior_strength,
        opponent_context_max_weight,
        opponent_context_retention,
    ) = opponent_context_args
    n_occurrences = player_indices.shape[0]
    n_matches = match_day_numbers.shape[0]
    if current_league_pool is not None:
        (
            row_league_indices,
            _league_start_ratings,
            _league_defense_start_ratings,
            frozen_player_league_indices,
        ) = current_league_pool
    out_player_indices = np.empty(n_occurrences, dtype=np.int64)
    out_team_side_indices = np.empty(n_occurrences, dtype=np.int64)
    out_pre_off = np.empty(n_occurrences, dtype=np.float64)
    out_pre_def = np.empty(n_occurrences, dtype=np.float64)
    out_pred_off = np.empty(n_occurrences, dtype=np.float64)
    out_pred_def = np.empty(n_occurrences, dtype=np.float64)
    out_team_ratings = np.empty(n_occurrences, dtype=np.float64)
    out_opponent_ratings = np.empty(n_occurrences, dtype=np.float64)
    out_pre_off_confidence = np.empty(n_occurrences, dtype=np.float64)
    # center_opponent_on_league: each team's latest pre-match side ratings,
    # committed once its update group is applied, so a row's league level
    # reads earlier groups only (empty league_side_team: switch off, level 0.0).
    use_league_level = league_side_team.shape[0] > 0
    out_league_off = np.zeros(n_occurrences, dtype=np.float64)
    out_league_def = np.zeros(n_occurrences, dtype=np.float64)
    league_off_sum = 0.0
    league_def_sum = 0.0
    league_count = 0
    for league_team in range(league_off_values.shape[0]):
        if not math.isnan(league_off_values[league_team]):
            league_off_sum += league_off_values[league_team]
            league_def_sum += league_def_values[league_team]
            league_count += 1
    league_pending_team = np.empty(2 * n_matches, dtype=np.int64)
    league_pending_off = np.empty(2 * n_matches, dtype=np.float64)
    league_pending_def = np.empty(2 * n_matches, dtype=np.float64)
    league_pending_count = 0

    pending_player_indices = np.empty(n_occurrences, dtype=np.int64)
    pending_pre_off = np.empty(n_occurrences, dtype=np.float64)
    pending_off_changes = np.empty(n_occurrences, dtype=np.float64)
    pending_def_changes = np.empty(n_occurrences, dtype=np.float64)
    pending_off_steps = np.zeros(n_occurrences, dtype=np.float64)
    pending_def_steps = np.zeros(n_occurrences, dtype=np.float64)
    pending_off_confidence_weights = np.empty(n_occurrences, dtype=np.float64)
    pending_def_confidence_weights = np.empty(n_occurrences, dtype=np.float64)
    pending_day_numbers = np.empty(n_occurrences, dtype=np.int64)
    pending_side_indices = np.empty(n_occurrences, dtype=np.int64)
    rating_update_graph = _new_rating_update_graph(
        off_ratings.shape[0],
        rating_update_propagation_strength,
        rating_update_relation_mode_id,
    )
    pending_position = 0
    pending_occ_start = 0
    output_position = 0
    last_update_index = -1
    pending_team_ids = np.empty(2 * n_matches, dtype=np.int64)
    pending_team_changes = np.empty(2 * n_matches, dtype=np.float64)
    pending_team_weights = np.empty(2 * n_matches, dtype=np.float64)
    pending_defense_team_ids = np.empty(2 * n_matches, dtype=np.int64)
    pending_defense_team_changes = np.empty(2 * n_matches, dtype=np.float64)
    pending_defense_team_weights = np.empty(2 * n_matches, dtype=np.float64)
    pending_defense_team_count = 0
    pending_team_count = 0
    pending_context_team_ids = np.empty(2 * n_matches, dtype=np.int64)
    pending_context_team_changes = np.empty(2 * n_matches, dtype=np.float64)
    pending_context_team_weights = np.empty(2 * n_matches, dtype=np.float64)
    pending_context_team_count = 0
    if opponent_context_entity_2 is not None:
        pending_context2_team_ids = np.empty(2 * n_matches, dtype=np.int64)
        pending_context2_team_changes = np.empty(2 * n_matches, dtype=np.float64)
        pending_context2_team_weights = np.empty(2 * n_matches, dtype=np.float64)
        pending_context2_team_count = 0
    league_cache_size = _league_slot_count(player_league_indices, start_population_first_days)
    cached_offense_start_ratings = np.full(league_cache_size, math.nan)
    cached_defense_start_ratings = np.full(league_cache_size, math.nan)
    population_off_sums = np.zeros(league_cache_size)
    population_off_counts = np.full(league_cache_size, -1, dtype=np.int64)
    population_def_sums = np.zeros(league_cache_size)
    population_def_counts = np.full(league_cache_size, -1, dtype=np.int64)
    cached_start_day = -1
    frozen_off_ratings = persisted_pool_off_ratings
    frozen_def_ratings = persisted_pool_def_ratings
    frozen_off_last_day = persisted_pool_off_last_day
    frozen_def_last_day = persisted_pool_def_last_day
    frozen_prior_stats = persisted_pool_prior_stats
    frozen_experience_offsets = persisted_pool_experience_offsets
    frozen_defense_experience_offsets = persisted_pool_defense_experience_offsets
    start_pool_day = persisted_pool_day[0]
    no_leagues = np.empty(0, dtype=np.int64)
    if current_league_pool is not None:
        if start_pool_day < 0:
            frozen_player_league_indices[:] = player_league_indices
        pool_members = _new_league_members(
            frozen_player_league_indices,
            player_league_indices,
            side_starts,
            side_lengths,
            player_indices,
            no_leagues,
            row_league_indices,
        )
    else:
        pool_members = _new_league_members(
            player_league_indices,
            player_league_indices,
            side_starts,
            side_lengths,
            player_indices,
            no_leagues,
            no_leagues,
        )
    # The rows whose players' leagues ``pool_members`` holds (-1: a resumed
    # pool, which any earlier row may have left behind).
    pool_synced_row = -1 if start_pool_day >= 0 else 0
    active_rate_memo = _new_active_rate_memo(
        pool_members, off_ratings.shape[0], offense_population_game_retention < 1.0
    )
    propagation_members = _new_league_members(
        player_current_league,
        player_current_league,
        side_starts,
        side_lengths,
        player_indices,
        side_league_indices,
        no_leagues,
    )

    for match_index in range(n_matches):
        update_index = match_update_indices[match_index]
        if last_update_index != -1 and update_index != last_update_index:
            if (
                match_day_numbers[match_index] == cached_start_day
                and start_pool_day != cached_start_day
            ):
                _freeze_day_start_pool(
                    off_ratings,
                    def_ratings,
                    off_last_day,
                    def_last_day,
                    start_prior_stats,
                    start_experience_offsets,
                    start_defense_experience_offsets,
                    frozen_off_ratings,
                    frozen_def_ratings,
                    frozen_off_last_day,
                    frozen_def_last_day,
                    frozen_prior_stats,
                    frozen_experience_offsets,
                    frozen_defense_experience_offsets,
                )
                start_pool_day = cached_start_day
            _apply_league_rating_update_propagation(
                off_ratings,
                def_ratings,
                pending_player_indices[:pending_position],
                pending_side_indices[:pending_position],
                pending_off_changes[:pending_position],
                pending_def_changes[:pending_position],
                side_league_indices,
                player_current_league,
                propagation_members,
                rating_update_propagation_strength,
                rating_update_relation_mode_id,
                use_off_def_split,
            )
            settled_label_games = (
                0 if start_prior_label_sums.shape[0] > 0 else start_prior_label_games
            )
            _apply_player_rating_updates(
                off_ratings,
                def_ratings,
                off_confidence,
                def_confidence,
                off_games,
                off_entry_weight,
                def_games,
                off_last_day,
                def_last_day,
                pending_player_indices[:pending_position],
                pending_pre_off[:pending_position],
                pending_off_changes[:pending_position],
                pending_def_changes[:pending_position],
                pending_off_confidence_weights[:pending_position],
                pending_def_confidence_weights[:pending_position],
                pending_day_numbers[:pending_position],
                confidence_max_days,
                confidence_days_ago_multiplier,
                confidence_max_sum,
                rating_update_graph,
                rating_update_propagation_strength,
                rating_update_propagation_decay,
                rating_update_propagation_iterations,
                rating_update_relation_update_rate,
                rating_update_relation_mode_id,
                rating_update_propagation_cross_weight_power,
                rating_update_schedule_direct_weight,
                rating_update_schedule_common_weight,
                rating_update_schedule_score_scale,
                rating_update_relation_decay_days,
                player_league_indices,
                start_experience_offsets,
                start_defense_experience_offsets,
                player_start_priors,
                start_prior_gain_ratios,
                start_prior_stats,
                settled_label_games,
                use_off_def_split,
                pending_off_steps[:pending_position],
                pending_def_steps[:pending_position],
                start_experience_split,
                current_league_pool,
                pending_occ_start,
                start_population_first_days,
                start_defense_population_first_days,
            )
            _record_implied_prior_labels(
                pending_player_indices[:pending_position],
                player_league_indices,
                off_games,
                off_entry_weight,
                player_start_priors,
                start_prior_stats,
                start_prior_label_games,
                start_prior_label_sums,
            )
            _apply_team_entity_updates(
                team_entity_values,
                team_entity_weights,
                pending_team_ids,
                pending_team_changes,
                pending_team_weights,
                pending_team_count,
                team_entity_max_weight,
            )
            pending_team_count = 0
            _apply_team_entity_updates(
                defense_team_entity_values,
                defense_team_entity_weights,
                pending_defense_team_ids,
                pending_defense_team_changes,
                pending_defense_team_weights,
                pending_defense_team_count,
                defense_team_entity_max_weight,
            )
            pending_defense_team_count = 0
            _apply_team_entity_updates(
                opponent_context_values,
                opponent_context_weights,
                pending_context_team_ids,
                pending_context_team_changes,
                pending_context_team_weights,
                pending_context_team_count,
                opponent_context_max_weight,
            )
            pending_context_team_count = 0
            if opponent_context_entity_2 is not None:
                _apply_team_entity_updates(
                    opponent_context2_values,
                    opponent_context2_weights,
                    pending_context2_team_ids,
                    pending_context2_team_changes,
                    pending_context2_team_weights,
                    pending_context2_team_count,
                    opponent_context2_max_weight,
                )
                pending_context2_team_count = 0
            for league_item in range(league_pending_count):
                league_team = league_pending_team[league_item]
                if math.isnan(league_off_values[league_team]):
                    league_count += 1
                else:
                    league_off_sum -= league_off_values[league_team]
                    league_def_sum -= league_def_values[league_team]
                league_off_values[league_team] = league_pending_off[league_item]
                league_def_values[league_team] = league_pending_def[league_item]
                league_off_sum += league_pending_off[league_item]
                league_def_sum += league_pending_def[league_item]
            league_pending_count = 0
            if match_day_numbers[match_index] != cached_start_day:
                _apply_population_anchor(
                    population_anchor,
                    match_day_numbers[match_index],
                    off_ratings,
                    off_last_day,
                    def_ratings,
                    def_last_day,
                )
            pending_position = 0
            last_update_index = update_index

        side1 = match_index * 2
        side2 = side1 + 1
        day_number = match_day_numbers[match_index]
        if cached_start_day != day_number:
            cached_offense_start_ratings[:] = math.nan
            cached_defense_start_ratings[:] = math.nan
            population_off_counts[:] = -1
            population_def_counts[:] = -1
            if current_league_pool is not None and start_pool_day != day_number:
                _freeze_day_start_pool(
                    off_ratings,
                    def_ratings,
                    off_last_day,
                    def_last_day,
                    start_prior_stats,
                    start_experience_offsets,
                    start_defense_experience_offsets,
                    frozen_off_ratings,
                    frozen_def_ratings,
                    frozen_off_last_day,
                    frozen_def_last_day,
                    frozen_prior_stats,
                    frozen_experience_offsets,
                    frozen_defense_experience_offsets,
                )
                _sync_league_members(
                    pool_members,
                    frozen_player_league_indices,
                    player_league_indices,
                    player_indices,
                    pool_synced_row,
                    side_starts[side1],
                )
                pool_synced_row = pending_occ_start if pending_position > 0 else side_starts[side1]
                start_pool_day = day_number
            cached_start_day = day_number
        if start_pool_day == day_number:
            pool_off_ratings = frozen_off_ratings
            pool_def_ratings = frozen_def_ratings
            pool_off_last_day = frozen_off_last_day
            pool_def_last_day = frozen_def_last_day
            pool_prior_stats = frozen_prior_stats
            pool_experience_offsets = frozen_experience_offsets
            pool_defense_experience_offsets = frozen_defense_experience_offsets
        else:
            pool_off_ratings = off_ratings
            pool_def_ratings = def_ratings
            pool_off_last_day = off_last_day
            pool_def_last_day = def_last_day
            pool_prior_stats = start_prior_stats
            pool_experience_offsets = start_experience_offsets
            pool_defense_experience_offsets = start_defense_experience_offsets

        _initialize_side_start_ratings(
            side1,
            day_number,
            side_starts,
            side_lengths,
            player_indices,
            player_league_indices,
            player_start_ratings,
            player_defense_start_ratings,
            player_start_priors,
            pool_prior_stats,
            off_ratings,
            def_ratings,
            off_last_day,
            def_last_day,
            pool_off_ratings,
            pool_def_ratings,
            pool_off_last_day,
            pool_def_last_day,
            default_start_rating,
            start_use_league_quantile,
            start_league_quantile,
            start_mean_scale,
            start_population_first_days,
            pool_experience_offsets,
            start_max_days_ago_league_entities,
            default_defense_start_rating,
            start_defense_use_league_quantile,
            start_defense_league_quantile,
            start_defense_mean_scale,
            start_defense_population_first_days,
            pool_defense_experience_offsets,
            start_defense_max_days_ago_league_entities,
            cached_offense_start_ratings,
            cached_defense_start_ratings,
            use_off_def_split,
            off_start_values,
            def_start_values,
            pool_members,
            current_league_pool,
        )
        _initialize_side_start_ratings(
            side2,
            day_number,
            side_starts,
            side_lengths,
            player_indices,
            player_league_indices,
            player_start_ratings,
            player_defense_start_ratings,
            player_start_priors,
            pool_prior_stats,
            off_ratings,
            def_ratings,
            off_last_day,
            def_last_day,
            pool_off_ratings,
            pool_def_ratings,
            pool_off_last_day,
            pool_def_last_day,
            default_start_rating,
            start_use_league_quantile,
            start_league_quantile,
            start_mean_scale,
            start_population_first_days,
            pool_experience_offsets,
            start_max_days_ago_league_entities,
            default_defense_start_rating,
            start_defense_use_league_quantile,
            start_defense_league_quantile,
            start_defense_mean_scale,
            start_defense_population_first_days,
            pool_defense_experience_offsets,
            start_defense_max_days_ago_league_entities,
            cached_offense_start_ratings,
            cached_defense_start_ratings,
            use_off_def_split,
            off_start_values,
            def_start_values,
            pool_members,
            current_league_pool,
        )

        _apply_period_reversion_for_side(
            side1,
            side_starts,
            side_lengths,
            player_indices,
            rating_reversion_period,
            rating_reversion_count,
            rating_transition_code,
            rating_transition_off_shifts,
            rating_transition_def_shifts,
            off_ratings,
            def_ratings,
            reversion_current_period,
            reversion_current_period_count,
            reversion_current_period_off_rating_sum,
            reversion_current_period_def_rating_sum,
            reversion_completed_period_count,
            reversion_history_cursor,
            reversion_history_off_rating,
            reversion_history_def_rating,
            reversion_history_count,
            rating_reversion_retention,
            rating_reversion_defense_retention,
            offense_game_retention,
            offense_population_game_retention,
            offense_anchor_game_retention,
            rating_reversion_min_periods,
            rating_reversion_min_count,
            rating_reversion_population_anchor,
            day_number,
            player_league_indices,
            pool_off_ratings,
            pool_def_ratings,
            pool_off_last_day,
            pool_def_last_day,
            start_max_days_ago_league_entities,
            start_defense_max_days_ago_league_entities,
            off_confidence,
            offense_update_prior_strength,
            use_off_def_split,
            start_pool_day != day_number,
            population_off_sums,
            population_off_counts,
            population_def_sums,
            population_def_counts,
            active_rate_memo,
            pool_members,
            rating_reversion_team_shrink=rating_reversion_team_shrink,
            current_league_pool=current_league_pool,
        )
        _apply_period_reversion_for_side(
            side2,
            side_starts,
            side_lengths,
            player_indices,
            rating_reversion_period,
            rating_reversion_count,
            rating_transition_code,
            rating_transition_off_shifts,
            rating_transition_def_shifts,
            off_ratings,
            def_ratings,
            reversion_current_period,
            reversion_current_period_count,
            reversion_current_period_off_rating_sum,
            reversion_current_period_def_rating_sum,
            reversion_completed_period_count,
            reversion_history_cursor,
            reversion_history_off_rating,
            reversion_history_def_rating,
            reversion_history_count,
            rating_reversion_retention,
            rating_reversion_defense_retention,
            offense_game_retention,
            offense_population_game_retention,
            offense_anchor_game_retention,
            rating_reversion_min_periods,
            rating_reversion_min_count,
            rating_reversion_population_anchor,
            day_number,
            player_league_indices,
            pool_off_ratings,
            pool_def_ratings,
            pool_off_last_day,
            pool_def_last_day,
            start_max_days_ago_league_entities,
            start_defense_max_days_ago_league_entities,
            off_confidence,
            offense_update_prior_strength,
            use_off_def_split,
            start_pool_day != day_number,
            population_off_sums,
            population_off_counts,
            population_def_sums,
            population_def_counts,
            active_rate_memo,
            pool_members,
            rating_reversion_team_shrink=rating_reversion_team_shrink,
            current_league_pool=current_league_pool,
        )

        for teammate_side in (side1, side2):
            if teammate_feature_column < 0:
                break
            _fill_teammate_feature(
                teammate_side,
                day_number,
                side_starts,
                side_lengths,
                player_indices,
                participation_weight,
                projected_participation_weight,
                off_ratings,
                extra_values,
                teammate_feature_column,
                teammate_population,
                teammate_log,
                league_weight,
                teammate_rate=teammate_rate,
            )
        side1_off_rating, side1_def_rating = _side_team_rating(
            side1,
            side_starts,
            side_lengths,
            player_indices,
            projected_participation_weight,
            projected_defense_weight,
            off_ratings,
            def_ratings,
            use_off_def_split,
            use_projected_participation_weight,
            team_rate=team_rate,
        )
        side2_off_rating, side2_def_rating = _side_team_rating(
            side2,
            side_starts,
            side_lengths,
            player_indices,
            projected_participation_weight,
            projected_defense_weight,
            off_ratings,
            def_ratings,
            use_off_def_split,
            use_projected_participation_weight,
            team_rate=team_rate,
        )
        # The team component is part of each player's rating on that side,
        # so it is part of the side's offense the opponent's defense faces.
        side1_team_value = _team_entity_pre_match(
            side1,
            side_starts,
            side_lengths,
            side_team_entity,
            rating_reversion_period,
            team_entity_values,
            team_entity_weights,
            team_entity_periods,
            team_entity_retention,
        )
        side2_team_value = _team_entity_pre_match(
            side2,
            side_starts,
            side_lengths,
            side_team_entity,
            rating_reversion_period,
            team_entity_values,
            team_entity_weights,
            team_entity_periods,
            team_entity_retention,
        )
        side1_off_rating += side1_team_value
        side2_off_rating += side2_team_value
        # The defense team component is part of the side's shared defense
        # rating: what its defenders are judged against and what the opposing
        # attackers face.
        side1_def_rating += _team_entity_pre_match(
            side1,
            side_starts,
            side_lengths,
            defense_side_team_entity,
            rating_reversion_period,
            defense_team_entity_values,
            defense_team_entity_weights,
            defense_team_entity_periods,
            defense_team_entity_retention,
        )
        side2_def_rating += _team_entity_pre_match(
            side2,
            side_starts,
            side_lengths,
            defense_side_team_entity,
            rating_reversion_period,
            defense_team_entity_values,
            defense_team_entity_weights,
            defense_team_entity_periods,
            defense_team_entity_retention,
        )
        if opponent_context_state_column >= 0:
            # Each side's attackers read the opposing team's opponent context state.
            side1_context_state = _team_entity_pre_match(
                side1,
                side_starts,
                side_lengths,
                opponent_context_side_team,
                rating_reversion_period,
                opponent_context_values,
                opponent_context_weights,
                opponent_context_periods,
                opponent_context_retention,
            )
            side2_context_state = _team_entity_pre_match(
                side2,
                side_starts,
                side_lengths,
                opponent_context_side_team,
                rating_reversion_period,
                opponent_context_values,
                opponent_context_weights,
                opponent_context_periods,
                opponent_context_retention,
            )
            for context_side, context_state in (
                (side1, side2_context_state),
                (side2, side1_context_state),
            ):
                _fill_opponent_context_feature(
                    context_side,
                    side_starts,
                    side_lengths,
                    projected_participation_weight,
                    extra_values,
                    opponent_context_state_column,
                    opponent_context_column,
                    context_state,
                    opponent_context_secondary_column=opponent_context_secondary_column,
                    opponent_context_secondary_weight=opponent_context_secondary_weight,
                )
        if opponent_context_entity_2 is not None:
            side1_context2_state = _team_entity_pre_match(
                side1,
                side_starts,
                side_lengths,
                opponent_context2_side_team,
                rating_reversion_period,
                opponent_context2_values,
                opponent_context2_weights,
                opponent_context2_periods,
                opponent_context2_retention,
            )
            side2_context2_state = _team_entity_pre_match(
                side2,
                side_starts,
                side_lengths,
                opponent_context2_side_team,
                rating_reversion_period,
                opponent_context2_values,
                opponent_context2_weights,
                opponent_context2_periods,
                opponent_context2_retention,
            )
            for context_side, context_state in (
                (side1, side2_context2_state),
                (side2, side1_context2_state),
            ):
                _fill_opponent_context_feature(
                    context_side,
                    side_starts,
                    side_lengths,
                    projected_participation_weight,
                    extra_values,
                    opponent_context2_state_column,
                    opponent_context2_column,
                    context_state,
                )
        league_off_level = 0.0
        league_def_level = 0.0
        if use_league_level:
            if league_count > 0:
                league_off_level = league_off_sum / league_count
                league_def_level = league_def_sum / league_count
            for league_side, league_off_value, league_def_value in (
                (side1, side1_off_rating, side1_def_rating),
                (side2, side2_off_rating, side2_def_rating),
            ):
                league_team = league_side_team[league_side]
                if league_team >= 0:
                    league_pending_team[league_pending_count] = league_team
                    league_pending_off[league_pending_count] = league_off_value
                    league_pending_def[league_pending_count] = league_def_value
                    league_pending_count += 1
        if team_budget_rate:
            side1_off_rating = _side_budget_team_rating(
                side1,
                side_starts,
                side_lengths,
                player_indices,
                projected_participation_weight,
                off_ratings,
                side1_team_value,
                side2_def_rating - league_def_level,
                extra_values,
                feature_ids,
                coefficients,
                intercept,
                reference_rating,
                use_projected_participation_weight,
            )
            side2_off_rating = _side_budget_team_rating(
                side2,
                side_starts,
                side_lengths,
                player_indices,
                projected_participation_weight,
                off_ratings,
                side2_team_value,
                side1_def_rating - league_def_level,
                extra_values,
                feature_ids,
                coefficients,
                intercept,
                reference_rating,
                use_projected_participation_weight,
            )
        _accumulate_population_anchor(
            side1,
            side_starts,
            side_lengths,
            player_indices,
            participation_weight,
            off_ratings,
            def_ratings,
            population_anchor,
        )
        side1_off_perf = _side_weighted_performance(
            side1,
            side_starts,
            side_lengths,
            performance,
            performance_valid,
            participation_weight,
        )
        side2_off_perf = _side_weighted_performance(
            side2,
            side_starts,
            side_lengths,
            performance,
            performance_valid,
            participation_weight,
        )
        side1_def_mean = _side_weighted_performance(
            side1,
            side_starts,
            side_lengths,
            defense_performance,
            defense_performance_valid,
            defense_weight,
        )
        side2_def_mean = _side_weighted_performance(
            side2,
            side_starts,
            side_lengths,
            defense_performance,
            defense_performance_valid,
            defense_weight,
        )

        if use_off_def_split:
            side1_complete_def = _side_has_complete_valid_values(
                side1,
                side_starts,
                side_lengths,
                defense_performance_valid,
                defense_weight,
            )
            side2_complete_def = _side_has_complete_valid_values(
                side2,
                side_starts,
                side_lengths,
                defense_performance_valid,
                defense_weight,
            )
            side1_def_perf = (
                side1_def_mean
                if side1_complete_def and not math.isnan(side1_def_mean)
                else 1.0 - side2_off_perf
            )
            side2_def_perf = (
                side2_def_mean
                if side2_complete_def and not math.isnan(side2_def_mean)
                else 1.0 - side1_off_perf
            )
        else:
            side1_def_perf = side1_off_perf
            side2_def_perf = side2_off_perf

        side1_pending_start = pending_position
        if current_league_pool is not None and pending_position == 0:
            pending_occ_start = side_starts[side1]
        side1_output_start = output_position
        output_position, pending_position = _queue_side_updates(
            side1,
            output_position,
            pending_position,
            feature_ids,
            coefficients,
            intercept,
            defense_intercept,
            reference_rating,
            target_model_id,
            min_prediction,
            max_prediction,
            zero_inflated_probability,
            side_starts,
            side_lengths,
            player_indices,
            performance,
            performance_valid,
            participation_weight,
            offense_update_prior_strength,
            offense_update_prediction_exponent,
            projected_participation_weight,
            defense_weight,
            defense_performance,
            defense_performance_valid,
            extra_values,
            confidence_shock,
            off_ratings,
            def_ratings,
            off_confidence,
            def_confidence,
            side1_off_rating,
            side1_def_rating,
            side2_off_rating,
            side2_def_rating,
            side1_def_perf,
            side1_def_mean,
            use_off_def_split,
            shared_defense_credit,
            defense_prediction_uses_opponent_role,
            defense_prediction_uses_team_mixture,
            rating_change_multiplier_offense,
            rating_change_multiplier_defense,
            min_rating_change_multiplier_ratio,
            arithmetic_log_step,
            entry_uncertainty,
            off_entry_weight,
            player_start_priors,
            start_prior_label_sums,
            confidence_value_denom,
            confidence_weight,
            pending_player_indices,
            pending_pre_off,
            pending_off_changes,
            pending_def_changes,
            pending_off_steps,
            pending_def_steps,
            pending_off_confidence_weights,
            pending_def_confidence_weights,
            pending_day_numbers,
            day_number,
            out_player_indices,
            out_team_side_indices,
            out_pre_off,
            out_pre_def,
            out_pred_off,
            out_pred_def,
            out_team_ratings,
            out_opponent_ratings,
            out_pre_off_confidence,
            defense_opponent_context,
            defense_context_weight,
            side2,
            defense_prediction_uses_observed_team_mixture,
            side1_team_value,
            league_off_level,
            league_def_level,
        )
        side2_output_start = output_position
        side2_pending_start = pending_position
        output_position, pending_position = _queue_side_updates(
            side2,
            output_position,
            pending_position,
            feature_ids,
            coefficients,
            intercept,
            defense_intercept,
            reference_rating,
            target_model_id,
            min_prediction,
            max_prediction,
            zero_inflated_probability,
            side_starts,
            side_lengths,
            player_indices,
            performance,
            performance_valid,
            participation_weight,
            offense_update_prior_strength,
            offense_update_prediction_exponent,
            projected_participation_weight,
            defense_weight,
            defense_performance,
            defense_performance_valid,
            extra_values,
            confidence_shock,
            off_ratings,
            def_ratings,
            off_confidence,
            def_confidence,
            side2_off_rating,
            side2_def_rating,
            side1_off_rating,
            side1_def_rating,
            side2_def_perf,
            side2_def_mean,
            use_off_def_split,
            shared_defense_credit,
            defense_prediction_uses_opponent_role,
            defense_prediction_uses_team_mixture,
            rating_change_multiplier_offense,
            rating_change_multiplier_defense,
            min_rating_change_multiplier_ratio,
            arithmetic_log_step,
            entry_uncertainty,
            off_entry_weight,
            player_start_priors,
            start_prior_label_sums,
            confidence_value_denom,
            confidence_weight,
            pending_player_indices,
            pending_pre_off,
            pending_off_changes,
            pending_def_changes,
            pending_off_steps,
            pending_def_steps,
            pending_off_confidence_weights,
            pending_def_confidence_weights,
            pending_day_numbers,
            day_number,
            out_player_indices,
            out_team_side_indices,
            out_pre_off,
            out_pre_def,
            out_pred_off,
            out_pred_def,
            out_team_ratings,
            out_opponent_ratings,
            out_pre_off_confidence,
            defense_opponent_context,
            defense_context_weight,
            side1,
            defense_prediction_uses_observed_team_mixture,
            side2_team_value,
            league_off_level,
            league_def_level,
        )
        if use_league_level:
            for league_row in range(side1_output_start, output_position):
                out_league_off[league_row] = league_off_level
                out_league_def[league_row] = league_def_level
        for team_side, team_output_start in (
            (side1, side1_output_start),
            (side2, side2_output_start),
        ):
            team, team_change, team_weight = _team_entity_side_change(
                team_side,
                team_output_start,
                side_starts,
                side_lengths,
                side_team_entity,
                performance,
                performance_valid,
                participation_weight,
                out_pred_off,
                target_model_id,
                zero_inflated_probability,
                team_entity_weights,
                team_entity_prior_strength,
            )
            if team >= 0:
                pending_team_ids[pending_team_count] = team
                pending_team_changes[pending_team_count] = team_change
                pending_team_weights[pending_team_count] = team_weight
                pending_team_count += 1
        for team_side, team_output_start, team_def_perf, team_def_mean in (
            (side1, side1_output_start, side1_def_perf, side1_def_mean),
            (side2, side2_output_start, side2_def_perf, side2_def_mean),
        ):
            team, team_change, team_weight = _defense_team_entity_side_change(
                team_side,
                team_output_start,
                side_starts,
                side_lengths,
                defense_side_team_entity,
                defense_performance,
                defense_performance_valid,
                defense_weight,
                team_def_perf,
                team_def_mean,
                out_pred_def,
                target_model_id,
                zero_inflated_probability,
                defense_team_entity_weights,
                defense_team_entity_prior_strength,
                defense_team_entity_rating_scale=defense_team_entity_rating_scale,
            )
            if team >= 0:
                pending_defense_team_ids[pending_defense_team_count] = team
                pending_defense_team_changes[pending_defense_team_count] = team_change
                pending_defense_team_weights[pending_defense_team_count] = team_weight
                pending_defense_team_count += 1
        if opponent_context_state_column >= 0:
            for context_side, context_opponent, context_output_start in (
                (side1, side2, side1_output_start),
                (side2, side1, side2_output_start),
            ):
                team, team_change, team_weight = _opponent_context_side_change(
                    context_side,
                    context_opponent,
                    context_output_start,
                    side_starts,
                    side_lengths,
                    opponent_context_side_team,
                    performance,
                    performance_valid,
                    participation_weight,
                    extra_values,
                    opponent_context_column,
                    out_pred_off,
                    target_model_id,
                    zero_inflated_probability,
                    opponent_context_weights,
                    opponent_context_prior_strength,
                    opponent_context_secondary_column=opponent_context_secondary_column,
                    opponent_context_secondary_weight=opponent_context_secondary_weight,
                )
                if team >= 0:
                    pending_context_team_ids[pending_context_team_count] = team
                    pending_context_team_changes[pending_context_team_count] = team_change
                    pending_context_team_weights[pending_context_team_count] = team_weight
                    pending_context_team_count += 1
        if opponent_context_entity_2 is not None:
            for context_side, context_opponent, context_output_start in (
                (side1, side2, side1_output_start),
                (side2, side1, side2_output_start),
            ):
                team, team_change, team_weight = _opponent_context_side_change(
                    context_side,
                    context_opponent,
                    context_output_start,
                    side_starts,
                    side_lengths,
                    opponent_context2_side_team,
                    performance,
                    performance_valid,
                    participation_weight,
                    extra_values,
                    opponent_context2_column,
                    out_pred_off,
                    target_model_id,
                    zero_inflated_probability,
                    opponent_context2_weights,
                    opponent_context2_prior_strength,
                )
                if team >= 0:
                    pending_context2_team_ids[pending_context2_team_count] = team
                    pending_context2_team_changes[pending_context2_team_count] = team_change
                    pending_context2_team_weights[pending_context2_team_count] = team_weight
                    pending_context2_team_count += 1
        pending_side_indices[side1_pending_start:side2_pending_start] = side1
        pending_side_indices[side2_pending_start:pending_position] = side2
        if last_update_index == -1:
            last_update_index = update_index

    if pending_position > 0:
        if cached_start_day >= 0 and start_pool_day != cached_start_day:
            # The day's first update is about to land: the next run on this
            # day must still start newcomers from the day-start state.
            _freeze_day_start_pool(
                off_ratings,
                def_ratings,
                off_last_day,
                def_last_day,
                start_prior_stats,
                start_experience_offsets,
                start_defense_experience_offsets,
                frozen_off_ratings,
                frozen_def_ratings,
                frozen_off_last_day,
                frozen_def_last_day,
                frozen_prior_stats,
                frozen_experience_offsets,
                frozen_defense_experience_offsets,
            )
            start_pool_day = cached_start_day
        _apply_league_rating_update_propagation(
            off_ratings,
            def_ratings,
            pending_player_indices[:pending_position],
            pending_side_indices[:pending_position],
            pending_off_changes[:pending_position],
            pending_def_changes[:pending_position],
            side_league_indices,
            player_current_league,
            propagation_members,
            rating_update_propagation_strength,
            rating_update_relation_mode_id,
            use_off_def_split,
        )
        settled_label_games = 0 if start_prior_label_sums.shape[0] > 0 else start_prior_label_games
        _apply_player_rating_updates(
            off_ratings,
            def_ratings,
            off_confidence,
            def_confidence,
            off_games,
            off_entry_weight,
            def_games,
            off_last_day,
            def_last_day,
            pending_player_indices[:pending_position],
            pending_pre_off[:pending_position],
            pending_off_changes[:pending_position],
            pending_def_changes[:pending_position],
            pending_off_confidence_weights[:pending_position],
            pending_def_confidence_weights[:pending_position],
            pending_day_numbers[:pending_position],
            confidence_max_days,
            confidence_days_ago_multiplier,
            confidence_max_sum,
            rating_update_graph,
            rating_update_propagation_strength,
            rating_update_propagation_decay,
            rating_update_propagation_iterations,
            rating_update_relation_update_rate,
            rating_update_relation_mode_id,
            rating_update_propagation_cross_weight_power,
            rating_update_schedule_direct_weight,
            rating_update_schedule_common_weight,
            rating_update_schedule_score_scale,
            rating_update_relation_decay_days,
            player_league_indices,
            start_experience_offsets,
            start_defense_experience_offsets,
            player_start_priors,
            start_prior_gain_ratios,
            start_prior_stats,
            settled_label_games,
            use_off_def_split,
            pending_off_steps[:pending_position],
            pending_def_steps[:pending_position],
            start_experience_split,
            current_league_pool,
            pending_occ_start,
            start_population_first_days,
            start_defense_population_first_days,
        )
        _record_implied_prior_labels(
            pending_player_indices[:pending_position],
            player_league_indices,
            off_games,
            off_entry_weight,
            player_start_priors,
            start_prior_stats,
            start_prior_label_games,
            start_prior_label_sums,
        )
        _apply_team_entity_updates(
            team_entity_values,
            team_entity_weights,
            pending_team_ids,
            pending_team_changes,
            pending_team_weights,
            pending_team_count,
            team_entity_max_weight,
        )
        pending_team_count = 0
        _apply_team_entity_updates(
            defense_team_entity_values,
            defense_team_entity_weights,
            pending_defense_team_ids,
            pending_defense_team_changes,
            pending_defense_team_weights,
            pending_defense_team_count,
            defense_team_entity_max_weight,
        )
        pending_defense_team_count = 0
        _apply_team_entity_updates(
            opponent_context_values,
            opponent_context_weights,
            pending_context_team_ids,
            pending_context_team_changes,
            pending_context_team_weights,
            pending_context_team_count,
            opponent_context_max_weight,
        )
        pending_context_team_count = 0
        if opponent_context_entity_2 is not None:
            _apply_team_entity_updates(
                opponent_context2_values,
                opponent_context2_weights,
                pending_context2_team_ids,
                pending_context2_team_changes,
                pending_context2_team_weights,
                pending_context2_team_count,
                opponent_context2_max_weight,
            )
            pending_context2_team_count = 0
        for league_item in range(league_pending_count):
            league_team = league_pending_team[league_item]
            if math.isnan(league_off_values[league_team]):
                league_count += 1
            else:
                league_off_sum -= league_off_values[league_team]
                league_def_sum -= league_def_values[league_team]
            league_off_values[league_team] = league_pending_off[league_item]
            league_def_values[league_team] = league_pending_def[league_item]
            league_off_sum += league_pending_off[league_item]
            league_def_sum += league_pending_def[league_item]
        league_pending_count = 0
        _apply_population_anchor(
            population_anchor,
            cached_start_day,
            off_ratings,
            off_last_day,
            def_ratings,
            def_last_day,
        )

    persisted_pool_day[0] = start_pool_day

    return (
        out_player_indices,
        out_team_side_indices,
        out_pre_off,
        out_pre_def,
        out_pred_off,
        out_pred_def,
        out_team_ratings,
        out_opponent_ratings,
        out_pre_off_confidence,
        out_league_off,
        out_league_def,
    )


@njit(cache=True)
def _new_rating_update_graph(
    n_players: int,
    rating_update_propagation_strength: float,
    rating_update_relation_mode_id: int = _RATING_UPDATE_RELATION_MODE_PROVENANCE,
) -> np.ndarray:
    if (
        rating_update_propagation_strength <= 0.0
        or rating_update_relation_mode_id == _RATING_UPDATE_RELATION_MODE_LEAGUE
    ):
        return np.empty((0, 0), dtype=np.float64)
    relation_matrix = np.zeros((n_players, n_players), dtype=np.float64)
    if rating_update_relation_mode_id == _RATING_UPDATE_RELATION_MODE_PROVENANCE:
        for player_index in range(n_players):
            relation_matrix[player_index, player_index] = 1.0
    return relation_matrix


def _league_propagation_arrays(
    side_league_indices: np.ndarray | None,
    player_current_league: np.ndarray | None,
    n_players: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Kernel inputs of league propagation; none (no-op) when not supplied."""
    if side_league_indices is None:
        if player_current_league is not None:
            raise ValueError("player_current_league requires side_league_indices")
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if player_current_league is None or player_current_league.shape[0] != n_players:
        raise ValueError("League propagation needs one current league code per player state slot")
    return (
        np.asarray(side_league_indices, dtype=np.int64),
        np.asarray(player_current_league, dtype=np.int64),
    )


@njit(cache=True)
def _apply_league_rating_update_propagation(
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    player_indices: np.ndarray,
    side_indices: np.ndarray,
    off_changes: np.ndarray,
    def_changes: np.ndarray,
    side_league_indices: np.ndarray,
    player_current_league: np.ndarray,
    members: LeagueMembers,
    strength: float,
    relation_mode_id: int,
    has_defense_state: bool,
) -> None:
    """League relation mode: a match between sides of different leagues is
    evidence about both whole leagues. Each such side's mean rating change,
    times ``strength``, moves every other entity whose current league is the
    side's league; entities in the update keep only their own change.

    ``player_current_league`` is each entity's league at its latest update
    (-1 before one) and is advanced here, with its ``members``, for the
    update's entities.
    """
    if (
        relation_mode_id != _RATING_UPDATE_RELATION_MODE_LEAGUE
        or strength <= 0.0
        or side_league_indices.shape[0] == 0
    ):
        return
    n_rows = player_indices.shape[0]
    for row in range(n_rows):
        league = side_league_indices[side_indices[row]]
        player = player_indices[row]
        if league >= 0 and player_current_league[player] != league:
            _move_league_member(members, player, player_current_league[player], league)
            player_current_league[player] = league

    n_leagues = 0
    leagues = np.empty(n_rows, dtype=np.int64)
    off_shift = np.zeros(n_rows, dtype=np.float64)
    def_shift = np.zeros(n_rows, dtype=np.float64)
    row = 0
    while row < n_rows:
        side = side_indices[row]
        end = row
        off_sum = 0.0
        def_sum = 0.0
        while end < n_rows and side_indices[end] == side:
            off_sum += off_changes[end]
            def_sum += def_changes[end]
            end += 1
        league = side_league_indices[side]
        opponent_league = side_league_indices[side ^ 1]
        if league >= 0 and opponent_league >= 0 and league != opponent_league:
            slot = -1
            for index in range(n_leagues):
                if leagues[index] == league:
                    slot = index
                    break
            if slot < 0:
                slot = n_leagues
                leagues[slot] = league
                n_leagues += 1
            count = float(end - row)
            off_shift[slot] += strength * off_sum / count
            def_shift[slot] += strength * def_sum / count
        row = end
    if n_leagues == 0:
        return

    own_off = np.empty(n_rows, dtype=np.float64)
    own_def = np.empty(n_rows, dtype=np.float64)
    for row in range(n_rows):
        own_off[row] = off_ratings[player_indices[row]]
        own_def[row] = def_ratings[player_indices[row]]
    starts, counts, entities = members
    for index in range(n_leagues):
        start = starts[leagues[index]]
        for position in range(start, start + counts[leagues[index]]):
            off_ratings[entities[position]] += off_shift[index]
            if has_defense_state:
                def_ratings[entities[position]] += def_shift[index]
    for row in range(n_rows):
        off_ratings[player_indices[row]] = own_off[row]
        if has_defense_state:
            def_ratings[player_indices[row]] = own_def[row]


@njit(cache=True)
def _diffuse_rating_update_messages(
    rating_update_graph: np.ndarray,
    direct_changes: np.ndarray,
    excluded_indices: np.ndarray,
    strength: float,
    decay: float,
    iterations: int,
    rating_update_relation_mode_id: int = _RATING_UPDATE_RELATION_MODE_PROVENANCE,
) -> np.ndarray:
    n_players = direct_changes.shape[0]
    source_indices = np.empty(n_players, dtype=np.int64)
    for player_index in range(n_players):
        source_indices[player_index] = player_index
    return _diffuse_rating_update_messages_from_sources(
        rating_update_graph,
        direct_changes,
        source_indices,
        excluded_indices,
        strength,
        decay,
        iterations,
        rating_update_relation_mode_id,
    )


@njit(cache=True)
def _diffuse_rating_update_messages_from_sources(
    rating_update_graph: np.ndarray,
    direct_changes: np.ndarray,
    source_indices: np.ndarray,
    excluded_indices: np.ndarray,
    strength: float,
    decay: float,
    iterations: int,
    rating_update_relation_mode_id: int,
) -> np.ndarray:
    n_players = direct_changes.shape[0]
    propagated = np.zeros(n_players, dtype=np.float64)
    if rating_update_graph.shape[0] == 0 or strength <= 0.0 or iterations <= 0:
        return propagated

    current = direct_changes.copy()
    next_message = np.zeros(n_players, dtype=np.float64)
    iteration_weight = strength
    for iteration_index in range(iterations):
        for target_index in range(n_players):
            next_message[target_index] = 0.0
            if _is_excluded_index(target_index, excluded_indices):
                continue
            if iteration_index == 0:
                for source_position in range(source_indices.shape[0]):
                    source_index = source_indices[source_position]
                    if _is_prior_source_index(source_indices, source_position, source_index):
                        continue
                    source_change = current[source_index]
                    if source_change == 0.0:
                        continue
                    relation_weight = _rating_update_relation_weight(
                        rating_update_graph,
                        target_index,
                        source_index,
                        rating_update_relation_mode_id,
                    )
                    if relation_weight <= 0.0:
                        continue
                    next_message[target_index] += relation_weight * source_change
            else:
                for source_index in range(n_players):
                    source_change = current[source_index]
                    if source_change == 0.0:
                        continue
                    relation_weight = _rating_update_relation_weight(
                        rating_update_graph,
                        target_index,
                        source_index,
                        rating_update_relation_mode_id,
                    )
                    if relation_weight <= 0.0:
                        continue
                    next_message[target_index] += relation_weight * source_change

        for player_index in range(n_players):
            propagated[player_index] += iteration_weight * next_message[player_index]
            current[player_index] = next_message[player_index]
        iteration_weight *= decay
        if iteration_weight == 0.0:
            break
    return propagated


@njit(cache=True)
def _source_change_sum(
    player_indices: np.ndarray,
    changes: np.ndarray,
    source_index: int,
) -> float:
    value = 0.0
    for position in range(player_indices.shape[0]):
        if player_indices[position] == source_index:
            value += changes[position]
    return value


@njit(cache=True)
def _apply_sparse_diffused_rating_update_messages(
    rating_update_graph: np.ndarray,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    player_indices: np.ndarray,
    off_changes: np.ndarray,
    def_changes: np.ndarray,
    strength: float,
    decay: float,
    iterations: int,
    rating_update_relation_mode_id: int,
    has_defense_state: bool,
) -> None:
    n_players = off_ratings.shape[0]
    if rating_update_graph.shape[0] == 0 or strength <= 0.0 or iterations <= 0:
        return

    current_off = np.empty(0, dtype=np.float64)
    current_def = np.empty(0, dtype=np.float64)
    next_off = np.empty(0, dtype=np.float64)
    next_def = np.empty(0, dtype=np.float64)
    if iterations > 1:
        current_off = np.zeros(n_players, dtype=np.float64)
        current_def = np.zeros(n_players, dtype=np.float64)
        next_off = np.zeros(n_players, dtype=np.float64)
        next_def = np.zeros(n_players, dtype=np.float64)

    iteration_weight = strength
    for target_index in range(n_players):
        msg_off = 0.0
        msg_def = 0.0
        if not _is_excluded_index(target_index, player_indices):
            for source_position in range(player_indices.shape[0]):
                source_index = player_indices[source_position]
                if _is_prior_source_index(player_indices, source_position, source_index):
                    continue
                relation_weight = _rating_update_relation_weight(
                    rating_update_graph,
                    target_index,
                    source_index,
                    rating_update_relation_mode_id,
                )
                if relation_weight <= 0.0:
                    continue
                source_off_change = _source_change_sum(
                    player_indices,
                    off_changes,
                    source_index,
                )
                source_def_change = _source_change_sum(
                    player_indices,
                    def_changes,
                    source_index,
                )
                if source_off_change != 0.0:
                    msg_off += relation_weight * source_off_change
                if source_def_change != 0.0:
                    msg_def += relation_weight * source_def_change
        off_ratings[target_index] += iteration_weight * msg_off
        if has_defense_state:
            def_ratings[target_index] += iteration_weight * msg_def
        if iterations > 1:
            current_off[target_index] = msg_off
            current_def[target_index] = msg_def

    iteration_weight *= decay
    for _ in range(1, iterations):
        if iteration_weight == 0.0:
            break
        for target_index in range(n_players):
            msg_off = 0.0
            msg_def = 0.0
            if not _is_excluded_index(target_index, player_indices):
                for source_index in range(n_players):
                    source_off_change = current_off[source_index]
                    source_def_change = current_def[source_index]
                    if source_off_change == 0.0 and source_def_change == 0.0:
                        continue
                    relation_weight = _rating_update_relation_weight(
                        rating_update_graph,
                        target_index,
                        source_index,
                        rating_update_relation_mode_id,
                    )
                    if relation_weight <= 0.0:
                        continue
                    if source_off_change != 0.0:
                        msg_off += relation_weight * source_off_change
                    if source_def_change != 0.0:
                        msg_def += relation_weight * source_def_change
            off_ratings[target_index] += iteration_weight * msg_off
            if has_defense_state:
                def_ratings[target_index] += iteration_weight * msg_def
            next_off[target_index] = msg_off
            next_def[target_index] = msg_def

        for player_index in range(n_players):
            current_off[player_index] = next_off[player_index]
            current_def[player_index] = next_def[player_index]
            next_off[player_index] = 0.0
            next_def[player_index] = 0.0
        iteration_weight *= decay


@njit(cache=True)
def _rating_update_relation_weight(
    rating_update_graph: np.ndarray,
    target_index: int,
    source_index: int,
    rating_update_relation_mode_id: int,
) -> float:
    if rating_update_relation_mode_id == _RATING_UPDATE_RELATION_MODE_SCHEDULE_OVERLAP:
        degree = rating_update_graph[target_index, target_index]
        if degree <= 0.0 or target_index == source_index:
            return 0.0
        return rating_update_graph[target_index, source_index] / degree
    return rating_update_graph[target_index, source_index]


@njit(cache=True)
def _update_rating_relation_matrix(
    rating_update_graph: np.ndarray,
    player_indices: np.ndarray,
    update_rate: float,
    rating_update_relation_mode_id: int = _RATING_UPDATE_RELATION_MODE_PROVENANCE,
) -> None:
    if rating_update_graph.shape[0] == 0 or update_rate <= 0.0 or player_indices.shape[0] <= 1:
        return
    if rating_update_relation_mode_id == _RATING_UPDATE_RELATION_MODE_SCHEDULE_OVERLAP:
        _update_schedule_overlap_relation_matrix(
            rating_update_graph,
            player_indices,
            update_rate,
        )
        return
    blend = update_rate
    if blend > 0.5:
        blend = 0.5

    n_participants = player_indices.shape[0]
    n_players = rating_update_graph.shape[0]
    participant_values = np.empty(n_participants, dtype=np.float64)
    for target_index in range(n_players):
        participant_sum = 0.0
        for participant_position in range(n_participants):
            participant_index = player_indices[participant_position]
            participant_value = rating_update_graph[target_index, participant_index]
            participant_values[participant_position] = participant_value
            participant_sum += participant_value

        if participant_sum <= 0.0:
            continue

        row_sum = 0.0
        for participant_position in range(n_participants):
            participant_index = player_indices[participant_position]
            participant_value = participant_values[participant_position]
            peer_mean = (participant_sum - participant_value) / float(n_participants - 1)
            updated = (1.0 - blend) * participant_value + blend * peer_mean
            rating_update_graph[target_index, participant_index] = updated

        for source_index in range(n_players):
            row_sum += rating_update_graph[target_index, source_index]
        if row_sum <= 0.0:
            continue
        for source_index in range(n_players):
            rating_update_graph[target_index, source_index] /= row_sum

    for participant_position in range(n_participants):
        participant_index = player_indices[participant_position]
        for source_index in range(n_players):
            rating_update_graph[participant_index, source_index] *= 1.0 - blend
        rating_update_graph[participant_index, participant_index] += blend


@njit(cache=True)
def _update_schedule_overlap_relation_matrix(
    rating_update_graph: np.ndarray,
    player_indices: np.ndarray,
    update_rate: float,
) -> None:
    edge_weight = update_rate
    if edge_weight <= 0.0:
        return
    for left_position in range(player_indices.shape[0]):
        left_index = player_indices[left_position]
        for right_position in range(left_position + 1, player_indices.shape[0]):
            right_index = player_indices[right_position]
            if left_index == right_index:
                continue
            rating_update_graph[left_index, right_index] += edge_weight
            rating_update_graph[right_index, left_index] += edge_weight
            rating_update_graph[left_index, left_index] += edge_weight
            rating_update_graph[right_index, right_index] += edge_weight


@njit(cache=True)
def _schedule_overlap_relation_score(
    rating_update_graph: np.ndarray,
    left_index: int,
    right_index: int,
    direct_weight: float,
    common_weight: float,
    score_scale: float,
) -> float:
    if left_index == right_index:
        return 1.0
    left_degree = rating_update_graph[left_index, left_index]
    right_degree = rating_update_graph[right_index, right_index]
    direct = 0.0
    common = 0.0
    if left_degree > 0.0:
        direct += 0.5 * rating_update_graph[left_index, right_index] / left_degree
    if right_degree > 0.0:
        direct += 0.5 * rating_update_graph[right_index, left_index] / right_degree
    if left_degree > 0.0 and right_degree > 0.0:
        for source_index in range(rating_update_graph.shape[0]):
            if source_index == left_index or source_index == right_index:  # noqa: SIM109
                continue
            left_share = rating_update_graph[left_index, source_index] / left_degree
            right_share = rating_update_graph[right_index, source_index] / right_degree
            if left_share < right_share:
                common += left_share
            else:
                common += right_share
    raw_score = direct_weight * direct + common_weight * common
    score = 1.0 - math.exp(-score_scale * raw_score)
    if score < 0.0:
        return 0.0
    if score > 1.0:
        return 1.0
    return score


@njit(cache=True)
def _participant_relation_score(
    rating_update_graph: np.ndarray,
    player_indices: np.ndarray,
    rating_update_relation_mode_id: int,
    schedule_direct_weight: float,
    schedule_common_weight: float,
    schedule_score_scale: float,
) -> float:
    if rating_update_graph.shape[0] == 0 or player_indices.shape[0] <= 1:
        return 0.0
    score_sum = 0.0
    pair_count = 0
    for left_position in range(player_indices.shape[0]):
        left_index = player_indices[left_position]
        for right_position in range(left_position + 1, player_indices.shape[0]):
            right_index = player_indices[right_position]
            if left_index == right_index:
                continue
            if rating_update_relation_mode_id == _RATING_UPDATE_RELATION_MODE_SCHEDULE_OVERLAP:
                score = _schedule_overlap_relation_score(
                    rating_update_graph,
                    left_index,
                    right_index,
                    schedule_direct_weight,
                    schedule_common_weight,
                    schedule_score_scale,
                )
            else:
                score = 0.5 * (
                    rating_update_graph[left_index, right_index]
                    + rating_update_graph[right_index, left_index]
                )
            score_sum += score
            pair_count += 1
    if pair_count == 0:
        return 0.0
    return score_sum / float(pair_count)


@njit(cache=True)
def _propagation_cross_match_weight(
    rating_update_graph: np.ndarray,
    player_indices: np.ndarray,
    rating_update_relation_mode_id: int,
    cross_weight_power: float,
    schedule_direct_weight: float,
    schedule_common_weight: float,
    schedule_score_scale: float,
) -> float:
    if cross_weight_power <= 0.0:
        return 1.0
    relation_score = _participant_relation_score(
        rating_update_graph,
        player_indices,
        rating_update_relation_mode_id,
        schedule_direct_weight,
        schedule_common_weight,
        schedule_score_scale,
    )
    cross_weight = 1.0 - relation_score
    if cross_weight < 0.0:
        cross_weight = 0.0
    elif cross_weight > 1.0:
        cross_weight = 1.0
    if cross_weight_power == 1.0:
        return cross_weight
    return cross_weight**cross_weight_power


@njit(cache=True)
def _is_prior_source_index(
    source_indices: np.ndarray,
    position: int,
    source_index: int,
) -> bool:
    for prior_position in range(position):  # noqa: SIM110 - numba-friendly loop
        if source_indices[prior_position] == source_index:
            return True
    return False


@njit(cache=True)
def _is_excluded_index(
    state_index: int,
    excluded_indices: np.ndarray,
) -> bool:
    for excluded_position in range(excluded_indices.shape[0]):
        if excluded_indices[excluded_position] == state_index:
            return True
    return False


@njit(cache=True)
def _decay_schedule_overlap_relation_matrix(
    rating_update_graph: np.ndarray,
    player_indices: np.ndarray,
    day_numbers: np.ndarray,
    off_last_day: np.ndarray,
    decay_days: float,
) -> None:
    if rating_update_graph.shape[0] == 0 or decay_days <= 0.0 or player_indices.shape[0] == 0:
        return
    for position in range(player_indices.shape[0]):
        player_index = player_indices[position]
        if _is_prior_source_index(player_indices, position, player_index):
            continue
        last_day = off_last_day[player_index]
        if last_day < 0:
            continue
        days_since = day_numbers[position] - last_day
        if days_since <= 0:
            continue
        decay = math.exp(-float(days_since) / decay_days)
        for source_index in range(rating_update_graph.shape[0]):
            rating_update_graph[player_index, source_index] *= decay
            if source_index != player_index:
                rating_update_graph[source_index, player_index] *= decay


@njit(cache=True)
def _learned_prior_start(start_prior_stats: np.ndarray, slot: int, prior: float) -> float:
    """Least-squares settled rating of earlier prior-started entities given
    their prior, at this prior; NaN without a prior or before enough pairs."""
    if not math.isfinite(prior) or slot >= start_prior_stats.shape[0]:
        return math.nan
    count = start_prior_stats[slot, 0]
    if count < _MIN_PRIOR_START_PAIRS:
        return math.nan
    sum_x = start_prior_stats[slot, 1]
    sum_y = start_prior_stats[slot, 2]
    spread = count * start_prior_stats[slot, 3] - sum_x * sum_x
    if spread <= 1e-12 * count * count:
        return sum_y / count
    slope = (count * start_prior_stats[slot, 4] - sum_x * sum_y) / spread
    return (sum_y - slope * sum_x) / count + slope * prior


@njit(cache=True)
def _record_settled_prior_entities(
    player_indices: np.ndarray,
    player_league_indices: np.ndarray,
    ratings: np.ndarray,
    games: np.ndarray,
    player_start_priors: np.ndarray,
    start_prior_stats: np.ndarray,
    start_prior_label_games: int,
) -> None:
    """Add (prior, rating) of each prior-started entity that just settled."""
    if start_prior_label_games <= 0:
        return
    for update_index in range(player_indices.shape[0]):
        state_index = player_indices[update_index]
        if state_index >= player_start_priors.shape[0]:
            continue
        prior = player_start_priors[state_index]
        if not math.isfinite(prior) or int(games[state_index]) != start_prior_label_games:
            continue
        slot = player_league_indices[state_index] + 1
        if slot >= start_prior_stats.shape[0]:
            continue
        rating = ratings[state_index]
        start_prior_stats[slot, 0] += 1.0
        start_prior_stats[slot, 1] += prior
        start_prior_stats[slot, 2] += rating
        start_prior_stats[slot, 3] += prior * prior
        start_prior_stats[slot, 4] += prior * rating


@njit(cache=True)
def _scale_prior_newcomer_changes(
    player_indices: np.ndarray,
    games: np.ndarray,
    changes: np.ndarray,
    player_start_priors: np.ndarray,
    start_prior_gain_ratios: np.ndarray,
) -> None:
    """Weigh a prior-started newcomer's update by its Kalman gain.

    ``start_prior_gain_ratios[g]`` is the gain after ``g`` games relative to
    the rating's steady-state speed; beyond the table the ratio is 1.
    """
    n_ratios = start_prior_gain_ratios.shape[0]
    if n_ratios == 0:
        return
    for update_index in range(player_indices.shape[0]):
        state_index = player_indices[update_index]
        if state_index >= player_start_priors.shape[0] or not math.isfinite(
            player_start_priors[state_index]
        ):
            continue
        experience = int(games[state_index])
        if experience < n_ratios:
            changes[update_index] *= start_prior_gain_ratios[experience]


@njit(cache=True)
def _learn_and_apply_experience_offsets(
    player_indices: np.ndarray,
    player_league_indices: np.ndarray,
    ratings: np.ndarray,
    games: np.ndarray,
    changes: np.ndarray,
    confidence_weights: np.ndarray,
    experience_offsets: np.ndarray,
    steps: np.ndarray,
    split: bool,
) -> None:
    """Learn and apply where newcomers perform during their first games.

    ``experience_offsets[population + 1, g]`` is how far an entity of the
    population performs from its skill rating while it has played ``g``
    games; the offsets end after the last column. A newcomer's rating carries
    the offset of its current experience: it starts with column 0 and, after
    each update, moves by the difference to the next column (to zero after the
    last), so the transient never stays in its skill rating.

    Each newcomer update teaches its column the newcomer's rating change minus
    the mean change of the population's established entities in the same
    update, so residual shared by everyone never accumulates into the curve.

    ``split`` (``start_newcomer_experience_split``; off reproduces the rule
    above) makes the curve a stable estimate for any update speed. The rule
    above credits a newcomer's miss twice, to its own rating (its change) and
    to its column (the same change), and a column moves by the sum over the
    newcomers sharing it in one update, while each newcomer leaves a column
    by subtracting the column's current value, not the one it carried in. With
    n newcomers at step a in one column (a rookie class debuting together)
    the column's error is multiplied by 1 - (n + 1) a per update, so it
    diverges once (n + 1) a > 2: a precision update's entry step n / (n + k)
    reaches that with one class. Split instead:

    - a column learns the share of its newcomers' miss their own steps left,
      (1 - step) * change, averaged over the newcomers sharing it in the
      update: one miss is credited at most once in total
      (a + a (1 - a) <= 1), so the error of a column and of its newcomers
      decays as (1 - a)^2 per update for every step a in [0, 1];
    - every entity whose experience the column covers moves with the
      column's change, so a rating always carries its column's current value
      and leaving it removes exactly what was carried: the transient never
      stays in the skill rating.
    """
    n_games = experience_offsets.shape[1]
    if n_games == 0:
        return
    n_slots = experience_offsets.shape[0]
    established_sum = np.zeros(n_slots)
    established_count = np.zeros(n_slots)
    for update_index in range(player_indices.shape[0]):
        if confidence_weights[update_index] <= 0.0:
            continue
        state_index = player_indices[update_index]
        if games[state_index] >= n_games:
            slot = player_league_indices[state_index] + 1
            established_sum[slot] += changes[update_index]
            established_count[slot] += 1.0
    if split:
        _learn_and_apply_split_experience_offsets(
            player_indices,
            player_league_indices,
            ratings,
            games,
            changes,
            confidence_weights,
            experience_offsets,
            steps,
            established_sum,
            established_count,
        )
        return
    for update_index in range(player_indices.shape[0]):
        state_index = player_indices[update_index]
        experience = int(games[state_index])
        if experience >= n_games:
            continue
        slot = player_league_indices[state_index] + 1
        current_offset = experience_offsets[slot, experience]
        next_offset = experience_offsets[slot, experience + 1] if experience + 1 < n_games else 0.0
        # Every update advances the games count, so the carried offset follows.
        ratings[state_index] += next_offset - current_offset
        if confidence_weights[update_index] > 0.0 and established_count[slot] > 0.0:
            experience_offsets[slot, experience] += changes[update_index] - (
                established_sum[slot] / established_count[slot]
            )


@njit(cache=True)
def _learn_and_apply_split_experience_offsets(
    player_indices: np.ndarray,
    player_league_indices: np.ndarray,
    ratings: np.ndarray,
    games: np.ndarray,
    changes: np.ndarray,
    confidence_weights: np.ndarray,
    experience_offsets: np.ndarray,
    steps: np.ndarray,
    established_sum: np.ndarray,
    established_count: np.ndarray,
) -> None:
    """The split newcomer curve (see ``_learn_and_apply_experience_offsets``)."""
    n_slots = experience_offsets.shape[0]
    n_games = experience_offsets.shape[1]
    column_changes = np.zeros((n_slots, n_games))
    column_members = np.zeros((n_slots, n_games))
    for update_index in range(player_indices.shape[0]):
        state_index = player_indices[update_index]
        experience = int(games[state_index])
        if experience >= n_games or confidence_weights[update_index] <= 0.0:
            continue
        slot = player_league_indices[state_index] + 1
        if established_count[slot] <= 0.0:
            continue
        left = 1.0 - min(max(steps[update_index], 0.0), 1.0)
        column_changes[slot, experience] += left * (
            changes[update_index] - established_sum[slot] / established_count[slot]
        )
        column_members[slot, experience] += 1.0
    for slot in range(n_slots):
        for experience in range(n_games):
            if column_members[slot, experience] > 0.0:
                change = column_changes[slot, experience] / column_members[slot, experience]
                column_changes[slot, experience] = change
                experience_offsets[slot, experience] += change
    # Every entity in a column carries its current value. Capacity rows past
    # the encoded players have no population and are never read.
    for state_index in range(player_league_indices.shape[0]):
        experience = int(games[state_index])
        if experience < n_games:
            slot = player_league_indices[state_index] + 1
            ratings[state_index] += column_changes[slot, experience]
    # Every update advances the games count, so the carried offset follows.
    for update_index in range(player_indices.shape[0]):
        state_index = player_indices[update_index]
        experience = int(games[state_index])
        if experience >= n_games:
            continue
        slot = player_league_indices[state_index] + 1
        next_offset = experience_offsets[slot, experience + 1] if experience + 1 < n_games else 0.0
        ratings[state_index] += next_offset - experience_offsets[slot, experience]


_TEAMMATE_LEVEL_SUM = 0
_TEAMMATE_LEVEL_WEIGHT = 1
_TEAMMATE_DAY_SUM = 2
_TEAMMATE_DAY_WEIGHT = 3
_TEAMMATE_DAY = 4
_TEAMMATE_START_LEVEL = 5
TEAMMATE_POPULATION_SLOTS = 6


def new_teammate_population(start_level: float, *, log_form: bool = True) -> np.ndarray:
    """The population level the teammate term is measured against, mutated by the kernels.

    The participation-weighted mean pre-match rating over all earlier days
    (a day's own ratings join it only when the next day starts, so history
    and a later serving request read the same level). Before any history the
    log form (``log_teammates_rating``) reads the population's start level;
    the linear form (``teammates_rating``) is zero: teammates measured
    against themselves.
    """
    if log_form and (not math.isfinite(start_level) or start_level <= 0.0):
        raise ValueError("log_teammates_rating needs a positive start level")
    population = np.zeros(TEAMMATE_POPULATION_SLOTS, dtype=np.float64)
    population[_TEAMMATE_DAY] = -1.0
    population[_TEAMMATE_START_LEVEL] = float(start_level)
    return population


def _teammate_population_array(population: np.ndarray | None, feature_column: int) -> np.ndarray:
    if feature_column < 0:
        return np.empty(0, dtype=np.float64)
    if population is None or population.shape != (TEAMMATE_POPULATION_SLOTS,):
        raise ValueError("A teammate term needs a population from new_teammate_population")
    return population


@njit(cache=True)
def _fill_teammate_feature(
    side: int,
    day_number: int,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    player_indices: np.ndarray,
    participation_weight: np.ndarray,
    projected_participation_weight: np.ndarray,
    off_ratings: np.ndarray,
    extra_values: np.ndarray,
    feature_column: int,
    population: np.ndarray,
    log_form: bool,
    population_weight: np.ndarray,
    teammate_rate: bool = False,
) -> None:
    """Each player's teammate term from the teammates' projected-weighted mean pre-match rating.

    ``log_teammates_rating`` (``log_form``) is log(that mean / population
    level); ``teammates_rating`` is that mean minus the population level.
    Only pre-match state and projected participation: known before the
    match, the same in history and serving. The player himself is left out.
    Each row joins the population with ``population_weight``: its realized
    participation, 0 on an update-only row (``offense_update_only``).

    ``teammate_rate`` (off by default; a log-target rating): the mean and the
    population level are of exp(rating), the rates the ratings stand for, and
    the term is log(teammates' mean rate / population mean rate), zero before
    any history. Rates, not ratings, add up on a shared opportunity (one block
    per shot): an elite teammate weighs by his rate.
    """
    if population[_TEAMMATE_DAY] != day_number:
        population[_TEAMMATE_LEVEL_SUM] += population[_TEAMMATE_DAY_SUM]
        population[_TEAMMATE_LEVEL_WEIGHT] += population[_TEAMMATE_DAY_WEIGHT]
        population[_TEAMMATE_DAY_SUM] = 0.0
        population[_TEAMMATE_DAY_WEIGHT] = 0.0
        population[_TEAMMATE_DAY] = day_number
    has_level = population[_TEAMMATE_LEVEL_WEIGHT] > 0.0
    level = population[_TEAMMATE_START_LEVEL]
    if has_level:
        level = population[_TEAMMATE_LEVEL_SUM] / population[_TEAMMATE_LEVEL_WEIGHT]
    start = side_starts[side]
    end = start + side_lengths[side]
    weighted_sum = 0.0
    weight_sum = 0.0
    for occurrence in range(start, end):
        weight = projected_participation_weight[occurrence]
        if weight > 0.0:
            weighted_sum += weight * off_ratings[player_indices[occurrence]]
            weight_sum += weight
            if teammate_rate:
                weighted_sum += weight * (
                    math.exp(off_ratings[player_indices[occurrence]])
                    - off_ratings[player_indices[occurrence]]
                )
    for occurrence in range(start, end):
        rating = off_ratings[player_indices[occurrence]]
        if teammate_rate:
            rating = math.exp(rating)
        weight = projected_participation_weight[occurrence]
        own = weight if weight > 0.0 else 0.0
        others = weight_sum - own
        if others <= 0.0:
            raise ValueError("A teammate term needs a teammate with projected participation")
        teammates = (weighted_sum - own * rating) / others
        if log_form:
            extra_values[occurrence, feature_column] = _safe_log_rating_numba(teammates) - math.log(
                level
            )
        elif has_level:
            extra_values[occurrence, feature_column] = teammates - level
        else:
            extra_values[occurrence, feature_column] = 0.0
        if teammate_rate:
            extra_values[occurrence, feature_column] = (
                math.log(teammates) - math.log(level)
                if has_level and teammates > 0.0 and level > 0.0
                else 0.0
            )
        realized = population_weight[occurrence]
        if realized > 0.0:
            population[_TEAMMATE_DAY_SUM] += realized * rating
            population[_TEAMMATE_DAY_WEIGHT] += realized


# rating_reversion_anchor codes (the reversion kernel's ``population_anchor``).
_REVERSION_ANCHOR_HISTORY = 0
_REVERSION_ANCHOR_POPULATION = 1
_REVERSION_ANCHOR_ZERO = 2
REVERSION_ANCHOR_CODES = {
    "history": _REVERSION_ANCHOR_HISTORY,
    "population": _REVERSION_ANCHOR_POPULATION,
    "zero": _REVERSION_ANCHOR_ZERO,
}
_ANCHOR_TARGET = 0
_ANCHOR_CHECK_FREQUENCY = 1
_ANCHOR_ACTIVE_DAYS = 2
_ANCHOR_WEIGHTED_RATING_SUM = 3
_ANCHOR_WEIGHT_SUM = 4
_ANCHOR_MATCHES = 5
_ANCHOR_DEFENSE = 6
_ANCHOR_DEF_TARGET = 7
_ANCHOR_DEF_WEIGHTED_RATING_SUM = 8
_ANCHOR_DEF_WEIGHT_SUM = 9
POPULATION_ANCHOR_SLOTS = 10
_OFFENSE_ONLY_ANCHOR_SLOTS = 6


def new_population_anchor(
    target: float | None,
    check_frequency: int,
    active_days: int,
    use_off_def_split: bool = False,
) -> np.ndarray:
    """Configuration and running window of the population-mean anchor, mutated by the kernels.

    The window holds the participation-weighted sum of the pre-match offense
    ratings the predictions used since the last anchoring, so a fit that
    continues in a later call resumes the same window. Without an explicit
    target the first window's mean becomes it: the population is held at the
    level it entered with, the level the predictor's intercept was calibrated
    against before any rating history. Under an offense/defense split the
    defense ratings get their own window and target the same way, so every
    offense-versus-defense difference keeps its level.
    """
    if check_frequency < 1:
        raise ValueError("rating_mean_adjustment_check_frequency must be at least 1")
    if active_days < 0:
        raise ValueError("rating_mean_adjustment_active_days must be non-negative")
    anchor = np.zeros(POPULATION_ANCHOR_SLOTS, dtype=np.float64)
    anchor[_ANCHOR_TARGET] = math.nan if target is None else float(target)
    anchor[_ANCHOR_CHECK_FREQUENCY] = float(check_frequency)
    anchor[_ANCHOR_ACTIVE_DAYS] = float(active_days)
    anchor[_ANCHOR_DEFENSE] = 1.0 if use_off_def_split else 0.0
    anchor[_ANCHOR_DEF_TARGET] = anchor[_ANCHOR_TARGET]
    return anchor


def resumed_population_anchor(population_anchor: np.ndarray) -> np.ndarray:
    """A saved anchor in the current layout; anchors saved before the defense window hold offense only."""
    if population_anchor.shape == (_OFFENSE_ONLY_ANCHOR_SLOTS,):
        resumed = np.zeros(POPULATION_ANCHOR_SLOTS, dtype=np.float64)
        resumed[:_OFFENSE_ONLY_ANCHOR_SLOTS] = population_anchor
        resumed[_ANCHOR_DEF_TARGET] = math.nan
        return resumed
    return population_anchor


def _population_anchor_array(population_anchor: np.ndarray | None) -> np.ndarray:
    if population_anchor is None:
        return np.empty(0, dtype=np.float64)
    if population_anchor.shape != (POPULATION_ANCHOR_SLOTS,):
        raise ValueError("population_anchor must come from new_population_anchor")
    return population_anchor


@njit(cache=True)
def _accumulate_population_anchor(
    side1: int,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    player_indices: np.ndarray,
    participation_weight: np.ndarray,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    population_anchor: np.ndarray,
) -> None:
    if population_anchor.shape[0] == 0:
        return
    defense = population_anchor[_ANCHOR_DEFENSE] > 0.0
    for side in range(side1, side1 + 2):
        start = side_starts[side]
        for occurrence in range(start, start + side_lengths[side]):
            weight = participation_weight[occurrence]
            if weight <= 0.0:
                continue
            player = player_indices[occurrence]
            rating = off_ratings[player]
            if not math.isnan(rating):
                population_anchor[_ANCHOR_WEIGHTED_RATING_SUM] += weight * rating
                population_anchor[_ANCHOR_WEIGHT_SUM] += weight
            if defense:
                rating = def_ratings[player]
                if not math.isnan(rating):
                    population_anchor[_ANCHOR_DEF_WEIGHTED_RATING_SUM] += weight * rating
                    population_anchor[_ANCHOR_DEF_WEIGHT_SUM] += weight
    population_anchor[_ANCHOR_MATCHES] += 1.0


@njit(cache=True)
def _anchor_window_shift(
    population_anchor: np.ndarray, target_slot: int, sum_slot: int, weight_slot: int
) -> float:
    """The shift that moves one window's mean to its target; resets the window."""
    weight_sum = population_anchor[weight_slot]
    shift = 0.0
    if weight_sum > 0.0:
        window_mean = population_anchor[sum_slot] / weight_sum
        if math.isnan(population_anchor[target_slot]):
            population_anchor[target_slot] = window_mean
        shift = population_anchor[target_slot] - window_mean
    population_anchor[sum_slot] = 0.0
    population_anchor[weight_slot] = 0.0
    return shift


@njit(cache=True)
def _shift_active_ratings(
    ratings: np.ndarray,
    last_days: np.ndarray,
    day_number: int,
    active_days: float,
    shift: float,
) -> None:
    for player in range(last_days.shape[0]):
        last_day = last_days[player]
        if last_day >= 0 and day_number - last_day <= active_days:
            ratings[player] += shift


@njit(cache=True)
def _apply_population_anchor(
    population_anchor: np.ndarray,
    day_number: int,
    off_ratings: np.ndarray,
    off_last_day: np.ndarray,
    def_ratings: np.ndarray,
    def_last_day: np.ndarray,
) -> None:
    """Shift every active entity's ratings so the window's participation-weighted mean meets the target.

    Runs between days, after the day's updates landed. Relative ratings, and
    so every start quantile and update, are unchanged; only the population
    level a cohort drifts to (unearned newcomer starts, asymmetric updates) is
    removed. Under an offense/defense split the defense ratings are anchored
    to their own target from their own window.
    """
    if population_anchor.shape[0] == 0:
        return
    if population_anchor[_ANCHOR_MATCHES] < population_anchor[_ANCHOR_CHECK_FREQUENCY]:
        return
    active_days = population_anchor[_ANCHOR_ACTIVE_DAYS]
    shift = _anchor_window_shift(
        population_anchor,
        _ANCHOR_TARGET,
        _ANCHOR_WEIGHTED_RATING_SUM,
        _ANCHOR_WEIGHT_SUM,
    )
    _shift_active_ratings(off_ratings, off_last_day, day_number, active_days, shift)
    if population_anchor[_ANCHOR_DEFENSE] > 0.0:
        shift = _anchor_window_shift(
            population_anchor,
            _ANCHOR_DEF_TARGET,
            _ANCHOR_DEF_WEIGHTED_RATING_SUM,
            _ANCHOR_DEF_WEIGHT_SUM,
        )
        _shift_active_ratings(def_ratings, def_last_day, day_number, active_days, shift)
    population_anchor[_ANCHOR_MATCHES] = 0.0


@njit(cache=True)
def _apply_player_rating_updates(
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    off_confidence: np.ndarray,
    def_confidence: np.ndarray,
    off_games: np.ndarray,
    off_entry_weight: np.ndarray,
    def_games: np.ndarray,
    off_last_day: np.ndarray,
    def_last_day: np.ndarray,
    player_indices: np.ndarray,
    pre_off_ratings: np.ndarray,
    off_changes: np.ndarray,
    def_changes: np.ndarray,
    off_confidence_weights: np.ndarray,
    def_confidence_weights: np.ndarray,
    day_numbers: np.ndarray,
    confidence_max_days: float,
    confidence_days_ago_multiplier: float,
    confidence_max_sum: float,
    rating_update_graph: np.ndarray,
    rating_update_propagation_strength: float,
    rating_update_propagation_decay: float,
    rating_update_propagation_iterations: int,
    rating_update_relation_update_rate: float,
    rating_update_relation_mode_id: int,
    rating_update_propagation_cross_weight_power: float,
    rating_update_schedule_direct_weight: float,
    rating_update_schedule_common_weight: float,
    rating_update_schedule_score_scale: float,
    rating_update_relation_decay_days: float,
    player_league_indices: np.ndarray,
    start_experience_offsets: np.ndarray,
    start_defense_experience_offsets: np.ndarray,
    player_start_priors: np.ndarray,
    start_prior_gain_ratios: np.ndarray,
    start_prior_stats: np.ndarray,
    start_prior_label_games: int,
    has_defense_state: bool,
    off_steps: np.ndarray,
    def_steps: np.ndarray,
    experience_split: bool,
    current_league_pool: tuple | None = None,
    pending_occ_start: int = 0,
    start_population_first_days: np.ndarray | None = None,
    start_defense_population_first_days: np.ndarray | None = None,
) -> None:
    if experience_split:
        _scale_prior_newcomer_changes(
            player_indices,
            off_games,
            off_steps,
            player_start_priors,
            start_prior_gain_ratios,
        )
    _scale_prior_newcomer_changes(
        player_indices,
        off_games,
        off_changes,
        player_start_priors,
        start_prior_gain_ratios,
    )
    if rating_update_relation_mode_id == _RATING_UPDATE_RELATION_MODE_SCHEDULE_OVERLAP:
        _decay_schedule_overlap_relation_matrix(
            rating_update_graph,
            player_indices,
            day_numbers,
            off_last_day,
            rating_update_relation_decay_days,
        )

    if rating_update_graph.shape[0] > 0 and rating_update_propagation_strength > 0.0:
        propagation_weight = _propagation_cross_match_weight(
            rating_update_graph,
            player_indices,
            rating_update_relation_mode_id,
            rating_update_propagation_cross_weight_power,
            rating_update_schedule_direct_weight,
            rating_update_schedule_common_weight,
            rating_update_schedule_score_scale,
        )
        _apply_sparse_diffused_rating_update_messages(
            rating_update_graph,
            off_ratings,
            def_ratings,
            player_indices,
            off_changes,
            def_changes,
            rating_update_propagation_strength * propagation_weight,
            rating_update_propagation_decay,
            rating_update_propagation_iterations,
            rating_update_relation_mode_id,
            has_defense_state,
        )

    if current_league_pool is not None:
        row_league_indices = current_league_pool[0]
        n_off_exp = start_experience_offsets.shape[1]
        n_def_exp = start_defense_experience_offsets.shape[1]
        for update_index in range(player_indices.shape[0]):
            updated_league = off_confidence_weights[update_index] > 0.0 or (
                has_defense_state and def_confidence_weights[update_index] > 0.0
            )
            if not updated_league:
                continue
            state_index = player_indices[update_index]
            old_league = player_league_indices[state_index]
            new_league = row_league_indices[pending_occ_start + update_index]
            if new_league >= 0 and old_league != new_league:
                if old_league >= 0:
                    if n_off_exp > 0 and off_last_day[state_index] >= 0:
                        off_exp = int(off_games[state_index])
                        if off_exp < n_off_exp:
                            off_ratings[state_index] += (
                                start_experience_offsets[new_league + 1, off_exp]
                                - start_experience_offsets[old_league + 1, off_exp]
                            )
                    if has_defense_state and n_def_exp > 0 and def_last_day[state_index] >= 0:
                        def_exp = int(def_games[state_index])
                        if def_exp < n_def_exp:
                            def_ratings[state_index] += (
                                start_defense_experience_offsets[new_league + 1, def_exp]
                                - start_defense_experience_offsets[old_league + 1, def_exp]
                            )
                player_league_indices[state_index] = new_league

    _learn_and_apply_experience_offsets(
        player_indices,
        player_league_indices,
        off_ratings,
        off_games,
        off_changes,
        off_confidence_weights,
        start_experience_offsets,
        off_steps,
        experience_split,
    )
    if has_defense_state:
        _learn_and_apply_experience_offsets(
            player_indices,
            player_league_indices,
            def_ratings,
            def_games,
            def_changes,
            def_confidence_weights,
            start_defense_experience_offsets,
            def_steps,
            experience_split,
        )

    for update_index in range(player_indices.shape[0]):
        state_index = player_indices[update_index]
        day_number = day_numbers[update_index]

        off_confidence_weight = off_confidence_weights[update_index]
        if off_confidence_weight > 0.0:
            if off_last_day[state_index] < 0:
                off_days_ago = 0.0
            else:
                off_days_ago = float(day_number - off_last_day[state_index])
            off_conf = (
                -min(off_days_ago, confidence_max_days) * confidence_days_ago_multiplier
                + off_confidence[state_index]
                + off_confidence_weight
            )
            off_confidence[state_index] = max(0.0, min(off_conf, confidence_max_sum))
            off_last_day[state_index] = day_number
        off_ratings[state_index] += off_changes[update_index]
        off_games[state_index] += 1.0
        if off_confidence_weight > 0.0:
            off_entry_weight[state_index] += off_confidence_weight

        if has_defense_state:
            def_confidence_weight = def_confidence_weights[update_index]
            if def_confidence_weight > 0.0:
                if def_last_day[state_index] < 0:
                    def_days_ago = 0.0
                else:
                    def_days_ago = float(day_number - def_last_day[state_index])
                def_conf = (
                    -min(def_days_ago, confidence_max_days) * confidence_days_ago_multiplier
                    + def_confidence[state_index]
                    + def_confidence_weight
                )
                def_confidence[state_index] = max(0.0, min(def_conf, confidence_max_sum))
                def_last_day[state_index] = day_number
            def_ratings[state_index] += def_changes[update_index]
            def_games[state_index] += 1.0
        if current_league_pool is not None and (
            off_confidence_weight > 0.0
            or (has_defense_state and def_confidence_weights[update_index] > 0.0)
        ):
            new_league = row_league_indices[pending_occ_start + update_index]
            if new_league >= 0:
                if (
                    start_population_first_days is not None
                    and off_last_day[state_index] >= 0
                    and start_population_first_days[new_league + 1] < 0
                ):
                    start_population_first_days[new_league + 1] = day_number
                if (
                    has_defense_state
                    and start_defense_population_first_days is not None
                    and def_last_day[state_index] >= 0
                    and start_defense_population_first_days[new_league + 1] < 0
                ):
                    start_defense_population_first_days[new_league + 1] = day_number

    _record_settled_prior_entities(
        player_indices,
        player_league_indices,
        off_ratings,
        off_games,
        player_start_priors,
        start_prior_stats,
        start_prior_label_games,
    )

    _update_rating_relation_matrix(
        rating_update_graph,
        player_indices,
        rating_update_relation_update_rate,
        rating_update_relation_mode_id,
    )


@njit(cache=True)
def _apply_confidence_shock_numba(
    off_confidence: np.ndarray,
    def_confidence: np.ndarray,
    player_index: int,
    shock: float,
    has_defense_state: bool,
) -> None:
    """An event that makes a player's level less certain lowers her confidence before the update."""
    if shock > 0.0:
        off_confidence[player_index] = max(0.0, off_confidence[player_index] - shock)
        if has_defense_state:
            def_confidence[player_index] = max(0.0, def_confidence[player_index] - shock)


@njit(cache=True)
def _bounded_step_numba(multiplier: float, weight: float) -> float:
    """A rating moves at most to its observed value in one update.

    The own-rating term has coefficient 1, so a step of ``multiplier * weight``
    above 1 would overshoot the observation and oscillate; it is capped at 1.
    """
    return min(multiplier * weight, 1.0)


@njit(cache=True)
def _offense_step_numba(
    multiplier: float,
    weight: float,
    confidence_sum: float,
    prior_strength: float,
    arithmetic_log_step: bool,
) -> float:
    """The offense update's share of its residual.

    A finite ``prior_strength`` k with ``arithmetic_log_step`` is the running
    shrunk mean of the rate (or share), (S * m + n * y) / (S + n) with S = accumulated
    observations + k: a game of n observations moves the expected rate
    n / (S + n) of the way to the observed rate. The share stays below 1, so a
    zero observation never sends a log rate to minus infinity, and the fixed
    point is the mean outcome. Otherwise the step is the bounded multiplier.
    """
    if (
        arithmetic_log_step
        and not math.isnan(prior_strength)
        and math.isfinite(weight)
        and weight > 0.0
    ):
        return weight / (confidence_sum + prior_strength + weight)
    return _bounded_step_numba(multiplier, weight)


@njit(cache=True)
def _offense_update_multiplier_numba(
    confidence_sum: float,
    prior_strength: float,
    base_multiplier: float,
    min_rating_change_multiplier_ratio: float,
    confidence_value_denom: float,
    confidence_weight: float,
) -> float:
    """Per-observation offense update rate.

    A finite ``prior_strength`` k is a precision (running shrunk mean) update:
    with raw observation counts as participation, a game of n observations
    moves the rating by n / (accumulated observations + k) of its residual.
    Otherwise the confidence-scheduled multiplier applies.
    """
    if math.isnan(prior_strength):
        return _applied_multiplier_numba(
            confidence_sum,
            base_multiplier,
            min_rating_change_multiplier_ratio,
            confidence_value_denom,
            confidence_weight,
        )
    return 1.0 / (confidence_sum + prior_strength)


@njit(cache=True)
def _applied_multiplier_numba(
    confidence_sum: float,
    base_multiplier: float,
    min_rating_change_multiplier_ratio: float,
    confidence_value_denom: float,
    confidence_weight: float,
) -> float:
    min_mult = base_multiplier * min_rating_change_multiplier_ratio
    conf_mult = base_multiplier * ((30.0 - confidence_sum) / confidence_value_denom + 1.0)
    applied = conf_mult * confidence_weight + (1.0 - confidence_weight) * base_multiplier
    return max(min_mult, applied)


@njit(cache=True)
def _predict_match_player_changes(
    feature_ids: np.ndarray,
    coefficients: np.ndarray,
    intercept: float,
    defense_intercept: float,
    reference_rating: float,
    target_model_id: int,
    min_prediction: float,
    max_prediction: float,
    zero_inflated_probability: float,
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    off_confidence: np.ndarray,
    def_confidence: np.ndarray,
    performance: np.ndarray,
    performance_valid: np.ndarray,
    participation_weight: np.ndarray,
    offense_update_prior_strength: np.ndarray,
    offense_update_prediction_exponent: np.ndarray,
    defense_weight: np.ndarray,
    defense_performance: np.ndarray,
    defense_performance_valid: np.ndarray,
    extra_values: np.ndarray,
    confidence_shock: np.ndarray,
    off_team_rating: np.ndarray,
    off_opponent_rating: np.ndarray,
    def_team_rating: np.ndarray,
    def_opponent_rating: np.ndarray,
    team_defense_performance: float,
    team_mean_defense_performance: float,
    use_off_def_split: bool,
    defense_prediction_uses_opponent_role: bool,
    defense_prediction_uses_team_mixture: bool,
    rating_change_multiplier_offense: float,
    rating_change_multiplier_defense: float,
    min_rating_change_multiplier_ratio: float,
    arithmetic_log_step: bool,
    confidence_value_denom: float,
    confidence_weight: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_players = off_ratings.shape[0]
    predicted_offense = np.empty(n_players, dtype=np.float64)
    predicted_defense = np.empty(n_players, dtype=np.float64)
    offense_changes = np.empty(n_players, dtype=np.float64)
    defense_changes = np.empty(n_players, dtype=np.float64)

    for index in range(n_players):
        _apply_confidence_shock_numba(
            off_confidence,
            def_confidence,
            index,
            confidence_shock[index],
            use_off_def_split,
        )
        pred_off = _predict_compiled_performance(
            feature_ids,
            coefficients,
            off_ratings[index],
            off_team_rating[index],
            off_opponent_rating[index],
            extra_values[index],
            intercept,
            reference_rating,
            target_model_id,
            min_prediction,
            max_prediction,
            zero_inflated_probability,
        )
        off_score = (
            _score_compiled_performance(
                feature_ids,
                coefficients,
                off_ratings[index],
                off_team_rating[index],
                off_opponent_rating[index],
                extra_values[index],
                intercept,
                reference_rating,
            )
            if arithmetic_log_step
            and target_model_id == 1
            and math.isnan(min_prediction)
            and math.isnan(max_prediction)
            else math.nan
        )
        pred_def = _predict_compiled_performance(
            feature_ids,
            coefficients,
            def_opponent_rating[index]
            if defense_prediction_uses_opponent_role
            else def_ratings[index],
            def_opponent_rating[index]
            if defense_prediction_uses_opponent_role
            else def_team_rating[index],
            def_ratings[index]
            if defense_prediction_uses_opponent_role
            else def_opponent_rating[index],
            extra_values[index],
            defense_intercept,
            reference_rating,
            target_model_id,
            min_prediction,
            max_prediction,
            zero_inflated_probability,
        )

        off_change = 0.0
        if performance_valid[index]:
            mult_off = _offense_update_multiplier_numba(
                off_confidence[index],
                offense_update_prior_strength[index],
                rating_change_multiplier_offense,
                min_rating_change_multiplier_ratio,
                confidence_value_denom,
                confidence_weight,
            )
            off_change = _rating_step(
                _update_target(
                    performance[index], pred_off, offense_update_prediction_exponent[index]
                ),
                pred_off,
                target_model_id,
                zero_inflated_probability,
                _offense_step_numba(
                    mult_off,
                    participation_weight[index],
                    off_confidence[index],
                    offense_update_prior_strength[index],
                    arithmetic_log_step,
                ),
                arithmetic_log_step,
                off_score,
            )

        def_change = 0.0
        if not math.isnan(team_defense_performance) and (
            use_off_def_split or performance_valid[index]
        ):
            if use_off_def_split:
                def_perf = team_defense_performance
                if defense_performance_valid[index] and not math.isnan(
                    team_mean_defense_performance
                ):
                    def_perf = team_defense_performance + (
                        defense_performance[index] - team_mean_defense_performance
                    )
            else:
                pred_def = pred_off
                def_perf = performance[index]

            if math.isfinite(defense_weight[index]):
                mult_def = _applied_multiplier_numba(
                    def_confidence[index],
                    rating_change_multiplier_defense,
                    min_rating_change_multiplier_ratio,
                    confidence_value_denom,
                    confidence_weight,
                )
                def_change = _rating_step(
                    def_perf,
                    pred_def,
                    target_model_id,
                    zero_inflated_probability,
                    _bounded_step_numba(mult_def, defense_weight[index]),
                    arithmetic_log_step,
                    math.nan if use_off_def_split else off_score,
                )

        predicted_offense[index] = pred_off
        predicted_defense[index] = pred_def
        offense_changes[index] = off_change
        defense_changes[index] = def_change

    return predicted_offense, predicted_defense, offense_changes, defense_changes


@njit(cache=True)
def _safe_log_rating_numba(value: float) -> float:
    return math.log(max(float(value), 1e-12))


@njit(cache=True)
def _feature_value(
    feature_id: int,
    player_rating: float,
    team_rating: float,
    opponent_rating: float,
    rating_mean: float,
    team_rating_diff: float,
    reference_rating: float,
    extra_values: np.ndarray,
) -> float:
    if feature_id >= _OPPONENT_CONTEXT_OFFSET:
        return opponent_rating * extra_values[feature_id - _OPPONENT_CONTEXT_OFFSET]
    if feature_id >= _EXTRA_FEATURE_OFFSET:
        return extra_values[feature_id - _EXTRA_FEATURE_OFFSET]
    if feature_id == 0:
        return player_rating
    if feature_id == 1:
        return _safe_log_rating_numba(player_rating)
    if feature_id == 2:
        return team_rating
    if feature_id == 3:
        return _safe_log_rating_numba(team_rating)
    if feature_id == 4 or feature_id == 6:
        return opponent_rating
    if feature_id == 5 or feature_id == 7:
        return _safe_log_rating_numba(opponent_rating)
    if feature_id == 8:
        return player_rating - opponent_rating
    if feature_id == 9:
        return team_rating - player_rating
    if feature_id == 10 or feature_id == 11:
        return team_rating_diff
    if feature_id == 12:
        return rating_mean
    if feature_id == 13:
        return _safe_log_rating_numba(rating_mean)
    if feature_id == 14:
        return player_rating - reference_rating
    if feature_id == 15:
        return rating_mean - reference_rating
    return extra_values[feature_id - _EXTRA_FEATURE_OFFSET]


@njit(cache=True)
def _inverse_target_model(score: float, target_model_id: int, zero_probability: float) -> float:
    if target_model_id == 1:
        return 1.0 / (1.0 + math.exp(-score))
    if target_model_id == 2:
        return math.exp(score)
    if target_model_id == 3:
        return max(0.0, math.expm1(score))
    if target_model_id == 4:
        return zero_probability * max(0.0, math.expm1(score))
    return score


@njit(cache=True)
def _prediction_derivative_from_score(
    score: float,
    prediction: float,
    target_model_id: int,
    zero_probability: float,
) -> float:
    if target_model_id == 1:
        return prediction * (1.0 - prediction)
    if target_model_id == 2:
        return prediction
    if target_model_id == 3:
        return math.exp(score)
    if target_model_id == 4:
        return zero_probability * math.exp(score)
    return 1.0


@njit(cache=True)
def _score_compiled_performance(
    feature_ids: np.ndarray,
    coefficients: np.ndarray,
    player_rating: float,
    team_rating: float,
    opponent_rating: float,
    extra_values: np.ndarray,
    intercept: float,
    reference_rating: float,
) -> float:
    """A prediction's score (link scale) before its inverse link."""
    rating_mean = 0.5 * player_rating + 0.5 * opponent_rating
    team_rating_diff = team_rating - opponent_rating
    score = intercept
    for index in range(feature_ids.shape[0]):
        score += coefficients[index] * _feature_value(
            feature_ids[index],
            player_rating,
            team_rating,
            opponent_rating,
            rating_mean,
            team_rating_diff,
            reference_rating,
            extra_values,
        )
    return score


@njit(cache=True)
def _predict_compiled_performance(
    feature_ids: np.ndarray,
    coefficients: np.ndarray,
    player_rating: float,
    team_rating: float,
    opponent_rating: float,
    extra_values: np.ndarray,
    intercept: float,
    reference_rating: float,
    target_model_id: int,
    min_prediction: float,
    max_prediction: float,
    zero_inflated_probability: float,
) -> float:
    score = _score_compiled_performance(
        feature_ids,
        coefficients,
        player_rating,
        team_rating,
        opponent_rating,
        extra_values,
        intercept,
        reference_rating,
    )
    return _prediction_from_score(
        score, target_model_id, min_prediction, max_prediction, zero_inflated_probability
    )


@njit(cache=True)
def _prediction_from_score(
    score: float,
    target_model_id: int,
    min_prediction: float,
    max_prediction: float,
    zero_inflated_probability: float,
) -> float:
    value = _inverse_target_model(score, target_model_id, zero_inflated_probability)
    if not math.isnan(min_prediction):
        value = max(min_prediction, value)
    if not math.isnan(max_prediction):
        value = min(max_prediction, value)
    return value


@njit(cache=True)
def _readable_ratings(
    feature_ids: np.ndarray,
    coefficients: np.ndarray,
    intercept: float,
    reference_rating: float,
    target_model_id: int,
    min_prediction: float,
    max_prediction: float,
    zero_inflated_probability: float,
    ratings: np.ndarray,
    opponent_rating: float,
    as_defense: bool,
    own_rating: float,
    n_extra: int,
    as_team: bool = False,
) -> np.ndarray:
    out = np.empty(ratings.shape[0], dtype=np.float64)
    extra = np.zeros(n_extra, dtype=np.float64)
    hold_team_neutral = False
    if not as_defense:
        player_slope = _score_compiled_performance(
            feature_ids,
            coefficients,
            2.0,
            own_rating,
            opponent_rating,
            extra,
            intercept,
            reference_rating,
        ) - _score_compiled_performance(
            feature_ids,
            coefficients,
            1.0,
            own_rating,
            opponent_rating,
            extra,
            intercept,
            reference_rating,
        )
        # Structural zero-slope tolerance for floating-point cancellation (e.g. player_rating=1, team_rating=-1).
        if abs(player_slope) > 1e-12 and not as_team:
            hold_team_neutral = True
    for index in range(ratings.shape[0]):
        rating = ratings[index]
        if math.isnan(rating):
            out[index] = math.nan
        elif as_defense:
            out[index] = _predict_compiled_performance(
                feature_ids,
                coefficients,
                own_rating,
                own_rating,
                rating,
                extra,
                intercept,
                reference_rating,
                target_model_id,
                min_prediction,
                max_prediction,
                zero_inflated_probability,
            )
        else:
            team_value = own_rating if hold_team_neutral else rating
            out[index] = _predict_compiled_performance(
                feature_ids,
                coefficients,
                rating,
                team_value,
                opponent_rating,
                extra,
                intercept,
                reference_rating,
                target_model_id,
                min_prediction,
                max_prediction,
                zero_inflated_probability,
            )
    return out


@njit(cache=True)
def _inverse_scores(
    scores: np.ndarray, target_model_id: int, zero_probability: float
) -> np.ndarray:
    out = np.empty(scores.shape[0], dtype=np.float64)
    for index in range(scores.shape[0]):
        score = scores[index]
        out[index] = (
            math.nan
            if math.isnan(score)
            else _inverse_target_model(score, target_model_id, zero_probability)
        )
    return out


@njit(cache=True)
def _start_prior_keeps_level(start_prior_stats: np.ndarray) -> bool:
    """Whether prior-started entities keep their population's start level
    (``start_prior_keep_level``): the prior stats then carry a sixth column,
    1 in every slot, and the prior moves the start by the map's slope alone."""
    return start_prior_stats.shape[1] > 5 and start_prior_stats[0, 5] > 0.0


@njit(cache=True)
def _learned_prior_shift(start_prior_stats: np.ndarray, slot: int, prior: float) -> float:
    """The least-squares slope of earlier prior-started entities' settled
    ratings on their prior times this prior's distance from their mean prior:
    how far the prior moves the population's start; NaN without a prior or
    before enough pairs."""
    if not math.isfinite(prior) or slot >= start_prior_stats.shape[0]:
        return math.nan
    count = start_prior_stats[slot, 0]
    if count < _MIN_PRIOR_START_PAIRS:
        return math.nan
    sum_x = start_prior_stats[slot, 1]
    sum_y = start_prior_stats[slot, 2]
    spread = count * start_prior_stats[slot, 3] - sum_x * sum_x
    if spread <= 1e-12 * count * count:
        return 0.0
    slope = (count * start_prior_stats[slot, 4] - sum_x * sum_y) / spread
    return slope * (prior - sum_x / count)


@njit(cache=True)
def _add_prior_label_evidence(
    start_prior_label_sums: np.ndarray,
    player_start_priors: np.ndarray,
    player_index: int,
    rating: float,
    target: float,
    prediction: float,
    score: float,
    target_model_id: int,
    zero_probability: float,
    weight: float,
) -> None:
    """Add one game's weighted implied rating of a prior-started entity.

    The implied rating is the pre-game rating plus the residual over the
    prediction's slope in the score, the score the game alone would give it.
    """
    if (
        start_prior_label_sums.shape[0] == 0
        or player_index >= start_prior_label_sums.shape[0]
        or player_index >= player_start_priors.shape[0]
        or not math.isfinite(player_start_priors[player_index])
        or not (math.isfinite(weight) and weight > 0.0)
    ):
        return
    slope = _prediction_derivative_from_score(score, prediction, target_model_id, zero_probability)
    if not slope > 0.0:
        return
    start_prior_label_sums[player_index] += weight * (rating + (target - prediction) / slope)


@njit(cache=True)
def _record_implied_prior_labels(
    player_indices: np.ndarray,
    player_league_indices: np.ndarray,
    games: np.ndarray,
    off_entry_weight: np.ndarray,
    player_start_priors: np.ndarray,
    start_prior_stats: np.ndarray,
    start_prior_label_games: int,
    start_prior_label_sums: np.ndarray,
) -> None:
    """Add (prior, implied label) of each prior-started entity that just reached its label game.

    With ``start_prior_label_sums`` (empty when off) the label is the entity's
    weight-averaged implied rating over its games up to the label game, not its
    rating there: a rating with a large prior strength still holds mostly its
    start at any horizon, so regressing that rating on the prior learns little.
    """
    if start_prior_label_sums.shape[0] == 0 or start_prior_label_games <= 0:
        return
    for update_index in range(player_indices.shape[0]):
        state_index = player_indices[update_index]
        if (
            state_index >= player_start_priors.shape[0]
            or state_index >= start_prior_label_sums.shape[0]
        ):
            continue
        prior = player_start_priors[state_index]
        if not math.isfinite(prior) or int(games[state_index]) != start_prior_label_games:
            continue
        slot = player_league_indices[state_index] + 1
        if slot >= start_prior_stats.shape[0]:
            continue
        weight = off_entry_weight[state_index]
        if not (math.isfinite(weight) and weight > 0.0):
            continue
        label = start_prior_label_sums[state_index] / weight
        if not math.isfinite(label):
            continue
        start_prior_stats[slot, 0] += 1.0
        start_prior_stats[slot, 1] += prior
        start_prior_stats[slot, 2] += label
        start_prior_stats[slot, 3] += prior * prior
        start_prior_stats[slot, 4] += prior * label


@njit(cache=True)
def _side_budget_team_rating(
    side_index: int,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    player_indices: np.ndarray,
    projected_participation_weight: np.ndarray,
    off_ratings: np.ndarray,
    team_entity_value: float,
    opponent_def_rating: float,
    extra_values: np.ndarray,
    feature_ids: np.ndarray,
    coefficients: np.ndarray,
    intercept: float,
    reference_rating: float,
    use_projected_participation_weight: bool,
) -> float:
    """Budget-normalized side rating: r_mean + log(E_w[exp(score - score_mean)]).

    Includes within-team context dispersion (Jensen excess) in the side's log rate budget while
    leaving team-constant terms unchanged so E_w[exp(score)] conserves team usage across rosters.
    """
    start = side_starts[side_index]
    length = side_lengths[side_index]
    weight_sum = 0.0
    score_sum = 0.0
    r_sum = 0.0
    scores = np.empty(length, dtype=np.float64)
    weights = np.empty(length, dtype=np.float64)
    for item in range(length):
        occurrence_index = start + item
        weight = (
            projected_participation_weight[occurrence_index]
            if use_projected_participation_weight
            else 1.0
        )
        if weight > 0.0:
            player_rating = off_ratings[player_indices[occurrence_index]] + team_entity_value
            score = _score_compiled_performance(
                feature_ids,
                coefficients,
                player_rating,
                0.0,
                opponent_def_rating,
                extra_values[occurrence_index],
                intercept,
                reference_rating,
            )
            scores[item] = score
            weights[item] = weight
            weight_sum += weight
            score_sum += weight * score
            r_sum += weight * player_rating
        else:
            scores[item] = 0.0
            weights[item] = 0.0
    if weight_sum <= 0.0:
        return 0.0
    score_mean = score_sum / weight_sum
    r_mean = r_sum / weight_sum
    max_diff = -math.inf
    for item in range(length):
        if weights[item] > 0.0:
            diff = scores[item] - score_mean
            if diff > max_diff:
                max_diff = diff
    exp_sum = 0.0
    for item in range(length):
        if weights[item] > 0.0:
            exp_sum += weights[item] * math.exp((scores[item] - score_mean) - max_diff)
    if exp_sum <= 0.0:
        return r_mean
    return r_mean + max_diff + math.log(exp_sum / weight_sum)
