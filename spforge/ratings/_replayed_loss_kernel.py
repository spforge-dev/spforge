"""Bit-exact zero-allocation fused scalar-loss replay kernel for PredictedPerformanceOptimizer.

Computes the exact replayed loss (weighted_mse, binomial, or poisson) of a chronological
rating replay without allocating full-history output arrays, mutating ``extra_values``,
or rebuilding Python objects per evaluation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit

from spforge.ratings._compiled_performance_predictor import (
    _EXTRA_FEATURE_OFFSET,
    _FEATURE_IDS,
    _OPPONENT_CONTEXT_OFFSET,
    _REVERSION_ANCHOR_POPULATION,
    _TEAMMATE_DAY,
    _TEAMMATE_DAY_SUM,
    _TEAMMATE_DAY_WEIGHT,
    _TEAMMATE_LEVEL_SUM,
    _TEAMMATE_LEVEL_WEIGHT,
    _TEAMMATE_START_LEVEL,
    TEAM_ENTITY_NO_PERIOD,
    NonFiniteRatingStateError,
    _accumulate_population_anchor,
    _add_prior_label_evidence,
    _apply_confidence_shock_numba,
    _apply_league_rating_update_propagation,
    _apply_period_reversion_for_side,
    _apply_player_rating_updates,
    _apply_population_anchor,
    _apply_team_entity_updates,
    _count_period_ratings,
    _current_league_kernel_arrays,
    _day_pool_entities,
    _defense_team_entity_side_change,
    _freeze_day_pool_ratings,
    _initialize_side_start_ratings,
    _match_starts_or_reverts,
    _new_active_rate_memo,
    _new_league_members,
    _new_rating_update_graph,
    _opponent_context_side_change,
    _prediction_from_score,
    _rating_step,
    _record_implied_prior_labels,
    _safe_log_rating_numba,
    _side_has_complete_valid_values,
    _side_team_rating,
    _side_weighted_performance,
    _sync_league_members,
    _team_entity_pre_match,
    _team_entity_side_change,
)
from spforge.ratings._vectorized_loss_kernel import (
    precompute_invariant_schedule,
    run_vectorized_loss_kernel,
)

LOSS_WEIGHTED_MSE = 0
LOSS_BINOMIAL = 1
LOSS_POISSON = 2
_PROBABILITY_EPSILON = 1e-12


@njit(inline="always")
def _prediction_from_score_local(
    score: float,
    target_model_id: int,
    min_prediction: float,
    max_prediction: float,
    zero_inflated_probability: float,
) -> float:
    if target_model_id == 0:
        value = score
        if not math.isnan(min_prediction):
            value = max(min_prediction, value)
        if not math.isnan(max_prediction):
            value = min(max_prediction, value)
        return value
    return _prediction_from_score(
        score, target_model_id, min_prediction, max_prediction, zero_inflated_probability
    )


@njit(inline="always")
def _applied_multiplier_local(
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


@njit(inline="always")
def _offense_update_multiplier_local(
    confidence_sum: float,
    prior_strength: float,
    base_multiplier: float,
    min_rating_change_multiplier_ratio: float,
    confidence_value_denom: float,
    confidence_weight: float,
) -> float:
    if math.isnan(prior_strength):
        return _applied_multiplier_local(
            confidence_sum,
            base_multiplier,
            min_rating_change_multiplier_ratio,
            confidence_value_denom,
            confidence_weight,
        )
    return 1.0 / (confidence_sum + prior_strength)


@njit(inline="always")
def _offense_step_local(
    multiplier: float,
    weight: float,
    confidence_sum: float,
    prior_strength: float,
    arithmetic_log_step: bool,
) -> float:
    if (
        arithmetic_log_step
        and not math.isnan(prior_strength)
        and math.isfinite(weight)
        and weight > 0.0
    ):
        return weight / (confidence_sum + prior_strength + weight)
    return min(multiplier * weight, 1.0)


@njit(inline="always")
def _newcomer_step_local(step: float, initial_uncertainty: float, information: float) -> float:
    if initial_uncertainty == 0.0:
        return step
    excess = 1.0 / ((1.0 / initial_uncertainty + 0.5) * math.exp(2.0 * information) - 0.5)
    return step * (1.0 + excess) / (1.0 + step * excess)


@njit(inline="always")
def _rating_step_local(
    target: float,
    prediction: float,
    target_model_id: int,
    zero_inflated_probability: float,
    step: float,
    arithmetic_log_step: bool,
    score: float,
) -> float:
    if target_model_id == 0:
        return (target - prediction) * step
    return _rating_step(
        target,
        prediction,
        target_model_id,
        zero_inflated_probability,
        step,
        arithmetic_log_step,
        score,
    )


@njit(inline="always")
def _score_exact_local(
    feature_ids: np.ndarray,
    coefficients: np.ndarray,
    player_rating: float,
    team_rating: float,
    opponent_rating: float,
    extra_values: np.ndarray,
    occurrence: int,
    item: int,
    intercept: float,
    reference_rating: float,
    teammate_col: int,
    side_teammate: np.ndarray,
    opp_ctx_col: int,
    side_opp_ctx: np.ndarray,
    opp_ctx2_col: int,
    side_opp_ctx2: np.ndarray,
) -> float:
    """Bit-identical to ``_score_compiled_performance`` while reading computed terms from match-local buffers."""
    rating_mean = 0.5 * player_rating + 0.5 * opponent_rating
    team_rating_diff = team_rating - opponent_rating
    score = intercept
    n_features = feature_ids.shape[0]
    for index in range(n_features):
        fid = feature_ids[index]
        if fid >= _EXTRA_FEATURE_OFFSET:
            if fid < _OPPONENT_CONTEXT_OFFSET:
                col = fid - _EXTRA_FEATURE_OFFSET
                if col == teammate_col:
                    val = side_teammate[item]
                elif col == opp_ctx_col:
                    val = side_opp_ctx[item]
                elif col == opp_ctx2_col:
                    val = side_opp_ctx2[item]
                else:
                    val = extra_values[occurrence, col]
                score += coefficients[index] * val
            else:
                col = fid - _OPPONENT_CONTEXT_OFFSET
                if col == teammate_col:
                    val = side_teammate[item]
                elif col == opp_ctx_col:
                    val = side_opp_ctx[item]
                elif col == opp_ctx2_col:
                    val = side_opp_ctx2[item]
                else:
                    val = extra_values[occurrence, col]
                score += coefficients[index] * (opponent_rating * val)
        elif fid == 0:
            score += coefficients[index] * player_rating
        elif fid == 4 or fid == 6:
            score += coefficients[index] * opponent_rating
        elif fid == 1:
            score += coefficients[index] * _safe_log_rating_numba(player_rating)
        elif fid == 2:
            score += coefficients[index] * team_rating
        elif fid == 3:
            score += coefficients[index] * _safe_log_rating_numba(team_rating)
        elif fid == 5 or fid == 7:
            score += coefficients[index] * _safe_log_rating_numba(opponent_rating)
        elif fid == 8:
            score += coefficients[index] * (player_rating - opponent_rating)
        elif fid == 9:
            score += coefficients[index] * (team_rating - player_rating)
        elif fid == 10 or fid == 11:
            score += coefficients[index] * team_rating_diff
        elif fid == 12:
            score += coefficients[index] * rating_mean
        elif fid == 13:
            score += coefficients[index] * _safe_log_rating_numba(rating_mean)
        elif fid == 14:
            score += coefficients[index] * (player_rating - reference_rating)
        elif fid == 15:
            score += coefficients[index] * (rating_mean - reference_rating)
    return score


@njit(cache=True)
def _fill_teammate_feature_local(
    side: int,
    day_number: int,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    player_indices: np.ndarray,
    projected_participation_weight: np.ndarray,
    off_ratings: np.ndarray,
    side_teammate: np.ndarray,
    population: np.ndarray,
    log_form: bool,
    population_weight: np.ndarray,
    teammate_rate: bool,
) -> None:
    """Compute a side's teammate term into a match-local buffer without mutating ``extra_values``."""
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
    length = side_lengths[side]
    weighted_sum = 0.0
    weight_sum = 0.0
    for item in range(length):
        occurrence = start + item
        weight = projected_participation_weight[occurrence]
        if weight > 0.0:
            rating = off_ratings[player_indices[occurrence]]
            weighted_sum += weight * rating
            weight_sum += weight
            if teammate_rate:
                weighted_sum += weight * (math.exp(rating) - rating)
    for item in range(length):
        occurrence = start + item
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
            val = _safe_log_rating_numba(teammates) - math.log(level)
        elif has_level:
            val = teammates - level
        else:
            val = 0.0
        if teammate_rate:
            val = (
                math.log(teammates) - math.log(level)
                if has_level and teammates > 0.0 and level > 0.0
                else 0.0
            )
        side_teammate[item] = val
        realized = population_weight[occurrence]
        if realized > 0.0:
            population[_TEAMMATE_DAY_SUM] += realized * rating
            population[_TEAMMATE_DAY_WEIGHT] += realized


@njit(cache=True)
def _fill_opponent_context_feature_local(
    side: int,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    projected_participation_weight: np.ndarray,
    extra_values: np.ndarray,
    side_opp_ctx: np.ndarray,
    context_column: int,
    opponent_value: float,
    opponent_context_secondary_column: int,
    opponent_context_secondary_weight: float,
) -> None:
    """Compute a side's opponent-context term into a match-local buffer without mutating ``extra_values``."""
    start = side_starts[side]
    length = side_lengths[side]
    weighted_sum = 0.0
    weight_sum = 0.0
    for item in range(length):
        occurrence = start + item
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
    for item in range(length):
        occurrence = start + item
        context = extra_values[occurrence, context_column]
        if opponent_context_secondary_weight:
            context += (
                opponent_context_secondary_weight
                * extra_values[occurrence, opponent_context_secondary_column]
            )
        side_opp_ctx[item] = opponent_value * (context - mean) if math.isfinite(context) else 0.0


@njit(cache=True)
def _opponent_observed_response_local(
    feature_ids: np.ndarray,
    coefficients: np.ndarray,
    off_ratings: np.ndarray,
    player_indices: np.ndarray,
    attacking_team_rating: float,
    defending_rating: float,
    extra_values: np.ndarray,
    weights: np.ndarray,
    start: int,
    length: int,
    intercept: float,
    reference_rating: float,
    target_model_id: int,
    min_prediction: float,
    max_prediction: float,
    zero_inflated_probability: float,
    teammate_col: int,
    opp_teammate: np.ndarray,
    opp_ctx_col: int,
    opp_ctx: np.ndarray,
    opp_ctx2_col: int,
    opp_ctx2: np.ndarray,
) -> float:
    numerator = 0.0
    denominator = 0.0
    for item in range(length):
        row = start + item
        weight = weights[row]
        if weight > 0.0:
            score = _score_exact_local(
                feature_ids,
                coefficients,
                off_ratings[player_indices[row]],
                attacking_team_rating,
                defending_rating,
                extra_values,
                row,
                item,
                intercept,
                reference_rating,
                teammate_col,
                opp_teammate,
                opp_ctx_col,
                opp_ctx,
                opp_ctx2_col,
                opp_ctx2,
            )
            prediction = _prediction_from_score_local(
                score, target_model_id, min_prediction, max_prediction, zero_inflated_probability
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


@njit(cache=True)
def _opponent_context_local(
    feature_ids: np.ndarray,
    coefficients: np.ndarray,
    player_rating: float,
    team_rating: float,
    opponent_rating: float,
    extra_values: np.ndarray,
    weights: np.ndarray,
    start: int,
    length: int,
    intercept: float,
    reference_rating: float,
    target_model_id: int,
    min_prediction: float,
    max_prediction: float,
    zero_inflated_probability: float,
    teammate_col: int,
    opp_teammate: np.ndarray,
    opp_ctx_col: int,
    opp_ctx: np.ndarray,
    opp_ctx2_col: int,
    opp_ctx2: np.ndarray,
) -> float:
    numerator = 0.0
    denominator = 0.0
    for item in range(length):
        row = start + item
        weight = weights[row]
        if weight > 0.0:
            score = _score_exact_local(
                feature_ids,
                coefficients,
                player_rating,
                team_rating,
                opponent_rating,
                extra_values,
                row,
                item,
                intercept,
                reference_rating,
                teammate_col,
                opp_teammate,
                opp_ctx_col,
                opp_ctx,
                opp_ctx2_col,
                opp_ctx2,
            )
            prediction = _prediction_from_score_local(
                score, target_model_id, min_prediction, max_prediction, zero_inflated_probability
            )
            if not math.isfinite(prediction):
                raise NonFiniteRatingStateError(
                    "Opponent context response must be finite for positive exposure"
                )
            numerator += weight * prediction
            denominator += weight
    if denominator <= 0.0:
        return math.nan
    if not math.isfinite(numerator) or not math.isfinite(denominator):
        raise NonFiniteRatingStateError("Opponent context weighted response must be finite")
    return numerator / denominator


@njit(cache=True)
def _side_budget_team_rating_local(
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
    teammate_col: int,
    side_teammate: np.ndarray,
    opp_ctx_col: int,
    side_opp_ctx: np.ndarray,
    opp_ctx2_col: int,
    side_opp_ctx2: np.ndarray,
) -> float:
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
            score = _score_exact_local(
                feature_ids,
                coefficients,
                player_rating,
                0.0,
                opponent_def_rating,
                extra_values,
                occurrence_index,
                item,
                intercept,
                reference_rating,
                teammate_col,
                side_teammate,
                opp_ctx_col,
                side_opp_ctx,
                opp_ctx2_col,
                side_opp_ctx2,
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


@njit(cache=True)
def _opponent_side_mixture_local(
    opponent_side: int,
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
    teammate_col: int,
    opp_teammate: np.ndarray,
    opp_ctx_col: int,
    opp_ctx: np.ndarray,
    opp_ctx2_col: int,
    opp_ctx2: np.ndarray,
) -> float:
    start = side_starts[opponent_side]
    length = side_lengths[opponent_side]
    weighted_prediction = 0.0
    total_weight = 0.0
    for item in range(length):
        occurrence = start + item
        weight = projected_participation_weight[occurrence]
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError("Team-mixture projection weights must be finite and non-negative")
        if weight == 0.0:
            continue
        score = _score_exact_local(
            feature_ids,
            coefficients,
            off_ratings[player_indices[occurrence]],
            opponent_off_rating,
            team_def_rating,
            extra_values,
            occurrence,
            item,
            intercept,
            reference_rating,
            teammate_col,
            opp_teammate,
            opp_ctx_col,
            opp_ctx,
            opp_ctx2_col,
            opp_ctx2,
        )
        prediction = _prediction_from_score(
            score, target_model_id, min_prediction, max_prediction, zero_inflated_probability
        )
        if not math.isfinite(prediction):
            raise NonFiniteRatingStateError("Team-mixture forecast must be finite")
        weighted_prediction += weight * prediction
        total_weight += weight
    if total_weight <= 0.0:
        raise ValueError("Team-mixture opponent must have positive projected exposure")
    return weighted_prediction / total_weight


@njit(cache=True)
def _queue_side_loss_updates(
    side_index: int,
    opponent_side: int,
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
    loss_id: int,
    use_direct_mse_sum: bool,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    player_indices: np.ndarray,
    performance: np.ndarray,
    performance_valid: np.ndarray,
    participation_weight: np.ndarray,
    loss_weights: np.ndarray,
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
    side_pred_off: np.ndarray,
    side_pred_def: np.ndarray,
    defense_opponent_context: bool,
    defense_context_weight: np.ndarray,
    defense_prediction_uses_observed_team_mixture: bool,
    team_entity_value: float,
    league_off_level: float,
    league_def_level: float,
    teammate_col: int,
    side_teammate: np.ndarray,
    opp_teammate: np.ndarray,
    opp_ctx_col: int,
    side_opp_ctx: np.ndarray,
    opp_ctx: np.ndarray,
    opp_ctx2_col: int,
    side_opp_ctx2: np.ndarray,
    opp_ctx2: np.ndarray,
    row_losses: np.ndarray,
    kept_pos: int,
    direct_mse_sum: float,
) -> tuple[int, int, float]:
    start = side_starts[side_index]
    length = side_lengths[side_index]
    shared_prediction = math.nan
    if defense_prediction_uses_team_mixture:
        shared_prediction = _opponent_side_mixture_local(
            opponent_side,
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
            teammate_col,
            opp_teammate,
            opp_ctx_col,
            opp_ctx,
            opp_ctx2_col,
            opp_ctx2,
        )
    shared_observed_prediction = math.nan
    shared_opponent_context_prediction = math.nan
    if length > 0 and shared_defense_credit:
        if defense_prediction_uses_observed_team_mixture:
            shared_observed_prediction = _opponent_observed_response_local(
                feature_ids,
                coefficients,
                off_ratings,
                player_indices,
                opponent_off_rating,
                team_def_rating,
                extra_values,
                defense_context_weight,
                side_starts[opponent_side],
                side_lengths[opponent_side],
                defense_intercept,
                reference_rating,
                target_model_id,
                min_prediction,
                max_prediction,
                zero_inflated_probability,
                teammate_col,
                opp_teammate,
                opp_ctx_col,
                opp_ctx,
                opp_ctx2_col,
                opp_ctx2,
            )
        elif defense_opponent_context:
            shared_opponent_context_prediction = _opponent_context_local(
                feature_ids,
                coefficients,
                opponent_off_rating if defense_prediction_uses_opponent_role else team_def_rating,
                opponent_off_rating if defense_prediction_uses_opponent_role else team_def_rating,
                team_def_rating if defense_prediction_uses_opponent_role else opponent_off_rating,
                extra_values,
                defense_context_weight,
                side_starts[opponent_side],
                side_lengths[opponent_side],
                defense_intercept,
                reference_rating,
                target_model_id,
                min_prediction,
                max_prediction,
                zero_inflated_probability,
                teammate_col,
                opp_teammate,
                opp_ctx_col,
                opp_ctx,
                opp_ctx2_col,
                opp_ctx2,
            )

    has_conf_shock = confidence_shock.shape[0] > 0
    has_prior_labels = start_prior_label_sums.shape[0] > 0

    for item in range(length):
        occurrence_index = start + item
        player_index = player_indices[occurrence_index]
        if has_conf_shock:
            _apply_confidence_shock_numba(
                off_confidence,
                def_confidence,
                player_index,
                confidence_shock[occurrence_index],
                use_off_def_split,
            )
        off_pre = off_ratings[player_index]
        def_pre = def_ratings[player_index]
        pred_off_score = _score_exact_local(
            feature_ids,
            coefficients,
            off_pre + team_entity_value,
            team_off_rating,
            opponent_def_rating - league_def_level,
            extra_values,
            occurrence_index,
            item,
            intercept,
            reference_rating,
            teammate_col,
            side_teammate,
            opp_ctx_col,
            side_opp_ctx,
            opp_ctx2_col,
            side_opp_ctx2,
        )
        pred_off = _prediction_from_score_local(
            pred_off_score,
            target_model_id,
            min_prediction,
            max_prediction,
            zero_inflated_probability,
        )
        loss_w = loss_weights[occurrence_index]
        if loss_w > 0.0:
            y = performance[occurrence_index]
            if loss_id == LOSS_WEIGHTED_MSE:
                err = pred_off - y
                if use_direct_mse_sum:
                    direct_mse_sum += loss_w * err * err
                else:
                    row_losses[kept_pos] = loss_w * err * err
                    kept_pos += 1
            elif loss_id == LOSS_BINOMIAL:
                p = pred_off
                if p < _PROBABILITY_EPSILON:
                    p = _PROBABILITY_EPSILON
                elif p > 1.0 - _PROBABILITY_EPSILON:
                    p = 1.0 - _PROBABILITY_EPSILON
                row_losses[kept_pos] = (loss_w * y) * math.log(p) + (loss_w * (1.0 - y)) * math.log(
                    1.0 - p
                )
                kept_pos += 1
            else:
                rate = pred_off if pred_off > _PROBABILITY_EPSILON else _PROBABILITY_EPSILON
                if y > 0.0:
                    row_losses[kept_pos] = (
                        loss_w * 2.0 * (y * math.log(y) - y * math.log(rate) - y + rate)
                    )
                else:
                    row_losses[kept_pos] = loss_w * 2.0 * rate
                kept_pos += 1

        off_score = (
            pred_off_score
            if arithmetic_log_step
            and target_model_id == 1
            and math.isnan(min_prediction)
            and math.isnan(max_prediction)
            else math.nan
        )
        if defense_prediction_uses_observed_team_mixture:
            if shared_defense_credit:
                pred_def = shared_observed_prediction
            else:
                pred_def = _opponent_observed_response_local(
                    feature_ids,
                    coefficients,
                    off_ratings,
                    player_indices,
                    opponent_off_rating,
                    def_pre,
                    extra_values,
                    defense_context_weight,
                    side_starts[opponent_side],
                    side_lengths[opponent_side],
                    defense_intercept,
                    reference_rating,
                    target_model_id,
                    min_prediction,
                    max_prediction,
                    zero_inflated_probability,
                    teammate_col,
                    opp_teammate,
                    opp_ctx_col,
                    opp_ctx,
                    opp_ctx2_col,
                    opp_ctx2,
                )
        elif defense_opponent_context:
            if shared_defense_credit:
                pred_def = shared_opponent_context_prediction
            else:
                pred_def = _opponent_context_local(
                    feature_ids,
                    coefficients,
                    opponent_off_rating if defense_prediction_uses_opponent_role else def_pre,
                    opponent_off_rating
                    if defense_prediction_uses_opponent_role
                    else team_def_rating,
                    def_pre if defense_prediction_uses_opponent_role else opponent_off_rating,
                    extra_values,
                    defense_context_weight,
                    side_starts[opponent_side],
                    side_lengths[opponent_side],
                    defense_intercept,
                    reference_rating,
                    target_model_id,
                    min_prediction,
                    max_prediction,
                    zero_inflated_probability,
                    teammate_col,
                    opp_teammate,
                    opp_ctx_col,
                    opp_ctx,
                    opp_ctx2_col,
                    opp_ctx2,
                )
        elif defense_prediction_uses_team_mixture:
            pred_def = shared_prediction
        elif (
            not use_off_def_split
            and not math.isnan(team_defense_performance)
            and performance_valid[occurrence_index]
        ):
            pred_def = pred_off
        else:
            def_score = _score_exact_local(
                feature_ids,
                coefficients,
                opponent_off_rating
                if defense_prediction_uses_opponent_role
                else (team_def_rating if shared_defense_credit else def_pre),
                opponent_off_rating if defense_prediction_uses_opponent_role else team_def_rating,
                ((team_def_rating if shared_defense_credit else def_pre) - league_def_level)
                if defense_prediction_uses_opponent_role
                else opponent_off_rating - league_off_level,
                extra_values,
                occurrence_index,
                item,
                defense_intercept,
                reference_rating,
                teammate_col,
                side_teammate,
                opp_ctx_col,
                side_opp_ctx,
                opp_ctx2_col,
                side_opp_ctx2,
            )
            pred_def = _prediction_from_score_local(
                def_score,
                target_model_id,
                min_prediction,
                max_prediction,
                zero_inflated_probability,
            )

        off_change = 0.0
        off_step = 0.0
        off_confidence_weight = 0.0
        if performance_valid[occurrence_index]:
            mult_off = _offense_update_multiplier_local(
                off_confidence[player_index],
                offense_update_prior_strength[occurrence_index],
                rating_change_multiplier_offense,
                min_rating_change_multiplier_ratio,
                confidence_value_denom,
                confidence_weight,
            )
            off_step = _newcomer_step_local(
                _offense_step_local(
                    mult_off,
                    participation_weight[occurrence_index],
                    off_confidence[player_index],
                    offense_update_prior_strength[occurrence_index],
                    arithmetic_log_step,
                ),
                entry_uncertainty[player_index],
                rating_change_multiplier_offense * off_entry_weight[player_index],
            )
            exp_val = offense_update_prediction_exponent[occurrence_index]
            upd_target = (
                performance[occurrence_index]
                if exp_val == 0.0
                else performance[occurrence_index] * pred_off**exp_val
            )
            off_change = _rating_step_local(
                upd_target,
                pred_off,
                target_model_id,
                zero_inflated_probability,
                off_step,
                arithmetic_log_step,
                off_score,
            )
            if (
                math.isfinite(participation_weight[occurrence_index])
                and participation_weight[occurrence_index] > 0.0
            ):
                off_confidence_weight = participation_weight[occurrence_index]
            if has_prior_labels:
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
                mult_def = _applied_multiplier_local(
                    def_confidence[player_index],
                    rating_change_multiplier_defense,
                    min_rating_change_multiplier_ratio,
                    confidence_value_denom,
                    confidence_weight,
                )
                def_step = min(mult_def * defense_weight[occurrence_index], 1.0)
                def_change = _rating_step_local(
                    def_perf,
                    pred_def,
                    target_model_id,
                    zero_inflated_probability,
                    def_step,
                    arithmetic_log_step,
                    math.nan if use_off_def_split else off_score,
                )
                if defense_weight[occurrence_index] > 0.0:
                    def_confidence_weight = defense_weight[occurrence_index]

        side_pred_off[item] = pred_off
        side_pred_def[item] = pred_def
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

    return pending_position, kept_pos, direct_mse_sum


@njit(cache=True, nogil=True)
def _run_replayed_loss_kernel(
    feature_ids: np.ndarray,
    coefficients: np.ndarray,
    intercept: float,
    defense_intercept: float,
    reference_rating: float,
    target_model_id: int,
    min_prediction: float,
    max_prediction: float,
    zero_inflated_probability: float,
    loss_id: int,
    use_direct_mse_sum: bool,
    loss_weights: np.ndarray,
    total_loss_weight: float,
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
    frozen_off_ratings: np.ndarray,
    frozen_def_ratings: np.ndarray,
    frozen_off_last_day: np.ndarray,
    frozen_def_last_day: np.ndarray,
    frozen_prior_stats: np.ndarray,
    frozen_experience_offsets: np.ndarray,
    frozen_defense_experience_offsets: np.ndarray,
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
    defense_opponent_context: bool,
    defense_context_weight: np.ndarray,
    defense_prediction_uses_observed_team_mixture: bool,
    league_side_team: np.ndarray,
    league_off_values: np.ndarray,
    league_def_values: np.ndarray,
    teammate_rate: bool,
    team_rate: bool,
    team_budget_rate: bool,
    defense_team_entity_rating_scale: float,
    opponent_context_side_team: np.ndarray,
    opponent_context_values: np.ndarray,
    opponent_context_weights: np.ndarray,
    opponent_context_periods: np.ndarray,
    opponent_context_prior_strength: float,
    opponent_context_max_weight: float,
    opponent_context_retention: float,
    opponent_context_state_column: int,
    opponent_context_column: int,
    opponent_context_secondary_column: int,
    opponent_context_secondary_weight: float,
    opponent_context2_side_team: np.ndarray,
    opponent_context2_values: np.ndarray,
    opponent_context2_weights: np.ndarray,
    opponent_context2_periods: np.ndarray,
    opponent_context2_prior_strength: float,
    opponent_context2_max_weight: float,
    opponent_context2_retention: float,
    opponent_context2_state_column: int,
    opponent_context2_column: int,
    rating_reversion_team_shrink: float,
    start_experience_split: bool,
    # Pre-allocated small scratch buffers:
    pending_player_indices: np.ndarray,
    pending_pre_off: np.ndarray,
    pending_off_changes: np.ndarray,
    pending_def_changes: np.ndarray,
    pending_off_steps: np.ndarray,
    pending_def_steps: np.ndarray,
    pending_off_confidence_weights: np.ndarray,
    pending_def_confidence_weights: np.ndarray,
    pending_day_numbers: np.ndarray,
    pending_side_indices: np.ndarray,
    pending_team_ids: np.ndarray,
    pending_team_changes: np.ndarray,
    pending_team_weights: np.ndarray,
    pending_defense_team_ids: np.ndarray,
    pending_defense_team_changes: np.ndarray,
    pending_defense_team_weights: np.ndarray,
    pending_context_team_ids: np.ndarray,
    pending_context_team_changes: np.ndarray,
    pending_context_team_weights: np.ndarray,
    pending_context2_team_ids: np.ndarray,
    pending_context2_team_changes: np.ndarray,
    pending_context2_team_weights: np.ndarray,
    league_pending_team: np.ndarray,
    league_pending_off: np.ndarray,
    league_pending_def: np.ndarray,
    cached_offense_start_ratings: np.ndarray,
    cached_defense_start_ratings: np.ndarray,
    population_off_sums: np.ndarray,
    population_off_counts: np.ndarray,
    population_def_sums: np.ndarray,
    population_def_counts: np.ndarray,
    side1_pred_off: np.ndarray,
    side1_pred_def: np.ndarray,
    side2_pred_off: np.ndarray,
    side2_pred_def: np.ndarray,
    side1_teammate: np.ndarray,
    side2_teammate: np.ndarray,
    side1_opp_ctx: np.ndarray,
    side2_opp_ctx: np.ndarray,
    side1_opp_ctx2: np.ndarray,
    side2_opp_ctx2: np.ndarray,
    row_losses: np.ndarray,
    current_league_pool: tuple | None = None,
) -> tuple[int, float]:
    n_matches = match_day_numbers.shape[0]
    if current_league_pool is not None:
        (
            row_league_indices,
            _league_start_ratings,
            _league_defense_start_ratings,
            frozen_player_league_indices,
        ) = current_league_pool
    use_league_level = league_side_team.shape[0] > 0
    league_off_sum = 0.0
    league_def_sum = 0.0
    league_count = 0
    for league_team in range(league_off_values.shape[0]):
        if not math.isnan(league_off_values[league_team]):
            league_off_sum += league_off_values[league_team]
            league_def_sum += league_def_values[league_team]
            league_count += 1
    league_pending_count = 0
    rating_update_graph = _new_rating_update_graph(
        off_ratings.shape[0],
        rating_update_propagation_strength,
        rating_update_relation_mode_id,
    )
    pending_position = 0
    pending_occ_start = 0
    last_update_index = -1
    pending_team_count = 0
    pending_defense_team_count = 0
    pending_context_team_count = 0
    pending_context2_team_count = 0
    has_ctx2 = opponent_context2_state_column >= 0
    has_team_entity = side_team_entity.shape[0] > 0
    has_def_team_entity = defense_side_team_entity.shape[0] > 0
    has_pop_anchor = population_anchor.shape[0] > 0
    has_league_prop = side_league_indices.shape[0] > 0 and rating_update_propagation_strength != 0.0
    has_prior_labels = start_prior_label_sums.shape[0] > 0 or start_prior_label_games > 0
    fast_player_update = (
        rating_update_graph.shape[0] == 0
        and rating_update_propagation_strength == 0.0
        and rating_update_relation_mode_id == 0
        and start_prior_gain_ratios.shape[0] == 0
        and start_experience_offsets.shape[1] == 0
        and start_defense_experience_offsets.shape[1] == 0
        and start_prior_label_games <= 0
        and not start_experience_split
    )
    has_prior_stats_arr = start_prior_stats.shape[0] > 0
    has_exp_offsets_arr = start_experience_offsets.shape[1] > 0
    has_def_exp_offsets_arr = start_defense_experience_offsets.shape[1] > 0
    cached_start_day = -1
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
    every_match_reverts = (
        offense_game_retention < 1.0
        or offense_population_game_retention < 1.0
        or offense_anchor_game_retention < 1.0
    )
    every_row_reads_pool = (
        rating_reversion_population_anchor == _REVERSION_ANCHOR_POPULATION
        or rating_reversion_team_shrink > 0.0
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
    kept_pos = 0
    direct_mse_sum = 0.0

    for match_index in range(n_matches):
        update_index = match_update_indices[match_index]
        if last_update_index != -1 and update_index != last_update_index:
            if (
                match_day_numbers[match_index] == cached_start_day
                and start_pool_day != cached_start_day
            ):
                _freeze_day_pool_ratings(
                    _day_pool_entities(
                        match_index,
                        match_day_numbers,
                        side_starts,
                        side_lengths,
                        player_indices,
                        no_leagues,
                        player_league_indices,
                        pool_members,
                        off_last_day,
                        def_last_day,
                        use_off_def_split,
                        every_row_reads_pool,
                        rating_reversion_team_shrink > 0.0,
                    ),
                    off_ratings,
                    def_ratings,
                    off_last_day,
                    def_last_day,
                    use_off_def_split,
                    frozen_off_ratings,
                    frozen_def_ratings,
                    frozen_off_last_day,
                    frozen_def_last_day,
                )
                if has_prior_stats_arr:
                    frozen_prior_stats[:, :] = start_prior_stats
                if has_exp_offsets_arr:
                    frozen_experience_offsets[:, :] = start_experience_offsets
                if has_def_exp_offsets_arr:
                    frozen_defense_experience_offsets[:, :] = start_defense_experience_offsets
                start_pool_day = cached_start_day
            if has_league_prop:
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
            if fast_player_update:
                for u_idx in range(pending_position):
                    st_idx = pending_player_indices[u_idx]
                    u_day = pending_day_numbers[u_idx]
                    ocw = pending_off_confidence_weights[u_idx]
                    if ocw > 0.0:
                        if off_last_day[st_idx] < 0:
                            o_days = 0.0
                        else:
                            o_days = float(u_day - off_last_day[st_idx])
                        o_conf = (
                            -min(o_days, confidence_max_days) * confidence_days_ago_multiplier
                            + off_confidence[st_idx]
                            + ocw
                        )
                        off_confidence[st_idx] = max(0.0, min(o_conf, confidence_max_sum))
                        off_last_day[st_idx] = u_day
                        off_entry_weight[st_idx] += ocw
                    off_ratings[st_idx] += pending_off_changes[u_idx]
                    off_games[st_idx] += 1.0
                    if use_off_def_split:
                        dcw = pending_def_confidence_weights[u_idx]
                        if dcw > 0.0:
                            if def_last_day[st_idx] < 0:
                                d_days = 0.0
                            else:
                                d_days = float(u_day - def_last_day[st_idx])
                            d_conf = (
                                -min(d_days, confidence_max_days) * confidence_days_ago_multiplier
                                + def_confidence[st_idx]
                                + dcw
                            )
                            def_confidence[st_idx] = max(0.0, min(d_conf, confidence_max_sum))
                            def_last_day[st_idx] = u_day
                        def_ratings[st_idx] += pending_def_changes[u_idx]
                        def_games[st_idx] += 1.0
                    if current_league_pool is not None and (
                        ocw > 0.0
                        or (use_off_def_split and pending_def_confidence_weights[u_idx] > 0.0)
                    ):
                        new_li = row_league_indices[pending_occ_start + u_idx]
                        if new_li >= 0:
                            player_league_indices[st_idx] = new_li
                            if (
                                off_last_day[st_idx] >= 0
                                and start_population_first_days[new_li + 1] < 0
                            ):
                                start_population_first_days[new_li + 1] = u_day
                            if (
                                use_off_def_split
                                and def_last_day[st_idx] >= 0
                                and start_defense_population_first_days[new_li + 1] < 0
                            ):
                                start_defense_population_first_days[new_li + 1] = u_day
            else:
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
            if has_prior_labels:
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
            if pending_team_count > 0:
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
            if pending_defense_team_count > 0:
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
            if pending_context_team_count > 0:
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
            if pending_context2_team_count > 0:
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
            if league_pending_count > 0:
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
            if has_pop_anchor and match_day_numbers[match_index] != cached_start_day:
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
                if has_prior_stats_arr:
                    frozen_prior_stats[:, :] = start_prior_stats
                if has_exp_offsets_arr:
                    frozen_experience_offsets[:, :] = start_experience_offsets
                if has_def_exp_offsets_arr:
                    frozen_defense_experience_offsets[:, :] = start_defense_experience_offsets
                _sync_league_members(
                    pool_members,
                    frozen_player_league_indices,
                    player_league_indices,
                    player_indices,
                    pool_synced_row,
                    side_starts[side1],
                )
                pool_synced_row = pending_occ_start if pending_position > 0 else side_starts[side1]
                _freeze_day_pool_ratings(
                    _day_pool_entities(
                        match_index,
                        match_day_numbers,
                        side_starts,
                        side_lengths,
                        player_indices,
                        row_league_indices,
                        player_league_indices,
                        pool_members,
                        off_last_day,
                        def_last_day,
                        use_off_def_split,
                        every_row_reads_pool,
                        False,
                    ),
                    off_ratings,
                    def_ratings,
                    off_last_day,
                    def_last_day,
                    use_off_def_split,
                    frozen_off_ratings,
                    frozen_def_ratings,
                    frozen_off_last_day,
                    frozen_def_last_day,
                )
                start_pool_day = day_number
            cached_start_day = day_number
        if every_match_reverts or _match_starts_or_reverts(
            match_index,
            side_starts,
            side_lengths,
            player_indices,
            rating_reversion_period,
            reversion_current_period,
            off_last_day,
            def_last_day,
            use_off_def_split,
        ):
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
        else:
            for side in (side1, side2):
                _count_period_ratings(
                    side,
                    side_starts,
                    side_lengths,
                    player_indices,
                    rating_reversion_count,
                    off_ratings,
                    def_ratings,
                    reversion_current_period_count,
                    reversion_current_period_off_rating_sum,
                    reversion_current_period_def_rating_sum,
                )

        if teammate_feature_column >= 0:
            _fill_teammate_feature_local(
                side1,
                day_number,
                side_starts,
                side_lengths,
                player_indices,
                projected_participation_weight,
                off_ratings,
                side1_teammate,
                teammate_population,
                teammate_log,
                league_weight,
                teammate_rate,
            )
            _fill_teammate_feature_local(
                side2,
                day_number,
                side_starts,
                side_lengths,
                player_indices,
                projected_participation_weight,
                off_ratings,
                side2_teammate,
                teammate_population,
                teammate_log,
                league_weight,
                teammate_rate,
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
        side1_team_value = 0.0
        side2_team_value = 0.0
        if has_team_entity:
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
        if has_def_team_entity:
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
            _fill_opponent_context_feature_local(
                side1,
                side_starts,
                side_lengths,
                projected_participation_weight,
                extra_values,
                side1_opp_ctx,
                opponent_context_column,
                side2_context_state,
                opponent_context_secondary_column,
                opponent_context_secondary_weight,
            )
            _fill_opponent_context_feature_local(
                side2,
                side_starts,
                side_lengths,
                projected_participation_weight,
                extra_values,
                side2_opp_ctx,
                opponent_context_column,
                side1_context_state,
                opponent_context_secondary_column,
                opponent_context_secondary_weight,
            )

        if has_ctx2:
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
            _fill_opponent_context_feature_local(
                side1,
                side_starts,
                side_lengths,
                projected_participation_weight,
                extra_values,
                side1_opp_ctx2,
                opponent_context2_column,
                side2_context2_state,
                0,
                0.0,
            )
            _fill_opponent_context_feature_local(
                side2,
                side_starts,
                side_lengths,
                projected_participation_weight,
                extra_values,
                side2_opp_ctx2,
                opponent_context2_column,
                side1_context2_state,
                0,
                0.0,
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
            side1_off_rating = _side_budget_team_rating_local(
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
                teammate_feature_column,
                side1_teammate,
                opponent_context_state_column,
                side1_opp_ctx,
                opponent_context2_state_column,
                side1_opp_ctx2,
            )
            side2_off_rating = _side_budget_team_rating_local(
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
                teammate_feature_column,
                side2_teammate,
                opponent_context_state_column,
                side2_opp_ctx,
                opponent_context2_state_column,
                side2_opp_ctx2,
            )

        if has_pop_anchor:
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
            side1, side_starts, side_lengths, performance, performance_valid, participation_weight
        )
        side2_off_perf = _side_weighted_performance(
            side2, side_starts, side_lengths, performance, performance_valid, participation_weight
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
                side1, side_starts, side_lengths, defense_performance_valid, defense_weight
            )
            side2_complete_def = _side_has_complete_valid_values(
                side2, side_starts, side_lengths, defense_performance_valid, defense_weight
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
        pending_position, kept_pos, direct_mse_sum = _queue_side_loss_updates(
            side1,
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
            loss_id,
            use_direct_mse_sum,
            side_starts,
            side_lengths,
            player_indices,
            performance,
            performance_valid,
            participation_weight,
            loss_weights,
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
            side1_pred_off,
            side1_pred_def,
            defense_opponent_context,
            defense_context_weight,
            defense_prediction_uses_observed_team_mixture,
            side1_team_value,
            league_off_level,
            league_def_level,
            teammate_feature_column,
            side1_teammate,
            side2_teammate,
            opponent_context_state_column,
            side1_opp_ctx,
            side2_opp_ctx,
            opponent_context2_state_column,
            side1_opp_ctx2,
            side2_opp_ctx2,
            row_losses,
            kept_pos,
            direct_mse_sum,
        )
        side2_pending_start = pending_position
        pending_position, kept_pos, direct_mse_sum = _queue_side_loss_updates(
            side2,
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
            loss_id,
            use_direct_mse_sum,
            side_starts,
            side_lengths,
            player_indices,
            performance,
            performance_valid,
            participation_weight,
            loss_weights,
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
            side2_pred_off,
            side2_pred_def,
            defense_opponent_context,
            defense_context_weight,
            defense_prediction_uses_observed_team_mixture,
            side2_team_value,
            league_off_level,
            league_def_level,
            teammate_feature_column,
            side2_teammate,
            side1_teammate,
            opponent_context_state_column,
            side2_opp_ctx,
            side1_opp_ctx,
            opponent_context2_state_column,
            side2_opp_ctx2,
            side1_opp_ctx2,
            row_losses,
            kept_pos,
            direct_mse_sum,
        )

        if has_team_entity:
            for team_side, side_off_buf in ((side1, side1_pred_off), (side2, side2_pred_off)):
                team, team_change, team_weight = _team_entity_side_change(
                    team_side,
                    0,
                    side_starts,
                    side_lengths,
                    side_team_entity,
                    performance,
                    performance_valid,
                    participation_weight,
                    side_off_buf,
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

        if has_def_team_entity:
            for team_side, side_def_buf, team_def_perf, team_def_mean in (
                (side1, side1_pred_def, side1_def_perf, side1_def_mean),
                (side2, side2_pred_def, side2_def_perf, side2_def_mean),
            ):
                team, team_change, team_weight = _defense_team_entity_side_change(
                    team_side,
                    0,
                    side_starts,
                    side_lengths,
                    defense_side_team_entity,
                    defense_performance,
                    defense_performance_valid,
                    defense_weight,
                    team_def_perf,
                    team_def_mean,
                    side_def_buf,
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
            for context_side, context_opponent, side_off_buf in (
                (side1, side2, side1_pred_off),
                (side2, side1, side2_pred_off),
            ):
                team, team_change, team_weight = _opponent_context_side_change(
                    context_side,
                    context_opponent,
                    0,
                    side_starts,
                    side_lengths,
                    opponent_context_side_team,
                    performance,
                    performance_valid,
                    participation_weight,
                    extra_values,
                    opponent_context_column,
                    side_off_buf,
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

        if has_ctx2:
            for context_side, context_opponent, side_off_buf in (
                (side1, side2, side1_pred_off),
                (side2, side1, side2_pred_off),
            ):
                team, team_change, team_weight = _opponent_context_side_change(
                    context_side,
                    context_opponent,
                    0,
                    side_starts,
                    side_lengths,
                    opponent_context2_side_team,
                    performance,
                    performance_valid,
                    participation_weight,
                    extra_values,
                    opponent_context2_column,
                    side_off_buf,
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

        if has_league_prop:
            pending_side_indices[side1_pending_start:side2_pending_start] = side1
            pending_side_indices[side2_pending_start:pending_position] = side2
        if last_update_index == -1:
            last_update_index = update_index

    return kept_pos, direct_mse_sum


def _max_group_bounds(
    side_lengths: np.ndarray, match_update_indices: np.ndarray
) -> tuple[int, int, int]:
    """Maximum rows per update group, max matches per update group, and max side length."""
    n_matches = int(match_update_indices.shape[0])
    if n_matches == 0:
        return 1, 1, 1
    max_side = int(np.max(side_lengths)) if side_lengths.size else 1
    max_rows = 1
    max_group_matches = 1
    cur_rows = 0
    cur_matches = 0
    last_u = int(match_update_indices[0])
    for m in range(n_matches):
        u = int(match_update_indices[m])
        if u != last_u:
            if cur_rows > max_rows:
                max_rows = cur_rows
            if cur_matches > max_group_matches:
                max_group_matches = cur_matches
            cur_rows = 0
            cur_matches = 0
            last_u = u
        cur_rows += int(side_lengths[2 * m]) + int(side_lengths[2 * m + 1])
        cur_matches += 1
    if cur_rows > max_rows:
        max_rows = cur_rows
    if cur_matches > max_group_matches:
        max_group_matches = cur_matches
    return max(1, max_rows), max(1, max_group_matches), max(1, max_side)


@dataclass
class ReplayedLossScratch:
    """Per-worker reusable mutable state and small scratch arrays."""

    off_ratings: np.ndarray
    def_ratings: np.ndarray
    off_confidence: np.ndarray
    def_confidence: np.ndarray
    off_games: np.ndarray
    off_entry_weight: np.ndarray
    def_games: np.ndarray
    off_last_day: np.ndarray
    def_last_day: np.ndarray
    reversion_current_period: np.ndarray
    reversion_current_period_count: np.ndarray
    reversion_current_period_off_rating_sum: np.ndarray
    reversion_current_period_def_rating_sum: np.ndarray
    reversion_completed_period_count: np.ndarray
    reversion_history_cursor: np.ndarray
    reversion_history_off_rating: np.ndarray
    reversion_history_def_rating: np.ndarray
    reversion_history_count: np.ndarray
    start_prior_stats: np.ndarray
    start_prior_label_sums: np.ndarray
    start_population_first_days: np.ndarray
    start_experience_offsets: np.ndarray
    start_defense_population_first_days: np.ndarray
    start_defense_experience_offsets: np.ndarray
    frozen_off_ratings: np.ndarray
    frozen_def_ratings: np.ndarray
    frozen_off_last_day: np.ndarray
    frozen_def_last_day: np.ndarray
    frozen_prior_stats: np.ndarray
    frozen_experience_offsets: np.ndarray
    frozen_defense_experience_offsets: np.ndarray
    player_league_indices: np.ndarray
    frozen_player_league_indices: np.ndarray
    player_current_league: np.ndarray
    population_anchor: np.ndarray
    teammate_population: np.ndarray
    off_start_values: np.ndarray
    def_start_values: np.ndarray
    team_entity_values: np.ndarray
    team_entity_weights: np.ndarray
    team_entity_periods: np.ndarray
    defense_team_entity_values: np.ndarray
    defense_team_entity_weights: np.ndarray
    defense_team_entity_periods: np.ndarray
    league_off_values: np.ndarray
    league_def_values: np.ndarray
    opponent_context_values: np.ndarray
    opponent_context_weights: np.ndarray
    opponent_context_periods: np.ndarray
    opponent_context2_values: np.ndarray
    opponent_context2_weights: np.ndarray
    opponent_context2_periods: np.ndarray
    pending_player_indices: np.ndarray
    pending_pre_off: np.ndarray
    pending_off_changes: np.ndarray
    pending_def_changes: np.ndarray
    pending_off_steps: np.ndarray
    pending_def_steps: np.ndarray
    pending_off_confidence_weights: np.ndarray
    pending_def_confidence_weights: np.ndarray
    pending_day_numbers: np.ndarray
    pending_side_indices: np.ndarray
    pending_team_ids: np.ndarray
    pending_team_changes: np.ndarray
    pending_team_weights: np.ndarray
    pending_defense_team_ids: np.ndarray
    pending_defense_team_changes: np.ndarray
    pending_defense_team_weights: np.ndarray
    pending_context_team_ids: np.ndarray
    pending_context_team_changes: np.ndarray
    pending_context_team_weights: np.ndarray
    pending_context2_team_ids: np.ndarray
    pending_context2_team_changes: np.ndarray
    pending_context2_team_weights: np.ndarray
    league_pending_team: np.ndarray
    league_pending_off: np.ndarray
    league_pending_def: np.ndarray
    cached_offense_start_ratings: np.ndarray
    cached_defense_start_ratings: np.ndarray
    population_off_sums: np.ndarray
    population_off_counts: np.ndarray
    population_def_sums: np.ndarray
    population_def_counts: np.ndarray
    side1_pred_off: np.ndarray
    side1_pred_def: np.ndarray
    side2_pred_off: np.ndarray
    side2_pred_def: np.ndarray
    side1_teammate: np.ndarray
    side2_teammate: np.ndarray
    side1_opp_ctx: np.ndarray
    side2_opp_ctx: np.ndarray
    side1_opp_ctx2: np.ndarray
    side2_opp_ctx2: np.ndarray
    row_losses: np.ndarray


@dataclass
class VectorizedLossScratch:
    """Per-worker reusable C-contiguous scratch arrays for lockstep K-lane replays."""

    k: int
    off_ratings: np.ndarray
    def_ratings: np.ndarray
    frozen_off_ratings: np.ndarray
    frozen_def_ratings: np.ndarray
    off_last_day: np.ndarray
    def_last_day: np.ndarray
    frozen_off_last_day: np.ndarray
    frozen_def_last_day: np.ndarray
    player_league_indices: np.ndarray
    frozen_player_league_indices: np.ndarray
    start_pop_first_days: np.ndarray
    start_def_pop_first_days: np.ndarray
    cached_off_starts: np.ndarray
    cached_def_starts: np.ndarray
    pop_off_sums: np.ndarray
    pop_off_counts: np.ndarray
    pop_def_sums: np.ndarray
    pop_def_counts: np.ndarray
    rev_cur_period: np.ndarray
    rev_cur_count: np.ndarray
    rev_cur_off_sum: np.ndarray
    rev_cur_def_sum: np.ndarray
    rev_hist_cursor: np.ndarray
    rev_hist_count: np.ndarray
    rev_hist_off: np.ndarray
    rev_hist_def: np.ndarray
    team_entity_values: np.ndarray
    team_entity_weights: np.ndarray
    team_entity_periods: np.ndarray
    pending_player_indices: np.ndarray
    pending_off_changes: np.ndarray
    pending_def_changes: np.ndarray
    pending_off_conf_pos: np.ndarray
    pending_def_conf_pos: np.ndarray
    pending_day_numbers: np.ndarray
    pending_team_ids: np.ndarray
    pending_team_changes: np.ndarray
    pending_team_weights: np.ndarray
    side1_pred_off: np.ndarray
    side2_pred_off: np.ndarray
    side1_teammate: np.ndarray
    side2_teammate: np.ndarray
    sort_buf: np.ndarray
    row_losses: np.ndarray
    coeff_mat: np.ndarray
    intercept_vec: np.ndarray
    defense_intercept_vec: np.ndarray


class ReplayedLossContext:
    """Immutable prepared context for repeated bit-exact zero-allocation scalar-loss replays."""

    def __init__(
        self,
        *,
        feature_ids: np.ndarray,
        feature_centers: np.ndarray,
        defense_center_gaps: np.ndarray | None,
        reference_rating: float,
        target_model_id: int,
        min_prediction: float,
        max_prediction: float,
        zero_inflated_probability: float,
        loss_id: int,
        loss_weights: np.ndarray,
        total_loss_weight: float,
        n_kept: int,
        n_players: int,
        state_size: int,
        reversion_lookback: int,
        offense_start_rating: float,
        defense_start_rating: float,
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
        init_start_prior_stats: np.ndarray,
        start_prior_label_games: int,
        start_prior_label_sums_shape: tuple[int, ...],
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
        rating_reversion_period: np.ndarray,
        rating_reversion_count: np.ndarray,
        rating_transition_code: np.ndarray,
        rating_transition_off_shifts: np.ndarray,
        rating_transition_def_shifts: np.ndarray,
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
        init_start_population_first_days: np.ndarray,
        init_start_experience_offsets: np.ndarray,
        start_max_days_ago_league_entities: int,
        default_defense_start_rating: float,
        start_defense_use_league_quantile: bool,
        start_defense_league_quantile: float,
        start_defense_mean_scale: float,
        init_start_defense_population_first_days: np.ndarray,
        init_start_defense_experience_offsets: np.ndarray,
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
        init_player_current_league: np.ndarray,
        init_population_anchor: np.ndarray,
        teammate_feature_column: int,
        init_teammate_population: np.ndarray,
        teammate_log: bool,
        league_weight: np.ndarray,
        off_start_values_len: int,
        def_start_values_len: int,
        side_team_entity: np.ndarray,
        team_entity_len: int,
        team_entity_prior_strength: float,
        team_entity_max_weight: float,
        team_entity_retention: float,
        defense_side_team_entity: np.ndarray,
        defense_team_entity_len: int,
        defense_team_entity_prior_strength: float,
        defense_team_entity_max_weight: float,
        defense_team_entity_retention: float,
        defense_opponent_context: bool,
        defense_context_weight: np.ndarray,
        defense_prediction_uses_observed_team_mixture: bool,
        league_side_team: np.ndarray,
        league_values_len: int,
        teammate_rate: bool,
        team_rate: bool,
        defense_team_entity_rating_scale_enabled: bool,
        opponent_context_side_team: np.ndarray,
        opponent_context_len: int,
        opponent_context_prior_strength: float,
        opponent_context_max_weight: float,
        opponent_context_retention: float,
        opponent_context_state_column: int,
        opponent_context_column: int,
        opponent_context_secondary_column: int,
        opponent_context_secondary_weight: float,
        opponent_context2_side_team: np.ndarray,
        opponent_context2_len: int,
        opponent_context2_prior_strength: float,
        opponent_context2_max_weight: float,
        opponent_context2_retention: float,
        opponent_context2_state_column: int,
        opponent_context2_column: int,
        rating_reversion_team_shrink: float,
        start_experience_split: bool,
        team_budget_rate: bool = False,
        row_league_indices: np.ndarray | None = None,
        league_start_ratings: np.ndarray | None = None,
        league_defense_start_ratings: np.ndarray | None = None,
    ) -> None:
        self.feature_ids = np.asarray(feature_ids, dtype=np.int64)
        self.feature_centers = np.asarray(feature_centers, dtype=np.float64)
        self.defense_center_gaps = (
            None
            if defense_center_gaps is None or not defense_center_gaps.size
            else np.asarray(defense_center_gaps, dtype=np.float64)
        )
        self.reference_rating = float(reference_rating)
        self.target_model_id = int(target_model_id)
        self.min_prediction = float(min_prediction)
        self.max_prediction = float(max_prediction)
        self.zero_inflated_probability = float(zero_inflated_probability)
        self.loss_id = int(loss_id)
        self.loss_weights = loss_weights
        self.total_loss_weight = float(total_loss_weight)
        self.n_kept = int(n_kept)
        self.n_players = int(n_players)
        self.state_size = int(state_size)
        self.reversion_lookback = int(reversion_lookback)
        self.offense_start_rating = float(offense_start_rating)
        self.defense_start_rating = float(defense_start_rating)
        self.side_starts = side_starts
        self.side_lengths = side_lengths
        self.match_day_numbers = match_day_numbers
        self.match_update_indices = match_update_indices
        self.player_indices = player_indices
        self.player_league_indices = player_league_indices
        self.player_start_ratings = player_start_ratings
        self.player_defense_start_ratings = player_defense_start_ratings
        self.player_start_priors = player_start_priors
        self.start_prior_gain_ratios = start_prior_gain_ratios
        self.init_start_prior_stats = init_start_prior_stats
        self.start_prior_label_games = int(start_prior_label_games)
        self.start_prior_label_sums_shape = start_prior_label_sums_shape
        self.performance = performance
        self.performance_valid = performance_valid
        self.participation_weight = participation_weight
        self.offense_update_prior_strength = offense_update_prior_strength
        self.offense_update_prediction_exponent = offense_update_prediction_exponent
        self.projected_participation_weight = projected_participation_weight
        self.projected_defense_weight = projected_defense_weight
        self.defense_weight = defense_weight
        self.defense_performance = defense_performance
        self.defense_performance_valid = defense_performance_valid
        self.extra_values = extra_values
        self.confidence_shock = confidence_shock
        self.rating_reversion_period = rating_reversion_period
        self.rating_reversion_count = rating_reversion_count
        self.rating_transition_code = rating_transition_code
        self.rating_transition_off_shifts = rating_transition_off_shifts
        self.rating_transition_def_shifts = rating_transition_def_shifts
        self.rating_reversion_retention = float(rating_reversion_retention)
        self.rating_reversion_defense_retention = float(rating_reversion_defense_retention)
        self.offense_game_retention = float(offense_game_retention)
        self.offense_population_game_retention = float(offense_population_game_retention)
        self.offense_anchor_game_retention = float(offense_anchor_game_retention)
        self.rating_reversion_min_periods = int(rating_reversion_min_periods)
        self.rating_reversion_min_count = float(rating_reversion_min_count)
        self.rating_reversion_population_anchor = int(rating_reversion_population_anchor)
        self.use_off_def_split = bool(use_off_def_split)
        self.shared_defense_credit = bool(shared_defense_credit)
        self.defense_prediction_uses_opponent_role = bool(defense_prediction_uses_opponent_role)
        self.defense_prediction_uses_team_mixture = bool(defense_prediction_uses_team_mixture)
        self.use_projected_participation_weight = bool(use_projected_participation_weight)
        self.rating_change_multiplier_offense = float(rating_change_multiplier_offense)
        self.rating_change_multiplier_defense = float(rating_change_multiplier_defense)
        self.min_rating_change_multiplier_ratio = float(min_rating_change_multiplier_ratio)
        self.arithmetic_log_step = bool(arithmetic_log_step)
        self.entry_uncertainty = entry_uncertainty
        self.confidence_value_denom = float(confidence_value_denom)
        self.confidence_weight = float(confidence_weight)
        self.confidence_max_days = float(confidence_max_days)
        self.confidence_days_ago_multiplier = float(confidence_days_ago_multiplier)
        self.confidence_max_sum = float(confidence_max_sum)
        self.default_start_rating = float(default_start_rating)
        self.start_use_league_quantile = bool(start_use_league_quantile)
        self.start_league_quantile = float(start_league_quantile)
        self.start_mean_scale = float(start_mean_scale)
        self.init_start_population_first_days = init_start_population_first_days
        self.init_start_experience_offsets = init_start_experience_offsets
        self.start_max_days_ago_league_entities = int(start_max_days_ago_league_entities)
        self.default_defense_start_rating = float(default_defense_start_rating)
        self.start_defense_use_league_quantile = bool(start_defense_use_league_quantile)
        self.start_defense_league_quantile = float(start_defense_league_quantile)
        self.start_defense_mean_scale = float(start_defense_mean_scale)
        self.init_start_defense_population_first_days = init_start_defense_population_first_days
        self.init_start_defense_experience_offsets = init_start_defense_experience_offsets
        self.start_defense_max_days_ago_league_entities = int(
            start_defense_max_days_ago_league_entities
        )
        self.rating_update_propagation_strength = float(rating_update_propagation_strength)
        self.rating_update_propagation_decay = float(rating_update_propagation_decay)
        self.rating_update_propagation_iterations = int(rating_update_propagation_iterations)
        self.rating_update_relation_update_rate = float(rating_update_relation_update_rate)
        self.rating_update_relation_mode_id = int(rating_update_relation_mode_id)
        self.rating_update_propagation_cross_weight_power = float(
            rating_update_propagation_cross_weight_power
        )
        self.rating_update_schedule_direct_weight = float(rating_update_schedule_direct_weight)
        self.rating_update_schedule_common_weight = float(rating_update_schedule_common_weight)
        self.rating_update_schedule_score_scale = float(rating_update_schedule_score_scale)
        self.rating_update_relation_decay_days = float(rating_update_relation_decay_days)
        self.side_league_indices = side_league_indices
        self.init_player_current_league = init_player_current_league
        self.init_population_anchor = init_population_anchor
        self.teammate_feature_column = int(teammate_feature_column)
        self.init_teammate_population = init_teammate_population
        self.teammate_log = bool(teammate_log)
        self.league_weight = league_weight
        self.off_start_values_len = int(off_start_values_len)
        self.def_start_values_len = int(def_start_values_len)
        self.side_team_entity = side_team_entity
        self.team_entity_len = int(team_entity_len)
        self.team_entity_prior_strength = float(team_entity_prior_strength)
        self.team_entity_max_weight = float(team_entity_max_weight)
        self.team_entity_retention = float(team_entity_retention)
        self.defense_side_team_entity = defense_side_team_entity
        self.defense_team_entity_len = int(defense_team_entity_len)
        self.defense_team_entity_prior_strength = float(defense_team_entity_prior_strength)
        self.defense_team_entity_max_weight = float(defense_team_entity_max_weight)
        self.defense_team_entity_retention = float(defense_team_entity_retention)
        self.defense_opponent_context = bool(defense_opponent_context)
        self.defense_context_weight = defense_context_weight
        self.defense_prediction_uses_observed_team_mixture = bool(
            defense_prediction_uses_observed_team_mixture
        )
        self.league_side_team = league_side_team
        self.league_values_len = int(league_values_len)
        self.teammate_rate = bool(teammate_rate)
        self.team_rate = bool(team_rate)
        self.team_budget_rate = bool(team_budget_rate)
        self.defense_team_entity_rating_scale_enabled = bool(
            defense_team_entity_rating_scale_enabled
        )
        self.opponent_context_side_team = opponent_context_side_team
        self.opponent_context_len = int(opponent_context_len)
        self.opponent_context_prior_strength = float(opponent_context_prior_strength)
        self.opponent_context_max_weight = float(opponent_context_max_weight)
        self.opponent_context_retention = float(opponent_context_retention)
        self.opponent_context_state_column = int(opponent_context_state_column)
        self.opponent_context_column = int(opponent_context_column)
        self.opponent_context_secondary_column = int(opponent_context_secondary_column)
        self.opponent_context_secondary_weight = float(opponent_context_secondary_weight)
        self.opponent_context2_side_team = opponent_context2_side_team
        self.opponent_context2_len = int(opponent_context2_len)
        self.opponent_context2_prior_strength = float(opponent_context2_prior_strength)
        self.opponent_context2_max_weight = float(opponent_context2_max_weight)
        self.opponent_context2_retention = float(opponent_context2_retention)
        self.opponent_context2_state_column = int(opponent_context2_state_column)
        self.opponent_context2_column = int(opponent_context2_column)
        self.rating_reversion_team_shrink = float(rating_reversion_team_shrink)
        self.start_experience_split = bool(start_experience_split)
        self.current_league_arrays = _current_league_kernel_arrays(
            row_league_indices,
            league_start_ratings,
            league_defense_start_ratings,
        )

        # Match the exact accumulation rule of the legacy path so weighted_mse without
        # entities matches _run_weighted_mse_direct_kernel's left-to-right sum bit-for-bit,
        # while all other modes match NumPy's pairwise np.sum bit-for-bit.
        self.use_direct_mse_sum = (
            self.loss_id == LOSS_WEIGHTED_MSE
            and self.side_team_entity.shape[0] == 0
            and self.defense_side_team_entity.shape[0] == 0
            and self.opponent_context_state_column < 0
            and self.opponent_context2_state_column < 0
            and self.league_side_team.shape[0] == 0
        )

        self._opp_team_rating_mask = self.feature_ids == _FEATURE_IDS["opponent_team_rating"]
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
        self._other_opp_readers_mask = np.isin(self.feature_ids, other_readers) | (
            self.feature_ids >= _OPPONENT_CONTEXT_OFFSET
        )

        self.max_pending, self.max_group_matches, self.max_side_length = _max_group_bounds(
            side_lengths, match_update_indices
        )
        max_league = int(np.max(player_league_indices)) if player_league_indices.size else -1
        if self.current_league_arrays is not None:
            max_league = max(max_league, int(np.max(self.current_league_arrays[0])))
        self.league_cache_size = max(
            2, max_league + 2, int(init_start_population_first_days.shape[0])
        )
        self.supports_vectorized = (
            self.rating_update_propagation_strength == 0.0
            and self.rating_update_relation_mode_id == 0
            and self.start_prior_gain_ratios.shape[0] == 0
            and self.start_prior_label_games <= 0
            and self.start_prior_label_sums_shape[0] == 0
            and self.init_start_experience_offsets.shape[1] == 0
            and self.init_start_defense_experience_offsets.shape[1] == 0
            and not self.start_experience_split
            and not bool(np.any(np.isfinite(self.player_start_priors)))
            and self.init_population_anchor.shape[0] == 0
            and self.league_side_team.shape[0] == 0
            and self.opponent_context_state_column < 0
            and self.opponent_context2_state_column < 0
            and self.defense_side_team_entity.shape[0] == 0
            and not bool(np.any(self.offense_update_prediction_exponent != 0.0))
            and not bool(np.any(self.rating_transition_code >= 0))
            and self.offense_game_retention >= 1.0
            and self.offense_population_game_retention >= 1.0
            and self.offense_anchor_game_retention >= 1.0
            and self.rating_reversion_team_shrink == 0.0
            and not self.defense_prediction_uses_team_mixture
            and self.start_mean_scale <= 0.0
            and self.start_defense_mean_scale <= 0.0
            and self.off_start_values_len == 0
            and self.def_start_values_len == 0
            and not self.team_rate
            and not self.team_budget_rate
            and not self.teammate_rate
            and not self.defense_team_entity_rating_scale_enabled
        )
        self._vec_schedule: tuple[np.ndarray, ...] | None = None
        if self.supports_vectorized:
            self._vec_schedule = precompute_invariant_schedule(
                self.side_starts,
                self.side_lengths,
                self.match_day_numbers,
                self.match_update_indices,
                self.player_indices,
                self.performance,
                self.performance_valid,
                self.participation_weight,
                self.offense_update_prior_strength,
                self.defense_weight,
                self.defense_performance,
                self.defense_performance_valid,
                self.confidence_shock,
                self.rating_reversion_period,
                self.rating_reversion_count,
                self.rating_reversion_retention,
                self.rating_reversion_min_periods,
                self.rating_reversion_min_count,
                self.rating_reversion_population_anchor,
                self.reversion_lookback,
                self.use_off_def_split,
                self.rating_change_multiplier_offense,
                self.rating_change_multiplier_defense,
                self.min_rating_change_multiplier_ratio,
                self.arithmetic_log_step,
                self.entry_uncertainty,
                self.confidence_value_denom,
                self.confidence_weight,
                self.confidence_max_days,
                self.confidence_days_ago_multiplier,
                self.confidence_max_sum,
                self.state_size,
                self.n_players,
            )

    def create_vectorized_scratch(self, k: int) -> VectorizedLossScratch:
        s = self.state_size
        n_p = max(1, self.n_players)
        mp = self.max_pending
        mt = max(1, 2 * self.max_group_matches)
        ms = self.max_side_length
        lc = self.league_cache_size
        te_len = max(1, self.team_entity_len)
        track_hist = (
            self.rating_reversion_period.shape[0] > 0
            and self.rating_reversion_population_anchor == 0
        )
        hist_p = n_p if track_hist else 1
        hist_lb = self.reversion_lookback if track_hist else 1
        off_r = np.empty((s, k), dtype=np.float64)
        def_r = np.empty((s, k), dtype=np.float64) if self.use_off_def_split else off_r
        f_off_r = np.empty((s, k), dtype=np.float64)
        f_def_r = np.empty((s, k), dtype=np.float64) if self.use_off_def_split else f_off_r
        row_losses_len = 1 if self.use_direct_mse_sum else max(1, self.n_kept)
        track_league = self.current_league_arrays is not None
        return VectorizedLossScratch(
            k=k,
            off_ratings=off_r,
            def_ratings=def_r,
            frozen_off_ratings=f_off_r,
            frozen_def_ratings=f_def_r,
            off_last_day=np.empty(s, dtype=np.int64),
            def_last_day=np.empty(s, dtype=np.int64),
            frozen_off_last_day=np.empty(s, dtype=np.int64),
            frozen_def_last_day=np.empty(s, dtype=np.int64),
            player_league_indices=(
                np.empty(s, dtype=np.int64) if track_league else self.player_league_indices
            ),
            frozen_player_league_indices=(
                np.empty(s, dtype=np.int64) if track_league else np.empty(0, dtype=np.int64)
            ),
            start_pop_first_days=np.empty_like(self.init_start_population_first_days),
            start_def_pop_first_days=np.empty_like(self.init_start_defense_population_first_days),
            cached_off_starts=np.empty((lc, k), dtype=np.float64),
            cached_def_starts=np.empty((lc, k), dtype=np.float64),
            pop_off_sums=np.zeros((lc, k), dtype=np.float64),
            pop_off_counts=np.empty(lc, dtype=np.int64),
            pop_def_sums=np.zeros((lc, k), dtype=np.float64),
            pop_def_counts=np.empty(lc, dtype=np.int64),
            rev_cur_period=np.empty(n_p, dtype=np.int64),
            rev_cur_count=np.empty(n_p, dtype=np.float64),
            rev_cur_off_sum=np.empty((hist_p, k), dtype=np.float64),
            rev_cur_def_sum=np.empty((hist_p, k), dtype=np.float64),
            rev_hist_cursor=np.empty(n_p, dtype=np.int64),
            rev_hist_count=np.empty((n_p, self.reversion_lookback), dtype=np.float64),
            rev_hist_off=np.empty((hist_p, hist_lb, k), dtype=np.float64),
            rev_hist_def=np.empty((hist_p, hist_lb, k), dtype=np.float64),
            team_entity_values=np.empty((te_len, k), dtype=np.float64),
            team_entity_weights=np.empty(te_len, dtype=np.float64),
            team_entity_periods=np.empty(te_len, dtype=np.int64),
            pending_player_indices=np.empty(mp, dtype=np.int64),
            pending_off_changes=np.empty((mp, k), dtype=np.float64),
            pending_def_changes=np.empty((mp, k), dtype=np.float64),
            pending_off_conf_pos=np.empty(mp, dtype=np.bool_),
            pending_def_conf_pos=np.empty(mp, dtype=np.bool_),
            pending_day_numbers=np.empty(mp, dtype=np.int64),
            pending_team_ids=np.empty(mt, dtype=np.int64),
            pending_team_changes=np.empty((mt, k), dtype=np.float64),
            pending_team_weights=np.empty(mt, dtype=np.float64),
            side1_pred_off=np.empty((ms, k), dtype=np.float64),
            side2_pred_off=np.empty((ms, k), dtype=np.float64),
            side1_teammate=np.empty((ms, k), dtype=np.float64),
            side2_teammate=np.empty((ms, k), dtype=np.float64),
            sort_buf=np.empty(s, dtype=np.float64),
            row_losses=np.empty((k, row_losses_len), dtype=np.float64),
            coeff_mat=np.empty((self.feature_ids.shape[0], k), dtype=np.float64),
            intercept_vec=np.empty(k, dtype=np.float64),
            defense_intercept_vec=np.empty(k, dtype=np.float64),
        )

    def _reset_vectorized_scratch(self, sc: VectorizedLossScratch) -> None:
        sc.off_ratings.fill(self.offense_start_rating)
        sc.off_last_day.fill(-1)
        sc.def_last_day.fill(-1)
        if self.current_league_arrays is not None:
            sc.player_league_indices.fill(-1)
        if self.use_off_def_split:
            sc.def_ratings.fill(self.defense_start_rating)
        np.copyto(sc.start_pop_first_days, self.init_start_population_first_days)
        np.copyto(sc.start_def_pop_first_days, self.init_start_defense_population_first_days)
        sc.cached_off_starts.fill(math.nan)
        sc.cached_def_starts.fill(math.nan)
        sc.pop_off_sums.fill(0.0)
        sc.pop_off_counts.fill(-1)
        sc.pop_def_sums.fill(0.0)
        sc.pop_def_counts.fill(-1)
        sc.rev_cur_period.fill(-1)
        sc.rev_cur_count.fill(0.0)
        sc.rev_cur_off_sum.fill(0.0)
        sc.rev_cur_def_sum.fill(0.0)
        sc.rev_hist_cursor.fill(0)
        sc.rev_hist_count.fill(0.0)
        sc.rev_hist_off.fill(0.0)
        sc.rev_hist_def.fill(0.0)
        sc.team_entity_values.fill(0.0)
        sc.team_entity_weights.fill(0.0)
        sc.team_entity_periods.fill(TEAM_ENTITY_NO_PERIOD)

    def evaluate_batch(
        self,
        items: list[tuple[np.ndarray, float]],
        scratch: VectorizedLossScratch,
    ) -> list[float]:
        assert self._vec_schedule is not None
        k = len(items)
        self._reset_vectorized_scratch(scratch)
        for lane, (coeffs, intercept) in enumerate(items):
            scratch.coeff_mat[:, lane] = coeffs
            ci = float(intercept) - float(np.dot(coeffs, self.feature_centers))
            scratch.intercept_vec[lane] = ci
            scratch.defense_intercept_vec[lane] = (
                ci + float(np.dot(coeffs, self.defense_center_gaps))
                if self.defense_center_gaps is not None
                else ci
            )
        (
            occ_off_step,
            occ_def_step,
            occ_def_perf,
            occ_has_def_update,
            occ_off_conf_pos,
            occ_def_conf_pos,
            side_has_newcomer,
            side_has_reversion,
            _,
            _,
        ) = self._vec_schedule
        tm_start = (
            float(self.init_teammate_population[_TEAMMATE_START_LEVEL])
            if self.init_teammate_population.size > _TEAMMATE_START_LEVEL
            else 0.0
        )
        current_league_pool = (
            None
            if self.current_league_arrays is None
            else (*self.current_league_arrays, scratch.frozen_player_league_indices)
        )
        kept_pos, direct_mse_sums, lane_failed = run_vectorized_loss_kernel(
            self.feature_ids,
            scratch.coeff_mat,
            scratch.intercept_vec,
            scratch.defense_intercept_vec,
            self.reference_rating,
            self.target_model_id,
            self.min_prediction,
            self.max_prediction,
            self.zero_inflated_probability,
            self.loss_id,
            self.use_direct_mse_sum,
            self.loss_weights,
            self.side_starts,
            self.side_lengths,
            self.match_day_numbers,
            self.match_update_indices,
            self.player_indices,
            scratch.player_league_indices,
            self.player_start_ratings,
            self.player_defense_start_ratings,
            self.performance,
            self.performance_valid,
            self.participation_weight,
            self.projected_participation_weight,
            self.projected_defense_weight,
            self.defense_weight,
            self.extra_values,
            self.rating_reversion_period,
            self.rating_reversion_count,
            self.rating_reversion_retention,
            self.rating_reversion_defense_retention,
            self.rating_reversion_min_periods,
            self.rating_reversion_min_count,
            self.rating_reversion_population_anchor,
            self.reversion_lookback,
            self.use_off_def_split,
            self.shared_defense_credit,
            self.defense_prediction_uses_opponent_role,
            self.defense_opponent_context,
            self.defense_context_weight,
            self.defense_prediction_uses_observed_team_mixture,
            self.use_projected_participation_weight,
            self.arithmetic_log_step,
            self.default_start_rating,
            self.start_use_league_quantile,
            self.start_league_quantile,
            self.start_max_days_ago_league_entities,
            self.default_defense_start_rating,
            self.start_defense_use_league_quantile,
            self.start_defense_league_quantile,
            self.start_defense_max_days_ago_league_entities,
            self.teammate_feature_column,
            self.teammate_log,
            tm_start,
            self.league_weight,
            self.side_team_entity,
            self.team_entity_prior_strength,
            self.team_entity_max_weight,
            self.team_entity_retention,
            occ_off_step,
            occ_def_step,
            occ_def_perf,
            occ_has_def_update,
            occ_off_conf_pos,
            occ_def_conf_pos,
            side_has_newcomer,
            side_has_reversion,
            scratch.off_ratings,
            scratch.def_ratings,
            scratch.frozen_off_ratings,
            scratch.frozen_def_ratings,
            scratch.off_last_day,
            scratch.def_last_day,
            scratch.frozen_off_last_day,
            scratch.frozen_def_last_day,
            scratch.start_pop_first_days,
            scratch.start_def_pop_first_days,
            scratch.cached_off_starts,
            scratch.cached_def_starts,
            scratch.pop_off_sums,
            scratch.pop_off_counts,
            scratch.pop_def_sums,
            scratch.pop_def_counts,
            scratch.rev_cur_period,
            scratch.rev_cur_count,
            scratch.rev_cur_off_sum,
            scratch.rev_cur_def_sum,
            scratch.rev_hist_cursor,
            scratch.rev_hist_count,
            scratch.rev_hist_off,
            scratch.rev_hist_def,
            scratch.team_entity_values,
            scratch.team_entity_weights,
            scratch.team_entity_periods,
            scratch.pending_player_indices,
            scratch.pending_off_changes,
            scratch.pending_def_changes,
            scratch.pending_off_conf_pos,
            scratch.pending_def_conf_pos,
            scratch.pending_day_numbers,
            scratch.pending_team_ids,
            scratch.pending_team_changes,
            scratch.pending_team_weights,
            scratch.side1_pred_off,
            scratch.side2_pred_off,
            scratch.side1_teammate,
            scratch.side2_teammate,
            scratch.sort_buf,
            scratch.row_losses,
            current_league_pool,
        )
        out: list[float] = []
        if self.total_loss_weight <= 0.0:
            return [math.inf] * k
        for lane in range(k):
            if lane_failed[lane]:
                out.append(math.inf)
                continue
            if self.use_direct_mse_sum:
                val = float(direct_mse_sums[lane] / self.total_loss_weight)
            else:
                total = float(np.sum(scratch.row_losses[lane, :kept_pos]))
                if self.loss_id == LOSS_BINOMIAL:
                    val = float(-total / self.total_loss_weight)
                else:
                    val = float(total / self.total_loss_weight)
            out.append(val if math.isfinite(val) else math.inf)
        return out

    def create_scratch(self) -> ReplayedLossScratch:
        s = self.state_size
        n_p = self.n_players
        mp = self.max_pending
        mt = max(1, 2 * self.max_group_matches)
        ms = self.max_side_length
        lc = self.league_cache_size

        off_ratings = np.empty(s, dtype=np.float64)
        off_confidence = np.empty(s, dtype=np.float64)
        off_games = np.empty(s, dtype=np.float64)
        off_last_day = np.empty(s, dtype=np.int64)
        if self.use_off_def_split:
            def_ratings = np.empty(s, dtype=np.float64)
            def_confidence = np.empty(s, dtype=np.float64)
            def_games = np.empty(s, dtype=np.float64)
            def_last_day = np.empty(s, dtype=np.int64)
        else:
            def_ratings = off_ratings
            def_confidence = off_confidence
            def_games = off_games
            def_last_day = off_last_day

        row_losses_len = 1 if self.use_direct_mse_sum else max(1, self.n_kept)
        track_league = self.current_league_arrays is not None
        return ReplayedLossScratch(
            off_ratings=off_ratings,
            def_ratings=def_ratings,
            off_confidence=off_confidence,
            def_confidence=def_confidence,
            off_games=off_games,
            off_entry_weight=np.empty(s, dtype=np.float64),
            def_games=def_games,
            off_last_day=off_last_day,
            def_last_day=def_last_day,
            reversion_current_period=np.empty(n_p, dtype=np.int64),
            reversion_current_period_count=np.empty(n_p, dtype=np.float64),
            reversion_current_period_off_rating_sum=np.empty(n_p, dtype=np.float64),
            reversion_current_period_def_rating_sum=np.empty(n_p, dtype=np.float64),
            reversion_completed_period_count=np.empty(n_p, dtype=np.int64),
            reversion_history_cursor=np.empty(n_p, dtype=np.int64),
            reversion_history_off_rating=np.empty((n_p, self.reversion_lookback), dtype=np.float64),
            reversion_history_def_rating=np.empty((n_p, self.reversion_lookback), dtype=np.float64),
            reversion_history_count=np.empty((n_p, self.reversion_lookback), dtype=np.float64),
            start_prior_stats=np.empty_like(self.init_start_prior_stats),
            start_prior_label_sums=np.empty(self.start_prior_label_sums_shape, dtype=np.float64),
            start_population_first_days=np.empty_like(self.init_start_population_first_days),
            start_experience_offsets=np.empty_like(self.init_start_experience_offsets),
            start_defense_population_first_days=np.empty_like(
                self.init_start_defense_population_first_days
            ),
            start_defense_experience_offsets=np.empty_like(
                self.init_start_defense_experience_offsets
            ),
            frozen_off_ratings=np.empty(s, dtype=np.float64),
            frozen_def_ratings=np.empty(s, dtype=np.float64),
            frozen_off_last_day=np.empty(s, dtype=np.int64),
            frozen_def_last_day=np.empty(s, dtype=np.int64),
            frozen_prior_stats=np.empty_like(self.init_start_prior_stats),
            frozen_experience_offsets=np.empty_like(self.init_start_experience_offsets),
            frozen_defense_experience_offsets=np.empty_like(
                self.init_start_defense_experience_offsets
            ),
            player_league_indices=(
                np.empty(s, dtype=np.int64) if track_league else self.player_league_indices
            ),
            frozen_player_league_indices=(
                np.empty(s, dtype=np.int64) if track_league else np.empty(0, dtype=np.int64)
            ),
            player_current_league=np.empty_like(self.init_player_current_league),
            population_anchor=np.empty_like(self.init_population_anchor),
            teammate_population=np.empty_like(self.init_teammate_population),
            off_start_values=np.empty(self.off_start_values_len, dtype=np.float64),
            def_start_values=np.empty(self.def_start_values_len, dtype=np.float64),
            team_entity_values=np.empty(self.team_entity_len, dtype=np.float64),
            team_entity_weights=np.empty(self.team_entity_len, dtype=np.float64),
            team_entity_periods=np.empty(self.team_entity_len, dtype=np.int64),
            defense_team_entity_values=np.empty(self.defense_team_entity_len, dtype=np.float64),
            defense_team_entity_weights=np.empty(self.defense_team_entity_len, dtype=np.float64),
            defense_team_entity_periods=np.empty(self.defense_team_entity_len, dtype=np.int64),
            league_off_values=np.empty(self.league_values_len, dtype=np.float64),
            league_def_values=np.empty(self.league_values_len, dtype=np.float64),
            opponent_context_values=np.empty(self.opponent_context_len, dtype=np.float64),
            opponent_context_weights=np.empty(self.opponent_context_len, dtype=np.float64),
            opponent_context_periods=np.empty(self.opponent_context_len, dtype=np.int64),
            opponent_context2_values=np.empty(self.opponent_context2_len, dtype=np.float64),
            opponent_context2_weights=np.empty(self.opponent_context2_len, dtype=np.float64),
            opponent_context2_periods=np.empty(self.opponent_context2_len, dtype=np.int64),
            pending_player_indices=np.empty(mp, dtype=np.int64),
            pending_pre_off=np.empty(mp, dtype=np.float64),
            pending_off_changes=np.empty(mp, dtype=np.float64),
            pending_def_changes=np.empty(mp, dtype=np.float64),
            pending_off_steps=np.zeros(mp, dtype=np.float64),
            pending_def_steps=np.zeros(mp, dtype=np.float64),
            pending_off_confidence_weights=np.empty(mp, dtype=np.float64),
            pending_def_confidence_weights=np.empty(mp, dtype=np.float64),
            pending_day_numbers=np.empty(mp, dtype=np.int64),
            pending_side_indices=np.empty(mp, dtype=np.int64),
            pending_team_ids=np.empty(mt, dtype=np.int64),
            pending_team_changes=np.empty(mt, dtype=np.float64),
            pending_team_weights=np.empty(mt, dtype=np.float64),
            pending_defense_team_ids=np.empty(mt, dtype=np.int64),
            pending_defense_team_changes=np.empty(mt, dtype=np.float64),
            pending_defense_team_weights=np.empty(mt, dtype=np.float64),
            pending_context_team_ids=np.empty(mt, dtype=np.int64),
            pending_context_team_changes=np.empty(mt, dtype=np.float64),
            pending_context_team_weights=np.empty(mt, dtype=np.float64),
            pending_context2_team_ids=np.empty(mt, dtype=np.int64),
            pending_context2_team_changes=np.empty(mt, dtype=np.float64),
            pending_context2_team_weights=np.empty(mt, dtype=np.float64),
            league_pending_team=np.empty(mt, dtype=np.int64),
            league_pending_off=np.empty(mt, dtype=np.float64),
            league_pending_def=np.empty(mt, dtype=np.float64),
            cached_offense_start_ratings=np.empty(lc, dtype=np.float64),
            cached_defense_start_ratings=np.empty(lc, dtype=np.float64),
            population_off_sums=np.zeros(lc, dtype=np.float64),
            population_off_counts=np.empty(lc, dtype=np.int64),
            population_def_sums=np.zeros(lc, dtype=np.float64),
            population_def_counts=np.empty(lc, dtype=np.int64),
            side1_pred_off=np.empty(ms, dtype=np.float64),
            side1_pred_def=np.empty(ms, dtype=np.float64),
            side2_pred_off=np.empty(ms, dtype=np.float64),
            side2_pred_def=np.empty(ms, dtype=np.float64),
            side1_teammate=np.empty(ms, dtype=np.float64),
            side2_teammate=np.empty(ms, dtype=np.float64),
            side1_opp_ctx=np.empty(ms, dtype=np.float64),
            side2_opp_ctx=np.empty(ms, dtype=np.float64),
            side1_opp_ctx2=np.empty(ms, dtype=np.float64),
            side2_opp_ctx2=np.empty(ms, dtype=np.float64),
            row_losses=np.empty(row_losses_len, dtype=np.float64),
        )

    def _reset_scratch(self, sc: ReplayedLossScratch) -> None:
        sc.off_ratings.fill(self.offense_start_rating)
        sc.off_confidence.fill(0.0)
        sc.off_games.fill(0.0)
        sc.off_entry_weight.fill(0.0)
        sc.off_last_day.fill(-1)
        if self.current_league_arrays is not None:
            sc.player_league_indices.fill(-1)
        if self.use_off_def_split:
            sc.def_ratings.fill(self.defense_start_rating)
            sc.def_confidence.fill(0.0)
            sc.def_games.fill(0.0)
            sc.def_last_day.fill(-1)
        sc.reversion_current_period.fill(-1)
        sc.reversion_current_period_count.fill(0.0)
        sc.reversion_current_period_off_rating_sum.fill(0.0)
        sc.reversion_current_period_def_rating_sum.fill(0.0)
        sc.reversion_completed_period_count.fill(0)
        sc.reversion_history_cursor.fill(0)
        sc.reversion_history_off_rating.fill(0.0)
        sc.reversion_history_def_rating.fill(0.0)
        sc.reversion_history_count.fill(0.0)
        np.copyto(sc.start_prior_stats, self.init_start_prior_stats)
        if sc.start_prior_label_sums.size:
            sc.start_prior_label_sums.fill(0.0)
        np.copyto(sc.start_population_first_days, self.init_start_population_first_days)
        np.copyto(sc.start_experience_offsets, self.init_start_experience_offsets)
        np.copyto(
            sc.start_defense_population_first_days,
            self.init_start_defense_population_first_days,
        )
        np.copyto(
            sc.start_defense_experience_offsets,
            self.init_start_defense_experience_offsets,
        )
        np.copyto(sc.player_current_league, self.init_player_current_league)
        np.copyto(sc.population_anchor, self.init_population_anchor)
        np.copyto(sc.teammate_population, self.init_teammate_population)
        if sc.off_start_values.size:
            sc.off_start_values.fill(math.nan)
        if sc.def_start_values.size:
            sc.def_start_values.fill(math.nan)
        if sc.team_entity_values.size:
            sc.team_entity_values.fill(0.0)
            sc.team_entity_weights.fill(0.0)
            sc.team_entity_periods.fill(TEAM_ENTITY_NO_PERIOD)
        if sc.defense_team_entity_values.size:
            sc.defense_team_entity_values.fill(0.0)
            sc.defense_team_entity_weights.fill(0.0)
            sc.defense_team_entity_periods.fill(TEAM_ENTITY_NO_PERIOD)
        if sc.league_off_values.size:
            sc.league_off_values.fill(math.nan)
            sc.league_def_values.fill(math.nan)
        if sc.opponent_context_values.size:
            sc.opponent_context_values.fill(0.0)
            sc.opponent_context_weights.fill(0.0)
            sc.opponent_context_periods.fill(TEAM_ENTITY_NO_PERIOD)
        if sc.opponent_context2_values.size:
            sc.opponent_context2_values.fill(0.0)
            sc.opponent_context2_weights.fill(0.0)
            sc.opponent_context2_periods.fill(TEAM_ENTITY_NO_PERIOD)
        sc.cached_offense_start_ratings.fill(math.nan)
        sc.cached_defense_start_ratings.fill(math.nan)
        sc.population_off_sums.fill(0.0)
        sc.population_off_counts.fill(-1)
        sc.population_def_sums.fill(0.0)
        sc.population_def_counts.fill(-1)

    def evaluate(
        self,
        *,
        coefficients: np.ndarray,
        intercept: float,
        scratch: ReplayedLossScratch,
    ) -> float:
        self._reset_scratch(scratch)
        centered_intercept = float(intercept) - float(np.dot(coefficients, self.feature_centers))
        defense_intercept = (
            centered_intercept + float(np.dot(coefficients, self.defense_center_gaps))
            if self.defense_center_gaps is not None
            else centered_intercept
        )
        if self.defense_team_entity_rating_scale_enabled:
            if bool(np.any(self._other_opp_readers_mask & (coefficients != 0.0))):
                raise ValueError(
                    "defense_team_entity_rating_scale needs the defending rating read only by opponent_team_rating"
                )
            d_scale = float(coefficients[self._opp_team_rating_mask].sum())
            if not math.isfinite(d_scale):
                raise ValueError(
                    "defense_team_entity_rating_scale needs a finite opponent_team_rating coefficient"
                )
        else:
            d_scale = 0.0
        current_league_pool = (
            None
            if self.current_league_arrays is None
            else (*self.current_league_arrays, scratch.frozen_player_league_indices)
        )
        kept_pos, direct_mse_sum = _run_replayed_loss_kernel(
            self.feature_ids,
            coefficients,
            centered_intercept,
            defense_intercept,
            self.reference_rating,
            self.target_model_id,
            self.min_prediction,
            self.max_prediction,
            self.zero_inflated_probability,
            self.loss_id,
            self.use_direct_mse_sum,
            self.loss_weights,
            self.total_loss_weight,
            self.side_starts,
            self.side_lengths,
            self.match_day_numbers,
            self.match_update_indices,
            self.player_indices,
            scratch.player_league_indices,
            self.player_start_ratings,
            self.player_defense_start_ratings,
            self.player_start_priors,
            self.start_prior_gain_ratios,
            scratch.start_prior_stats,
            self.start_prior_label_games,
            scratch.start_prior_label_sums,
            self.performance,
            self.performance_valid,
            self.participation_weight,
            self.offense_update_prior_strength,
            self.offense_update_prediction_exponent,
            self.projected_participation_weight,
            self.projected_defense_weight,
            self.defense_weight,
            self.defense_performance,
            self.defense_performance_valid,
            self.extra_values,
            self.confidence_shock,
            scratch.off_ratings,
            scratch.def_ratings,
            scratch.off_confidence,
            scratch.def_confidence,
            scratch.off_games,
            scratch.off_entry_weight,
            scratch.def_games,
            scratch.off_last_day,
            scratch.def_last_day,
            self.rating_reversion_period,
            self.rating_reversion_count,
            self.rating_transition_code,
            self.rating_transition_off_shifts,
            self.rating_transition_def_shifts,
            scratch.reversion_current_period,
            scratch.reversion_current_period_count,
            scratch.reversion_current_period_off_rating_sum,
            scratch.reversion_current_period_def_rating_sum,
            scratch.reversion_completed_period_count,
            scratch.reversion_history_cursor,
            scratch.reversion_history_off_rating,
            scratch.reversion_history_def_rating,
            scratch.reversion_history_count,
            self.rating_reversion_retention,
            self.rating_reversion_defense_retention,
            self.offense_game_retention,
            self.offense_population_game_retention,
            self.offense_anchor_game_retention,
            self.rating_reversion_min_periods,
            self.rating_reversion_min_count,
            self.rating_reversion_population_anchor,
            self.use_off_def_split,
            self.shared_defense_credit,
            self.defense_prediction_uses_opponent_role,
            self.defense_prediction_uses_team_mixture,
            self.use_projected_participation_weight,
            self.rating_change_multiplier_offense,
            self.rating_change_multiplier_defense,
            self.min_rating_change_multiplier_ratio,
            self.arithmetic_log_step,
            self.entry_uncertainty,
            self.confidence_value_denom,
            self.confidence_weight,
            self.confidence_max_days,
            self.confidence_days_ago_multiplier,
            self.confidence_max_sum,
            self.default_start_rating,
            self.start_use_league_quantile,
            self.start_league_quantile,
            self.start_mean_scale,
            scratch.start_population_first_days,
            scratch.start_experience_offsets,
            self.start_max_days_ago_league_entities,
            self.default_defense_start_rating,
            self.start_defense_use_league_quantile,
            self.start_defense_league_quantile,
            self.start_defense_mean_scale,
            scratch.start_defense_population_first_days,
            scratch.start_defense_experience_offsets,
            self.start_defense_max_days_ago_league_entities,
            self.rating_update_propagation_strength,
            self.rating_update_propagation_decay,
            self.rating_update_propagation_iterations,
            self.rating_update_relation_update_rate,
            self.rating_update_relation_mode_id,
            self.rating_update_propagation_cross_weight_power,
            self.rating_update_schedule_direct_weight,
            self.rating_update_schedule_common_weight,
            self.rating_update_schedule_score_scale,
            self.rating_update_relation_decay_days,
            scratch.frozen_off_ratings,
            scratch.frozen_def_ratings,
            scratch.frozen_off_last_day,
            scratch.frozen_def_last_day,
            scratch.frozen_prior_stats,
            scratch.frozen_experience_offsets,
            scratch.frozen_defense_experience_offsets,
            self.side_league_indices,
            scratch.player_current_league,
            scratch.population_anchor,
            self.teammate_feature_column,
            scratch.teammate_population,
            self.teammate_log,
            self.league_weight,
            scratch.off_start_values,
            scratch.def_start_values,
            self.side_team_entity,
            scratch.team_entity_values,
            scratch.team_entity_weights,
            scratch.team_entity_periods,
            self.team_entity_prior_strength,
            self.team_entity_max_weight,
            self.team_entity_retention,
            self.defense_side_team_entity,
            scratch.defense_team_entity_values,
            scratch.defense_team_entity_weights,
            scratch.defense_team_entity_periods,
            self.defense_team_entity_prior_strength,
            self.defense_team_entity_max_weight,
            self.defense_team_entity_retention,
            self.defense_opponent_context,
            self.defense_context_weight,
            self.defense_prediction_uses_observed_team_mixture,
            self.league_side_team,
            scratch.league_off_values,
            scratch.league_def_values,
            self.teammate_rate,
            self.team_rate,
            self.team_budget_rate,
            d_scale,
            self.opponent_context_side_team,
            scratch.opponent_context_values,
            scratch.opponent_context_weights,
            scratch.opponent_context_periods,
            self.opponent_context_prior_strength,
            self.opponent_context_max_weight,
            self.opponent_context_retention,
            self.opponent_context_state_column,
            self.opponent_context_column,
            self.opponent_context_secondary_column,
            self.opponent_context_secondary_weight,
            self.opponent_context2_side_team,
            scratch.opponent_context2_values,
            scratch.opponent_context2_weights,
            scratch.opponent_context2_periods,
            self.opponent_context2_prior_strength,
            self.opponent_context2_max_weight,
            self.opponent_context2_retention,
            self.opponent_context2_state_column,
            self.opponent_context2_column,
            self.rating_reversion_team_shrink,
            self.start_experience_split,
            scratch.pending_player_indices,
            scratch.pending_pre_off,
            scratch.pending_off_changes,
            scratch.pending_def_changes,
            scratch.pending_off_steps,
            scratch.pending_def_steps,
            scratch.pending_off_confidence_weights,
            scratch.pending_def_confidence_weights,
            scratch.pending_day_numbers,
            scratch.pending_side_indices,
            scratch.pending_team_ids,
            scratch.pending_team_changes,
            scratch.pending_team_weights,
            scratch.pending_defense_team_ids,
            scratch.pending_defense_team_changes,
            scratch.pending_defense_team_weights,
            scratch.pending_context_team_ids,
            scratch.pending_context_team_changes,
            scratch.pending_context_team_weights,
            scratch.pending_context2_team_ids,
            scratch.pending_context2_team_changes,
            scratch.pending_context2_team_weights,
            scratch.league_pending_team,
            scratch.league_pending_off,
            scratch.league_pending_def,
            scratch.cached_offense_start_ratings,
            scratch.cached_defense_start_ratings,
            scratch.population_off_sums,
            scratch.population_off_counts,
            scratch.population_def_sums,
            scratch.population_def_counts,
            scratch.side1_pred_off,
            scratch.side1_pred_def,
            scratch.side2_pred_off,
            scratch.side2_pred_def,
            scratch.side1_teammate,
            scratch.side2_teammate,
            scratch.side1_opp_ctx,
            scratch.side2_opp_ctx,
            scratch.side1_opp_ctx2,
            scratch.side2_opp_ctx2,
            scratch.row_losses,
            current_league_pool,
        )
        if self.total_loss_weight <= 0.0:
            return math.inf
        if self.use_direct_mse_sum:
            return float(direct_mse_sum / self.total_loss_weight)
        total = float(np.sum(scratch.row_losses[:kept_pos]))
        if self.loss_id == LOSS_BINOMIAL:
            return float(-total / self.total_loss_weight)
        return float(total / self.total_loss_weight)
