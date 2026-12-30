"""Bit-exact lockstep K-lane SIMD vectorized scalar-loss replay kernel.

Evaluates K coefficient vectors in lockstep over the shared chronological match schedule
so every shared array (``extra_values``, ``player_indices``, weights, precomputed update
steps, newcomer/reversion triggers) is loaded once per K perturbations while every lane
executes the exact IEEE-754 arithmetic order of the scalar kernel.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from spforge.ratings._compiled_performance_predictor import (
    _EXTRA_FEATURE_OFFSET,
    _OPPONENT_CONTEXT_OFFSET,
    _REVERSION_ANCHOR_HISTORY,
    _REVERSION_ANCHOR_POPULATION,
    _REVERSION_ANCHOR_ZERO,
    TEAM_ENTITY_NO_PERIOD,
    LeagueMembers,
    _active_population_entities,
    _applied_multiplier_numba,
    _apply_confidence_shock_numba,
    _bounded_step_numba,
    _day_pool_entities,
    _freeze_day_pool_ratings,
    _new_league_members,
    _newcomer_step,
    _offense_step_numba,
    _offense_update_multiplier_numba,
    _prediction_from_score,
    _rating_step,
    _safe_log_rating_numba,
    _side_has_complete_valid_values,
    _side_weighted_performance,
    _sorted_pair,
    _sync_league_members,
    _working_residual,
)

_LOSS_WEIGHTED_MSE = 0
_LOSS_BINOMIAL = 1
_LOSS_POISSON = 2
_PROBABILITY_EPSILON = 1e-12


@njit(cache=True)
def precompute_invariant_schedule(
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    match_day_numbers: np.ndarray,
    match_update_indices: np.ndarray,
    player_indices: np.ndarray,
    performance: np.ndarray,
    performance_valid: np.ndarray,
    participation_weight: np.ndarray,
    offense_update_prior_strength: np.ndarray,
    defense_weight: np.ndarray,
    defense_performance: np.ndarray,
    defense_performance_valid: np.ndarray,
    confidence_shock: np.ndarray,
    rating_reversion_period: np.ndarray,
    rating_reversion_count: np.ndarray,
    rating_reversion_retention: float,
    rating_reversion_min_periods: int,
    rating_reversion_min_count: float,
    rating_reversion_population_anchor: int,
    reversion_lookback: int,
    use_off_def_split: bool,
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
    state_size: int,
    n_players: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Precompute coefficient-invariant steps, targets, and side event flags once per optimize()."""
    n_occ = performance.shape[0]
    n_matches = match_day_numbers.shape[0]
    n_sides = n_matches * 2

    occ_off_step = np.zeros(n_occ, dtype=np.float64)
    occ_def_step = np.zeros(n_occ, dtype=np.float64)
    occ_def_perf = np.full(n_occ, math.nan, dtype=np.float64)
    occ_has_def_update = np.zeros(n_occ, dtype=np.bool_)
    occ_off_conf_pos = np.zeros(n_occ, dtype=np.bool_)
    occ_def_conf_pos = np.zeros(n_occ, dtype=np.bool_)
    side_has_newcomer = np.zeros(n_sides, dtype=np.bool_)
    side_has_reversion = np.zeros(n_sides, dtype=np.bool_)
    side_def_perf_arr = np.full(n_sides, math.nan, dtype=np.float64)
    side_def_mean_arr = np.full(n_sides, math.nan, dtype=np.float64)

    off_conf = np.zeros(state_size, dtype=np.float64)
    def_conf = np.zeros(state_size, dtype=np.float64)
    off_entry_w = np.zeros(state_size, dtype=np.float64)
    off_last_day = np.full(state_size, -1, dtype=np.int64)
    def_last_day = np.full(state_size, -1, dtype=np.int64)

    cur_period = np.full(max(1, n_players), -1, dtype=np.int64)
    cur_period_count = np.zeros(max(1, n_players), dtype=np.float64)
    hist_cursor = np.zeros(max(1, n_players), dtype=np.int64)
    hist_count = np.zeros((max(1, n_players), max(1, reversion_lookback)), dtype=np.float64)
    lookback = reversion_lookback

    has_conf_shock = confidence_shock.shape[0] > 0
    has_reversion_arr = rating_reversion_period.shape[0] > 0

    pending_p = np.empty(max(1, n_occ), dtype=np.int64)
    pending_ocw = np.empty(max(1, n_occ), dtype=np.float64)
    pending_dcw = np.empty(max(1, n_occ), dtype=np.float64)
    pending_day = np.empty(max(1, n_occ), dtype=np.int64)
    pending_pos = 0
    last_update_idx = -1

    for match_index in range(n_matches):
        update_idx = match_update_indices[match_index]
        if last_update_idx != -1 and update_idx != last_update_idx:
            for u in range(pending_pos):
                p = pending_p[u]
                u_day = pending_day[u]
                ocw = pending_ocw[u]
                if ocw > 0.0:
                    o_days = 0.0 if off_last_day[p] < 0 else float(u_day - off_last_day[p])
                    o_c = (
                        -min(o_days, confidence_max_days) * confidence_days_ago_multiplier
                        + off_conf[p]
                        + ocw
                    )
                    off_conf[p] = max(0.0, min(o_c, confidence_max_sum))
                    off_last_day[p] = u_day
                    off_entry_w[p] += ocw
                if use_off_def_split:
                    dcw = pending_dcw[u]
                    if dcw > 0.0:
                        d_days = 0.0 if def_last_day[p] < 0 else float(u_day - def_last_day[p])
                        d_c = (
                            -min(d_days, confidence_max_days) * confidence_days_ago_multiplier
                            + def_conf[p]
                            + dcw
                        )
                        def_conf[p] = max(0.0, min(d_c, confidence_max_sum))
                        def_last_day[p] = u_day
                else:
                    def_conf[p] = off_conf[p]
                    def_last_day[p] = off_last_day[p]
            pending_pos = 0
            last_update_idx = update_idx

        side1 = match_index * 2
        side2 = side1 + 1
        day_number = match_day_numbers[match_index]

        for s in (side1, side2):
            st = side_starts[s]
            ln = side_lengths[s]
            has_nc = False
            has_rev = False
            for item in range(ln):
                occ = st + item
                p = player_indices[occ]
                if off_last_day[p] < 0 or (use_off_def_split and def_last_day[p] < 0):
                    has_nc = True
                if has_reversion_arr:
                    per = rating_reversion_period[occ]
                    prev = cur_period[p]
                    if prev < 0:
                        cur_period[p] = per
                    elif per != prev:
                        has_rev = True
                        p_cnt = cur_period_count[p]
                        if p_cnt > 0.0:
                            cur_slot = hist_cursor[p]
                            hist_count[p, cur_slot] = p_cnt
                            hist_cursor[p] = (cur_slot + 1) % lookback
                            comp_w = 0
                            cnt_sum = 0.0
                            for h_i in range(lookback):
                                w_h = hist_count[p, h_i]
                                if w_h > 0.0:
                                    comp_w += 1
                                    cnt_sum += w_h
                            if (
                                comp_w >= rating_reversion_min_periods
                                and cnt_sum >= rating_reversion_min_count
                                and rating_reversion_population_anchor != _REVERSION_ANCHOR_HISTORY
                            ):
                                ps = offense_update_prior_strength[occ]
                                if not math.isnan(ps):
                                    var = (
                                        rating_reversion_retention
                                        * rating_reversion_retention
                                        / (ps + off_conf[p])
                                        + (
                                            1.0
                                            - rating_reversion_retention
                                            * rating_reversion_retention
                                        )
                                        / ps
                                    )
                                    off_conf[p] = max(0.0, 1.0 / var - ps)
                        cur_period[p] = per
                        cur_period_count[p] = 0.0
                    occ_cnt = rating_reversion_count[occ]
                    if math.isfinite(occ_cnt) and occ_cnt > 0.0:
                        cur_period_count[p] += occ_cnt
            side_has_newcomer[s] = has_nc
            side_has_reversion[s] = has_rev

        s1_off_perf = _side_weighted_performance(
            side1, side_starts, side_lengths, performance, performance_valid, participation_weight
        )
        s2_off_perf = _side_weighted_performance(
            side2, side_starts, side_lengths, performance, performance_valid, participation_weight
        )
        s1_def_mean = _side_weighted_performance(
            side1,
            side_starts,
            side_lengths,
            defense_performance,
            defense_performance_valid,
            defense_weight,
        )
        s2_def_mean = _side_weighted_performance(
            side2,
            side_starts,
            side_lengths,
            defense_performance,
            defense_performance_valid,
            defense_weight,
        )
        if use_off_def_split:
            s1_comp = _side_has_complete_valid_values(
                side1, side_starts, side_lengths, defense_performance_valid, defense_weight
            )
            s2_comp = _side_has_complete_valid_values(
                side2, side_starts, side_lengths, defense_performance_valid, defense_weight
            )
            s1_def_perf = (
                s1_def_mean if s1_comp and not math.isnan(s1_def_mean) else 1.0 - s2_off_perf
            )
            s2_def_perf = (
                s2_def_mean if s2_comp and not math.isnan(s2_def_mean) else 1.0 - s1_off_perf
            )
        else:
            s1_def_perf = s1_off_perf
            s2_def_perf = s2_off_perf

        side_def_perf_arr[side1] = s1_def_perf
        side_def_perf_arr[side2] = s2_def_perf
        side_def_mean_arr[side1] = s1_def_mean
        side_def_mean_arr[side2] = s2_def_mean

        for s_idx in range(2):
            s = side1 if s_idx == 0 else side2
            t_def_perf = s1_def_perf if s_idx == 0 else s2_def_perf
            t_def_mean = s1_def_mean if s_idx == 0 else s2_def_mean
            st = side_starts[s]
            ln = side_lengths[s]
            for item in range(ln):
                occ = st + item
                p = player_indices[occ]
                if has_conf_shock:
                    _apply_confidence_shock_numba(
                        off_conf, def_conf, p, confidence_shock[occ], use_off_def_split
                    )
                ocw = 0.0
                if performance_valid[occ]:
                    m_off = _offense_update_multiplier_numba(
                        off_conf[p],
                        offense_update_prior_strength[occ],
                        rating_change_multiplier_offense,
                        min_rating_change_multiplier_ratio,
                        confidence_value_denom,
                        confidence_weight,
                    )
                    occ_off_step[occ] = _newcomer_step(
                        _offense_step_numba(
                            m_off,
                            participation_weight[occ],
                            off_conf[p],
                            offense_update_prior_strength[occ],
                            arithmetic_log_step,
                        ),
                        entry_uncertainty[p],
                        rating_change_multiplier_offense * off_entry_w[p],
                    )
                    if math.isfinite(participation_weight[occ]) and participation_weight[occ] > 0.0:
                        ocw = participation_weight[occ]
                        occ_off_conf_pos[occ] = True

                dcw = 0.0
                if not math.isnan(t_def_perf) and (use_off_def_split or performance_valid[occ]):
                    if use_off_def_split:
                        dp = t_def_perf
                        if defense_performance_valid[occ] and not math.isnan(t_def_mean):
                            dp = t_def_perf + (defense_performance[occ] - t_def_mean)
                    else:
                        dp = performance[occ]
                    occ_def_perf[occ] = dp
                    occ_has_def_update[occ] = True
                    if math.isfinite(defense_weight[occ]):
                        m_def = _applied_multiplier_numba(
                            def_conf[p],
                            rating_change_multiplier_defense,
                            min_rating_change_multiplier_ratio,
                            confidence_value_denom,
                            confidence_weight,
                        )
                        occ_def_step[occ] = _bounded_step_numba(m_def, defense_weight[occ])
                        if defense_weight[occ] > 0.0:
                            dcw = defense_weight[occ]
                            occ_def_conf_pos[occ] = True

                pending_p[pending_pos] = p
                pending_ocw[pending_pos] = ocw
                pending_dcw[pending_pos] = dcw
                pending_day[pending_pos] = day_number
                pending_pos += 1

        if last_update_idx == -1:
            last_update_idx = update_idx

    return (
        occ_off_step,
        occ_def_step,
        occ_def_perf,
        occ_has_def_update,
        occ_off_conf_pos,
        occ_def_conf_pos,
        side_has_newcomer,
        side_has_reversion,
        side_def_perf_arr,
        side_def_mean_arr,
    )


@njit(inline="always")
def _vec_score_exact(
    feature_ids: np.ndarray,
    coeff_mat: np.ndarray,
    intercept_vec: np.ndarray,
    pr: np.ndarray,
    tr: np.ndarray,
    opp: np.ndarray,
    extra_values: np.ndarray,
    occurrence: int,
    item: int,
    reference_rating: float,
    teammate_col: int,
    side_teammate: np.ndarray,
    out_score: np.ndarray,
    K: int,
) -> None:
    """Bit-identical to ``_score_compiled_performance`` across K lanes simultaneously."""
    for k in range(K):
        out_score[k] = intercept_vec[k]
    n_features = feature_ids.shape[0]
    for idx in range(n_features):
        fid = feature_ids[idx]
        if fid >= _EXTRA_FEATURE_OFFSET:
            if fid < _OPPONENT_CONTEXT_OFFSET:
                col = fid - _EXTRA_FEATURE_OFFSET
                if col == teammate_col:
                    for k in range(K):
                        out_score[k] += coeff_mat[idx, k] * side_teammate[item, k]
                else:
                    val = extra_values[occurrence, col]
                    for k in range(K):
                        out_score[k] += coeff_mat[idx, k] * val
            else:
                col = fid - _OPPONENT_CONTEXT_OFFSET
                if col == teammate_col:
                    for k in range(K):
                        out_score[k] += coeff_mat[idx, k] * (opp[k] * side_teammate[item, k])
                else:
                    val = extra_values[occurrence, col]
                    for k in range(K):
                        out_score[k] += coeff_mat[idx, k] * (opp[k] * val)
        elif fid == 0:
            for k in range(K):
                out_score[k] += coeff_mat[idx, k] * pr[k]
        elif fid == 4 or fid == 6:
            for k in range(K):
                out_score[k] += coeff_mat[idx, k] * opp[k]
        elif fid == 1:
            for k in range(K):
                out_score[k] += coeff_mat[idx, k] * _safe_log_rating_numba(pr[k])
        elif fid == 2:
            for k in range(K):
                out_score[k] += coeff_mat[idx, k] * tr[k]
        elif fid == 3:
            for k in range(K):
                out_score[k] += coeff_mat[idx, k] * _safe_log_rating_numba(tr[k])
        elif fid == 5 or fid == 7:
            for k in range(K):
                out_score[k] += coeff_mat[idx, k] * _safe_log_rating_numba(opp[k])
        elif fid == 8:
            for k in range(K):
                out_score[k] += coeff_mat[idx, k] * (pr[k] - opp[k])
        elif fid == 9:
            for k in range(K):
                out_score[k] += coeff_mat[idx, k] * (tr[k] - pr[k])
        elif fid == 10 or fid == 11:
            for k in range(K):
                out_score[k] += coeff_mat[idx, k] * (tr[k] - opp[k])
        elif fid == 12:
            for k in range(K):
                out_score[k] += coeff_mat[idx, k] * (0.5 * pr[k] + 0.5 * opp[k])
        elif fid == 13:
            for k in range(K):
                out_score[k] += coeff_mat[idx, k] * _safe_log_rating_numba(
                    0.5 * pr[k] + 0.5 * opp[k]
                )
        elif fid == 14:
            for k in range(K):
                out_score[k] += coeff_mat[idx, k] * (pr[k] - reference_rating)
        elif fid == 15:
            for k in range(K):
                out_score[k] += coeff_mat[idx, k] * (
                    (0.5 * pr[k] + 0.5 * opp[k]) - reference_rating
                )


@njit(inline="always")
def _vec_pred_from_score(
    score_val: float,
    target_model_id: int,
    min_prediction: float,
    max_prediction: float,
    zero_inflated_probability: float,
) -> float:
    if target_model_id == 0:
        val = score_val
        if not math.isnan(min_prediction):
            val = max(min_prediction, val)
        if not math.isnan(max_prediction):
            val = min(max_prediction, val)
        return val
    return _prediction_from_score(
        score_val, target_model_id, min_prediction, max_prediction, zero_inflated_probability
    )


@njit(cache=True)
def _vec_league_start_ratings(
    current_day: int,
    league_index: int,
    members: LeagueMembers,
    pool_ratings: np.ndarray,
    pool_last_day: np.ndarray,
    default_start_rating: float,
    use_quantile: bool,
    quantile_q: float,
    population_first_days: np.ndarray,
    max_days_ago: int,
    out_cached: np.ndarray,
    cache_index: int,
    sort_buf: np.ndarray,
    K: int,
) -> None:
    active = _active_population_entities(
        current_day, league_index, members, pool_last_day, max_days_ago
    )
    count = active.shape[0]
    if count == 0:
        for k in range(K):
            out_cached[cache_index, k] = default_start_rating
        return
    first_day = population_first_days[cache_index]
    if not use_quantile or first_day < 0 or current_day - first_day < max_days_ago:
        for k in range(K):
            total = 0.0
            for i in range(count):
                total += pool_ratings[active[i], k]
            out_cached[cache_index, k] = total / count
        return
    position = quantile_q * (count - 1)
    lower_index = int(math.floor(position))
    upper_index = int(math.ceil(position))
    upper_weight = position - lower_index
    for k in range(K):
        for i in range(count):
            sort_buf[i] = pool_ratings[active[i], k]
        lower_value, upper_value = _sorted_pair(sort_buf[:count], lower_index, upper_index)
        if lower_index == upper_index:
            out_cached[cache_index, k] = lower_value
        else:
            out_cached[cache_index, k] = (
                lower_value * (1.0 - upper_weight) + upper_value * upper_weight
            )


@njit(cache=True)
def _vec_cached_active_pop_mean(
    current_day: int,
    league_index: int,
    members: LeagueMembers,
    pool_ratings: np.ndarray,
    pool_last_day: np.ndarray,
    max_days_ago: int,
    fallback: np.ndarray,
    pop_sums: np.ndarray,
    pop_counts: np.ndarray,
    out_anchor: np.ndarray,
    K: int,
) -> None:
    cache_index = league_index + 1
    count = pop_counts[cache_index]
    if count < 0:
        active = _active_population_entities(
            current_day, league_index, members, pool_last_day, max_days_ago
        )
        count = active.shape[0]
        for k in range(K):
            pop_sums[cache_index, k] = 0.0
        for i in range(count):
            for k in range(K):
                pop_sums[cache_index, k] += pool_ratings[active[i], k]
        pop_counts[cache_index] = count
    if count == 0:
        for k in range(K):
            out_anchor[k] = fallback[k]
    else:
        for k in range(K):
            out_anchor[k] = pop_sums[cache_index, k] / count


@njit(cache=True)
def _vec_shift_pop_sum(
    player_index: int,
    delta: np.ndarray,
    current_day: int,
    player_league_indices: np.ndarray,
    pool_last_day: np.ndarray,
    max_days_ago: int,
    pop_sums: np.ndarray,
    pop_counts: np.ndarray,
    K: int,
) -> None:
    ld = pool_last_day[player_index]
    if ld < 0 or current_day - ld > max_days_ago:
        return
    if pop_counts[0] >= 0:
        for k in range(K):
            pop_sums[0, k] += delta[k]
    league_index = player_league_indices[player_index]
    if league_index >= 0 and pop_counts[league_index + 1] >= 0:
        ci = league_index + 1
        for k in range(K):
            pop_sums[ci, k] += delta[k]


@njit(cache=True, nogil=True)
def run_vectorized_loss_kernel(
    feature_ids: np.ndarray,
    coeff_mat: np.ndarray,
    intercept_vec: np.ndarray,
    defense_intercept_vec: np.ndarray,
    reference_rating: float,
    target_model_id: int,
    min_prediction: float,
    max_prediction: float,
    zero_inflated_probability: float,
    loss_id: int,
    use_direct_mse_sum: bool,
    loss_weights: np.ndarray,
    side_starts: np.ndarray,
    side_lengths: np.ndarray,
    match_day_numbers: np.ndarray,
    match_update_indices: np.ndarray,
    player_indices: np.ndarray,
    player_league_indices: np.ndarray,
    player_start_ratings: np.ndarray,
    player_defense_start_ratings: np.ndarray,
    performance: np.ndarray,
    performance_valid: np.ndarray,
    participation_weight: np.ndarray,
    projected_participation_weight: np.ndarray,
    projected_defense_weight: np.ndarray,
    defense_weight: np.ndarray,
    extra_values: np.ndarray,
    rating_reversion_period: np.ndarray,
    rating_reversion_count: np.ndarray,
    rating_reversion_retention: float,
    rating_reversion_defense_retention: float,
    rating_reversion_min_periods: int,
    rating_reversion_min_count: float,
    rating_reversion_population_anchor: int,
    reversion_lookback: int,
    use_off_def_split: bool,
    shared_defense_credit: bool,
    defense_prediction_uses_opponent_role: bool,
    defense_opponent_context: bool,
    defense_context_weight: np.ndarray,
    defense_prediction_uses_observed_team_mixture: bool,
    use_projected_participation_weight: bool,
    arithmetic_log_step: bool,
    default_start_rating: float,
    start_use_league_quantile: bool,
    start_league_quantile: float,
    start_max_days_ago: int,
    default_defense_start_rating: float,
    start_defense_use_league_quantile: bool,
    start_defense_league_quantile: float,
    start_defense_max_days_ago: int,
    teammate_col: int,
    teammate_log: bool,
    teammate_start_level: float,
    league_weight: np.ndarray,
    side_team_entity: np.ndarray,
    team_entity_prior_strength: float,
    team_entity_max_weight: float,
    team_entity_retention: float,
    # Precomputed invariant schedule:
    occ_off_step: np.ndarray,
    occ_def_step: np.ndarray,
    occ_def_perf: np.ndarray,
    occ_has_def_update: np.ndarray,
    occ_off_conf_pos: np.ndarray,
    occ_def_conf_pos: np.ndarray,
    side_has_newcomer: np.ndarray,
    side_has_reversion: np.ndarray,
    # Scratch arrays (pre-allocated for K lanes):
    off_ratings: np.ndarray,
    def_ratings: np.ndarray,
    frozen_off_ratings: np.ndarray,
    frozen_def_ratings: np.ndarray,
    off_last_day: np.ndarray,
    def_last_day: np.ndarray,
    frozen_off_last_day: np.ndarray,
    frozen_def_last_day: np.ndarray,
    start_pop_first_days: np.ndarray,
    start_def_pop_first_days: np.ndarray,
    cached_off_starts: np.ndarray,
    cached_def_starts: np.ndarray,
    pop_off_sums: np.ndarray,
    pop_off_counts: np.ndarray,
    pop_def_sums: np.ndarray,
    pop_def_counts: np.ndarray,
    rev_cur_period: np.ndarray,
    rev_cur_count: np.ndarray,
    rev_cur_off_sum: np.ndarray,
    rev_cur_def_sum: np.ndarray,
    rev_hist_cursor: np.ndarray,
    rev_hist_count: np.ndarray,
    rev_hist_off: np.ndarray,
    rev_hist_def: np.ndarray,
    team_entity_values: np.ndarray,
    team_entity_weights: np.ndarray,
    team_entity_periods: np.ndarray,
    pending_player_indices: np.ndarray,
    pending_off_changes: np.ndarray,
    pending_def_changes: np.ndarray,
    pending_off_conf_pos: np.ndarray,
    pending_def_conf_pos: np.ndarray,
    pending_day_numbers: np.ndarray,
    pending_team_ids: np.ndarray,
    pending_team_changes: np.ndarray,
    pending_team_weights: np.ndarray,
    side1_pred_off: np.ndarray,
    side2_pred_off: np.ndarray,
    side1_teammate: np.ndarray,
    side2_teammate: np.ndarray,
    sort_buf: np.ndarray,
    row_losses: np.ndarray,
    current_league_pool: tuple | None = None,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Run K bit-exact replays in lockstep. Returns (kept_pos, direct_mse_sums, lane_failed)."""
    K = coeff_mat.shape[1]
    n_matches = match_day_numbers.shape[0]
    if current_league_pool is not None:
        (
            row_league_indices,
            league_start_ratings,
            league_defense_start_ratings,
            frozen_player_league_indices,
        ) = current_league_pool
    has_team_entity = side_team_entity.shape[0] > 0
    has_reversion_arr = rating_reversion_period.shape[0] > 0
    track_history_sums = (
        has_reversion_arr and rating_reversion_population_anchor == _REVERSION_ANCHOR_HISTORY
    )
    lookback = reversion_lookback

    direct_mse_sums = np.zeros(K, dtype=np.float64)
    lane_failed = np.zeros(K, dtype=np.bool_)

    # Teammate population state per lane
    tm_day = -1
    tm_day_sum = np.zeros(K, dtype=np.float64)
    tm_day_weight = 0.0
    tm_level_sum = np.zeros(K, dtype=np.float64)
    tm_level_weight = 0.0

    # Small match-local lane vectors (stack-friendly)
    s1_off_r = np.empty(K, dtype=np.float64)
    s1_def_r = np.empty(K, dtype=np.float64)
    s2_off_r = np.empty(K, dtype=np.float64)
    s2_def_r = np.empty(K, dtype=np.float64)
    s1_te_val = np.zeros(K, dtype=np.float64)
    s2_te_val = np.zeros(K, dtype=np.float64)
    tmp_pr = np.empty(K, dtype=np.float64)
    tmp_tr = np.empty(K, dtype=np.float64)
    tmp_opp = np.empty(K, dtype=np.float64)
    tmp_score = np.empty(K, dtype=np.float64)
    tmp_pred_off = np.empty(K, dtype=np.float64)
    tmp_pred_def = np.empty(K, dtype=np.float64)
    shared_obs_pred = np.empty(K, dtype=np.float64)
    shared_ctx_pred = np.empty(K, dtype=np.float64)
    tmp_anchor = np.empty(K, dtype=np.float64)
    tmp_delta = np.empty(K, dtype=np.float64)
    tmp_num = np.empty(K, dtype=np.float64)
    tmp_res_sum = np.empty(K, dtype=np.float64)
    tmp_wsum = np.empty(K, dtype=np.float64)

    pending_position = 0
    pending_occ_start = 0
    last_update_index = -1
    pending_team_count = 0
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
    every_row_reads_pool = rating_reversion_population_anchor == _REVERSION_ANCHOR_POPULATION
    # ``pool_members`` holds the leagues of every row before this one's players.
    pool_synced_row = 0
    kept_pos = 0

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
                start_pool_day = cached_start_day

            for u in range(pending_position):
                p = pending_player_indices[u]
                u_day = pending_day_numbers[u]
                if pending_off_conf_pos[u]:
                    off_last_day[p] = u_day
                for k in range(K):
                    off_ratings[p, k] += pending_off_changes[u, k]
                if use_off_def_split:
                    if pending_def_conf_pos[u]:
                        def_last_day[p] = u_day
                    for k in range(K):
                        def_ratings[p, k] += pending_def_changes[u, k]
                else:
                    def_last_day[p] = off_last_day[p]
                if current_league_pool is not None and (
                    pending_off_conf_pos[u] or (use_off_def_split and pending_def_conf_pos[u])
                ):
                    new_li = row_league_indices[pending_occ_start + u]
                    if new_li >= 0:
                        player_league_indices[p] = new_li
                        if off_last_day[p] >= 0 and start_pop_first_days[new_li + 1] < 0:
                            start_pop_first_days[new_li + 1] = u_day
                        if (
                            use_off_def_split
                            and def_last_day[p] >= 0
                            and start_def_pop_first_days[new_li + 1] < 0
                        ):
                            start_def_pop_first_days[new_li + 1] = u_day

            if pending_team_count > 0:
                for t_i in range(pending_team_count):
                    tid = pending_team_ids[t_i]
                    for k in range(K):
                        team_entity_values[tid, k] += pending_team_changes[t_i, k]
                    nw = team_entity_weights[tid] + pending_team_weights[t_i]
                    team_entity_weights[tid] = (
                        team_entity_max_weight if nw > team_entity_max_weight else nw
                    )
                pending_team_count = 0

            pending_position = 0
            last_update_index = update_index

        side1 = match_index * 2
        side2 = side1 + 1
        if current_league_pool is not None and pending_position == 0:
            pending_occ_start = side_starts[side1]
        day_number = match_day_numbers[match_index]
        if cached_start_day != day_number:
            cached_off_starts[:, :] = math.nan
            cached_def_starts[:, :] = math.nan
            pop_off_counts[:] = -1
            pop_def_counts[:] = -1
            if current_league_pool is not None and start_pool_day != day_number:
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

        pool_is_live = start_pool_day != day_number
        if pool_is_live:
            pool_off_r = off_ratings
            pool_def_r = def_ratings
            pool_off_ld = off_last_day
            pool_def_ld = def_last_day
            pool_pli = player_league_indices
        else:
            pool_off_r = frozen_off_ratings
            pool_def_r = frozen_def_ratings
            pool_off_ld = frozen_off_last_day
            pool_def_ld = frozen_def_last_day
            if current_league_pool is not None:
                pool_pli = frozen_player_league_indices
            else:
                pool_pli = player_league_indices

        # 1. Newcomer start ratings (only on sides with unseen players)
        for s_idx in range(2):
            s = side1 if s_idx == 0 else side2
            if not side_has_newcomer[s]:
                continue
            st = side_starts[s]
            ln = side_lengths[s]
            for item in range(ln):
                occ = st + item
                p = player_indices[occ]
                init_off = off_last_day[p] < 0
                init_def = use_off_def_split and def_last_day[p] < 0
                if not init_off and not init_def:
                    continue
                if current_league_pool is not None:
                    li = row_league_indices[occ]
                    if init_off and (not use_off_def_split or init_def) and li >= 0:
                        player_league_indices[p] = li
                else:
                    li = player_league_indices[p]
                ci = li + 1
                if init_off:
                    if start_pop_first_days[ci] < 0:
                        start_pop_first_days[ci] = day_number
                    if not math.isfinite(cached_off_starts[ci, 0]):
                        if current_league_pool is not None:
                            psr = league_start_ratings[li] if li >= 0 else math.nan
                        else:
                            psr = player_start_ratings[p]
                        ld_sr = psr if math.isfinite(psr) else default_start_rating
                        _vec_league_start_ratings(
                            day_number,
                            li,
                            pool_members,
                            pool_off_r,
                            pool_off_ld,
                            ld_sr,
                            start_use_league_quantile,
                            start_league_quantile,
                            start_pop_first_days,
                            start_max_days_ago,
                            cached_off_starts,
                            ci,
                            sort_buf,
                            K,
                        )
                    for k in range(K):
                        off_ratings[p, k] = cached_off_starts[ci, k]
                if init_def:
                    if start_def_pop_first_days[ci] < 0:
                        start_def_pop_first_days[ci] = day_number
                    if not math.isfinite(cached_def_starts[ci, 0]):
                        if current_league_pool is not None:
                            pdsr = league_defense_start_ratings[li] if li >= 0 else math.nan
                        else:
                            pdsr = player_defense_start_ratings[p]
                        ld_dsr = pdsr if math.isfinite(pdsr) else default_defense_start_rating
                        _vec_league_start_ratings(
                            day_number,
                            li,
                            pool_members,
                            pool_def_r,
                            pool_def_ld,
                            ld_dsr,
                            start_defense_use_league_quantile,
                            start_defense_league_quantile,
                            start_def_pop_first_days,
                            start_defense_max_days_ago,
                            cached_def_starts,
                            ci,
                            sort_buf,
                            K,
                        )
                    for k in range(K):
                        def_ratings[p, k] = cached_def_starts[ci, k]

        # 2. Period reversion (fast path: only do transition logic when side_has_reversion)
        if has_reversion_arr:
            for s_idx in range(2):
                s = side1 if s_idx == 0 else side2
                st = side_starts[s]
                ln = side_lengths[s]
                if side_has_reversion[s]:
                    for item in range(ln):
                        occ = st + item
                        p = player_indices[occ]
                        per = rating_reversion_period[occ]
                        prev = rev_cur_period[p]
                        if prev < 0:
                            rev_cur_period[p] = per
                        elif per != prev:
                            p_cnt = rev_cur_count[p]
                            if p_cnt > 0.0:
                                cur_slot = rev_hist_cursor[p]
                                rev_hist_count[p, cur_slot] = p_cnt
                                if track_history_sums:
                                    for k in range(K):
                                        rev_hist_off[p, cur_slot, k] = rev_cur_off_sum[p, k] / p_cnt
                                        if use_off_def_split:
                                            rev_hist_def[p, cur_slot, k] = (
                                                rev_cur_def_sum[p, k] / p_cnt
                                            )
                                rev_hist_cursor[p] = (cur_slot + 1) % lookback
                                comp_w = 0
                                cnt_sum = 0.0
                                for h_i in range(lookback):
                                    w_h = rev_hist_count[p, h_i]
                                    if w_h > 0.0:
                                        comp_w += 1
                                        cnt_sum += w_h
                                if (
                                    comp_w >= rating_reversion_min_periods
                                    and cnt_sum >= rating_reversion_min_count
                                ):
                                    if rating_reversion_population_anchor == _REVERSION_ANCHOR_ZERO:
                                        for k in range(K):
                                            tmp_anchor[k] = 0.0
                                    elif (
                                        rating_reversion_population_anchor
                                        == _REVERSION_ANCHOR_POPULATION
                                    ):
                                        if current_league_pool is not None:
                                            li = row_league_indices[occ]
                                        else:
                                            li = player_league_indices[p]
                                        for k in range(K):
                                            tmp_pr[k] = off_ratings[p, k]
                                        _vec_cached_active_pop_mean(
                                            day_number,
                                            li,
                                            pool_members,
                                            pool_off_r,
                                            pool_off_ld,
                                            start_max_days_ago,
                                            tmp_pr,
                                            pop_off_sums,
                                            pop_off_counts,
                                            tmp_anchor,
                                            K,
                                        )
                                    else:
                                        for k in range(K):
                                            s_o = 0.0
                                            for h_i in range(lookback):
                                                w_h = rev_hist_count[p, h_i]
                                                if w_h > 0.0:
                                                    s_o += rev_hist_off[p, h_i, k] * w_h
                                            tmp_anchor[k] = s_o / cnt_sum
                                    for k in range(K):
                                        prev_o = off_ratings[p, k]
                                        new_o = (
                                            rating_reversion_retention * prev_o
                                            + (1.0 - rating_reversion_retention) * tmp_anchor[k]
                                        )
                                        off_ratings[p, k] = new_o
                                        tmp_delta[k] = new_o - prev_o
                                    if pool_is_live:
                                        _vec_shift_pop_sum(
                                            p,
                                            tmp_delta,
                                            day_number,
                                            pool_pli,
                                            pool_off_ld,
                                            start_max_days_ago,
                                            pop_off_sums,
                                            pop_off_counts,
                                            K,
                                        )
                                    if use_off_def_split:
                                        if (
                                            rating_reversion_population_anchor
                                            == _REVERSION_ANCHOR_ZERO
                                        ):
                                            for k in range(K):
                                                tmp_anchor[k] = 0.0
                                        elif (
                                            rating_reversion_population_anchor
                                            == _REVERSION_ANCHOR_POPULATION
                                        ):
                                            if current_league_pool is not None:
                                                li = row_league_indices[occ]
                                            else:
                                                li = player_league_indices[p]
                                            for k in range(K):
                                                tmp_pr[k] = def_ratings[p, k]
                                            _vec_cached_active_pop_mean(
                                                day_number,
                                                li,
                                                pool_members,
                                                pool_def_r,
                                                pool_def_ld,
                                                start_defense_max_days_ago,
                                                tmp_pr,
                                                pop_def_sums,
                                                pop_def_counts,
                                                tmp_anchor,
                                                K,
                                            )
                                        else:
                                            for k in range(K):
                                                s_d = 0.0
                                                for h_i in range(lookback):
                                                    w_h = rev_hist_count[p, h_i]
                                                    if w_h > 0.0:
                                                        s_d += rev_hist_def[p, h_i, k] * w_h
                                                tmp_anchor[k] = s_d / cnt_sum
                                        for k in range(K):
                                            prev_d = def_ratings[p, k]
                                            new_d = (
                                                rating_reversion_defense_retention * prev_d
                                                + (1.0 - rating_reversion_defense_retention)
                                                * tmp_anchor[k]
                                            )
                                            def_ratings[p, k] = new_d
                                            tmp_delta[k] = new_d - prev_d
                                        if pool_is_live:
                                            _vec_shift_pop_sum(
                                                p,
                                                tmp_delta,
                                                day_number,
                                                pool_pli,
                                                pool_def_ld,
                                                start_defense_max_days_ago,
                                                pop_def_sums,
                                                pop_def_counts,
                                                K,
                                            )
                            rev_cur_period[p] = per
                            rev_cur_count[p] = 0.0
                            if track_history_sums:
                                for k in range(K):
                                    rev_cur_off_sum[p, k] = 0.0
                                    if use_off_def_split:
                                        rev_cur_def_sum[p, k] = 0.0
                        occ_cnt = rating_reversion_count[occ]
                        if math.isfinite(occ_cnt) and occ_cnt > 0.0:
                            rev_cur_count[p] += occ_cnt
                            if track_history_sums:
                                for k in range(K):
                                    rev_cur_off_sum[p, k] += off_ratings[p, k] * occ_cnt
                                    if use_off_def_split:
                                        rev_cur_def_sum[p, k] += def_ratings[p, k] * occ_cnt
                else:
                    for item in range(ln):
                        occ = st + item
                        p = player_indices[occ]
                        if rev_cur_period[p] < 0:
                            rev_cur_period[p] = rating_reversion_period[occ]
                        occ_cnt = rating_reversion_count[occ]
                        if math.isfinite(occ_cnt) and occ_cnt > 0.0:
                            rev_cur_count[p] += occ_cnt
                            if track_history_sums:
                                for k in range(K):
                                    rev_cur_off_sum[p, k] += off_ratings[p, k] * occ_cnt
                                    if use_off_def_split:
                                        rev_cur_def_sum[p, k] += def_ratings[p, k] * occ_cnt

        # 3. Teammate feature (lockstep K lanes)
        if teammate_col >= 0:
            for s_idx in range(2):
                s = side1 if s_idx == 0 else side2
                tm_buf = side1_teammate if s_idx == 0 else side2_teammate
                if tm_day != day_number:
                    for k in range(K):
                        tm_level_sum[k] += tm_day_sum[k]
                        tm_day_sum[k] = 0.0
                    tm_level_weight += tm_day_weight
                    tm_day_weight = 0.0
                    tm_day = day_number
                has_level = tm_level_weight > 0.0
                if has_level:
                    for k in range(K):
                        tmp_anchor[k] = tm_level_sum[k] / tm_level_weight
                else:
                    for k in range(K):
                        tmp_anchor[k] = teammate_start_level
                st = side_starts[s]
                ln = side_lengths[s]
                for k in range(K):
                    tmp_wsum[k] = 0.0
                w_sum = 0.0
                for item in range(ln):
                    occ = st + item
                    w = projected_participation_weight[occ]
                    if w > 0.0:
                        p = player_indices[occ]
                        for k in range(K):
                            tmp_wsum[k] += w * off_ratings[p, k]
                        w_sum += w
                for item in range(ln):
                    occ = st + item
                    p = player_indices[occ]
                    w = projected_participation_weight[occ]
                    own = w if w > 0.0 else 0.0
                    others = w_sum - own
                    if others <= 0.0:
                        raise ValueError(
                            "A teammate term needs a teammate with projected participation"
                        )
                    inv_others = others
                    if teammate_log:
                        for k in range(K):
                            tm_val = (tmp_wsum[k] - own * off_ratings[p, k]) / inv_others
                            tm_buf[item, k] = _safe_log_rating_numba(tm_val) - math.log(
                                tmp_anchor[k]
                            )
                    elif has_level:
                        for k in range(K):
                            tm_val = (tmp_wsum[k] - own * off_ratings[p, k]) / inv_others
                            tm_buf[item, k] = tm_val - tmp_anchor[k]
                    else:
                        for k in range(K):
                            tm_buf[item, k] = 0.0
                    realized = league_weight[occ]
                    if realized > 0.0:
                        for k in range(K):
                            tm_day_sum[k] += realized * off_ratings[p, k]
                        tm_day_weight += realized

        # 4. Side team ratings (lockstep K lanes)
        for s_idx in range(2):
            s = side1 if s_idx == 0 else side2
            out_o = s1_off_r if s_idx == 0 else s2_off_r
            out_d = s1_def_r if s_idx == 0 else s2_def_r
            st = side_starts[s]
            ln = side_lengths[s]
            for k in range(K):
                out_o[k] = 0.0
                out_d[k] = 0.0
            w_sum_o = 0.0
            w_sum_d = 0.0
            for item in range(ln):
                occ = st + item
                p = player_indices[occ]
                wo = (
                    projected_participation_weight[occ]
                    if use_projected_participation_weight
                    else 1.0
                )
                if wo > 0.0:
                    for k in range(K):
                        out_o[k] += off_ratings[p, k] * wo
                    w_sum_o += wo
                if use_off_def_split:
                    wd = (
                        projected_defense_weight[occ] if use_projected_participation_weight else 1.0
                    )
                    if wd > 0.0:
                        for k in range(K):
                            out_d[k] += def_ratings[p, k] * wd
                        w_sum_d += wd
            if w_sum_o > 0.0:
                for k in range(K):
                    out_o[k] = out_o[k] / w_sum_o
            if use_off_def_split:
                if w_sum_d > 0.0:
                    for k in range(K):
                        out_d[k] = out_d[k] / w_sum_d
            else:
                for k in range(K):
                    out_d[k] = out_o[k]

        # 5. Team entity pre-match
        if has_team_entity:
            for s_idx in range(2):
                s = side1 if s_idx == 0 else side2
                te_v = s1_te_val if s_idx == 0 else s2_te_val
                out_o = s1_off_r if s_idx == 0 else s2_off_r
                tid = side_team_entity[s]
                if tid >= 0:
                    if side_lengths[s] > 0 and has_reversion_arr:
                        per = rating_reversion_period[side_starts[s]]
                        if team_entity_periods[tid] != per:
                            if team_entity_periods[tid] != TEAM_ENTITY_NO_PERIOD:
                                for k in range(K):
                                    team_entity_values[tid, k] *= team_entity_retention
                                team_entity_weights[tid] *= team_entity_retention
                            team_entity_periods[tid] = per
                    for k in range(K):
                        tv = team_entity_values[tid, k]
                        te_v[k] = tv
                        out_o[k] += tv
                else:
                    for k in range(K):
                        te_v[k] = 0.0

        # 6. Score, accumulate loss, and queue updates for both sides (lockstep K lanes)
        for s_idx in range(2):
            side = side1 if s_idx == 0 else side2
            opp_side = side2 if s_idx == 0 else side1
            t_off_r = s1_off_r if s_idx == 0 else s2_off_r
            t_def_r = s1_def_r if s_idx == 0 else s2_def_r
            opp_off_r = s2_off_r if s_idx == 0 else s1_off_r
            opp_def_r = s2_def_r if s_idx == 0 else s1_def_r
            te_val = s1_te_val if s_idx == 0 else s2_te_val
            s_tm = side1_teammate if s_idx == 0 else side2_teammate
            o_tm = side2_teammate if s_idx == 0 else side1_teammate
            s_pred_off_buf = side1_pred_off if s_idx == 0 else side2_pred_off

            st = side_starts[side]
            ln = side_lengths[side]

            # Hoisted shared defense prediction (observed team mixture or opponent context)
            if ln > 0 and shared_defense_credit:
                if defense_prediction_uses_observed_team_mixture:
                    opp_st = side_starts[opp_side]
                    opp_ln = side_lengths[opp_side]
                    for k in range(K):
                        tmp_num[k] = 0.0
                    denom = 0.0
                    for o_item in range(opp_ln):
                        o_row = opp_st + o_item
                        w_ctx = defense_context_weight[o_row]
                        if w_ctx > 0.0:
                            o_p = player_indices[o_row]
                            for k in range(K):
                                tmp_pr[k] = off_ratings[o_p, k]
                            _vec_score_exact(
                                feature_ids,
                                coeff_mat,
                                defense_intercept_vec,
                                tmp_pr,
                                opp_off_r,
                                t_def_r,
                                extra_values,
                                o_row,
                                o_item,
                                reference_rating,
                                teammate_col,
                                o_tm,
                                tmp_score,
                                K,
                            )
                            for k in range(K):
                                p_val = _vec_pred_from_score(
                                    tmp_score[k],
                                    target_model_id,
                                    min_prediction,
                                    max_prediction,
                                    zero_inflated_probability,
                                )
                                if not math.isfinite(p_val):
                                    lane_failed[k] = True
                                tmp_num[k] += w_ctx * p_val
                            denom += w_ctx
                    if denom <= 0.0:
                        for k in range(K):
                            shared_obs_pred[k] = math.nan
                    else:
                        for k in range(K):
                            if not math.isfinite(tmp_num[k]):
                                lane_failed[k] = True
                            shared_obs_pred[k] = tmp_num[k] / denom
                elif defense_opponent_context:
                    opp_st = side_starts[opp_side]
                    opp_ln = side_lengths[opp_side]
                    for k in range(K):
                        tmp_num[k] = 0.0
                    denom = 0.0
                    if defense_prediction_uses_opponent_role:
                        c_pr = opp_off_r
                        c_tr = opp_off_r
                        c_opp = t_def_r
                    else:
                        c_pr = t_def_r
                        c_tr = t_def_r
                        c_opp = opp_off_r
                    for o_item in range(opp_ln):
                        o_row = opp_st + o_item
                        w_ctx = defense_context_weight[o_row]
                        if w_ctx > 0.0:
                            _vec_score_exact(
                                feature_ids,
                                coeff_mat,
                                defense_intercept_vec,
                                c_pr,
                                c_tr,
                                c_opp,
                                extra_values,
                                o_row,
                                o_item,
                                reference_rating,
                                teammate_col,
                                o_tm,
                                tmp_score,
                                K,
                            )
                            for k in range(K):
                                p_val = _vec_pred_from_score(
                                    tmp_score[k],
                                    target_model_id,
                                    min_prediction,
                                    max_prediction,
                                    zero_inflated_probability,
                                )
                                tmp_num[k] += w_ctx * p_val
                            denom += w_ctx
                    if denom <= 0.0:
                        for k in range(K):
                            shared_ctx_pred[k] = math.nan
                    else:
                        for k in range(K):
                            shared_ctx_pred[k] = tmp_num[k] / denom

            for item in range(ln):
                occ = st + item
                p = player_indices[occ]
                if has_team_entity:
                    for k in range(K):
                        tmp_pr[k] = off_ratings[p, k] + te_val[k]
                else:
                    for k in range(K):
                        tmp_pr[k] = off_ratings[p, k]
                _vec_score_exact(
                    feature_ids,
                    coeff_mat,
                    intercept_vec,
                    tmp_pr,
                    t_off_r,
                    opp_def_r,
                    extra_values,
                    occ,
                    item,
                    reference_rating,
                    teammate_col,
                    s_tm,
                    tmp_score,
                    K,
                )
                for k in range(K):
                    pv = _vec_pred_from_score(
                        tmp_score[k],
                        target_model_id,
                        min_prediction,
                        max_prediction,
                        zero_inflated_probability,
                    )
                    tmp_pred_off[k] = pv
                    if has_team_entity:
                        s_pred_off_buf[item, k] = pv

                lw = loss_weights[occ]
                if lw > 0.0:
                    y = performance[occ]
                    if loss_id == _LOSS_WEIGHTED_MSE:
                        if use_direct_mse_sum:
                            for k in range(K):
                                err = tmp_pred_off[k] - y
                                direct_mse_sums[k] += lw * err * err
                        else:
                            for k in range(K):
                                err = tmp_pred_off[k] - y
                                row_losses[k, kept_pos] = lw * err * err
                            kept_pos += 1
                    elif loss_id == _LOSS_BINOMIAL:
                        wy = lw * y
                        w1my = lw * (1.0 - y)
                        for k in range(K):
                            pk = tmp_pred_off[k]
                            if pk < _PROBABILITY_EPSILON:
                                pk = _PROBABILITY_EPSILON
                            elif pk > 1.0 - _PROBABILITY_EPSILON:
                                pk = 1.0 - _PROBABILITY_EPSILON
                            row_losses[k, kept_pos] = wy * math.log(pk) + w1my * math.log(1.0 - pk)
                        kept_pos += 1
                    else:
                        if y > 0.0:
                            ylogy = y * math.log(y)
                            for k in range(K):
                                rk = (
                                    tmp_pred_off[k]
                                    if tmp_pred_off[k] > _PROBABILITY_EPSILON
                                    else _PROBABILITY_EPSILON
                                )
                                row_losses[k, kept_pos] = (
                                    lw * 2.0 * (ylogy - y * math.log(rk) - y + rk)
                                )
                        else:
                            for k in range(K):
                                rk = (
                                    tmp_pred_off[k]
                                    if tmp_pred_off[k] > _PROBABILITY_EPSILON
                                    else _PROBABILITY_EPSILON
                                )
                                row_losses[k, kept_pos] = lw * 2.0 * rk
                        kept_pos += 1

                # Offense update
                ostep = occ_off_step[occ]
                if performance_valid[occ]:
                    y = performance[occ]
                    if target_model_id == 0:
                        for k in range(K):
                            pending_off_changes[pending_position, k] = (y - tmp_pred_off[k]) * ostep
                    else:
                        pass_score = (
                            arithmetic_log_step
                            and target_model_id == 1
                            and math.isnan(min_prediction)
                            and math.isnan(max_prediction)
                        )
                        for k in range(K):
                            if lane_failed[k]:
                                pending_off_changes[pending_position, k] = 0.0
                                continue
                            sc_k = tmp_score[k] if pass_score else math.nan
                            if target_model_id == 2 and not tmp_pred_off[k] > 0.0:
                                lane_failed[k] = True
                                pending_off_changes[pending_position, k] = 0.0
                                continue
                            if arithmetic_log_step and target_model_id == 2:
                                scaled = (
                                    _working_residual(
                                        y,
                                        tmp_pred_off[k],
                                        target_model_id,
                                        zero_inflated_probability,
                                    )
                                    * ostep
                                )
                                if not scaled > -1.0:
                                    lane_failed[k] = True
                                    pending_off_changes[pending_position, k] = 0.0
                                    continue
                            if arithmetic_log_step and target_model_id == 1:
                                if (y == 0.0 or y == 1.0) and ostep >= 1.0:
                                    lane_failed[k] = True
                                    pending_off_changes[pending_position, k] = 0.0
                                    continue
                                if math.isnan(sc_k) and not (0.0 < tmp_pred_off[k] < 1.0):
                                    lane_failed[k] = True
                                    pending_off_changes[pending_position, k] = 0.0
                                    continue
                            pending_off_changes[pending_position, k] = _rating_step(
                                y,
                                tmp_pred_off[k],
                                target_model_id,
                                zero_inflated_probability,
                                ostep,
                                arithmetic_log_step,
                                sc_k,
                            )
                else:
                    for k in range(K):
                        pending_off_changes[pending_position, k] = 0.0

                # Defense update
                if occ_has_def_update[occ] and math.isfinite(defense_weight[occ]):
                    if defense_prediction_uses_observed_team_mixture and shared_defense_credit:
                        for k in range(K):
                            tmp_pred_def[k] = shared_obs_pred[k]
                    elif defense_opponent_context and shared_defense_credit:
                        for k in range(K):
                            tmp_pred_def[k] = shared_ctx_pred[k]
                    elif not use_off_def_split and performance_valid[occ]:
                        for k in range(K):
                            tmp_pred_def[k] = tmp_pred_off[k]
                    elif defense_prediction_uses_observed_team_mixture:
                        # Unshared observed team mixture
                        opp_st = side_starts[opp_side]
                        opp_ln = side_lengths[opp_side]
                        for k in range(K):
                            tmp_num[k] = 0.0
                            tmp_opp[k] = def_ratings[p, k]
                        denom = 0.0
                        for o_item in range(opp_ln):
                            o_row = opp_st + o_item
                            w_ctx = defense_context_weight[o_row]
                            if w_ctx > 0.0:
                                o_p = player_indices[o_row]
                                for k in range(K):
                                    tmp_pr[k] = off_ratings[o_p, k]
                                _vec_score_exact(
                                    feature_ids,
                                    coeff_mat,
                                    defense_intercept_vec,
                                    tmp_pr,
                                    opp_off_r,
                                    tmp_opp,
                                    extra_values,
                                    o_row,
                                    o_item,
                                    reference_rating,
                                    teammate_col,
                                    o_tm,
                                    tmp_score,
                                    K,
                                )
                                for k in range(K):
                                    p_val = _vec_pred_from_score(
                                        tmp_score[k],
                                        target_model_id,
                                        min_prediction,
                                        max_prediction,
                                        zero_inflated_probability,
                                    )
                                    if not math.isfinite(p_val):
                                        lane_failed[k] = True
                                    tmp_num[k] += w_ctx * p_val
                                denom += w_ctx
                        if denom <= 0.0:
                            for k in range(K):
                                tmp_pred_def[k] = math.nan
                        else:
                            for k in range(K):
                                tmp_pred_def[k] = tmp_num[k] / denom
                    else:
                        if defense_prediction_uses_opponent_role:
                            for k in range(K):
                                tmp_pr[k] = opp_off_r[k]
                                tmp_tr[k] = opp_off_r[k]
                                tmp_opp[k] = (
                                    t_def_r[k] if shared_defense_credit else def_ratings[p, k]
                                )
                        else:
                            for k in range(K):
                                tmp_pr[k] = (
                                    t_def_r[k] if shared_defense_credit else def_ratings[p, k]
                                )
                                tmp_tr[k] = t_def_r[k]
                                tmp_opp[k] = opp_off_r[k]
                        _vec_score_exact(
                            feature_ids,
                            coeff_mat,
                            defense_intercept_vec,
                            tmp_pr,
                            tmp_tr,
                            tmp_opp,
                            extra_values,
                            occ,
                            item,
                            reference_rating,
                            teammate_col,
                            s_tm,
                            tmp_score,
                            K,
                        )
                        for k in range(K):
                            tmp_pred_def[k] = _vec_pred_from_score(
                                tmp_score[k],
                                target_model_id,
                                min_prediction,
                                max_prediction,
                                zero_inflated_probability,
                            )

                    dstep = occ_def_step[occ]
                    dperf = occ_def_perf[occ]
                    if target_model_id == 0:
                        if defense_opponent_context:
                            for k in range(K):
                                if math.isfinite(tmp_pred_def[k]):
                                    pending_def_changes[pending_position, k] = (
                                        dperf - tmp_pred_def[k]
                                    ) * dstep
                                else:
                                    pending_def_changes[pending_position, k] = 0.0
                        else:
                            for k in range(K):
                                pending_def_changes[pending_position, k] = (
                                    dperf - tmp_pred_def[k]
                                ) * dstep
                    else:
                        for k in range(K):
                            if lane_failed[k] or (
                                defense_opponent_context and not math.isfinite(tmp_pred_def[k])
                            ):
                                pending_def_changes[pending_position, k] = 0.0
                                continue
                            if target_model_id == 2 and (
                                not tmp_pred_def[k] > 0.0
                                or (
                                    arithmetic_log_step
                                    and not (dperf - tmp_pred_def[k]) / tmp_pred_def[k] * dstep
                                    > -1.0
                                )
                            ):
                                lane_failed[k] = True
                                pending_def_changes[pending_position, k] = 0.0
                                continue
                            # An unsplit side steps on the offense's own log-odds (tmp_score still
                            # holds them), as the scalar kernels do: a share within float
                            # precision of 0 or 1 has no log-odds of its own.
                            def_score = (
                                tmp_score[k]
                                if not use_off_def_split
                                and arithmetic_log_step
                                and target_model_id == 1
                                and math.isnan(min_prediction)
                                and math.isnan(max_prediction)
                                else math.nan
                            )
                            pending_def_changes[pending_position, k] = _rating_step(
                                dperf,
                                tmp_pred_def[k],
                                target_model_id,
                                zero_inflated_probability,
                                dstep,
                                arithmetic_log_step,
                                def_score,
                            )
                else:
                    for k in range(K):
                        pending_def_changes[pending_position, k] = 0.0

                pending_player_indices[pending_position] = p
                pending_off_conf_pos[pending_position] = occ_off_conf_pos[occ]
                pending_def_conf_pos[pending_position] = occ_def_conf_pos[occ]
                pending_day_numbers[pending_position] = day_number
                pending_position += 1

        # 7. Team entity side updates
        if has_team_entity and not math.isnan(team_entity_prior_strength):
            for s_idx in range(2):
                s = side1 if s_idx == 0 else side2
                tid = side_team_entity[s]
                if tid < 0:
                    continue
                s_pred_buf = side1_pred_off if s_idx == 0 else side2_pred_off
                st = side_starts[s]
                ln = side_lengths[s]
                for k in range(K):
                    tmp_res_sum[k] = 0.0
                w_sum = 0.0
                for item in range(ln):
                    occ = st + item
                    w = participation_weight[occ]
                    if performance_valid[occ] and math.isfinite(w) and w > 0.0:
                        y = performance[occ]
                        if target_model_id == 0:
                            for k in range(K):
                                tmp_res_sum[k] += w * (y - s_pred_buf[item, k])
                        else:
                            for k in range(K):
                                if not lane_failed[k]:
                                    tmp_res_sum[k] += w * _working_residual(
                                        y,
                                        s_pred_buf[item, k],
                                        target_model_id,
                                        zero_inflated_probability,
                                    )
                        w_sum += w
                if w_sum > 0.0:
                    step = w_sum / (team_entity_weights[tid] + team_entity_prior_strength + w_sum)
                    pending_team_ids[pending_team_count] = tid
                    for k in range(K):
                        pending_team_changes[pending_team_count, k] = step * tmp_res_sum[k] / w_sum
                    pending_team_weights[pending_team_count] = w_sum
                    pending_team_count += 1

        if last_update_index == -1:
            last_update_index = update_index

    return kept_pos, direct_mse_sums, lane_failed
