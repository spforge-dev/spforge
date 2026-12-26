from __future__ import annotations

import copy
import math
import os
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol, get_args, runtime_checkable

import numpy as np
from narwhals.typing import IntoFrameT
from scipy.optimize import minimize
from scipy.special import xlogy
from threadpoolctl import threadpool_limits

from spforge.ratings._compiled_performance_predictor import (
    NonFiniteRatingStateError,
    NonPositiveLogPredictionError,
)
from spforge.ratings._player_rating import PARTICIPATION_DEPENDENT_PERFORMANCE_FEATURES
from spforge.ratings.performance_calibration import PerformancePredictorFittedState
from spforge.ratings.player_performance_predictor import (
    COMPUTED_PERFORMANCE_FEATURES,
    PerformancePredictor,
    PredictedPerformanceSample,
    PredictedPerformanceSampleBatch,
)

# Fitted terms computed from the rating state, not read from a column.
_RATING_STATE_TERMS = PARTICIPATION_DEPENDENT_PERFORMANCE_FEATURES | COMPUTED_PERFORMANCE_FEATURES

OptimizerLoss = Literal["weighted_mse", "binomial", "poisson"]
_PROBABILITY_EPSILON = 1e-12
_WEIGHTED_MSE_MAX_ITERATIONS = 25
_BINOMIAL_MAX_ITERATIONS = 50
_POISSON_MAX_ITERATIONS = 50
# Structural (a search procedure value, never a result): what the coefficient search scores, in units of its
# start's loss, at coefficients whose replay has no finite loss (a log-link prediction at or below zero). L-BFGS-B's
# line search cannot backtrack from an infinite value and stops at its start; any finite value above the start
# (1) lets it backtrack, and its accepted steps only lower the loss, so the search never ends there.
_INFEASIBLE_SEARCH_LOSS = 1e3


def validate_optimizer_loss(loss: str, name: str = "loss") -> None:
    if loss not in get_args(OptimizerLoss):
        raise ValueError(f"{name} must be one of {', '.join(map(repr, get_args(OptimizerLoss)))}")


def poisson_deviance(predictions: np.ndarray, targets: np.ndarray, weights: np.ndarray) -> float:
    """Mean Poisson deviance per unit of exposure of rates (``targets``: events per exposure; ``weights``: exposure).

    ``2 * sum(w * (y * log(y / mu) - y + mu)) / sum(w)``, which is the deviance of the counts ``w * y`` around
    ``w * mu`` over the total exposure. A zero target contributes ``2 * w * mu``.
    """
    if bool(np.any(targets < 0.0)):
        raise ValueError("poisson loss requires non-negative targets")
    exposure_sum = float(np.sum(weights))
    if not exposure_sum:
        return math.inf
    rates = np.maximum(predictions, _PROBABILITY_EPSILON)
    deviance = 2.0 * (xlogy(targets, targets) - xlogy(targets, rates) - targets + rates)
    return float(np.sum(weights * deviance) / exposure_sum)


@runtime_checkable
class PredictionSampleCollector(Protocol):
    def fit_transform(self, df: IntoFrameT) -> Any: ...

    def enable_prediction_sample_collection(
        self,
        _enabled: bool = True,
        sample_target: str = "offense",
    ) -> None: ...

    @property
    def prediction_samples(self) -> list[PredictedPerformanceSample]: ...


@runtime_checkable
class PredictionSampleBatchCollector(PredictionSampleCollector, Protocol):
    def enable_prediction_sample_batch_collection(
        self,
        _enabled: bool = True,
        sample_target: str = "offense",
    ) -> None: ...

    @property
    def prediction_sample_batch(self) -> PredictedPerformanceSampleBatch | None: ...


@runtime_checkable
class PreparedPredictionSampleBatchCollector(PredictionSampleBatchCollector, Protocol):
    def _prepare_prediction_sample_batch_input(self, df: IntoFrameT) -> Any: ...

    def _collect_prediction_sample_batch_with_fixed_performance_predictor(
        self,
        _prepared_input: Any,
    ) -> PredictedPerformanceSampleBatch: ...

    def _evaluate_weighted_mse_loss_with_fixed_performance_predictor(
        self,
        _prepared_input: Any,
        coefficient_values: np.ndarray,
        intercept: float,
    ) -> float: ...

    def _replayed_offense_samples_with_fixed_performance_predictor(
        self,
        _prepared_input: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...


@dataclass
class PredictedPerformanceOptimizationResult:
    coefficients: dict[str, float]
    intercept: float
    loss_history: list[float]
    n_iterations: int
    rating_generator: Any
    telemetry: dict[str, Any] = field(default_factory=dict)

    @property
    def learned_coefficients(self) -> dict[str, float]:
        return self.coefficients


class PredictedPerformanceOptimizer:
    keep_held_centers: bool = False

    def __init__(
        self,
        rating_generator: Any,
        l2_penalty: float = 0.0,
        max_iterations: int | None = None,
        sample_target: str = "offense",
        loss: OptimizerLoss = "weighted_mse",
        fit_features: list[str] | None = None,
        fit_intercept: bool = True,
        replay_workers: int | None = None,
        backtrack_infeasible: bool = False,
        unclipped_search_start: bool = False,
        center_column_terms: bool = False,
        keep_held_centers: bool = False,
        center_held_terms: Sequence[str] | None = None,
    ):
        """``replay_workers`` threads evaluate a finite-difference gradient's
        replays concurrently, each on its own copy of the working generator
        (the prepared input is read-only and shared). The replays and their
        loss are the same at any count; ``None`` uses every CPU.

        ``backtrack_infeasible`` (correctness fix, per configuration; off
        reproduces the earlier output): coefficients whose replay has no finite
        loss (a log-link prediction at or below zero, or ratings that diverge
        until a prediction is not finite) score a finite value above
        the start for the search instead of infinity, so L-BFGS-B's line search
        backtracks from them instead of stopping at its start, where every
        replay-fitted term would keep its seed.

        ``unclipped_search_start`` (correctness fix, per configuration; off
        reproduces the earlier output): the least-squares start corrects the
        residuals of the predictor's link scores rather than of its clipped
        predictions. A row whose prediction sits at a bound has a clipped
        residual that does not see how far past the bound its score lies, so
        a term that pushed a whole group past it (a share rating's
        offensive-line term, every lineman predicted 0 against an observed
        0.00008) gets almost no correction and the search, on a loss that is
        flat there, keeps it.

        ``center_column_terms`` (per configuration; off reproduces the earlier
        output): a free term read from a row column is centered at its weighted
        mean on the replayed fit rows while the fit searches, as the terms
        computed from the rating state always are, and the fitted result folds
        the center into its intercept. In a rating without an intercept (a log
        target) an uncentered column term with a large mean (a log rate) moves
        every expectation's level with its coefficient, which the ratings own,
        so the replayed fit holds it near zero.

        ``keep_held_centers`` (correctness fix, per configuration; off
        reproduces the earlier output): the calibration fit of a subset of the
        terms keeps the centers of the terms it holds. Off, it keeps only the
        fitted terms' centers, so every held term's coefficient * center moves
        the level of a rating without an intercept."""
        validate_optimizer_loss(loss)
        self.rating_generator = rating_generator
        self.loss = loss
        self.fit_features = list(fit_features) if fit_features is not None else None
        self.fit_intercept = bool(fit_intercept)
        self.l2_penalty = l2_penalty
        self.max_iterations = (
            max_iterations if max_iterations is not None else self._default_max_iterations(loss)
        )
        self.sample_target = sample_target
        self.backtrack_infeasible = bool(backtrack_infeasible)
        self.unclipped_search_start = bool(unclipped_search_start)
        self.center_column_terms = bool(center_column_terms)
        self.keep_held_centers = bool(keep_held_centers)
        self.center_held_terms = tuple(center_held_terms) if center_held_terms else ()
        self.replay_workers = int(
            replay_workers if replay_workers is not None else (os.cpu_count() or 1)
        )
        if self.replay_workers < 1:
            raise ValueError("replay_workers must be positive")
        if self.l2_penalty < 0:
            raise ValueError("l2_penalty must be non-negative")
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be positive")
        if self.sample_target != "offense":
            raise ValueError("Only offense predicted performance optimization is supported")

    @threadpool_limits.wrap(limits=1, user_api="blas")
    def optimize(self, df: IntoFrameT) -> PredictedPerformanceOptimizationResult:
        coefficient_fit_generator = getattr(
            self.rating_generator,
            "coefficient_fit_generator",
            None,
        )
        working_generator = self._ensure_sample_collector(
            coefficient_fit_generator()
            if callable(coefficient_fit_generator)
            else copy.deepcopy(self.rating_generator)
        )
        predictor = self._ensure_performance_predictor(working_generator)
        predictor.fit_intercept = self.fit_intercept
        if self.fit_features == []:
            predictor.fit_features = []
        if self.keep_held_centers:
            predictor.keep_held_centers = True
        working_generator.fit_calibration(df)
        coefficients = dict(predictor.coefficients)
        intercept = float(predictor.intercept)
        if self.fit_features is not None:
            missing = [f for f in self.fit_features if f not in coefficients]
            if missing:
                raise ValueError(
                    f"fit_features must reference predictor coefficients; missing: {missing}"
                )
        if not isinstance(working_generator, PreparedPredictionSampleBatchCollector):
            raise TypeError(
                "PredictedPerformanceOptimizer requires compiled prepared-array support"
            )
        prepared_sample_input = working_generator._prepare_prediction_sample_batch_input(df)
        if prepared_sample_input is None:
            raise ValueError("PredictedPerformanceOptimizer requires compiled prepared-array input")
        if self.fit_features == [] and not self.fit_intercept:
            if self.loss == "weighted_mse":
                feature_names = tuple(coefficients)
                coefficient_values = np.asarray(
                    [coefficients[feature] for feature in feature_names],
                    dtype=np.float64,
                )
                loss = self._evaluate_prepared_weighted_mse_loss(
                    working_generator=working_generator,
                    prepared_sample_input=prepared_sample_input,
                    coefficient_values=coefficient_values,
                    intercept=intercept,
                )
                predictor_state = self._copy_predictor_state(predictor)
            else:
                loss, _, pass_predictor = self._evaluate(
                    working_generator=working_generator,
                    prepared_sample_input=prepared_sample_input,
                    coefficients=coefficients,
                    intercept=intercept,
                )
                predictor_state = self._copy_predictor_state(pass_predictor)

            result_generator = copy.deepcopy(self.rating_generator)
            result_predictor = self._ensure_performance_predictor(result_generator)
            self._restore_predictor_state(result_predictor, predictor_state)
            result_predictor.coefficients = dict(coefficients)
            result_predictor.intercept = float(intercept)
            result_predictor.fit_features = []
            result_predictor._target_model_explicit = False
            self._retain_learned_calibration(result_generator, working_generator)
            return PredictedPerformanceOptimizationResult(
                coefficients=dict(coefficients),
                intercept=float(intercept),
                loss_history=[float(loss)],
                n_iterations=1,
                rating_generator=result_generator,
            )
        return self._optimize_replayed(
            working_generator=working_generator,
            prepared_sample_input=prepared_sample_input,
            coefficients=coefficients,
            intercept=intercept,
            predictor=predictor,
        )

    def _optimize_replayed(
        self,
        *,
        working_generator: PreparedPredictionSampleBatchCollector,
        prepared_sample_input: Any,
        coefficients: dict[str, float],
        intercept: float,
        predictor: PerformancePredictor,
    ) -> PredictedPerformanceOptimizationResult:
        feature_names = tuple(coefficients)
        coefficient_values = np.asarray(
            [coefficients[feature] for feature in feature_names],
            dtype=np.float64,
        )
        frozen_indices = (
            np.asarray(
                [
                    index
                    for index, feature in enumerate(feature_names)
                    if feature not in self.fit_features
                ],
                dtype=np.int64,
            )
            if self.fit_features is not None
            else np.empty(0, dtype=np.int64)
        )
        free_coefficient_indices = np.asarray(
            [index for index in range(len(feature_names)) if index not in set(frozen_indices)],
            dtype=np.int64,
        )
        added_centers = self._center_free_computed_terms(
            working_generator=working_generator,
            prepared_sample_input=prepared_sample_input,
            predictor=predictor,
            free_coefficient_indices=free_coefficient_indices,
            center_column_terms=self.center_column_terms,
        )
        # The given intercept is on the raw terms (a fitted result folds these
        # centers into its intercept). A held intercept moves by
        # coefficient * center, so the search starts at the model it was given
        # and holds that model's level. A fitted intercept searches the level
        # itself: the centers only reparameterise its search.
        if not self.fit_intercept:
            for name in added_centers:
                intercept += coefficients[name] * predictor.feature_centers[name]
            predictor.intercept = float(intercept)
        if self.center_held_terms:
            held_added = self._center_held_computed_terms(
                working_generator=working_generator,
                prepared_sample_input=prepared_sample_input,
                predictor=predictor,
                held_names=self.center_held_terms,
            )
            added_centers = (*added_centers, *held_added)
        best_predictor_state = self._copy_predictor_state(predictor)
        initial_values = coefficient_values[free_coefficient_indices]
        if self.fit_intercept:
            initial_values = np.append(initial_values, intercept)

        # The least-squares start (the ratings held at the replay of the given
        # coefficients) and the weighted means of the free features there.
        start, free_feature_means, free_feature_scales = self._replayed_search_start(
            working_generator=working_generator,
            prepared_sample_input=prepared_sample_input,
            predictor=predictor,
            free_coefficient_indices=free_coefficient_indices,
            initial_values=initial_values,
        )
        if not self.fit_intercept:
            free_feature_means = np.zeros(free_coefficient_indices.size, dtype=np.float64)

        # Ratings sit at the target level, not at zero, so a fitted intercept
        # trades off almost one-for-one against every rating coefficient. The
        # search runs on the intercept at the mean feature values instead; the
        # loss and its optimum are unchanged, the search is conditioned.
        # Each free coefficient is searched per weighted standard deviation of
        # its feature (its effect on the prediction): L-BFGS-B's gradient
        # tolerance is absolute, and a context with a tiny spread (an opposing
        # defense's steal rate, sd ~0.0007) has a raw-coefficient gradient
        # below it while its optimum is still half the coefficient away (NBA 3P
        # opponent terms: the search stopped at its least-squares start).
        def to_search(values: np.ndarray) -> np.ndarray:
            free_values = values[: free_coefficient_indices.size]
            scaled = free_values * free_feature_scales
            if not self.fit_intercept:
                return scaled
            return np.append(scaled, values[-1] + float(np.dot(free_values, free_feature_means)))

        def unpack(values: np.ndarray) -> tuple[np.ndarray, float]:
            resolved_coefficients = coefficient_values.copy()
            free_values = values[: free_coefficient_indices.size] / free_feature_scales
            resolved_coefficients[free_coefficient_indices] = free_values
            resolved_intercept = (
                float(values[-1]) - float(np.dot(free_values, free_feature_means))
                if self.fit_intercept
                else float(intercept)
            )
            return resolved_coefficients, resolved_intercept

        loss_history: list[float] = []

        build_loss_context = getattr(working_generator, "_build_replayed_loss_context", None)
        loss_context = (
            build_loss_context(prepared_sample_input, self.loss)
            if callable(build_loss_context)
            else None
        )
        if loss_context is not None:
            return self._optimize_with_loss_context(
                loss_context=loss_context,
                working_generator=working_generator,
                prepared_sample_input=prepared_sample_input,
                feature_names=feature_names,
                coefficient_values=coefficient_values,
                free_coefficient_indices=free_coefficient_indices,
                free_feature_scales=free_feature_scales,
                initial_values=initial_values,
                start=start,
                to_search=to_search,
                unpack=unpack,
                added_centers=added_centers,
                best_predictor_state=best_predictor_state,
            )

        # The coefficients also steer every rating update, so the loss (squared
        # error, binomial or poisson) is minimized over the complete chronological
        # replay. A gradient that holds the ratings fixed can point uphill (for
        # example an opponent-defense term the passer and defender updates
        # absorb) and leave the fit at its start. The finite-difference
        # gradient below differentiates the true replayed loss instead, and
        # reaches the optimum of a derivative-free search in a fraction of its
        # replays.
        evaluated: dict[bytes, float] = {}
        # A gradient's replays run on worker threads, each replaying on its own
        # generator copy (a replay writes its coefficients into the generator)
        # and its own prepared input: the kernel writes a computed context term
        # (the teammate term) into the input's context values before reading
        # them, so replays sharing one array read each other's terms and the
        # same coefficients scored differently from run to run. The calling
        # thread replays on the working generator and input.
        replica = threading.local()

        def objective(values: np.ndarray) -> float:
            key = np.asarray(values, dtype=np.float64).tobytes()
            if key in evaluated:
                return evaluated[key]
            generator = getattr(replica, "generator", working_generator)
            replay_input = getattr(replica, "prepared_input", prepared_sample_input)
            resolved_coefficients, resolved_intercept = unpack(values)
            try:
                loss = self._replayed_loss(
                    working_generator=generator,
                    prepared_sample_input=replay_input,
                    feature_names=feature_names,
                    coefficient_values=resolved_coefficients,
                    intercept=resolved_intercept,
                )
            except (NonPositiveLogPredictionError, NonFiniteRatingStateError):
                loss = math.inf
            if self.l2_penalty:
                loss += self.l2_penalty * float(
                    np.dot(resolved_coefficients, resolved_coefficients)
                )
            # Coefficients whose replay is not finite (e.g. a log-link
            # prediction underflowing) are infeasible.
            evaluated[key] = float(loss) if math.isfinite(loss) else math.inf
            return evaluated[key]

        # The history starts at the coefficients this fit was given; the
        # least-squares start replaces them only when its replay is no worse
        # (the ratings respond to the coefficients it holds fixed).
        initial_values = to_search(initial_values)
        start = to_search(start)
        loss_history.append(objective(initial_values))
        start_loss = objective(start)
        if start_loss <= loss_history[0]:
            initial_values = start
            loss_history.append(start_loss)

        def record_accepted(values: np.ndarray) -> None:
            loss_history.append(objective(values))

        # The search runs on the loss relative to its start: L-BFGS-B's
        # tolerances are absolute, and a small-valued loss (a rate target) has
        # gradients below them before the first step.
        scale = (
            initial_loss
            if math.isfinite(initial_loss := loss_history[-1]) and initial_loss > 0.0
            else 1.0
        )
        options: dict[str, Any] = {"maxiter": self.max_iterations, "ftol": 1e-7, "gtol": 1e-5}
        with ExitStack() as stack:
            n_workers = min(self.replay_workers, len(initial_values))
            if n_workers > 1:
                replicas = [copy.deepcopy(working_generator) for _ in range(n_workers)]

                def adopt_replica() -> None:
                    replica.generator = replicas.pop()
                    replica.prepared_input = replace(
                        prepared_sample_input,
                        extra_values=prepared_sample_input.extra_values.copy(),
                    )

                pool = stack.enter_context(
                    ThreadPoolExecutor(max_workers=n_workers, initializer=adopt_replica)
                )
                options["workers"] = pool.map

            def searched(values: np.ndarray) -> float:
                loss = objective(values) / scale
                if self.backtrack_infeasible and not math.isfinite(loss):
                    return _INFEASIBLE_SEARCH_LOSS
                return loss

            result = minimize(
                searched,
                initial_values,
                method="L-BFGS-B",
                jac="2-point",
                bounds=self._scaled_bounds(
                    self._stable_bounds(
                        feature_names, coefficient_values, free_coefficient_indices
                    ),
                    free_feature_scales,
                ),
                callback=record_accepted,
                options=options,
            )
        # Without the backtrack, a search that met an infeasible replay and
        # never left its start returns every fitted term at its seed: a dead
        # fit that would publish as if fitted (db5c5cd: NBA 3PA per usage held
        # opponent_team_rating, is_home and is_playoffs at 0.0). It is refused.
        if (
            not self.backtrack_infeasible
            and np.array_equal(result.x, initial_values)
            and any(math.isinf(value) for value in evaluated.values())
        ):
            stuck = [feature_names[index] for index in free_coefficient_indices]
            raise ValueError(
                "Coefficient fit stopped at its start: a search step reached coefficients whose "
                "replay has no finite loss (a log-link prediction at or below zero), L-BFGS-B "
                f"cannot backtrack from it, and every fitted term would keep its seed ({stuck}). "
                "Fit with backtrack_infeasible=True (selection.optimizer_kwargs)."
            )
        final_loss = objective(result.x) if self.backtrack_infeasible else float(result.fun) * scale
        if not math.isfinite(final_loss):
            raise ValueError("Coefficient fit ended at a non-finite replayed loss")
        best_coefficients, best_intercept = unpack(result.x)
        if not loss_history or not math.isclose(
            loss_history[-1], final_loss, rel_tol=1e-12, abs_tol=1e-12
        ):
            loss_history.append(final_loss)

        best_coefficients_dict = {
            feature: float(value)
            for feature, value in zip(feature_names, best_coefficients, strict=False)
        }
        result_generator = copy.deepcopy(self.rating_generator)
        result_predictor = self._ensure_performance_predictor(result_generator)
        self._restore_predictor_state(result_predictor, best_predictor_state)
        for name in added_centers:
            best_intercept -= best_coefficients_dict[name] * result_predictor.feature_centers.pop(
                name
            )
        result_predictor.coefficients = dict(best_coefficients_dict)
        result_predictor.intercept = float(best_intercept)
        result_predictor.fit_features = []
        result_predictor._target_model_explicit = False
        self._retain_learned_calibration(result_generator, working_generator)

        return PredictedPerformanceOptimizationResult(
            coefficients=best_coefficients_dict,
            intercept=best_intercept,
            loss_history=loss_history,
            n_iterations=int(result.nit),
            rating_generator=result_generator,
        )

    @staticmethod
    def _center_free_computed_terms(
        *,
        working_generator: PreparedPredictionSampleBatchCollector,
        prepared_sample_input: Any,
        predictor: PerformancePredictor,
        free_coefficient_indices: np.ndarray,
        center_column_terms: bool = False,
    ) -> tuple[str, ...]:
        """Center the fitted terms the calibration fit could not: those computed from ratings.

        The calibration least squares centers fitted context columns
        (``feature_centers``); a term the kernel computes from the rating
        state (team, opponent and teammate terms such as
        ``log_opponent_team_rating``) is no column there. Uncentered in a
        rating without an intercept, its coefficient would also move the
        level, which the rating owns, so the replayed fit could not use it.
        Each such term is centered at its weighted mean on the replayed fit
        rows at the given coefficients while the fit searches; the caller
        moves the given (raw-term) intercept by the same amount, and the
        fitted result folds these centers back into its intercept (returned:
        their names), because the owning fit recomputes centers only for
        columns.
        """
        names = tuple(predictor.coefficients)
        missing = [
            index
            for index in free_coefficient_indices
            if (
                center_column_terms
                or names[index] in _RATING_STATE_TERMS
                or names[index].startswith("opponent_team_rating*")
            )
            and names[index] not in predictor.feature_centers
        ]
        if not missing:
            return ()
        batch = working_generator._collect_prediction_sample_batch_with_fixed_performance_predictor(
            prepared_sample_input
        )
        rows = predictor.target_model.fit_mask(batch.targets) & (batch.weights > 0.0)
        for index in missing:
            values = batch.features[:, index]
            valid = rows & np.isfinite(values)
            if not np.any(valid):
                raise ValueError(f"fitted term {names[index]} has no finite value on the fit rows")
            predictor.feature_centers[names[index]] = float(
                np.average(values[valid], weights=batch.weights[valid])
            )
        # A split rating's defense side reads the same term from the other
        # population (e.g. the opposing offense's states where the offense
        # side reads the opposing defense's). Each side's term is centered on
        # its own rows: the defense intercept moves by coefficient * (offense
        # center - defense center), so the coefficient moves neither level.
        defense_term_values = getattr(working_generator, "_replayed_defense_term_values", None)
        defense = (
            defense_term_values(prepared_sample_input) if callable(defense_term_values) else None
        )
        if defense is not None:
            features, targets, weights = defense
            defense_rows = weights > 0.0
            if targets is not None:
                defense_rows &= predictor.target_model.fit_mask(targets)
            for index in missing:
                values = features[:, index]
                valid = defense_rows & np.isfinite(values)
                if not np.any(valid):
                    raise ValueError(
                        f"fitted term {names[index]} has no finite value on the defense rows"
                    )
                predictor.defense_center_gaps[names[index]] = predictor.feature_centers[
                    names[index]
                ] - float(np.average(values[valid], weights=weights[valid]))
        return tuple(names[index] for index in missing)

    @staticmethod
    def _center_held_computed_terms(
        *,
        working_generator: PreparedPredictionSampleBatchCollector,
        prepared_sample_input: Any,
        predictor: PerformancePredictor,
        held_names: tuple[str, ...],
    ) -> tuple[str, ...]:
        """Center declared held terms (e.g. structural team_rating=-1.0) around their
        replayed weighted mean so the held term stays level-neutral without fit_intercept.
        """
        names = tuple(predictor.coefficients)
        missing = [
            index
            for index, name in enumerate(names)
            if name in held_names and name not in predictor.feature_centers
        ]
        if not missing:
            return ()
        saved = {names[index]: predictor.coefficients[names[index]] for index in missing}
        try:
            for index in missing:
                predictor.coefficients[names[index]] = 0.0
            batch = (
                working_generator._collect_prediction_sample_batch_with_fixed_performance_predictor(
                    prepared_sample_input
                )
            )
        finally:
            for name, value in saved.items():
                predictor.coefficients[name] = value
        rows = predictor.target_model.fit_mask(batch.targets) & (batch.weights > 0.0)
        for index in missing:
            values = batch.features[:, index]
            valid = rows & np.isfinite(values)
            if not np.any(valid):
                raise ValueError(f"held term {names[index]} has no finite value on the fit rows")
            predictor.feature_centers[names[index]] = float(
                np.average(values[valid], weights=batch.weights[valid])
            )
        return tuple(names[index] for index in missing)

    def _replayed_search_start(
        self,
        *,
        working_generator: PreparedPredictionSampleBatchCollector,
        prepared_sample_input: Any,
        predictor: PerformancePredictor,
        free_coefficient_indices: np.ndarray,
        initial_values: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Where the search starts, and the free features' weighted means and
        standard deviations there (1 where a feature does not vary).

        The predictions are clipped to their bounds, so the replayed loss is
        flat wherever a parameter pushes them past one, and a search that
        starts or steps there stays: with Powell's unit steps on a rate
        target (~0.04 per possession) the NBA defensive-foul fit moved the
        intercept, is_home and season-start terms to -3.6 and predicted 0 for
        every row. The search starts instead at the weighted least-squares
        correction of the replayed link-score residuals (one Gauss-Newton
        step, the ratings held at this replay).
        """
        batch = working_generator._collect_prediction_sample_batch_with_fixed_performance_predictor(
            prepared_sample_input
        )
        target_model = predictor.target_model
        rows = target_model.fit_mask(batch.targets) & (batch.weights > 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            residuals = np.zeros(batch.targets.shape[0], dtype=np.float64)
            residuals[rows] = target_model.transform(batch.targets[rows]) - target_model.transform(
                batch.predictions[rows]
            )
            if self.unclipped_search_start:
                # The link score the clipped prediction came from.
                scored = tuple(batch.feature_names)
                centers = np.asarray(
                    [predictor.feature_centers.get(name, 0.0) for name in scored], dtype=np.float64
                )
                coefficients = np.asarray(
                    [predictor.coefficients[name] for name in scored], dtype=np.float64
                )
                fitted = (
                    float(predictor.intercept) + (batch.features[rows] - centers) @ coefficients
                )
                residuals[rows] = target_model.transform(batch.targets[rows]) - fitted
        rows &= np.isfinite(residuals)
        if not np.any(rows):
            raise ValueError(
                "coefficient fit has no weighted rows with a finite residual to start from"
            )
        weights = batch.weights[rows]
        design = batch.features[rows][:, free_coefficient_indices]
        # The context as the predictor reads it: centered fitted terms centered.
        names = tuple(predictor.coefficients)
        design = design - np.asarray(
            [
                predictor.feature_centers.get(names[index], 0.0)
                for index in free_coefficient_indices
            ],
            dtype=np.float64,
        )
        if self.fit_intercept:
            design = np.column_stack([design, np.ones(design.shape[0])])
        root_weights = np.sqrt(weights)
        correction = np.linalg.lstsq(
            design * root_weights[:, None], residuals[rows] * root_weights, rcond=None
        )[0]
        start = initial_values + correction
        if not np.all(np.isfinite(start)):
            raise ValueError(f"coefficient fit start is not finite: {start}")
        free_design = design[:, : free_coefficient_indices.size]
        means = np.average(free_design, axis=0, weights=weights)
        scales = np.sqrt(np.average((free_design - means) ** 2, axis=0, weights=weights))
        scales = np.where(np.isfinite(scales) & (scales > 0.0), scales, 1.0)
        return start, np.asarray(means, dtype=np.float64), np.asarray(scales, dtype=np.float64)

    @staticmethod
    def _scaled_bounds(
        bounds: list[tuple[float | None, float | None]] | None,
        scales: np.ndarray,
    ) -> list[tuple[float | None, float | None]] | None:
        """Coefficient bounds in the search's per-standard-deviation units."""
        if bounds is None:
            return None
        scaled = [
            tuple(None if limit is None else float(limit) * float(scale) for limit in bound)
            for bound, scale in zip(bounds, scales, strict=False)
        ]
        return scaled + list(bounds[len(scales) :])

    def _stable_bounds(
        self,
        feature_names: tuple[str, ...],
        coefficient_values: np.ndarray,
        free_coefficient_indices: np.ndarray,
    ) -> list[tuple[float | None, float | None]] | None:
        """Where the replayed ratings stay identified, per searched value (None: unbounded everywhere).

        A teammate term with coefficient b moves every prediction by (1 + b)
        times a shift of every rating (scales it by c**(1 + b) in the log
        form), with the own rating's coefficient 1: at b <= -1 raising every
        rating lowers every prediction and the ratings run away (NBA usage:
        negative ratings, then NaN, from b = -1.12). Its coefficient is bounded
        below by minus the own term's.
        """
        names = [feature_names[index] for index in free_coefficient_indices]
        own_terms = {
            "log_teammates_rating": "log_player_rating",
            "teammates_rating": "player_rating",
        }
        teammate = next((name for name in names if name in own_terms), None)
        if teammate is None:
            return None
        own = dict(zip(feature_names, coefficient_values, strict=True)).get(own_terms[teammate])
        if own is None or own <= 0.0:
            raise ValueError(
                f"{teammate} needs the own {own_terms[teammate]} term with a positive coefficient"
            )
        bounds: list[tuple[float | None, float | None]] = [
            (-float(own), None) if name == teammate else (None, None) for name in names
        ]
        if self.fit_intercept:
            bounds.append((None, None))
        return bounds

    def _replayed_loss(
        self,
        *,
        working_generator: PreparedPredictionSampleBatchCollector,
        prepared_sample_input: Any,
        feature_names: tuple[str, ...],
        coefficient_values: np.ndarray,
        intercept: float,
    ) -> float:
        """The loss of a complete chronological replay with these coefficients steering every update."""
        # The fused weighted-MSE kernel has no team entity: with one, the loss
        # is read from the generic replay's samples, as the binomial loss is.
        if self.loss == "weighted_mse" and not (
            getattr(working_generator, "team_entity_enabled", False)
            or getattr(working_generator, "defense_team_entity_enabled", False)
            or getattr(working_generator, "opponent_context_entity", None)
            or getattr(working_generator, "opponent_context_entity_2", None)
        ):
            return self._evaluate_prepared_weighted_mse_loss(
                working_generator=working_generator,
                prepared_sample_input=prepared_sample_input,
                coefficient_values=coefficient_values,
                intercept=intercept,
            )
        # The loss reads the samples' predictions, targets and
        # weights only, so the replay skips the batch's feature matrix.
        self._install_pass_coefficients(
            working_generator,
            dict(zip(feature_names, coefficient_values.tolist(), strict=True)),
            intercept,
        )
        working_generator.enable_prediction_sample_batch_collection(
            True,
            sample_target=self.sample_target,
        )
        predictions, targets, weights = (
            working_generator._replayed_offense_samples_with_fixed_performance_predictor(
                prepared_sample_input
            )
        )
        if not targets.size:
            raise ValueError("No predicted performance samples were collected")
        if self.loss == "weighted_mse":
            error = predictions - targets
            weight_sum = float(np.sum(weights))
            return float(np.sum(weights * error * error) / weight_sum) if weight_sum else math.inf
        if self.loss == "poisson":
            return poisson_deviance(predictions, targets, weights)
        return self._binomial_loss(predictions, targets, weights)

    def _evaluate_prepared_weighted_mse_loss(
        self,
        *,
        working_generator: PreparedPredictionSampleBatchCollector,
        prepared_sample_input: Any,
        coefficient_values: np.ndarray,
        intercept: float,
    ) -> float:
        predictor = self._ensure_performance_predictor(working_generator)
        centers = predictor.feature_centers
        centered_intercept = float(intercept) - float(
            np.dot(
                coefficient_values,
                [centers.get(feature, 0.0) for feature in predictor.coefficients],
            )
        )
        return float(
            working_generator._evaluate_weighted_mse_loss_with_fixed_performance_predictor(
                prepared_sample_input,
                coefficient_values,
                centered_intercept,
            )
        )

    @staticmethod
    def _default_max_iterations(loss: OptimizerLoss) -> int:
        if loss == "binomial":
            return _BINOMIAL_MAX_ITERATIONS
        if loss == "poisson":
            return _POISSON_MAX_ITERATIONS
        return _WEIGHTED_MSE_MAX_ITERATIONS

    def _evaluate(
        self,
        *,
        working_generator: Any,
        prepared_sample_input: Any,
        coefficients: dict[str, float],
        intercept: float,
    ) -> tuple[
        float,
        PredictedPerformanceSampleBatch,
        PerformancePredictor,
    ]:
        if prepared_sample_input is None or not isinstance(
            working_generator, PreparedPredictionSampleBatchCollector
        ):
            raise ValueError("Compiled prepared-array input is required")
        pass_generator = working_generator
        pass_predictor = self._install_pass_coefficients(pass_generator, coefficients, intercept)
        pass_generator.enable_prediction_sample_batch_collection(
            True,
            sample_target=self.sample_target,
        )
        sample_batch = (
            pass_generator._collect_prediction_sample_batch_with_fixed_performance_predictor(
                prepared_sample_input
            )
        )
        if not sample_batch.targets.size:
            raise ValueError("No predicted performance samples were collected")
        return self._loss(sample_batch), sample_batch, pass_predictor

    def _install_pass_coefficients(
        self, generator: Any, coefficients: dict[str, float], intercept: float
    ) -> PerformancePredictor:
        """Make the generator's predictor replay with these coefficients."""
        predictor = self._ensure_performance_predictor(generator)
        predictor.coefficients = dict(coefficients)
        predictor.intercept = float(intercept)
        predictor.fit_features = []
        predictor._target_model_explicit = False
        return predictor

    @staticmethod
    def _ensure_sample_collector(rating_generator: Any) -> PredictionSampleCollector:
        if isinstance(rating_generator, PredictionSampleCollector):
            return rating_generator
        raise TypeError(
            "PredictedPerformanceOptimizer requires the performance-rating sample collector "
            "protocol"
        )

    @staticmethod
    def _ensure_performance_predictor(rating_generator: Any) -> PerformancePredictor:
        predictor = getattr(rating_generator, "_performance_predictor", None)
        if isinstance(predictor, PerformancePredictor):
            return predictor

        raise TypeError("Performance optimization requires the owning native PerformancePredictor")

    @staticmethod
    def _retain_learned_calibration(result_generator, working_generator) -> None:
        calibration = working_generator.calibration_state
        predictor = result_generator._performance_predictor
        # The coefficients are learned by this optimization on the same actual
        # training source as the calibration, not by feature-history replay.
        predictor.reference_rating = calibration.predictor_state.reference_rating
        result_generator.install_calibration_state(
            replace(
                calibration,
                predictor_state=PerformancePredictorFittedState.from_predictor(predictor),
            )
        )

    def _loss(self, samples: PredictedPerformanceSampleBatch) -> float:
        if self.loss == "binomial":
            return self._batch_binomial_loss(samples)
        if self.loss == "poisson":
            return poisson_deviance(samples.predictions, samples.targets, samples.weights)
        return self._batch_weighted_mse_loss(samples)

    @staticmethod
    def _batch_weighted_mse_loss(samples: PredictedPerformanceSampleBatch) -> float:
        error = samples.predictions - samples.targets
        weight_sum = float(np.sum(samples.weights))
        return (
            float(np.sum(samples.weights * error * error) / weight_sum) if weight_sum else math.inf
        )

    @classmethod
    def _batch_binomial_loss(cls, samples: PredictedPerformanceSampleBatch) -> float:
        return cls._binomial_loss(samples.predictions, samples.targets, samples.weights)

    @staticmethod
    def _binomial_loss(predictions: np.ndarray, targets: np.ndarray, weights: np.ndarray) -> float:
        if bool(np.any((targets < 0.0) | (targets > 1.0))):
            raise ValueError("binomial loss requires target rates between 0 and 1")
        predictions = np.clip(
            predictions,
            _PROBABILITY_EPSILON,
            1.0 - _PROBABILITY_EPSILON,
        )
        successes = weights * targets
        failures = weights * (1.0 - targets)
        log_likelihood = successes * np.log(predictions) + failures * np.log(1.0 - predictions)
        exposure_sum = float(np.sum(weights))
        return float(-np.sum(log_likelihood) / exposure_sum) if exposure_sum else math.inf

    @staticmethod
    def _copy_predictor_state(predictor: PerformancePredictor) -> dict[str, Any]:
        return {
            "target_model": copy.deepcopy(predictor.target_model),
            "target_model_name": predictor.target_model_name,
            "selected_target_model": predictor.selected_target_model,
            "sigmoid": predictor.sigmoid,
            "target_diagnostics": predictor.target_diagnostics,
            "target_mean": predictor.target_mean,
            "target_std": predictor.target_std,
            "target_zero_fraction": predictor.target_zero_fraction,
            "target_min": predictor.target_min,
            "target_max": predictor.target_max,
            "feature_centers": dict(predictor.feature_centers),
            "defense_center_gaps": dict(predictor.defense_center_gaps),
        }

    @staticmethod
    def _restore_predictor_state(
        predictor: PerformancePredictor,
        state: dict[str, Any],
    ) -> None:
        predictor.target_model = copy.deepcopy(state["target_model"])
        predictor.target_model_name = state["target_model_name"]
        predictor.selected_target_model = state["selected_target_model"]
        predictor.sigmoid = state["sigmoid"]
        predictor.target_diagnostics = state["target_diagnostics"]
        predictor.target_mean = state["target_mean"]
        predictor.target_std = state["target_std"]
        predictor.target_zero_fraction = state["target_zero_fraction"]
        predictor.target_min = state["target_min"]
        predictor.target_max = state["target_max"]
        predictor.feature_centers = dict(state["feature_centers"])
        predictor.defense_center_gaps = dict(state["defense_center_gaps"])

    def _optimize_with_loss_context(self, **kwargs: Any) -> PredictedPerformanceOptimizationResult:
        return self._optimize_with_warm_loss_context(**kwargs)

    def _optimize_with_warm_loss_context(
        self,
        *,
        loss_context: Any,
        working_generator: PreparedPredictionSampleBatchCollector,
        prepared_sample_input: Any,
        feature_names: list[str],
        coefficient_values: np.ndarray,
        free_coefficient_indices: np.ndarray,
        free_feature_scales: np.ndarray,
        initial_values: np.ndarray,
        start: np.ndarray,
        to_search: Any,
        unpack: Any,
        added_centers: tuple[str, ...],
        best_predictor_state: dict[str, Any],
    ) -> PredictedPerformanceOptimizationResult:
        loss_history: list[float] = []
        evaluated: dict[bytes, float] = {}
        replay_count = 0
        replay_thread_seconds = 0.0
        telemetry_lock = threading.Lock()
        replay_wall_start = time.perf_counter()

        main_scratch: Any = None
        worker_local = threading.local()
        use_vec = bool(loss_context.supports_vectorized)
        main_vec_scratches: dict[int, Any] = {}

        def _eval_with_context(
            resolved_coefficients: np.ndarray,
            resolved_intercept: float,
        ) -> float:
            nonlocal main_scratch, replay_count, replay_thread_seconds
            scratch = getattr(worker_local, "scratch", None)
            if scratch is None:
                if main_scratch is None:
                    main_scratch = loss_context.create_scratch()
                scratch = main_scratch
            t0 = time.perf_counter()
            try:
                loss = loss_context.evaluate(
                    coefficients=resolved_coefficients,
                    intercept=resolved_intercept,
                    scratch=scratch,
                )
            except (NonPositiveLogPredictionError, NonFiniteRatingStateError):
                loss = math.inf
            dt = time.perf_counter() - t0
            with telemetry_lock:
                replay_count += 1
                replay_thread_seconds += dt
            if self.l2_penalty:
                loss += self.l2_penalty * float(
                    np.dot(resolved_coefficients, resolved_coefficients)
                )
            return float(loss) if math.isfinite(loss) else math.inf

        def _eval_vec_chunk(chunk: list[tuple[np.ndarray, float]]) -> list[float]:
            nonlocal replay_count, replay_thread_seconds
            k = len(chunk)
            scratches = getattr(worker_local, "vec_scratches", None)
            if scratches is None:
                scratches = main_vec_scratches
            sc = scratches.get(k)
            if sc is None:
                sc = loss_context.create_vectorized_scratch(k)
                scratches[k] = sc
            t0 = time.perf_counter()
            try:
                raw_losses = loss_context.evaluate_batch(chunk, sc)
            except (NonPositiveLogPredictionError, NonFiniteRatingStateError):
                # The kernel names no lane: score each alone, so only the infeasible one is infinite.
                if k > 1:
                    return [_eval_vec_chunk([lane])[0] for lane in chunk]
                raw_losses = [math.inf]
            dt = time.perf_counter() - t0
            with telemetry_lock:
                replay_count += k
                replay_thread_seconds += dt
            if self.l2_penalty:
                pen = self.l2_penalty
                return [
                    float(val + pen * float(np.dot(c_arr, c_arr)))
                    if math.isfinite(val)
                    else math.inf
                    for val, (c_arr, _) in zip(raw_losses, chunk, strict=True)
                ]
            return raw_losses

        def objective(values: np.ndarray) -> float:
            arr = np.asarray(values, dtype=np.float64)
            key = arr.tobytes()
            if key in evaluated:
                return evaluated[key]
            resolved_coefficients, resolved_intercept = unpack(arr)
            if use_vec:
                evaluated[key] = _eval_vec_chunk([(resolved_coefficients, resolved_intercept)])[0]
            else:
                evaluated[key] = _eval_with_context(resolved_coefficients, resolved_intercept)
            return evaluated[key]

        initial_values = to_search(initial_values)
        start = to_search(start)
        if use_vec:
            init_key = initial_values.tobytes()
            start_key = start.tobytes()
            if init_key == start_key:
                init_loss = _eval_vec_chunk([unpack(initial_values)])[0]
                evaluated[init_key] = init_loss
                loss_history.append(init_loss)
                start_loss = init_loss
            else:
                init_loss, start_loss = _eval_vec_chunk([unpack(initial_values), unpack(start)])
                evaluated[init_key] = init_loss
                evaluated[start_key] = start_loss
                loss_history.append(init_loss)
        else:
            loss_history.append(objective(initial_values))
            start_loss = objective(start)
        if start_loss <= loss_history[0]:
            initial_values = start
            loss_history.append(start_loss)

        def record_accepted(values: np.ndarray) -> None:
            loss_history.append(objective(values))

        scale = (
            initial_loss
            if math.isfinite(initial_loss := loss_history[-1]) and initial_loss > 0.0
            else 1.0
        )
        options: dict[str, Any] = {"maxiter": self.max_iterations, "ftol": 1e-7, "gtol": 1e-5}
        scaled_bounds = self._scaled_bounds(
            self._stable_bounds(feature_names, coefficient_values, free_coefficient_indices),
            free_feature_scales,
        )

        def _scale_loss(raw_loss: float) -> float:
            scaled = raw_loss / scale
            if self.backtrack_infeasible and not math.isfinite(scaled):
                return _INFEASIBLE_SEARCH_LOSS
            return scaled

        n_params = len(initial_values)
        n_workers = min(self.replay_workers, n_params + 1)
        if use_vec:
            n_workers = min(n_workers, max(1, (n_params + 1 + 3) // 4))
        active_workers = max(1, int(n_workers))
        lb = np.full(n_params, -math.inf, dtype=np.float64)
        ub = np.full(n_params, math.inf, dtype=np.float64)
        has_bounds = False
        if scaled_bounds is not None:
            for idx, (low, high) in enumerate(scaled_bounds):
                if low is not None:
                    lb[idx] = float(low)
                    has_bounds = True
                if high is not None:
                    ub[idx] = float(high)
                    has_bounds = True
        rstep = float(np.finfo(np.float64).eps ** 0.5)

        minimize_replays_start = replay_count
        minimize_wall_start = time.perf_counter()
        with ExitStack() as stack:
            pool: ThreadPoolExecutor | None = None
            if n_workers > 1:

                def _init_scratch() -> None:
                    if not use_vec:
                        worker_local.scratch = loss_context.create_scratch()
                    worker_local.vec_scratches = {}

                pool = stack.enter_context(
                    ThreadPoolExecutor(max_workers=n_workers, initializer=_init_scratch)
                )

            def _eval_batch_item(item: tuple[np.ndarray, float]) -> float:
                c_arr, intercept_val = item
                return _eval_with_context(c_arr, intercept_val)

            def fun_and_grad(values: np.ndarray) -> tuple[float, np.ndarray]:
                x = np.asarray(values, dtype=np.float64)
                c0, b0 = unpack(x)
                sign_x = np.where(x >= 0.0, 1.0, -1.0)
                h = rstep * sign_x * np.maximum(1.0, np.abs(x))
                if has_bounds:
                    lower_dist = x - lb
                    upper_dist = ub - x
                    x_try = x + h
                    violated = (x_try < lb) | (x_try > ub)
                    fitting = np.abs(h) <= np.maximum(lower_dist, upper_dist)
                    h[violated & fitting] *= -1.0
                    forward = (upper_dist >= lower_dist) & ~fitting
                    h[forward] = upper_dist[forward]
                    backward = (upper_dist < lower_dist) & ~fitting
                    h[backward] = -lower_dist[backward]

                keys: list[bytes] = [x.tobytes()]
                dx = np.empty(n_params, dtype=np.float64)
                pending_pos: list[int] = []
                pending_items: list[tuple[np.ndarray, float]] = []
                losses = np.empty(n_params + 1, dtype=np.float64)

                if keys[0] in evaluated:
                    losses[0] = evaluated[keys[0]]
                else:
                    pending_pos.append(0)
                    pending_items.append((c0, b0))

                for j in range(n_params):
                    xj = x.copy()
                    xj[j] = x[j] + h[j]
                    dx[j] = xj[j] - x[j]
                    key_j = xj.tobytes()
                    keys.append(key_j)
                    if key_j in evaluated:
                        losses[j + 1] = evaluated[key_j]
                    else:
                        cj, bj = unpack(xj)
                        pending_pos.append(j + 1)
                        pending_items.append((cj, bj))

                if pending_items:
                    m_pending = len(pending_items)
                    if use_vec and m_pending >= 2:
                        n_chunks = min(n_workers, max(1, (m_pending + 3) // 4))
                        if pool is not None and n_chunks > 1:
                            base_sz, rem = divmod(m_pending, n_chunks)
                            chunks: list[list[tuple[np.ndarray, float]]] = []
                            offset = 0
                            for c_idx in range(n_chunks):
                                sz = base_sz + (1 if c_idx < rem else 0)
                                chunks.append(pending_items[offset : offset + sz])
                                offset += sz
                            chunk_results = list(pool.map(_eval_vec_chunk, chunks))
                            batch_results = [v for sub in chunk_results for v in sub]
                        else:
                            batch_results = _eval_vec_chunk(pending_items)
                    elif pool is not None and m_pending > 1:
                        batch_results = list(pool.map(_eval_batch_item, pending_items))
                    else:
                        batch_results = [_eval_batch_item(item) for item in pending_items]
                    for pos, raw_val in zip(pending_pos, batch_results, strict=True):
                        evaluated[keys[pos]] = raw_val
                        losses[pos] = raw_val

                s0 = _scale_loss(float(losses[0]))
                grad = np.empty(n_params, dtype=np.float64)
                with np.errstate(invalid="ignore", divide="ignore"):
                    for j in range(n_params):
                        grad[j] = (_scale_loss(float(losses[j + 1])) - s0) / dx[j]
                return s0, grad

            result = minimize(
                fun_and_grad,
                initial_values,
                method="L-BFGS-B",
                jac=True,
                bounds=scaled_bounds,
                callback=record_accepted,
                options=options,
            )
        minimize_wall_seconds = time.perf_counter() - minimize_wall_start
        minimize_replays = replay_count - minimize_replays_start

        if (
            not self.backtrack_infeasible
            and np.array_equal(result.x, initial_values)
            and any(math.isinf(value) for value in evaluated.values())
        ):
            stuck = [feature_names[index] for index in free_coefficient_indices]
            raise ValueError(
                "Coefficient fit stopped at its start: a search step reached coefficients whose "
                "replay has no finite loss (a log-link prediction at or below zero), L-BFGS-B "
                f"cannot backtrack from it, and every fitted term would keep its seed ({stuck}). "
                "Fit with backtrack_infeasible=True (selection.optimizer_kwargs)."
            )
        final_loss = objective(result.x) if self.backtrack_infeasible else float(result.fun) * scale
        if not math.isfinite(final_loss):
            raise ValueError("Coefficient fit ended at a non-finite replayed loss")
        best_coefficients, best_intercept = unpack(result.x)
        if not loss_history or not math.isclose(
            loss_history[-1], final_loss, rel_tol=1e-12, abs_tol=1e-12
        ):
            loss_history.append(final_loss)

        best_coefficients_dict = {
            feature: float(value)
            for feature, value in zip(feature_names, best_coefficients, strict=False)
        }
        result_generator = copy.deepcopy(self.rating_generator)
        result_predictor = self._ensure_performance_predictor(result_generator)
        self._restore_predictor_state(result_predictor, best_predictor_state)
        for name in added_centers:
            best_intercept -= best_coefficients_dict[name] * result_predictor.feature_centers.pop(
                name
            )
        result_predictor.coefficients = dict(best_coefficients_dict)
        result_predictor.intercept = float(best_intercept)
        result_predictor.fit_features = []
        result_predictor._target_model_explicit = False
        self._retain_learned_calibration(result_generator, working_generator)

        replay_wall_seconds = time.perf_counter() - replay_wall_start
        steady_wall_ms_per_replay = (
            1000.0 * minimize_wall_seconds / minimize_replays if minimize_replays > 0 else 0.0
        )
        steady_replay_wall_seconds = (
            minimize_wall_seconds * (replay_count / minimize_replays)
            if minimize_replays > 0
            else 0.0
        )
        n_rows = int(getattr(prepared_sample_input, "performance", np.empty(0)).shape[0])
        n_context_features = sum(
            1
            for idx in free_coefficient_indices
            if feature_names[int(idx)] not in _RATING_STATE_TERMS
        )
        telemetry = {
            "replay_count": int(replay_count),
            "replay_wall_seconds": float(replay_wall_seconds),
            "steady_replay_wall_seconds": float(steady_replay_wall_seconds),
            "replay_thread_seconds": float(replay_thread_seconds),
            "ms_per_replay": (1000.0 * replay_thread_seconds / replay_count)
            if replay_count > 0
            else 0.0,
            "wall_ms_per_replay": (1000.0 * replay_wall_seconds / replay_count)
            if replay_count > 0
            else 0.0,
            "steady_wall_ms_per_replay": float(steady_wall_ms_per_replay),
            "replay_workers": int(active_workers),
            "n_free_parameters": int(len(initial_values)),
            "n_context_features": int(n_context_features),
            "n_rows": n_rows,
            "n_iterations": int(result.nit),
            "used_fused_loss_kernel": True,
            "used_vectorized_loss_kernel": bool(use_vec),
            "loss": str(self.loss),
        }

        return PredictedPerformanceOptimizationResult(
            coefficients=best_coefficients_dict,
            intercept=best_intercept,
            loss_history=loss_history,
            n_iterations=int(result.nit),
            rating_generator=result_generator,
            telemetry=telemetry,
        )
