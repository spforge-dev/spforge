"""A league level's pre-game environment as a fitted local-level filter.

The environment is a pre-match forecast of each date's league level from
earlier dates only (codex/RATINGS_CONCEPTS.md "Environment offsets"). Instead
of a declared window, the forecast is the filtered league level on the
family's link scale, whose movement the data decide through three fitted
variances:

- ``drift``: the level's variance added between consecutive dates of a season;
- ``season_jump``: the variance added at a season boundary;
- ``playoff_offset``: the prior variance of the season's playoff offset, a
  second state that starts at 0 with the season's first playoff date and is
  read by every request after it in that season.

``family`` names the observation model and its link:

- ``binomial_logit``: a 0/1 event label; the level is the logit rate. The
  observation noise is binomial (each date's events are Bernoulli draws at the
  date's rate), and the initial state is ``initial_rate`` with the
  diffuse logit variance ``INITIAL_LOGIT_VARIANCE``: the first observed date
  replaces it. Selected by ``one_step_binomial_deviance``.
- ``gaussian_identity``: a real-valued label (optionally weighted by
  ``weight_column``); the level is in the label's units. Each date's weighted
  mean label is observed with variance ``sigma2 / (sum of weights)``. The
  observation variance ``sigma2`` is fitted with the variances: the three
  variances are its multiples (signal-to-noise ratios) and ``sigma2`` is the
  maximum-likelihood value given them, so the forecasts depend on the ratios
  only and nothing is in the label's scale. The initial state is diffuse: the
  first observed date sets the level and is not scored; ``initial_rate`` (the
  initial level in the label's units; the name is kept for stored filters) is
  read only by requests before any observation. Selected by
  ``one_step_gaussian_deviance`` (-2 log-likelihood of each date's mean under
  the forecast made before that date, ``sigma2`` at its maximum).

Structural, not fitted: the observation families above, the season boundary
and the playoff flag (the events' own ``season`` and ``is_playoffs``) and the
initial state.

Selection (``selection_metric``, declared next to each use and matching the
family): the variances minimise the chronological one-step deviance of each
date's league observation under the forecast made before that date. They are
fitted walk-forward: every season's dates are filtered with variances fitted
on the dates before that season's first date only, so no forecast of a date
reads variances fitted on it, and a fit on any prefix of the history
reproduces the history's values. A variance is searched only when those
earlier dates' deviance depends on it; otherwise it is 0 (structural: without
evidence of a movement the filter assumes none; e.g. the first season has no
earlier dates, so its level does not drift). Every fit is refitted on each fit
of the step and logged with its values (``fitted_variances``).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import polars as pl

from spforge.base_feature_generator import FeatureGenerator
from spforge.feature_generator._polars_native import polars_native
from spforge.feature_generator._source_evidence import canonical_history_projection
from spforge.serving_contract import (
    FeatureGeneratorServingContract,
    HistoricalEventFitSource,
)

logger = logging.getLogger(__name__)

BINOMIAL_LOGIT = "binomial_logit"
GAUSSIAN_IDENTITY = "gaussian_identity"
# Each family's selection metric (the one-step deviance of its observation model).
SELECTION_METRIC_BY_FAMILY = {
    BINOMIAL_LOGIT: "one_step_binomial_deviance",
    GAUSSIAN_IDENTITY: "one_step_gaussian_deviance",
}
FAMILIES = frozenset(SELECTION_METRIC_BY_FAMILY)
SELECTION_METRICS = frozenset(SELECTION_METRIC_BY_FAMILY.values())
# Structural: the binomial initial state's logit variance, diffuse so the first
# observed date (thousands of events) replaces the initial rate.
INITIAL_LOGIT_VARIANCE = 10.0
# Structural: the searched range of each log variance (logit units squared, or
# log multiples of the observation variance) and the search's start (never a
# value a fit returns); a fit at a bound is logged as such.
_LOG_VARIANCE_BOUNDS = {BINOMIAL_LOGIT: (-30.0, 2.0), GAUSSIAN_IDENTITY: (-30.0, 10.0)}
_SEARCH_START = (-10.0, -6.0, -6.0)
# Structural: smooth zero-inclusive variance transform v(u) = _SHARED_EXPM1_SCALE * expm1(u)
# for shared_variances=True (u=0 maps to exact 0.0 variance; upper bound matches _LOG_VARIANCE_BOUNDS).
_SHARED_EXPM1_SCALE = 1e-4
_SHARED_CORNER_VALUE = 1e-3
_NEWTON_STEPS = 100


@dataclass(frozen=True)
class _Observation:
    """One date's league observations of one regime: the label's (weighted) ``total`` over ``weight``.

    Binomial: ``total`` events made of ``weight`` events. Gaussian: the weighted label sum over the weight sum.
    """

    index: int
    season: object
    playoff: bool
    total: float
    weight: float


def _expit(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp = math.exp(value)
    return exp / (1.0 + exp)


def _logit(rate: float) -> float:
    return math.log(rate / (1.0 - rate))


class _LevelState:
    """The filtered level on the link scale and (when active) the season's playoff offset."""

    __slots__ = (
        "family",
        "level",
        "offset",
        "p_ll",
        "p_lo",
        "p_oo",
        "season",
        "playoffs",
        "date_index",
    )

    def __init__(self, initial_rate: float, family: str = BINOMIAL_LOGIT) -> None:
        self.family = family
        if family == BINOMIAL_LOGIT:
            self.level = _logit(initial_rate)
            self.p_ll = INITIAL_LOGIT_VARIANCE
        else:
            self.level = float(initial_rate)
            self.p_ll = math.inf
        self.offset = 0.0
        self.p_lo = 0.0
        self.p_oo = 0.0
        self.season: object = None
        self.playoffs = False
        self.date_index: int | None = None

    def forecast(self, season: object) -> float:
        """The link-scale level a request of ``season`` reads before its date's games."""
        if self.season is not None and season != self.season:
            return self.level
        return self.level + (self.offset if self.playoffs else 0.0)

    def value(self, season: object) -> float:
        """The forecast on the label's scale."""
        link = self.forecast(season)
        return _expit(link) if self.family == BINOMIAL_LOGIT else link

    def advance(self, season: object, date_index: int, drift: float, season_jump: float) -> None:
        """Move to a new date: drift within a season, a jump (and no playoff state) across seasons."""
        if self.date_index == date_index:
            return
        if self.season is None:
            self.season = season
        elif season != self.season:
            self.p_ll += season_jump
            self.offset, self.p_lo, self.p_oo, self.playoffs = 0.0, 0.0, 0.0, False
            self.season = season
        else:
            self.p_ll += drift
        self.date_index = date_index

    def _activate_playoffs(self, playoff: bool, playoff_offset: float) -> bool:
        """Start the season's playoff offset at its first playoff date; whether this observation reads it."""
        if playoff and not self.playoffs:
            self.playoffs, self.offset, self.p_lo, self.p_oo = True, 0.0, 0.0, playoff_offset
        return playoff and self.playoffs

    def update(self, observation: _Observation, playoff_offset: float) -> None:
        """Update on one regime's observation under the state's family."""
        if self.family == GAUSSIAN_IDENTITY:
            self.observe_gaussian(
                observation.total, observation.weight, observation.playoff, playoff_offset
            )
        else:
            self.observe_binomial(
                observation.total, observation.weight, observation.playoff, playoff_offset
            )

    def observe_binomial(
        self, made: float, events: float, playoff: bool, playoff_offset: float
    ) -> float:
        """Update on one regime's events; returns their one-step binomial deviance."""
        reads_offset = self._activate_playoffs(playoff, playoff_offset)
        mean = self.level + (self.offset if reads_offset else 0.0)
        # The forecast's variance of the observed logit and its covariance with each state.
        cov_l = self.p_ll + (self.p_lo if reads_offset else 0.0)
        cov_o = self.p_lo + (self.p_oo if reads_offset else 0.0)
        variance = cov_l + (cov_o if reads_offset else 0.0)
        rate = _expit(mean)
        deviance = -2.0 * (
            made * math.log(max(rate, 1e-300)) + (events - made) * math.log(max(1.0 - rate, 1e-300))
        )
        # Laplace update of the observed logit: the binomial posterior mode by safeguarded Newton.
        # The binomial-normal log-posterior is strictly concave in eta; undamped Newton can overshoot
        # across the sigmoid inflection point and diverge when mean is far in the tail. Halve the
        # step until the gradient shrinks so every accepted step moves monotonically toward the mode.
        eta = mean
        for _ in range(_NEWTON_STEPS):
            p = _expit(eta)
            gradient = made - events * p - (eta - mean) / variance
            curvature = events * p * (1.0 - p) + 1.0 / variance
            step = gradient / curvature
            if abs(step) < 1e-12:
                eta += step
                break
            scale = 1.0
            while abs(scale * step) >= 1e-12:
                candidate = eta + scale * step
                cand_grad = made - events * _expit(candidate) - (candidate - mean) / variance
                if abs(cand_grad) <= (1.0 - 0.25 * scale) * abs(gradient):
                    break
                scale *= 0.5
            if abs(scale * step) < 1e-12:
                break
            eta += scale * step
        p = _expit(eta)
        posterior = 1.0 / (events * p * (1.0 - p) + 1.0 / variance)
        # Gaussian conditioning of the states on the observed logit's posterior.
        shrink = (variance - posterior) / (variance * variance)
        gain_l, gain_o = cov_l / variance, cov_o / variance
        self.level += gain_l * (eta - mean)
        self.offset += gain_o * (eta - mean)
        self.p_ll -= cov_l * cov_l * shrink
        self.p_lo -= cov_l * cov_o * shrink
        self.p_oo -= cov_o * cov_o * shrink
        return deviance

    def observe_gaussian(
        self, total: float, weight: float, playoff: bool, playoff_offset: float
    ) -> tuple[float, float] | None:
        """Update on one regime's weighted label sum; returns ``(log F, v**2 / F)``.

        ``F`` and ``v`` are the one-step forecast variance and error of the date's mean label in units of the
        observation variance; None for the diffuse first observation, which is not scored.
        """
        reads_offset = self._activate_playoffs(playoff, playoff_offset)
        mean_label, noise = total / weight, 1.0 / weight
        if math.isinf(self.p_ll):
            # Diffuse start: the level takes the first observation; a read playoff offset keeps its prior.
            self.level = mean_label - (self.offset if reads_offset else 0.0)
            self.p_ll = noise + (self.p_oo if reads_offset else 0.0)
            self.p_lo = -self.p_oo if reads_offset else 0.0
            return None
        mean = self.level + (self.offset if reads_offset else 0.0)
        cov_l = self.p_ll + (self.p_lo if reads_offset else 0.0)
        cov_o = self.p_lo + (self.p_oo if reads_offset else 0.0)
        forecast_variance = cov_l + (cov_o if reads_offset else 0.0) + noise
        error = mean_label - mean
        self.level += cov_l / forecast_variance * error
        self.offset += cov_o / forecast_variance * error
        self.p_ll -= cov_l * cov_l / forecast_variance
        self.p_lo -= cov_l * cov_o / forecast_variance
        self.p_oo -= cov_o * cov_o / forecast_variance
        return math.log(forecast_variance), error * error / forecast_variance


def _run_filter(
    observations: Sequence[_Observation],
    *,
    initial_rate: float,
    family: str,
    drift: float,
    season_jump: float,
    playoff_offset: float,
) -> tuple[float, float | None]:
    """The one-step deviance and (Gaussian) the maximum-likelihood observation variance."""
    state = _LevelState(initial_rate, family)
    if family == BINOMIAL_LOGIT:
        total = 0.0
        for observation in observations:
            state.advance(observation.season, observation.index, drift, season_jump)
            total += state.observe_binomial(
                observation.total, observation.weight, observation.playoff, playoff_offset
            )
        return total, None
    log_variances = 0.0
    squared = 0.0
    scored = 0
    for observation in observations:
        state.advance(observation.season, observation.index, drift, season_jump)
        terms = state.observe_gaussian(
            observation.total, observation.weight, observation.playoff, playoff_offset
        )
        if terms is None:
            continue
        log_variances += terms[0]
        squared += terms[1]
        scored += 1
    if not scored:
        return 0.0, None
    sigma2 = max(squared / scored, 1e-300)
    return log_variances + scored * (math.log(2.0 * math.pi * sigma2) + 1.0), sigma2


def filter_deviance(
    observations: Sequence[_Observation],
    *,
    initial_rate: float,
    drift: float,
    season_jump: float,
    playoff_offset: float,
    family: str = BINOMIAL_LOGIT,
) -> float:
    """Total one-step deviance of the observations under constant variances."""
    return _run_filter(
        observations,
        initial_rate=initial_rate,
        family=family,
        drift=drift,
        season_jump=season_jump,
        playoff_offset=playoff_offset,
    )[0]


def fit_variances(
    observations: Sequence[_Observation],
    *,
    initial_rate: float,
    start: Sequence[float] = _SEARCH_START,
    family: str = BINOMIAL_LOGIT,
) -> tuple[tuple[float, float, float], float, tuple[bool, bool, bool], bool, float | None]:
    """The (drift, season_jump, playoff_offset) of the lowest one-step deviance on these observations.

    A variance is searched only when the observations' deviance depends on it (e.g. a season jump needs a
    season boundary followed by a date it moves); otherwise it is 0: without evidence of a movement the filter
    assumes none. Returns the variances, the deviance, which variances were searched, whether one ended at the
    search's bound and (Gaussian) the fitted observation variance, of which the variances are multiples.
    """
    from scipy.optimize import minimize  # noqa: PLC0415

    bounds = _LOG_VARIANCE_BOUNDS[family]
    low, high = bounds

    def run(variances: Sequence[float]) -> tuple[float, float | None]:
        drift, jump, offset = variances
        return _run_filter(
            observations,
            initial_rate=initial_rate,
            family=family,
            drift=drift,
            season_jump=jump,
            playoff_offset=offset,
        )

    def deviance(variances: Sequence[float]) -> float:
        return run(variances)[0]

    probe = [math.exp(value) for value in start]
    base = deviance(probe)
    searched = cast(
        tuple[bool, bool, bool],
        tuple(
            deviance(
                [
                    value * math.e**2 if position == index else value
                    for position, value in enumerate(probe)
                ]
            )
            != base
            for index in range(3)
        ),
    )
    dims = [index for index in range(3) if searched[index]]
    if not dims:
        fitted, sigma2 = run((0.0, 0.0, 0.0))
        return (0.0, 0.0, 0.0), fitted, searched, False, sigma2

    def variances_of(log_values) -> list[float]:
        variances = [0.0, 0.0, 0.0]
        for index, value in zip(dims, log_values, strict=True):
            variances[index] = math.exp(value)
        return variances

    result = minimize(
        lambda log_values: deviance(variances_of(log_values)),
        x0=[start[index] for index in dims],
        method="Nelder-Mead",
        bounds=[bounds] * len(dims),
        options={"xatol": 1e-3, "fatol": 1e-4, "maxiter": 2000, "maxfev": 4000},
    )
    at_bound = any(abs(value - low) < 1e-9 or abs(value - high) < 1e-9 for value in result.x)
    variances = variances_of(result.x)
    return tuple(variances), float(result.fun), searched, at_bound, run(variances)[1]  # type: ignore[return-value]


def _run_pooled_filter(
    prefixes: Sequence[Sequence[_Observation]],
    *,
    initial_rate: float,
    family: str,
    drift: float,
    season_jump: float,
    playoff_offset: float,
) -> tuple[float, float | None]:
    """Total one-step deviance pooled across entities and (Gaussian) pooled ML observation variance."""
    if family == BINOMIAL_LOGIT:
        total = 0.0
        for observations in prefixes:
            state = _LevelState(initial_rate, family)
            for observation in observations:
                state.advance(observation.season, observation.index, drift, season_jump)
                total += state.observe_binomial(
                    observation.total, observation.weight, observation.playoff, playoff_offset
                )
        return total, None
    log_variances = 0.0
    squared = 0.0
    scored = 0
    for observations in prefixes:
        state = _LevelState(initial_rate, family)
        for observation in observations:
            state.advance(observation.season, observation.index, drift, season_jump)
            terms = state.observe_gaussian(
                observation.total, observation.weight, observation.playoff, playoff_offset
            )
            if terms is None:
                continue
            log_variances += terms[0]
            squared += terms[1]
            scored += 1
    if not scored:
        return 0.0, None
    sigma2 = max(squared / scored, 1e-300)
    return log_variances + scored * (math.log(2.0 * math.pi * sigma2) + 1.0), sigma2


def fit_shared_variances(
    prefixes: Sequence[Sequence[_Observation]],
    *,
    initial_rate: float,
    family: str = BINOMIAL_LOGIT,
) -> tuple[tuple[float, float, float], float, tuple[bool, bool, bool], bool, float | None]:
    """Fit shared ``(drift, season_jump, playoff_offset)`` across entity prefixes via zero-inclusive search.

    Uses ``v(u) = _SHARED_EXPM1_SCALE * expm1(u)`` on ``u in [0, u_max]`` so exact ``0.0`` variance is
    reachable without a log-scale lower-bound trap. Screens the ``2^d`` corners in ``{0, 1e-3}^d`` (at most
    8 evaluations) and polishes the best corner with bounded ``L-BFGS-B`` (``eps=1e-4``). Independent of any
    external warm start; ``at_search_bound`` flags upper-bound truncation only (exact zero is not a bound).
    """
    import itertools  # noqa: PLC0415

    from scipy.optimize import minimize  # noqa: PLC0415

    high = _LOG_VARIANCE_BOUNDS[family][1]
    u_max = math.log1p(math.exp(high) / _SHARED_EXPM1_SCALE)
    u_mid = math.log1p(_SHARED_CORNER_VALUE / _SHARED_EXPM1_SCALE)

    def run(variances: Sequence[float]) -> tuple[float, float | None]:
        drift, jump, offset = variances
        return _run_pooled_filter(
            prefixes,
            initial_rate=initial_rate,
            family=family,
            drift=drift,
            season_jump=jump,
            playoff_offset=offset,
        )

    def deviance(variances: Sequence[float]) -> float:
        return run(variances)[0]

    base = deviance((0.0, 0.0, 0.0))
    searched = cast(
        tuple[bool, bool, bool],
        tuple(
            deviance(
                [_SHARED_CORNER_VALUE if position == index else 0.0 for position in range(3)]
            )
            != base
            for index in range(3)
        ),
    )
    dims = [index for index in range(3) if searched[index]]
    if not dims:
        fitted, sigma2 = run((0.0, 0.0, 0.0))
        return (0.0, 0.0, 0.0), fitted, searched, False, sigma2

    def variances_of(u_values: Sequence[float]) -> list[float]:
        variances = [0.0, 0.0, 0.0]
        for index, value in zip(dims, u_values, strict=True):
            clamped = max(0.0, float(value))
            variances[index] = 0.0 if clamped == 0.0 else _SHARED_EXPM1_SCALE * math.expm1(clamped)
        return variances

    best_u = (0.0,) * len(dims)
    best_loss = math.inf
    for corner in itertools.product((0.0, u_mid), repeat=len(dims)):
        loss = deviance(variances_of(corner))
        if loss < best_loss:
            best_loss = loss
            best_u = corner

    result = minimize(
        lambda u_values: deviance(variances_of(u_values)),
        x0=list(best_u),
        method="L-BFGS-B",
        bounds=[(0.0, u_max)] * len(dims),
        options={"eps": 1e-4, "ftol": 1e-12, "gtol": 1e-6},
    )
    polished_variances = variances_of(result.x)
    polished_loss, polished_sigma2 = run(polished_variances)
    if polished_loss <= best_loss:
        chosen, variances, final_loss, sigma2 = (
            result.x,
            polished_variances,
            polished_loss,
            polished_sigma2,
        )
    else:
        chosen, variances = best_u, variances_of(best_u)
        final_loss, sigma2 = run(variances)
    at_bound = any(abs(float(value) - u_max) < 1e-9 for value in chosen)
    return tuple(variances), float(final_loss), searched, at_bound, sigma2  # type: ignore[return-value]


class LeagueRateLevelFilter(FeatureGenerator):
    """Each request's pre-date league level from a fitted local-level filter (module docstring).

    The ``events`` fit source holds one row per observation (``event_id_column``
    within its game) with the ``label_column`` (0/1 for ``binomial_logit``,
    real for ``gaussian_identity``, weighted by ``weight_column`` when given);
    ``entity_column`` names the league. Requests read the state before any game
    of their date.
    """

    # States pickled before these were declared are unweighted binomial-logit fits.
    family: str = BINOMIAL_LOGIT
    weight_column: str | None = None
    shared_variances: bool = False

    def __init__(
        self,
        *,
        output: str,
        label_column: str,
        initial_rate: float,
        event_id_column: str | Sequence[str] = "action_number",
        entity_column: str = "league",
        playoff_column: str = "is_playoffs",
        selection_metric: str = "one_step_binomial_deviance",
        family: str = BINOMIAL_LOGIT,
        weight_column: str | None = None,
        exact_group_reductions: bool = False,
        shared_variances: bool = False,
    ) -> None:
        """``exact_group_reductions``: each entity-date's label and weight totals are correctly rounded and
        independent of row order (``spforge.utils``), so the same rows give bit-identical output and
        state. Default False (the dataframe engine's own reductions).

        ``shared_variances``: when True, fits one shared ``(drift, season_jump, playoff_offset)`` triple
        per season pooled across all entities (including single-entity league filters) strictly on dates
        before that season's first date, using a start-independent zero-inclusive search
        (``fit_shared_variances``) so exact zero variance is reachable without a log-scale bound trap.
        Default False preserves the existing per-entity warm-started Nelder-Mead path (which can stop
        early at the ``-30`` log-variance bound; existing consumers adopt shared variances and the
        start-independent search together in their own unit).
        """
        if family not in FAMILIES:
            raise ValueError(f"family is one of {sorted(FAMILIES)}")
        if selection_metric != SELECTION_METRIC_BY_FAMILY[family]:
            raise ValueError(f"family {family} is selected by {SELECTION_METRIC_BY_FAMILY[family]}")
        if family == BINOMIAL_LOGIT and not 0.0 < initial_rate < 1.0:
            raise ValueError("a binomial_logit initial_rate is strictly between 0 and 1")
        if not math.isfinite(initial_rate):
            raise ValueError("initial_rate must be finite")
        if family == BINOMIAL_LOGIT and weight_column is not None:
            raise ValueError("a binomial_logit filter counts events; it takes no weight_column")
        self.output = output
        self.label_column = label_column
        self.initial_rate = float(initial_rate)
        self.event_id_columns = (
            (event_id_column,) if isinstance(event_id_column, str) else tuple(event_id_column)
        )
        self.entity_column = entity_column
        self.playoff_column = playoff_column
        self.selection_metric = selection_metric
        self.family = family
        self.weight_column = weight_column
        self.exact_group_reductions = exact_group_reductions
        self.shared_variances = bool(shared_variances)
        self.fitted_variances: list[dict[str, object]] = []
        self._states: dict[object, _LevelState] = {}
        self._fitted = False
        future = frozenset({"game_id", "game_date", "season", entity_column})
        realized = frozenset({label_column} | ({weight_column} if weight_column else set()))
        self.event_columns = (
            frozenset(
                {
                    "game_id",
                    "game_date",
                    "season",
                    entity_column,
                    playoff_column,
                    *self.event_id_columns,
                }
            )
            | realized
        )
        self.serving_contract = FeatureGeneratorServingContract(
            historical_required_columns=future,
            future_required_columns=future,
            key_columns=("game_id", entity_column),
            produced_columns=(output,),
            entity_columns=(entity_column,),
            historical_evidence_columns=realized,
            historical_fit_sources=(
                HistoricalEventFitSource("events", "game_date", realized, self.event_columns),
            ),
        )
        super().__init__(features_out=[output], history_date_column="game_date")

    def _observations(
        self, events: pl.DataFrame, *, owner: str
    ) -> dict[object, list[_Observation]]:
        missing = sorted(self.event_columns.difference(events.columns))
        if missing:
            raise ValueError(f"{owner}: league events miss columns {missing}")
        columns = tuple(sorted(self.event_columns))
        observed = pl.col(self.label_column).is_not_null()
        if self.weight_column:
            observed = (
                observed
                & pl.col(self.weight_column).is_not_null()
                & (pl.col(self.weight_column) > 0)
            )
        source = canonical_history_projection(
            events,
            keys=tuple(dict.fromkeys(("game_id", *self.event_id_columns, self.entity_column))),
            columns=columns,
            owner=owner,
            non_null_columns=tuple(
                column
                for column in columns
                if column not in {self.label_column, self.weight_column}
            ),
        ).filter(observed)
        label = pl.col(self.label_column).cast(pl.Float64)
        if self.family == BINOMIAL_LOGIT:
            if source.filter(~label.is_in([0.0, 1.0])).height:
                raise ValueError(f"{owner}: observed {self.label_column} must be binary")
        elif source.filter(~label.is_finite()).height or (
            self.weight_column
            and source.filter(~pl.col(self.weight_column).cast(pl.Float64).is_finite()).height
        ):
            raise ValueError(f"{owner}: observed {self.label_column} and its weight must be finite")
        if (
            source.group_by("game_id")
            .agg(pl.col("game_date").n_unique(), pl.col("season").n_unique())
            .filter((pl.col("game_date") > 1) | (pl.col("season") > 1))
            .height
        ):
            raise ValueError(f"{owner}: a game has conflicting dates or seasons")
        weight = (
            pl.col(self.weight_column).cast(pl.Float64)
            if self.weight_column
            else pl.col(self.label_column).is_not_null().cast(pl.Float64)
        )
        totals = (
            source.group_by(self.entity_column, "game_date", "season", self.playoff_column)
            .agg((label * weight).sum().alias("total"), weight.sum().alias("weight"))
            .sort(self.entity_column, "game_date", self.playoff_column)
        )
        if self.exact_group_reductions:
            from spforge.utils import exact_sums_by  # noqa: PLC0415

            totals = exact_sums_by(
                source,
                [self.entity_column, "game_date", "season", self.playoff_column],
                {"total": label * weight, "weight": weight},
            ).sort(self.entity_column, "game_date", self.playoff_column)
        if (
            totals.group_by(self.entity_column, "game_date")
            .agg(pl.col("season").n_unique())
            .filter(pl.col("season") > 1)
            .height
        ):
            raise ValueError(f"{owner}: a date belongs to two seasons")
        observations: dict[object, list[_Observation]] = {}
        dates: dict[object, list] = {}
        for row in totals.iter_rows(named=True):
            entity = row[self.entity_column]
            entity_dates = dates.setdefault(entity, [])
            if not entity_dates or entity_dates[-1] != row["game_date"]:
                entity_dates.append(row["game_date"])
            observations.setdefault(entity, []).append(
                _Observation(
                    index=len(entity_dates) - 1,
                    season=row["season"],
                    playoff=bool(row[self.playoff_column]),
                    total=row["total"],
                    weight=row["weight"],
                )
            )
        self._observation_dates = dates
        return observations

    def _season_variances(
        self, entity: object, observations: list[_Observation], *, owner: str
    ) -> dict[object, tuple[float, float, float]]:
        """Each season's variances, fitted on the dates before its first date only (prefix-consistent)."""
        seasons: list[tuple[object, int]] = []
        for position, observation in enumerate(observations):
            if not seasons or observation.season != seasons[-1][0]:
                if any(season == observation.season for season, _ in seasons):
                    raise ValueError(
                        f"{owner}: season {observation.season!r} is not one contiguous run of dates"
                    )
                seasons.append((observation.season, position))
        fitted: dict[object, tuple[float, float, float]] = {}
        start = _SEARCH_START
        for season, position in seasons:
            variances, deviance, searched, at_bound, sigma2 = fit_variances(
                observations[:position],
                initial_rate=self.initial_rate,
                start=start,
                family=self.family,
            )
            start = tuple(
                math.log(value) if value > 0 else default
                for value, default in zip(variances, _SEARCH_START, strict=False)
            )
            fitted[season] = variances
            record = {
                "entity": entity,
                "season": season,
                "family": self.family,
                "fitted_on_dates_before": str(
                    self._observation_dates[entity][observations[position].index]
                ),
                "earlier_dates": len(
                    {observation.index for observation in observations[:position]}
                ),
                "drift": variances[0],
                "season_jump": variances[1],
                "playoff_offset": variances[2],
                "searched": dict(
                    zip(("drift", "season_jump", "playoff_offset"), searched, strict=True)
                ),
                "selection_metric": self.selection_metric,
                self.selection_metric: deviance,
                "at_search_bound": at_bound,
            }
            if self.family == GAUSSIAN_IDENTITY:
                # The variances above are multiples of this per-unit-weight observation variance.
                record["observation_variance"] = sigma2
            self.fitted_variances.append(record)
            logger.info("%s %s: fitted environment variances %s", owner, self.output, record)
        return fitted

    def _shared_season_variances(
        self, observations: dict[object, list[_Observation]], *, owner: str
    ) -> dict[object, tuple[float, float, float]]:
        """Each season's shared variances, fitted across all entities strictly before its first date."""
        season_first: dict[object, object] = {}
        for entity, entity_observations in observations.items():
            seen_seasons: list[object] = []
            entity_dates = self._observation_dates[entity]
            for observation in entity_observations:
                season = observation.season
                if not seen_seasons or season != seen_seasons[-1]:
                    if season in seen_seasons:
                        raise ValueError(
                            f"{owner}: season {season!r} is not one contiguous run of dates"
                        )
                    seen_seasons.append(season)
                date = entity_dates[observation.index]
                if season not in season_first or date < season_first[season]:
                    season_first[season] = date
        ordered_seasons = sorted(season_first, key=lambda season: season_first[season])
        fitted: dict[object, tuple[float, float, float]] = {}
        for season in ordered_seasons:
            cutoff = season_first[season]
            prefixes: list[list[_Observation]] = []
            earlier_dates: set[object] = set()
            for entity, entity_observations in observations.items():
                entity_dates = self._observation_dates[entity]
                prefix = [obs for obs in entity_observations if entity_dates[obs.index] < cutoff]
                if prefix:
                    prefixes.append(prefix)
                    earlier_dates.update(entity_dates[obs.index] for obs in prefix)
            variances, deviance, searched, at_bound, sigma2 = fit_shared_variances(
                prefixes,
                initial_rate=self.initial_rate,
                family=self.family,
            )
            fitted[season] = variances
            record = {
                "entity": None,
                "shared": True,
                "entities": len(prefixes),
                "season": season,
                "family": self.family,
                "fitted_on_dates_before": str(cutoff),
                "earlier_dates": len(earlier_dates),
                "drift": variances[0],
                "season_jump": variances[1],
                "playoff_offset": variances[2],
                "searched": dict(
                    zip(("drift", "season_jump", "playoff_offset"), searched, strict=True)
                ),
                "selection_metric": self.selection_metric,
                self.selection_metric: deviance,
                "at_search_bound": at_bound,
            }
            if self.family == GAUSSIAN_IDENTITY:
                record["observation_variance"] = sigma2
            self.fitted_variances.append(record)
            logger.info("%s %s: fitted shared environment variances %s", owner, self.output, record)
        return fitted

    @polars_native
    def _fit_transform(
        self, df: pl.DataFrame, column_names=None, *, events: pl.DataFrame
    ) -> pl.DataFrame:
        del column_names
        owner = type(self).__name__
        self.serving_contract.validate_historical(df, owner=owner)
        self.fitted_variances = []
        observations = self._observations(events, owner=owner)
        keys = list(self.serving_contract.key_columns)
        requests = df.select(*keys, "game_date", "season").unique(maintain_order=True)
        if requests.select(keys).is_duplicated().any():
            raise ValueError(f"{owner}: request date or season varies within a game")
        if requests.select(pl.any_horizontal(pl.all().is_null()).any()).item():
            raise ValueError(f"{owner}: requests need their game, league, date and season")
        values: list[pl.DataFrame] = []
        self._states = {}
        shared_variances = (
            self._shared_season_variances(observations, owner=owner)
            if getattr(self, "shared_variances", False)
            else None
        )
        for (entity,), entity_requests in (
            requests.sort("game_date")
            .partition_by(self.entity_column, as_dict=True, maintain_order=True)
            .items()
        ):
            entity_observations = observations.get(entity, [])
            variances = (
                shared_variances
                if shared_variances is not None
                else (
                    self._season_variances(entity, entity_observations, owner=owner)
                    if entity_observations
                    else {}
                )
            )
            state = _LevelState(self.initial_rate, self.family)
            dates = self._observation_dates.get(entity, [])
            forecasts: list[float] = []
            position = 0
            for date, season in entity_requests.select("game_date", "season").iter_rows():
                while (
                    position < len(entity_observations)
                    and dates[entity_observations[position].index] < date
                ):
                    observation = entity_observations[position]
                    drift, jump, offset = variances[observation.season]
                    state.advance(observation.season, observation.index, drift, jump)
                    state.update(observation, offset)
                    position += 1
                forecasts.append(state.value(season))
            while position < len(entity_observations):
                observation = entity_observations[position]
                drift, jump, offset = variances[observation.season]
                state.advance(observation.season, observation.index, drift, jump)
                state.update(observation, offset)
                position += 1
            self._states[entity] = state
            values.append(
                entity_requests.select(keys).with_columns(
                    pl.Series(self.output, forecasts, pl.Float64)
                )
            )
        for entity, entity_observations in observations.items():
            if entity in self._states:
                continue
            variances = (
                shared_variances
                if shared_variances is not None
                else self._season_variances(entity, entity_observations, owner=owner)
            )
            state = _LevelState(self.initial_rate, self.family)
            for observation in entity_observations:
                drift, jump, offset = variances[observation.season]
                state.advance(observation.season, observation.index, drift, jump)
                state.update(observation, offset)
            self._states[entity] = state
        self._fitted = True
        frame = (
            pl.concat(values)
            if values
            else requests.select(keys).with_columns(
                pl.lit(None, dtype=pl.Float64).alias(self.output)
            )
        )
        return df.drop(self.output, strict=False).join(
            frame, on=keys, how="left", validate="m:1", maintain_order="left", nulls_equal=True
        )

    @polars_native
    def _transform_future(self, df: pl.DataFrame) -> pl.DataFrame:
        owner = type(self).__name__
        self.serving_contract.validate_future(df, owner=owner)
        if not self._fitted:
            raise RuntimeError(f"{owner}: the league rate filter is not fitted")
        if df.is_empty():
            return df.drop(self.output, strict=False).with_columns(
                pl.lit(None, dtype=pl.Float64).alias(self.output)
            )
        unseen = _LevelState(self.initial_rate, self.family)
        forecasts = [
            self._states.get(entity, unseen).value(season)
            for entity, season in df.select(self.entity_column, "season").iter_rows()
        ]
        return df.drop(self.output, strict=False).with_columns(
            pl.Series(self.output, forecasts, pl.Float64)
        )


__all__ = ["LeagueRateLevelFilter", "filter_deviance", "fit_shared_variances", "fit_variances"]
