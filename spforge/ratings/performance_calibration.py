"""Frozen learned parameters, distinct from chronological player history.

Calibration is trained on an explicit factual source. Feature history consumes
these parameters; it must never relearn them from the rows it is predicting.
The JSON contract intentionally rejects incomplete or obsolete artifacts.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import MISSING, asdict, dataclass, fields
from io import BytesIO
from typing import Any

import narwhals.stable.v2 as nw
import polars as pl

from spforge.base_feature_generator import _history_dates
from spforge.data_structures import ColumnNames
from spforge.ratings.player_performance_predictor import (
    AutoTargetModel,
    PerformancePredictor,
    PerformanceTargetDiagnostics,
    ZeroInflatedLog1pTargetModel,
    _create_target_model,
)


def _exact_fields(value: dict[str, Any], cls: type) -> None:
    expected = {field.name for field in fields(cls)}
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"Incomplete/obsolete {cls.__name__} artifact; rebuild calibration")


def column_bindings(names: ColumnNames) -> tuple[tuple[str, Any], ...]:
    """The columns ``names`` binds; an unset optional column binds nothing.

    Leaving unset fields out keeps a calibration fitted before a new optional
    ``ColumnNames`` field valid while that field stays unset.
    """
    return tuple(
        (name, tuple(value) if isinstance(value, list) else value)
        for name, value in sorted(asdict(names).items())
        if value is not None
    )


def bound_columns(bindings: tuple[tuple[str, Any], ...]) -> tuple[tuple[str, Any], ...]:
    """Stored ``bindings`` as ``column_bindings`` states them (older artifacts kept unset fields)."""
    return tuple((name, value) for name, value in bindings if value is not None)


def calibration_source_recipe(owner: Any) -> tuple[tuple[str, Any], ...]:
    """Exact configured transformations of observed defense exposure."""
    result = [("defense_position_group_column", owner.defense_position_group_column)]
    for name in (
        "defense_participation_weight_multipliers",
        "defense_update_participation_weight_multipliers",
        "defense_projection_participation_weight_multipliers",
    ):
        value = getattr(owner, name)
        result.append((name, None if value is None else tuple(sorted(value.items()))))
    # Only when on, so calibrations saved before the option existed still match.
    if getattr(owner, "calibrate_offset_residual", False):
        result.append(("calibrate_offset_residual", True))
    if getattr(owner, "defense_prediction_uses_opponent_role", False):
        result.append(("defense_prediction_uses_opponent_role", True))
    if getattr(owner, "defense_prediction_uses_team_mixture", False):
        result.append(("defense_prediction_uses_team_mixture", True))
    if getattr(owner, "defense_context_side", "own") != "own":
        result.append(("defense_context_side", owner.defense_context_side))
    if getattr(owner, "defense_prediction_uses_observed_team_mixture", False):
        result.append(("defense_prediction_uses_observed_team_mixture", True))
    if getattr(owner, "start_population_follows_current_league", False):
        result.append(("start_population_follows_current_league", True))
    return tuple(sorted(result))


@dataclass(frozen=True)
class PerformanceRatingSelectionEvidence:
    """A selected artifact's actual development-evidence availability boundary.

    The selecting/publishing owner validates artifact provenance and derives
    the bound from real development dates before installation. Native history
    neither fabricates those facts nor learns from held-out selection rows.
    """

    artifact_sha256: str
    available_after_ns: int

    def validate(self) -> None:
        if len(self.artifact_sha256) != 64 or any(
            c not in "0123456789abcdef" for c in self.artifact_sha256
        ):
            raise ValueError(
                "Selection evidence requires actual selected-artifact content identity"
            )
        if type(self.available_after_ns) is not int:
            raise ValueError("Selection evidence requires an exact factual development cutoff")


@dataclass(frozen=True)
class PerformancePredictorFittedState:
    coefficients: tuple[tuple[str, float], ...]
    intercept: float
    reference_rating: float
    target_model_name: str
    selected_target_model: str
    target_model_explicit: bool
    nonzero_probability: float | None
    diagnostics: tuple[tuple[str, float | bool | None], ...]
    min_prediction: float | None
    max_prediction: float | None
    requires_centered_target_mean: bool
    fit_features: tuple[str, ...]
    fit_intercept: bool
    fit_regularization: float
    # Means the fitted context terms are measured from; a state learned
    # before context terms were centered has none (every term uncentered).
    feature_centers: tuple[tuple[str, float], ...] = ()
    # Per-term offset of the defense side's center from the offense side's
    # (split ratings); none before per-side centering existed.
    defense_center_gaps: tuple[tuple[str, float], ...] = ()

    @classmethod
    def from_predictor(cls, predictor: PerformancePredictor) -> PerformancePredictorFittedState:
        predictor.validate_prediction_state()
        if predictor.target_diagnostics is None:
            raise ValueError(
                "Predictor has no actual fitted target diagnostics; calibrate on factual evidence"
            )
        model = predictor.target_model
        selected = model.selected_model if isinstance(model, AutoTargetModel) else model
        # Arbitrary custom model objects need their own truthful serializer.
        if type(selected) is not type(_create_target_model(selected.name)):
            raise ValueError("Custom target model has no declared fitted-state serialization")
        return cls(
            coefficients=tuple(sorted(predictor.coefficients.items())),
            intercept=predictor.intercept,
            reference_rating=predictor.reference_rating,
            target_model_name=predictor.target_model_name,
            selected_target_model=predictor.selected_target_model,
            target_model_explicit=predictor._target_model_explicit,
            nonzero_probability=(
                selected.nonzero_probability
                if isinstance(selected, ZeroInflatedLog1pTargetModel)
                else None
            ),
            diagnostics=tuple(sorted(asdict(predictor.target_diagnostics).items())),
            min_prediction=predictor.min_prediction,
            max_prediction=predictor.max_prediction,
            requires_centered_target_mean=predictor.requires_centered_target_mean,
            fit_features=tuple(predictor.fit_features),
            fit_intercept=predictor.fit_intercept,
            fit_regularization=predictor.fit_regularization,
            feature_centers=tuple(sorted(predictor.feature_centers.items())),
            defense_center_gaps=tuple(sorted(predictor.defense_center_gaps.items())),
        )

    def build(self) -> PerformancePredictor:
        if not self.coefficients or not math.isfinite(self.reference_rating):
            raise ValueError("Calibration lacks finite learned predictor parameters")
        predictor = PerformancePredictor(
            coefficients=dict(self.coefficients),
            intercept=self.intercept,
            reference_rating=self.reference_rating,
            target_model=self.target_model_name,
            min_prediction=self.min_prediction,
            max_prediction=self.max_prediction,
            requires_centered_target_mean=self.requires_centered_target_mean,
            fit_features=list(self.fit_features),
            fit_intercept=self.fit_intercept,
            fit_regularization=self.fit_regularization,
        )
        expected_diagnostics = {field.name for field in fields(PerformanceTargetDiagnostics)}
        if set(dict(self.diagnostics)) != expected_diagnostics or len(self.diagnostics) != len(
            expected_diagnostics
        ):
            raise ValueError("Calibration lacks complete fitted target diagnostics")
        diagnostics = PerformanceTargetDiagnostics(**dict(self.diagnostics))
        for name in ("mean", "std", "zero_fraction", "min", "max", "skewness"):
            if not math.isfinite(getattr(diagnostics, name)):
                raise ValueError(f"Calibration diagnostic {name!r} must be finite")
        if (
            diagnostics.std < 0
            or not 0 <= diagnostics.zero_fraction <= 1
            or diagnostics.min > diagnostics.max
        ):
            raise ValueError("Invalid calibrated target diagnostics")
        selected = _create_target_model(self.selected_target_model)
        if isinstance(selected, AutoTargetModel):
            raise ValueError("Calibration must contain an actual selected target model")
        if isinstance(selected, ZeroInflatedLog1pTargetModel):
            probability = self.nonzero_probability
            if probability is None or not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("Calibration lacks measured zero-inflation probability")
            selected.nonzero_probability = probability
        elif self.nonzero_probability is not None:
            raise ValueError("Unexpected zero-inflation state for selected target model")
        if isinstance(predictor.target_model, AutoTargetModel):
            predictor.target_model.selected_model = selected
        elif predictor.target_model.name != selected.name:
            raise ValueError("Calibration target-model identity is inconsistent")
        else:
            predictor.target_model = selected
        predictor._target_model_explicit = self.target_model_explicit
        predictor.selected_target_model = selected.name
        predictor.sigmoid = selected.name == "logistic"
        predictor.target_diagnostics = diagnostics
        predictor.target_mean, predictor.target_std = diagnostics.mean, diagnostics.std
        predictor.target_zero_fraction = diagnostics.zero_fraction
        predictor.target_min, predictor.target_max = diagnostics.min, diagnostics.max
        predictor.feature_centers = dict(self.feature_centers)
        predictor.defense_center_gaps = dict(self.defense_center_gaps)
        predictor.validate_prediction_state()
        return predictor

    def to_dict(self) -> dict[str, Any]:
        self.build()
        return {
            **asdict(self),
            "coefficients": dict(self.coefficients),
            "diagnostics": dict(self.diagnostics),
            "fit_features": list(self.fit_features),
            "feature_centers": dict(self.feature_centers),
            "defense_center_gaps": dict(self.defense_center_gaps),
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> PerformancePredictorFittedState:
        value = {"feature_centers": {}, "defense_center_gaps": {}, **value}
        _exact_fields(value, cls)
        result = cls(
            **{
                **value,
                "coefficients": tuple(sorted(value["coefficients"].items())),
                "diagnostics": tuple(sorted(value["diagnostics"].items())),
                "fit_features": tuple(value["fit_features"]),
                "feature_centers": tuple(sorted(value["feature_centers"].items())),
                "defense_center_gaps": tuple(sorted(value["defense_center_gaps"].items())),
            }
        )
        result.build()
        return result


@dataclass(frozen=True)
class PerformanceRatingCalibration:
    version: int
    source_sha256: str
    source_start_ns: int
    source_end_ns: int
    source_rows: int
    source_columns: tuple[str, ...]
    source_key_columns: tuple[str, ...]
    column_names: tuple[tuple[str, Any], ...]
    source_recipe: tuple[tuple[str, Any], ...]
    performance_column: str
    defense_performance_column: str | None
    use_off_def_split: bool
    default_start_rating: float
    league_ratings: tuple[tuple[Any, float], ...]
    default_defense_start_rating: float
    defense_league_ratings: tuple[tuple[Any, float], ...]
    scale_participation_weights: bool
    participation_weight_max: float | None
    projected_participation_weight_max: float | None
    defense_participation_weight_max: float | None
    projected_defense_participation_weight_max: float | None
    predictor_state: PerformancePredictorFittedState

    def validate(self) -> None:
        if self.version != 1:
            raise ValueError("Obsolete performance-rating calibration artifact; rebuild")
        if len(self.source_sha256) != 64 or any(
            c not in "0123456789abcdef" for c in self.source_sha256
        ):
            raise ValueError("Calibration requires its actual source content identity")
        if self.source_rows < 1 or self.source_start_ns > self.source_end_ns:
            raise ValueError("Calibration requires a non-empty factual source with a real cutoff")
        if not self.source_key_columns or not set(self.source_key_columns).issubset(
            self.source_columns
        ):
            raise ValueError("Calibration lacks actual source observation keys")
        bindings = dict(bound_columns(self.column_names))
        declared = {field.name for field in fields(ColumnNames)}
        required = {
            field.name
            for field in fields(ColumnNames)
            if field.default is MISSING and field.default_factory is MISSING
        }
        if not required <= set(bindings) <= declared or len(dict(self.column_names)) != len(
            self.column_names
        ):
            raise ValueError("Calibration lacks complete resolved column identity")
        expected_recipe = {
            "defense_position_group_column",
            "defense_participation_weight_multipliers",
            "defense_update_participation_weight_multipliers",
            "defense_projection_participation_weight_multipliers",
        }
        recipe = dict(self.source_recipe)
        if recipe.get("calibrate_offset_residual") is True:
            expected_recipe.add("calibrate_offset_residual")
        if recipe.get("defense_prediction_uses_opponent_role") is True:
            expected_recipe.add("defense_prediction_uses_opponent_role")
        if recipe.get("defense_prediction_uses_team_mixture") is True:
            expected_recipe.add("defense_prediction_uses_team_mixture")
        if recipe.get("defense_prediction_uses_observed_team_mixture") is True:
            if recipe.get("defense_context_side") != "opponent":
                raise ValueError("Observed team mixture requires opponent observation context")
            expected_recipe.add("defense_prediction_uses_observed_team_mixture")
        if recipe.get("defense_context_side") == "opponent":
            expected_recipe.add("defense_context_side")
        if recipe.get("start_population_follows_current_league") is True:
            expected_recipe.add("start_population_follows_current_league")
        if set(recipe) != expected_recipe or len(recipe) != len(self.source_recipe):
            raise ValueError("Calibration lacks complete source transformation recipe")
        for name in expected_recipe - {
            "defense_position_group_column",
            "calibrate_offset_residual",
            "defense_prediction_uses_opponent_role",
            "defense_prediction_uses_team_mixture",
            "defense_context_side",
            "defense_prediction_uses_observed_team_mixture",
            "start_population_follows_current_league",
        }:
            values = recipe[name]
            if values is not None and any(
                not isinstance(key, str) or not math.isfinite(weight) or weight < 0
                for key, weight in values
            ):
                raise ValueError("Calibration exposure multipliers must be finite and non-negative")
        for name in (
            "default_start_rating",
            "default_defense_start_rating",
        ):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"Calibration {name!r} must be finite")
        for values in (self.league_ratings, self.defense_league_ratings):
            if any(not math.isfinite(value) for _, value in values):
                raise ValueError("Calibration league starts must be finite")
        for name in (
            "participation_weight_max",
            "projected_participation_weight_max",
            "defense_participation_weight_max",
            "projected_defense_participation_weight_max",
        ):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"Calibration {name!r} requires measured positive support")
        self.predictor_state.build()

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            **asdict(self),
            "column_names": dict(self.column_names),
            "source_recipe": dict(self.source_recipe),
            "predictor_state": self.predictor_state.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> PerformanceRatingCalibration:
        # Calibrations stored before the dead rating-mean adjustment was deleted
        # carry its target; nothing reads it (the population-mean anchor's
        # target is the population's entry level unless declared).
        value = {key: item for key, item in value.items() if key != "rating_mean_adjustment_target"}
        _exact_fields(value, cls)
        tuples = {name: tuple(value[name]) for name in ("source_columns", "source_key_columns")}
        result = cls(
            **{
                **value,
                **tuples,
                "column_names": tuple(
                    (name, tuple(v) if isinstance(v, list) else v)
                    for name, v in sorted(value["column_names"].items())
                ),
                "source_recipe": tuple(
                    (name, tuple(tuple(pair) for pair in v) if isinstance(v, list) else v)
                    for name, v in sorted(value["source_recipe"].items())
                ),
                "league_ratings": tuple(tuple(pair) for pair in value["league_ratings"]),
                "defense_league_ratings": tuple(
                    tuple(pair) for pair in value["defense_league_ratings"]
                ),
                "predictor_state": PerformancePredictorFittedState.from_dict(
                    value["predictor_state"]
                ),
            }
        )
        result.validate()
        return result


def calibration_source_identity(frame, names: ColumnNames, columns: list[str]):
    """Canonical consumed projection, not a caller-supplied provenance token."""
    source = (
        nw.from_native(frame).to_polars().select(sorted(set(columns))).unique(maintain_order=True)
    )
    keys = tuple(dict.fromkeys([names.match_id, names.team_id, names.player_id]))
    if source.select(keys).null_count().sum_horizontal().item() != 0:
        raise ValueError("Calibration observation keys cannot be null")
    if source.select(keys).n_unique() != source.height:
        raise ValueError("Calibration source contains conflicting player-event observations")
    dates = _history_dates(source, names.start_date)
    if source.is_empty():
        raise ValueError("Cannot learn performance calibration from an empty source")
    normalized = source.with_columns(
        dates.alias(names.start_date),
        *(
            pl.col(name).cast(pl.String)
            for name, dtype in source.schema.items()
            if dtype == pl.Categorical and name != names.start_date
        ),
    ).sort(list(keys))
    buffer = BytesIO()
    # The oldest Arrow layout writes strings as offsets and data, so equal frames
    # write equal bytes. The default view layout writes the buffers the strings
    # were built in (their input row order), and a categorical's dictionary
    # follows the process's category order.
    normalized.write_ipc(buffer, compression="uncompressed", compat_level=pl.CompatLevel.oldest())
    # The identity and the fit must describe the same numerical row order.
    # Keep the caller's date representation; only the identity normalizes it.
    return source.sort(list(keys)).rechunk(), {
        "source_sha256": hashlib.sha256(buffer.getvalue()).hexdigest(),
        "source_start_ns": dates.min(),
        "source_end_ns": dates.max(),
        "source_rows": source.height,
        "source_columns": tuple(source.columns),
        "source_key_columns": keys,
    }
