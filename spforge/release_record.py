"""What released spforge computes, recorded so any later spforge can be judged by computation.

spforge may not change what an existing configuration computes (``AGENTS.md``, "What an agent
may change"). ``CASES`` are fitted configurations shaped like the ones its consumer runs (a
rating, a stored feature pipeline, the estimator pipelines every stored model is).
``release_record.pkl``, installed with the package, holds per case the object a release
fitted (pickled by that release's code) and the rows it computed: its fit's rows and what the
fitted object serves.

``replay`` checks the code it imports against a record: each recorded object, loaded by this
code, must serve the rows it served, and a fresh fit of the case must compute and serve the
same rows. Run from an *older* release's installed copy of this file with a newer spforge first
on ``sys.path``, it judges the newer code by the older release's own cases and record: a
consumer moving its pin runs exactly that and learns, in seconds, whether the new pin computes
what the old one did. ``trace=True`` (under ``NUMBA_DISABLE_JIT=1``, so kernels trace too) also
returns the lines of the imported spforge the replay ran, so a consumer can tell which changed
code the replay proves and which it never reached.

Record and replay compute on one BLAS kernel set and one BLAS thread on every machine. OpenBLAS
picks its kernels for the CPU when it loads, and a coefficient search's fit moves by ~1e-7
between kernel sets (Haswell vs SkylakeX), past the comparison's rounding tolerance: unpinned,
a replay on another CPU would compare hardware, not code. A process whose OpenBLAS did not load
``PINNED_BLAS_CORE`` runs the record or replay in a child that does.

``--record`` adds new cases and refuses when a recorded case's computation changed, unless the
command names that case: a correctness fix re-records exactly the cases whose defect it fixes
(``AGENTS.md``). A consumer still judges the pin move by the old release's own record. Adding an
option whose default reproduces today's output needs nothing here.

    python -m spforge.release_record           # replay this code against the record
    python -m spforge.release_record --record  # add the cases not recorded yet
    python -m spforge.release_record --record CASE...  # and re-record these, which a fix corrects
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import pickle
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from importlib.metadata import version
from pathlib import Path

import numpy as np
import polars as pl
from lightgbm import LGBMClassifier
from sklearn.linear_model import LinearRegression
from threadpoolctl import threadpool_info, threadpool_limits

import spforge
from spforge import AutoPipeline, FeatureGeneratorPipeline
from spforge.data_structures import ColumnNames
from spforge.feature_generator import (
    CandidateHistoryGenerator,
    ConditionalObservationHistoryGenerator,
    FirstKnownContextGenerator,
    LagTransformer,
    LeagueRateLevelFilter,
    PreviousObservedMarketFeatureGenerator,
    ResidualFeatureGenerator,
    RollingMeanDaysTransformer,
    RollingWindowTransformer,
    RosterWeightedMean,
    RowFunctionFeature,
    SeasonTeamGameMeanGenerator,
)
from spforge.ratings import (
    PlayerPerformanceRatingGenerator,
    PredictedPerformanceOptimizer,
    RatingKnownFeatures,
)

RECORD = Path(__file__).with_name("release_record.pkl")

# Structural: the OpenBLAS kernel set every record and replay computes on (AVX2, which every
# x86-64 machine spforge runs on has); ``OPENBLAS_CORETYPE`` selects it when OpenBLAS loads.
PINNED_BLAS_CORE = "Haswell"
_PINNED_CHILD = "SPFORGE_RELEASE_RECORD_PINNED_CHILD"
_CHILD_CALL = (
    "import pickle, runpy, sys\n"
    "module = runpy.run_path(sys.argv[1])\n"
    "args, kwargs = pickle.loads(open(sys.argv[3], 'rb').read())\n"
    "open(sys.argv[3], 'wb').write(pickle.dumps(module[sys.argv[2]](*args, **kwargs)))\n"
)


def blas_pinned() -> bool:
    """Whether every OpenBLAS this process loaded runs ``PINNED_BLAS_CORE``'s kernels."""
    loaded = [info for info in threadpool_info() if info.get("internal_api") == "openblas"]
    return all(info.get("architecture") == PINNED_BLAS_CORE for info in loaded)


def _pinned(function: str, *args, **kwargs):
    """``function(*args, **kwargs)`` of this file, run where OpenBLAS loaded the pinned kernels:
    here when it did, else in a child process started with them (same ``sys.path``)."""
    if blas_pinned():
        return None
    if os.environ.get(_PINNED_CHILD):
        raise RuntimeError(
            f"OpenBLAS did not load the {PINNED_BLAS_CORE} kernels under "
            f"OPENBLAS_CORETYPE={PINNED_BLAS_CORE}: {threadpool_info()}"
        )
    with tempfile.TemporaryDirectory(prefix="spforge-release-record-") as scratch:
        exchange = Path(scratch) / "call.pkl"
        exchange.write_bytes(pickle.dumps((args, kwargs)))
        environment = os.environ | {
            "OPENBLAS_CORETYPE": PINNED_BLAS_CORE,
            _PINNED_CHILD: "1",
            "PYTHONPATH": os.pathsep.join(entry for entry in sys.path if entry),
        }
        run = subprocess.run(
            [sys.executable, "-c", _CHILD_CALL, __file__, function, str(exchange)],
            capture_output=True,
            text=True,
            env=environment,
            check=False,
        )
        if run.returncode != 0:
            raise RuntimeError(f"the pinned {function} failed:\n{run.stderr[-3000:]}")
        return (pickle.loads(exchange.read_bytes()),)


_PLAYERS = (("a", "A", 0.6), ("b", "A", 0.4), ("c", "B", 0.5), ("d", "B", 0.3))


def _columns():
    return ColumnNames(player_id="player", team_id="team", match_id="game", start_date="date")


def _games(month: str, wobble: float) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "player": player,
                "team": team,
                "game": f"{month}-g{day:02d}",
                "date": f"{month}-{day:02d}",
                # A deterministic wobble so ratings move and rolling windows differ by row.
                "perf": perf + wobble * ((day * (index + 1)) % 5 - 2) / 10,
            }
            for day in range(1, 21)
            for index, (player, team, perf) in enumerate(_PLAYERS)
        ]
    )


def _rating():
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=_columns(),
        rating_change_multiplier_offense=0.5,
        rating_change_multiplier_defense=0.5,
        performance_coefficients={"player_rating": 1.0},
        features_out=[
            RatingKnownFeatures.PLAYER_OFF_RATING,
            RatingKnownFeatures.PLAYER_DEF_RATING,
            RatingKnownFeatures.TEAM_OFF_RATING_PROJECTED,
        ],
    )
    # Its fixed state is learned on earlier games than any history row.
    generator.fit_calibration(_games("2020-12", 0.5))
    return generator


def _history_and_future() -> tuple[pl.DataFrame, pl.DataFrame]:
    history = _games("2021-01", 1.0)
    last = history["game"].max()
    return history.filter(pl.col("game") != last), history.filter(pl.col("game") == last).drop(
        "perf"
    )


def _player_rating():
    generator = _rating()
    fit, future = _history_and_future()
    return generator, future, generator.fit_transform(fit)


def _player_rating_earlier_levels():
    """A rating whose expectation moves by its chronologically learned level offset, the levels
    ranked among earlier expectations (as served NBA ratings are): fit learns the offsets and
    the reference, the future transform ranks against them without learning."""
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=_columns(),
        rating_change_multiplier_offense=0.5,
        rating_change_multiplier_defense=0.5,
        performance_coefficients={"player_rating": 1.0},
        expectation_level_offset_rate=0.2,
        expectation_level_offset_bins=3,
        expectation_level_offset_earlier_levels=True,
        features_out=[
            RatingKnownFeatures.PLAYER_OFF_RATING,
            RatingKnownFeatures.PLAYER_EXPECTED_PERFORMANCE,
        ],
    )
    generator.fit_calibration(_games("2020-12", 0.5))
    fit, future = _history_and_future()
    return generator, future, generator.fit_transform(fit)


def _feature_pipeline():
    """A rating followed by lag and rolling features, as a stored lag pipeline holds them."""
    pipeline = FeatureGeneratorPipeline(
        feature_generators=[
            _rating(),
            LagTransformer(features=["perf"], lag_length=2, granularity=["player"]),
            RollingWindowTransformer(features=["perf"], window=3, granularity=["player"]),
            RollingMeanDaysTransformer(features=["perf"], days=5, granularity=["player"]),
        ],
        column_names=_columns(),
    )
    fit, future = _history_and_future()
    return pipeline, future, pipeline.fit_transform(fit)


def _extended_feature_pipeline():
    """Lag and rolling features fitted on the games before a date, then on each later date's games
    alone, one of which a player sits out."""
    pipeline = FeatureGeneratorPipeline(
        feature_generators=[
            LagTransformer(features=["perf"], lag_length=2, granularity=["player"]),
            RollingWindowTransformer(features=["perf"], window=3, granularity=["player"]),
            RollingWindowTransformer(features=["perf"], window=4, granularity=["team"]),
        ],
        column_names=_columns(),
    )
    history, future = _history_and_future()
    history = history.filter(~((pl.col("player") == "b") & (pl.col("date") == "2021-01-18")))
    batches = [history.filter(pl.col("date") < "2021-01-17")]
    batches += history.filter(pl.col("date") >= "2021-01-17").partition_by("date")
    return pipeline, future, pl.concat([pipeline.fit_transform(batch) for batch in batches])


def _refitted_windows():
    """A player's window and what a position has done against each opponent, as stored matchup
    pipelines hold them, fitted again from nothing after a reset."""
    # Imported here, as in the hazard case: a case builder is all a release adds to this module.
    from spforge.feature_generator import RollingAgainstOpponentTransformer  # noqa: PLC0415

    def prepare(frame: pl.DataFrame) -> pl.DataFrame:
        guard = pl.col("player").is_in(["a", "c"])
        return frame.with_columns(
            pl.when(guard).then(pl.lit("G")).otherwise(pl.lit("C")).alias("position")
        )

    windows = [
        RollingWindowTransformer(features=["perf"], window=3, granularity=["player"]),
        RollingAgainstOpponentTransformer(features=["perf"], window=3, granularity=["position"]),
    ]
    fit, future = _history_and_future()

    def fitted():
        pipeline = FeatureGeneratorPipeline(feature_generators=windows, column_names=_columns())
        return pipeline, pipeline.fit_transform(prepare(fit))

    fitted()
    for window in windows:
        window.reset()
    pipeline, rows = fitted()
    return pipeline, prepare(future), rows


def _saved_histories():
    """A player's window and conditional history that outgrew what they retain, saved after the fit
    and served from the loaded copy, as every stored feature pipeline is."""
    fit, future = (
        frame.with_columns(
            pl.col("date").str.to_datetime().alias("day"), pl.lit(True).alias("eligible")
        )
        for frame in _history_and_future()
    )
    windows = [
        RollingWindowTransformer(features=["perf"], window=2, granularity=["player"]),
        ConditionalObservationHistoryGenerator(
            target_column="perf",
            date_column="day",
            event_keys=("game", "player"),
            granularity=("player",),
            eligibility_column="eligible",
            observation_means={"last2": 2},
            lags={"lag1": 1},
            count_column="count",
        ),
    ]
    pipeline = FeatureGeneratorPipeline(feature_generators=windows, column_names=_columns())
    rows = pipeline.fit_transform(fit)
    return pickle.loads(pickle.dumps(pipeline)), future, rows


def _estimator_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "x": [float(i) for i in range(40)],
            "z": [float((i * 7) % 11) for i in range(40)],
            "team": ["A", "B", "C", "D"] * 10,
            "y": [2.0 * i + (i % 3) - 0.5 * ((i * 7) % 11) for i in range(40)],
        }
    )


def _auto_pipeline():
    """A trainer's regression pipeline: a numeric and a categorical feature."""
    frame = _estimator_frame()
    model = AutoPipeline(estimator=LinearRegression(), estimator_features=["x", "team"])
    model.fit(frame.drop("y"), frame["y"])
    train = frame.drop("y")
    return model, train.head(5), _served(model, train)


def _auto_pipeline_classifier():
    """A trainer's probability pipeline on a boosted classifier."""
    frame = _estimator_frame()
    label = (frame["y"] > frame["y"].median()).cast(pl.Int64)
    model = AutoPipeline(
        estimator=LGBMClassifier(
            n_estimators=8,
            num_leaves=4,
            min_child_samples=2,
            n_jobs=1,
            random_state=0,
            deterministic=True,
            verbose=-1,
        ),
        estimator_features=["x", "z", "team"],
    )
    model.fit(frame.drop("y"), label)
    train = frame.drop("y")
    return model, train.head(5), _served(model, train)


def _auto_pipeline_binary_probit_classifier():
    """Opt-in binary probit classifier inside AutoPipeline with feature scaling."""
    from spforge.estimator import BinaryLinkClassifier  # noqa: PLC0415

    frame = _estimator_frame()
    label = (frame["y"] > frame["y"].median()).cast(pl.Int64)
    model = AutoPipeline(
        estimator=BinaryLinkClassifier(link="probit", C=1.0),
        estimator_features=["x", "z", "team"],
        scale_features=True,
    )
    train = frame.drop("y")
    model.fit(train, label)
    return model, train.head(5), _served(model, train)


def _auto_pipeline_distilled_classifier():
    """Dates are supplied only in training. The saved pipeline serves just the student."""
    from spforge.estimator import DistillationLGBMClassifier  # noqa: PLC0415

    frame = _estimator_frame()
    train = frame.select("x", "z").with_columns(
        day=pl.Series([date(2025, 1, 1) + timedelta(days=i // 4) for i in range(len(frame))])
    )
    model = AutoPipeline(
        estimator=DistillationLGBMClassifier(
            date_column="day",
            blocks=3,
            student_rounds=3,
            teacher_weight=0.5,
            objective="binary",
            n_estimators=8,
            num_leaves=4,
            min_child_samples=2,
            n_jobs=1,
            random_state=0,
            deterministic=True,
            verbose=-1,
        ),
        estimator_features=["x", "z"],
        fit_metadata_columns=["day"],
    )
    model.fit(train, (frame["z"] > 4).cast(pl.Int64))
    rows = train.drop("day")
    return model, rows.head(5), _served(model, rows)


def _auto_pipeline_leaf_refined_classifier():
    """A trainer's boosted probability pipeline whose leaf values are refitted together."""
    from spforge.estimator import LeafRefinedLGBMClassifier  # noqa: PLC0415 - as the hazard case

    frame = _estimator_frame()
    label = (frame["y"] > frame["y"].median()).cast(pl.Int64)
    model = AutoPipeline(
        estimator=LeafRefinedLGBMClassifier(
            leaf_refinement_l2=1.0,
            n_estimators=8,
            num_leaves=4,
            min_child_samples=2,
            n_jobs=1,
            random_state=0,
            deterministic=True,
            verbose=-1,
        ),
        estimator_features=["x", "z", "team"],
    )
    model.fit(frame.drop("y"), label)
    train = frame.drop("y")
    return model, train.head(5), _served(model, train)


def _auto_pipeline_leaf_refined_native_categories():
    """The same with the categories the trees split on themselves, as a trainer hands them to it."""
    from spforge.estimator import LeafRefinedLGBMClassifier  # noqa: PLC0415 - as the hazard case

    frame = _estimator_frame()
    label = frame["team"].is_in(["A", "C"]).cast(pl.Int64).alias("label")
    model = AutoPipeline(
        estimator=LeafRefinedLGBMClassifier(
            leaf_refinement_l2=1.0,
            n_estimators=8,
            num_leaves=4,
            min_child_samples=2,
            min_data_per_group=1,
            cat_smooth=0.0,
            max_cat_to_onehot=1,
            n_jobs=1,
            random_state=0,
            deterministic=True,
            verbose=-1,
        ),
        estimator_features=["x", "z", "team"],
        categorical_handling="native",
    )
    model.fit(frame.drop("y"), label)
    train = frame.drop("y")
    return model, train.head(5), _served(model, train)


def _auto_pipeline_discrete_hazard():
    """A trainer's ordered-class pipeline on a discrete hazard, as stored possession-seconds models
    are: a boosted binary hazard over (features, class) with a per-row class ceiling."""
    # Imported here: a case builder is all a release adds to this module, so a consumer judging a
    # pin move can run the new cases with the old module's comparison.
    from spforge.estimator import DiscreteHazardClassifier  # noqa: PLC0415 - see above

    frame = _estimator_frame().with_columns(
        (pl.col("x") % 6 + 1).alias("ceiling"),
    )
    label = frame.select(
        pl.min_horizontal(
            ((pl.col("y") - pl.col("y").min()) / 12).floor().cast(pl.Int64).clip(0, 7),
            (pl.col("ceiling") - 1).cast(pl.Int64),
        ).alias("label")
    )["label"]
    model = AutoPipeline(
        estimator=DiscreteHazardClassifier(
            LGBMClassifier(
                n_estimators=8,
                num_leaves=4,
                min_child_samples=2,
                n_jobs=1,
                random_state=0,
                deterministic=True,
                verbose=-1,
            ),
            tuple(range(8)),
            upper_class_feature="ceiling",
            upper_class_offset=-1,
        ),
        estimator_features=["x", "z", "team", "ceiling"],
    )
    model.fit(frame.drop("y"), label)
    train = frame.drop("y")
    return model, train.head(5), _served(model, train)


def _league() -> pl.DataFrame:
    """A small league whose per-event rates carry known effects: player skill, opposing defense,
    home, playoffs and a league environment (log effects), as rate ratings fit them."""
    rng = np.random.default_rng(7)
    teams, per_team, days, events = 8, 4, 64, 20
    skill = rng.normal(math.log(0.3), 0.25, (teams, per_team))
    defense = rng.normal(0.0, 0.25, teams)
    rows = []
    for day in range(days):
        order = rng.permutation(teams)
        for game, (a, b) in enumerate(zip(order[::2], order[1::2], strict=True)):
            environment = float(rng.normal(0.0, 0.15))
            playoffs = float(rng.random() < 0.2)
            for team, opponent, home in ((a, b, 1.0), (b, a, 0.0)):
                for player in range(per_team):
                    log_rate = (
                        skill[team, player]
                        + defense[opponent]
                        + math.log(1.08) * home
                        + math.log(0.9) * playoffs
                        + environment
                    )
                    value = max(rng.binomial(events, min(math.exp(log_rate), 0.95)) / events, 0.01)
                    rows.append(
                        {
                            "pid": f"T{team}P{player}",
                            "tid": f"T{team}",
                            "mid": f"M{day:02d}_{game}",
                            "dt": (date(2024, 1, 1) + timedelta(days=day)).isoformat(),
                            "perf": value,
                            "perf_against": value,
                            "pw": float(events),
                            "ppw": float(events),
                            "dpw": 1.0,
                            "pdpw": 1.0,
                            "is_home": home,
                            "is_playoffs": playoffs,
                            "environment": environment,
                        }
                    )
    return pl.DataFrame(rows)


# Production rating shapes, each with every term fitted by the coefficient search the
# orchestrator's tuner runs: (generator options, fit options).
_FITTED_RATINGS = {
    # Log target, split ratings, no intercept, precision update (NBA rate-per-usage ratings).
    "log_split_precision": (
        dict(
            target_model="log",
            use_off_def_split=True,
            defense_performance_column="perf_against",
            rating_change_multiplier_offense=0.19,
            rating_change_multiplier_defense=0.02,
            offense_update_prior_strength=20.0,
            confidence_weight=0.0,
            confidence_days_ago_multiplier=0.0,
            confidence_max_sum=2000.0,
            scale_participation_weights=False,
            auto_scale_participation_weights=False,
        ),
        dict(loss="weighted_mse", fit_intercept=False, backtrack_infeasible=True),
    ),
    # Rate ratings fitted on the binomial loss.
    "log_split_binomial": (
        dict(
            target_model="log",
            use_off_def_split=True,
            defense_performance_column="perf_against",
            rating_change_multiplier_offense=0.05,
            rating_change_multiplier_defense=0.02,
            scale_participation_weights=False,
            auto_scale_participation_weights=False,
        ),
        dict(loss="binomial", fit_intercept=False, backtrack_infeasible=True),
    ),
    # Shooting-success shape: linear target, one rating per player, a fitted intercept.
    "linear_unsplit_intercept": (
        dict(
            target_model="linear",
            use_off_def_split=False,
            rating_change_multiplier_offense=0.05,
            scale_participation_weights=True,
            auto_scale_participation_weights=False,
        ),
        dict(loss="weighted_mse", fit_intercept=True),
    ),
}


def _fitted_rating(shape: str):
    """A rating whose terms the coefficient search fitted, then fitted over history."""
    options, fit = _FITTED_RATINGS[shape]
    terms = ["opponent_team_rating", "is_home", "is_playoffs", "environment"]
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=ColumnNames(
            player_id="pid",
            team_id="tid",
            match_id="mid",
            start_date="dt",
            participation_weight="pw",
            projected_participation_weight="ppw",
            defense_participation_weight="dpw",
            projected_defense_participation_weight="pdpw",
        ),
        performance_predictor="difference",
        performance_coefficients={"player_rating": 1.0, **dict.fromkeys(terms, 0.0)},
        intercept=0.0,
        reference_rating=float("nan"),
        requires_centered_target_mean=False,
        non_predictor_features_out=["player_predicted_performance"],
        **options,
    )
    league = _league()
    last = league["dt"].max()
    history = league.filter(pl.col("dt") != last)
    future = league.filter(pl.col("dt") == last).drop("perf", "perf_against")
    fitted = (
        PredictedPerformanceOptimizer(
            rating_generator=generator, fit_features=terms, replay_workers=1, **fit
        )
        .optimize(history)
        .rating_generator
    )
    return fitted, future, fitted.fit_transform(history)


def _fitted_rating_opponent_context():
    """The NBA usage shape with the opponent context entity on: each team's state learns how its
    opponents' usage tilts along a player context column (the opposing defence moving usage
    between a side's players), the coefficient search fitting the other terms."""
    options, fit = _FITTED_RATINGS["log_split_precision"]
    terms = ["opponent_team_rating", "is_home"]
    league = _league().with_columns(
        ctx=(pl.col("pid").str.slice(-1).cast(pl.Int64).cast(pl.Float64) - 1.5) / 10
    )
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=ColumnNames(
            player_id="pid",
            team_id="tid",
            match_id="mid",
            start_date="dt",
            participation_weight="pw",
            projected_participation_weight="ppw",
            defense_participation_weight="dpw",
            projected_defense_participation_weight="pdpw",
        ),
        performance_predictor="difference",
        performance_coefficients={
            "player_rating": 1.0,
            "ctx": 0.0,
            "opponent_context_state": 1.0,
            **dict.fromkeys(terms, 0.0),
        },
        intercept=0.0,
        reference_rating=float("nan"),
        requires_centered_target_mean=False,
        non_predictor_features_out=["player_predicted_performance"],
        opponent_context_entity="ctx",
        opponent_context_entity_prior_strength=0.5,
        **options,
    )
    last = league["dt"].max()
    history = league.filter(pl.col("dt") != last)
    future = league.filter(pl.col("dt") == last).drop("perf", "perf_against")
    fitted = (
        PredictedPerformanceOptimizer(
            rating_generator=generator, fit_features=terms, replay_workers=1, **fit
        )
        .optimize(history)
        .rating_generator
    )
    return fitted, future, fitted.fit_transform(history)


def projection_share(frame: pl.DataFrame) -> pl.DataFrame:
    """The row function the polars-native generators case registers: a player's share of its game's projection."""
    total = pl.col("projection").sum().over("game")
    return frame.with_columns((pl.col("projection") / total).alias("projection_share"))


def _polars_native_generators():
    """The generic generators a consumer declares by name: a first-known context, a season team-game mean,
    roster-weighted means of a pregame column and a registered row function, as one stored pipeline."""

    def prepare(frame: pl.DataFrame) -> pl.DataFrame:
        day = pl.col("game").str.slice(-2).cast(pl.Int64)
        player = pl.col("player").replace_strict(
            {"a": 2.0, "b": 0.0, "c": 1.0, "d": -1.0}, return_dtype=pl.Float64
        )
        return frame.with_columns(
            pl.col("date").str.to_date(),
            pl.when(pl.col("player").is_in(["a", "c"]))
            .then(pl.lit("starter"))
            .otherwise(pl.lit("bench"))
            .alias("role"),
            pl.when(day > 3).then(pl.col("team") + "-set").otherwise(None).alias("context"),
            (20.0 + (day * 3) % 7 + player * 4).alias("minutes"),
            (0.5 + ((day * 3) % 5) / 10 + player / 10).alias("projection"),
        )

    pipeline = FeatureGeneratorPipeline(
        feature_generators=[
            FirstKnownContextGenerator(
                source_column="context",
                output_column="first_context",
                entity_columns=["player"],
                event_keys=["game", "player"],
                date_column="date",
                unavailable_value="none",
            ),
            SeasonTeamGameMeanGenerator(
                value_column="perf",
                output_column="perf_season_team",
                entity_column="player",
                team_column="team",
                match_column="game",
                date_column="date",
                year_start_month=10,
                games_output_column="team_games",
            ),
            RosterWeightedMean(
                columns={"projection": "teammates_projection"},
                side="teammates",
                weight_column="minutes",
                match_column="game",
                team_column="team",
                player_column="player",
            ),
            RosterWeightedMean(
                columns={"projection": "opponent_role_projection"},
                side="opponent_role",
                weight_column="minutes",
                match_column="game",
                team_column="team",
                role_column="role",
                log_outputs={"opponent_role_projection": "opponent_role_projection_log"},
            ),
            RowFunctionFeature(
                function="spforge.release_record:projection_share",
                input_columns=["game", "projection"],
                produced_columns=["projection_share"],
            ),
        ],
        column_names=_columns(),
    )
    fit, future = _history_and_future()
    return pipeline, prepare(future), pipeline.fit_transform(prepare(fit))


def _candidate_history():
    """Candidate history over choice events: windowed rates, matched and eligible subsets, a mean
    of a value, a difference of two features and a residual rate against an expected share."""
    days = [date(2025, 9, 7), date(2025, 9, 14), date(2025, 9, 21)]
    events = pl.DataFrame(
        {
            "game_id": [f"g{game}" for game in (1, 2, 3) for _ in range(4)],
            "play_id": [1, 1, 2, 2] * 3,
            "game_date": [day for day in days for _ in range(4)],
            "season": [2025] * 12,
            "posteam": ["A"] * 12,
            "candidate_player_id": ["p", "q"] * 6,
            "position": ["WR", "RB"] * 6,
            "family": [0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1],
            "share": [0.25, 0.75] * 6,
            "target": [1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0],
            "yards": [5.0, None, 7.0, None, None, 4.0, 3.0, None, None, 6.0, 2.0, None],
        }
    )

    def build():
        return CandidateHistoryGenerator(
            expected_share_column="share",
            features=[
                {"name": "rate", "statistic": "rate", "last_games": 4},
                {"name": "snaps", "statistic": "opportunities", "last_games": 4},
                {
                    "name": "family_1_rate",
                    "statistic": "rate",
                    "where": {"family": 1},
                    "eligible": {"position": ["WR"]},
                    "last_games": 4,
                },
                {"name": "games", "statistic": "games", "per_team": False, "same_season": True},
                {
                    "name": "yards_mean",
                    "statistic": "mean",
                    "value": "yards",
                    "per_team": False,
                    "last_games": 4,
                },
                {"name": "family_rate", "statistic": "rate", "match": ["family"], "last_games": 4},
                {
                    "name": "family_recent",
                    "statistic": "rate",
                    "match": ["family"],
                    "per_team": False,
                    "last_games": 1,
                },
                {
                    "name": "family_delta",
                    "statistic": "difference",
                    "of": ["family_recent", "family_rate"],
                },
                {
                    "name": "residual",
                    "statistic": "residual_rate",
                    "per_team": False,
                    "same_season": True,
                },
            ],
        )

    requests = [
        "game_id",
        "game_date",
        "season",
        "posteam",
        "candidate_player_id",
        "position",
        "family",
    ]
    future = pl.DataFrame(
        {
            "game_id": ["g4"] * 3,
            "game_date": [date(2025, 9, 28)] * 3,
            "season": [2025] * 3,
            "posteam": ["A"] * 3,
            "candidate_player_id": ["p", "p", "rookie"],
            "position": ["WR", "WR", "WR"],
            "family": [0, 1, 1],
        }
    )
    return build, events.select(requests).unique(maintain_order=True), future, {"events": events}


def _conditional_observation_history():
    """Day-window, observation-window, lag and count history of an eligible target per actor."""
    source = pl.DataFrame(
        {
            "event": ["a", "a", "b", "c", "d", "e", "f", "f"],
            "actor": [1, 2, 1, 1, 1, 1, 1, 3],
            "date": [datetime(2025, 1, day, tzinfo=UTC) for day in (1, 1, 2, 2, 3, 4, 6, 6)],
            "value": [10.0, 90.0, 30.0, 50.0, None, 0.0, 20.0, 40.0],
            "eligible": [True, True, True, True, False, True, True, True],
        }
    )

    def build():
        return ConditionalObservationHistoryGenerator(
            target_column="value",
            date_column="date",
            event_keys=("event", "actor"),
            granularity=("actor",),
            eligibility_column="eligible",
            day_means={"days2": 2},
            observation_means={"last2": 2},
            lags={"lag1": 1},
            count_column="count",
        )

    return build, source.head(6), source.tail(2).drop("value", "eligible"), {}


def _previous_observed_market():
    """Each entity's earlier observed market target and rate over windows of observations."""
    history = pl.DataFrame(
        {
            "game": ["g1", "g1", "g2", "g3", "g3"],
            "player": ["A", "B", "A", "A", "B"],
            "date": [date(2026, 1, day) for day in (1, 1, 2, 3, 3)],
            "market": [10.0, 4.0, None, 18.0, 6.0],
            "exposure": [20.0, 10.0, 20.0, 30.0, 12.0],
        }
    )
    future = pl.DataFrame(
        {"game": ["g4"] * 3, "player": ["A", "B", "New"], "date": [date(2026, 1, 4)] * 3}
    )

    def build():
        return PreviousObservedMarketFeatureGenerator(
            match_id="game",
            entity_id="player",
            start_date="date",
            market_target="market",
            exposure="exposure",
            output_prefix="prior",
            windows=(1, 2),
        )

    return build, history, future, {}


def _league_rate_filter():
    """A league's pre-date rate as a fitted local-level filter over binary events across two seasons."""
    games = [
        (f"g{index}", date(2024, 10, 1) + timedelta(days=7 * index), 2024 + index // 6)
        for index in range(12)
    ]
    labels = [0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0]
    events = pl.DataFrame(
        [
            {
                "game_id": game,
                "game_date": day,
                "season": season,
                "league": "L",
                "is_playoffs": index == 5,
                "action_number": action,
                "is_oreb": labels[(index + action) % len(labels)],
            }
            for index, (game, day, season) in enumerate(games)
            for action in range(5)
        ]
    )
    requests = events.select("game_id", "game_date", "season", "league").unique(maintain_order=True)
    future = pl.DataFrame(
        {"game_id": ["g12"], "game_date": [date(2025, 3, 31)], "season": [2025], "league": ["L"]}
    )

    def build():
        return LeagueRateLevelFilter(output="league_rate", label_column="is_oreb", initial_rate=0.3)

    return build, requests, future, {"events": events}


def _league_rate_filter_shared_variances():
    """Multi-entity pre-date rates fitted with shared_variances=True across three seasons."""
    games = [
        (f"g{index}", date(2023, 10, 1) + timedelta(days=7 * index), 2023 + index // 6)
        for index in range(18)
    ]
    entity_rates = {
        "L1": {2023: (1, 0, 0, 0, 0), 2024: (1, 1, 0, 0, 0), 2025: (1, 0, 1, 0, 0)},
        "L2": {2023: (1, 1, 0, 0, 0), 2024: (0, 1, 0, 0, 0), 2025: (1, 1, 1, 0, 0)},
    }
    events = pl.DataFrame(
        [
            {
                "game_id": f"{entity}_{game}",
                "game_date": day,
                "season": season,
                "league": entity,
                "is_playoffs": index % 6 == 5,
                "action_number": action,
                "is_oreb": entity_rates[entity][season][(index + action) % 5],
            }
            for entity in ("L1", "L2")
            for index, (game, day, season) in enumerate(games)
            for action in range(5)
        ]
    )
    requests = events.select("game_id", "game_date", "season", "league").unique(maintain_order=True)
    future = pl.DataFrame(
        {
            "game_id": ["L1_g18", "L2_g18", "New_g18"],
            "game_date": [date(2026, 2, 10)] * 3,
            "season": [2025] * 3,
            "league": ["L1", "L2", "New"],
        }
    )

    def build():
        return LeagueRateLevelFilter(
            output="league_rate",
            label_column="is_oreb",
            initial_rate=0.3,
            shared_variances=True,
        )

    return build, requests, future, {"events": events}


def _residual():
    """A realized-minus-predicted residual with its observation weight, and the served prediction."""
    history = pl.DataFrame(
        {
            "game": ["g1", "g2", "g3"],
            "date": [date(2025, 1, day) for day in (1, 2, 3)],
            "kills": [12.0, None, 20.0],
            "forecast": [10.0, 11.0, 23.5],
        }
    )
    future = pl.DataFrame({"game": ["g4"], "date": [date(2025, 1, 4)], "forecast": [15.0]})

    def build():
        return ResidualFeatureGenerator(
            target_column="kills",
            prediction_column="forecast",
            residual_output_column="residual",
            prediction_output_column="prediction",
            observation_output_column="observed",
            key_columns=("game",),
            history_date_column="date",
        )

    return build, history, future, {}


# Generators a consumer declares by name and fits on its own rows: (build, history, future, fit kwargs).
GENERATOR_INPUTS: dict[str, Callable[[], tuple]] = {
    "candidate_history": _candidate_history,
    "conditional_observation_history": _conditional_observation_history,
    "previous_observed_market": _previous_observed_market,
    "league_rate_filter": _league_rate_filter,
    "league_rate_filter_shared_variances": _league_rate_filter_shared_variances,
    "residual": _residual,
}


def _fitted_generator(name: str):
    """A GENERATOR_INPUTS generator fitted on its history, with the rows it serves."""
    build, history, future, fit_kwargs = GENERATOR_INPUTS[name]()
    generator = build()
    return generator, future, generator.fit_transform(history, **fit_kwargs)


def _tuned_rating():
    """A rating tuned through PerformanceRatingTuner, then fitted over history."""
    from spforge.hyperparameter_tuning import ParamSpec, PerformanceRatingTuner  # noqa: PLC0415
    from spforge.hyperparameter_tuning._default_search_spaces import (  # noqa: PLC0415
        get_default_search_space,
    )

    options, fit = _FITTED_RATINGS["linear_unsplit_intercept"]
    terms = ["opponent_team_rating", "is_home"]
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=ColumnNames(
            player_id="pid",
            team_id="tid",
            match_id="mid",
            start_date="dt",
            participation_weight="pw",
            projected_participation_weight="ppw",
            defense_participation_weight="dpw",
            projected_defense_participation_weight="pdpw",
        ),
        performance_predictor="difference",
        performance_coefficients={"player_rating": 1.0, **dict.fromkeys(terms, 0.0)},
        intercept=0.0,
        reference_rating=float("nan"),
        requires_centered_target_mean=False,
        non_predictor_features_out=["player_predicted_performance"],
        **options,
    )
    league = _league()
    dates = sorted(league["dt"].unique().to_list())
    last = dates[-1]
    val_day = dates[-2]
    train = league.filter(pl.col("dt") < val_day)
    val = league.filter(pl.col("dt") == val_day)
    history = league.filter(pl.col("dt") != last)
    future = league.filter(pl.col("dt") == last).drop("perf", "perf_against")
    defaults = get_default_search_space(generator)
    tuner = PerformanceRatingTuner(
        rating_generator=generator,
        validation_loss=fit["loss"],
        fit_features=terms,
        fit_intercept=fit["fit_intercept"],
        param_search_space={
            "rating_change_multiplier_offense": ParamSpec("categorical", choices=[0.05])
        },
        exclude_params=[k for k in defaults if k != "rating_change_multiplier_offense"],
        n_trials=1,
        optimizer_kwargs={"replay_workers": 1},
    )
    fitted = tuner.optimize(train, val).best_rating_generator
    return fitted, future, fitted.fit_transform(history)


Case = Callable[[], tuple[object, pl.DataFrame, pl.DataFrame]]


# Each returns (fitted object, rows to serve, the rows its fit computed). Add a case for any
# configuration whose computation a consumer relies on; never change a recorded one.
def _fitted_rating_population_pull():
    """The NBA turnover shape: each game pulls a player toward the active population's rate, with
    teammates' rates as a term. Players sit out stretches longer than the active window, so the
    population a row reads gains and loses members between days."""
    options, fit = _FITTED_RATINGS["log_split_precision"]
    terms = ["opponent_team_rating", "teammates_rating", "is_home"]
    day = pl.col("mid").str.slice(1, 2).cast(pl.Int64)
    player = pl.col("pid").str.slice(-1).cast(pl.Int64)
    team = pl.col("tid").str.slice(-1).cast(pl.Int64)
    league = (
        _league()
        .filter((player > 1) | ((day + 7 * team + 13 * player) % 40 < 22))
        .with_columns(season=(day >= 40).cast(pl.Int64) + 2024)
    )
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=ColumnNames(
            player_id="pid",
            team_id="tid",
            match_id="mid",
            start_date="dt",
            participation_weight="pw",
            projected_participation_weight="ppw",
            defense_participation_weight="dpw",
            projected_defense_participation_weight="pdpw",
        ),
        performance_predictor="difference",
        performance_coefficients={"player_rating": 1.0, **dict.fromkeys(terms, 0.0)},
        intercept=0.0,
        reference_rating=float("nan"),
        requires_centered_target_mean=False,
        non_predictor_features_out=["player_predicted_performance"],
        rating_reversion_period_column="season",
        rating_reversion_count_column="pw",
        rating_reversion_retention=0.8,
        rating_reversion_anchor="population",
        offense_population_game_retention=0.97,
        start_max_days_ago_league_entities=10,
        teammate_rate=True,
        **options,
    )
    last = league["dt"].max()
    history = league.filter(pl.col("dt") != last)
    future = league.filter(pl.col("dt") == last).drop("perf", "perf_against")
    fitted = (
        PredictedPerformanceOptimizer(
            rating_generator=generator, fit_features=terms, replay_workers=1, **fit
        )
        .optimize(history)
        .rating_generator
    )
    return fitted, future, fitted.fit_transform(history)


def _readable_rating_player_only():
    """Non-linear player-only rating (no team term): player offense, defense, and projected team outputs."""
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=_columns(),
        performance_predictor="difference",
        performance_coefficients={"player_rating": 1.0, "opponent_team_rating": -0.5},
        target_model="logistic",
        sigmoid=True,
        requires_centered_target_mean=False,
        fit_intercept=False,
        use_off_def_split=True,
        rating_change_multiplier_offense=0.2,
        rating_change_multiplier_defense=0.2,
        features_out=[
            RatingKnownFeatures.PLAYER_OFF_RATING,
            RatingKnownFeatures.PLAYER_DEF_RATING,
            RatingKnownFeatures.TEAM_OFF_RATING_PROJECTED,
        ],
    )
    generator.fit_calibration(_games("2020-12", 0.5))
    fit, future = _history_and_future()
    return generator, future, generator.fit_transform(fit)


def _readable_rating_team_only():
    """Non-linear team-only rating (closing_line shape): player and projected team outputs."""
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=_columns(),
        performance_predictor="difference",
        performance_coefficients={"team_rating_diff": 0.7},
        target_model="logistic",
        sigmoid=True,
        requires_centered_target_mean=False,
        fit_intercept=False,
        use_off_def_split=False,
        rating_change_multiplier_offense=0.2,
        features_out=[
            RatingKnownFeatures.PLAYER_OFF_RATING,
            RatingKnownFeatures.TEAM_OFF_RATING_PROJECTED,
        ],
    )
    generator.fit_calibration(_games("2020-12", 0.5))
    fit, future = _history_and_future()
    return generator, future, generator.fit_transform(fit)


def _readable_rating_lol_team():
    """Non-linear mixed rating (LoL game_winner shape): projected team output only."""
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=_columns(),
        performance_predictor="difference",
        performance_coefficients={
            "rating_difference": 1.0,
            "rating_diff_team_from_entity": 0.9,
            "team_rating_diff": -0.5,
        },
        target_model="logistic",
        sigmoid=True,
        requires_centered_target_mean=False,
        fit_intercept=False,
        use_off_def_split=False,
        rating_change_multiplier_offense=0.2,
        features_out=[RatingKnownFeatures.TEAM_RATING_PROJECTED],
    )
    generator.fit_calibration(_games("2020-12", 0.5))
    fit, future = _history_and_future()
    return generator, future, generator.fit_transform(fit)


def _rating_flag_mapping(shape: str):
    """The NBA usage shape: preseason rows update at their own rate, their performance mapped by what
    earlier preseasons said of the games that followed (``shape`` "declared": by a set scale and
    exponent, nothing fitted)."""

    def month(name: str, preseason_days: list[int]) -> pl.DataFrame:
        """A player performs above their level in preseason games, and one of each team joins late,
        so a preseason block holds newcomers and known players."""
        preseason = pl.col("date").str.slice(-2).cast(pl.Int64).is_in(preseason_days)
        performance = pl.when(preseason).then(pl.col("perf") * 1.15).otherwise(pl.col("perf"))
        late = pl.col("player").is_in(["b", "d"]) & (pl.col("date") < f"{name}-05")
        return (
            _games(name, 0.5)
            .filter(~late)
            .with_columns(
                preseason.alias("preseason"),
                pl.lit(1.0).alias("weight"),
                performance.alias("perf"),
            )
        )

    mapping = (
        dict(
            offense_update_flag_performance_scale=0.9, offense_update_flag_performance_exponent=0.3
        )
        if shape == "declared"
        else dict(offense_update_flag_fit_performance_mapping=True)
    )
    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=ColumnNames(
            player_id="player",
            team_id="team",
            match_id="game",
            start_date="date",
            participation_weight="weight",
        ),
        use_off_def_split=False,
        target_model="log",
        requires_centered_target_mean=False,
        fit_intercept=False,
        intercept=-0.7,
        rating_change_multiplier_offense=0.5,
        scale_participation_weights=True,
        auto_scale_participation_weights=False,
        performance_coefficients={"player_rating": 1.0},
        offense_update_flag_column="preseason",
        offense_update_flag_multiplier=1.5,
        features_out=[
            RatingKnownFeatures.PLAYER_OFF_RATING,
            RatingKnownFeatures.PLAYER_EXPECTED_PERFORMANCE,
        ],
        **mapping,
    )
    generator.fit_calibration(month("2020-12", []))
    if shape == "saved":
        # Preseason blocks each mapped by the ones before it, the last one closing the history; then
        # saved, loaded and fitted on later games with the mapping it was saved with, as a stored
        # rating is refreshed.
        rows = [generator.fit_transform(month("2021-01", [5, 6, 11, 12, 19, 20]))]
        generator = pickle.loads(pickle.dumps(generator))
        games = month("2021-02", [7, 8])
        starts = []
    elif shape == "in_parts":
        # Games before the first preseason block, the block with the games after it, then later parts
        # of the season alone. Every part fits the mapping again; none of its rows reads the new one:
        # the block has no earlier one to be mapped by, and no preseason row follows it.
        rows = []
        games = month("2021-01", [5, 6])
        starts = ["2021-01-04", "2021-01-12", "2021-01-16"]
    else:
        rows = []
        games = month("2021-01", [5, 6, 11, 12])
        starts = []
    last = games["date"].max()
    for start, end in zip(["", *starts], [*starts, last], strict=True):
        rows.append(
            generator.fit_transform(
                games.filter((pl.col("date") >= start) & (pl.col("date") < end))
            )
        )
    return generator, games.filter(pl.col("date") == last).drop("perf"), pl.concat(rows)


def _rating_number_ids_in_parts():
    """The NBA steals shape in parts: players and teams under number ids, each player starting from a
    prior the rating learns to weigh, with newcomers in later parts and one player stored without a
    counted game when the future rows come."""
    number = {"a": 101, "b": 102, "c": 201, "d": 202, "late": 103, "unplayed": 203}
    prior = {"a": 0.7, "b": 0.3, "c": 0.4, "d": 0.5, "late": 0.9, "unplayed": 0.8}

    def prepare(frame: pl.DataFrame) -> pl.DataFrame:
        joined = [
            frame.filter((pl.col("player") == mate) & (pl.col("date") >= start)).with_columns(
                pl.lit(name).alias("player"), value.alias("perf")
            )
            for name, mate, start, value in (
                ("late", "a", "2021-01-12", pl.col("perf") - 0.1),
                ("unplayed", "c", "2021-01-15", pl.lit(None, dtype=pl.Float64)),
            )
        ]
        return (
            pl.concat([frame, *joined])
            .sort("date", "team", "player")
            .with_columns(
                pl.col("player").replace_strict(prior, return_dtype=pl.Float64).alias("prior"),
                pl.col("player").replace_strict(number, return_dtype=pl.Int64),
                pl.col("team").replace_strict({"A": 1, "B": 2}, return_dtype=pl.Int64),
            )
        )

    generator = PlayerPerformanceRatingGenerator(
        performance_column="perf",
        column_names=_columns(),
        use_off_def_split=False,
        rating_change_multiplier_offense=0.5,
        performance_coefficients={"player_rating": 1.0},
        start_prior_column="prior",
        start_prior_label_games=2,
        start_prior_implied_label=True,
        features_out=[RatingKnownFeatures.PLAYER_OFF_RATING],
    )
    generator.fit_calibration(prepare(_games("2020-12", 0.5)))
    games = prepare(_games("2021-01", 1.0))
    last = games["date"].max()
    starts = ["2021-01-10", "2021-01-13", "2021-01-17"]
    rows = [
        generator.fit_transform(games.filter((pl.col("date") >= start) & (pl.col("date") < end)))
        for start, end in zip(["", *starts], [*starts, last], strict=True)
    ]
    return generator, games.filter(pl.col("date") == last).drop("perf"), pl.concat(rows)


CASES: dict[str, Case] = {
    "player_rating": _player_rating,
    "player_rating_earlier_levels": _player_rating_earlier_levels,
    "readable_rating_player_only": _readable_rating_player_only,
    "readable_rating_team_only": _readable_rating_team_only,
    "readable_rating_lol_team": _readable_rating_lol_team,
    "feature_pipeline": _feature_pipeline,
    "extended_feature_pipeline": _extended_feature_pipeline,
    "refitted_windows": _refitted_windows,
    "saved_histories": _saved_histories,
    **{
        f"rating_flag_mapping_{shape}": (lambda shape=shape: _rating_flag_mapping(shape))
        for shape in ("declared", "saved", "in_parts")
    },
    "rating_number_ids_in_parts": _rating_number_ids_in_parts,
    "auto_pipeline": _auto_pipeline,
    "auto_pipeline_binary_probit_classifier": _auto_pipeline_binary_probit_classifier,
    "auto_pipeline_classifier": _auto_pipeline_classifier,
    "auto_pipeline_distilled_classifier": _auto_pipeline_distilled_classifier,
    "auto_pipeline_discrete_hazard": _auto_pipeline_discrete_hazard,
    "auto_pipeline_leaf_refined_classifier": _auto_pipeline_leaf_refined_classifier,
    "auto_pipeline_leaf_refined_native_categories": _auto_pipeline_leaf_refined_native_categories,
    **{
        f"fitted_rating_{shape}": (lambda shape=shape: _fitted_rating(shape))
        for shape in _FITTED_RATINGS
    },
    "fitted_rating_opponent_context": _fitted_rating_opponent_context,
    "fitted_rating_population_pull": _fitted_rating_population_pull,
    "tuned_rating": _tuned_rating,
    "polars_native_generators": _polars_native_generators,
    **{name: (lambda name=name: _fitted_generator(name)) for name in GENERATOR_INPUTS},
}


def _served(model, rows: pl.DataFrame) -> pl.DataFrame:
    """An estimator pipeline's output: its predictions, and its probabilities when it has them."""
    out = {"prediction": np.asarray(model.predict(rows), dtype=float)}
    if hasattr(model.estimator, "predict_proba"):
        probabilities = np.asarray(model.predict_proba(rows))
        out |= {f"p{index}": probabilities[:, index] for index in range(probabilities.shape[1])}
    return pl.DataFrame(out)


def serve(fitted: object, future: pl.DataFrame) -> pl.DataFrame:
    """Inference on loaded state: an estimator pipeline's output, a feature generator's future rows."""
    if isinstance(fitted, AutoPipeline):
        return _served(fitted, future)
    return fitted.future_transform(future)


def same_rows(computed: pl.DataFrame, recorded: pl.DataFrame) -> str | None:
    """None when two computations agree up to float rounding, else where they differ."""
    if set(computed.columns) != set(recorded.columns) or computed.height != recorded.height:
        return (
            f"columns {sorted(computed.columns)} x {computed.height} rows != "
            f"{sorted(recorded.columns)} x {recorded.height}"
        )
    for name in recorded.columns:
        a, b = computed[name], recorded[name]
        if a.dtype.is_float() and b.dtype.is_float():
            same = np.allclose(a.to_numpy(), b.to_numpy(), rtol=1e-9, atol=1e-12, equal_nan=True)
        else:
            same = a.dtype == b.dtype and a.equals(b)
        if not same:
            return f"column {name!r}"
    return None


def _frame_bytes(frame: pl.DataFrame) -> bytes:
    buffer = io.BytesIO()
    frame.write_ipc(buffer)
    return buffer.getvalue()


def _frame(data: bytes) -> pl.DataFrame:
    return pl.read_ipc(io.BytesIO(data))


def read_record(path: Path = RECORD) -> dict[str, dict]:
    """``{case: {"version", "fitted" (pickle bytes), "fit", "served" (Arrow IPC bytes)}}``.
    Bytes per case: an object a later spforge cannot load fails its own case only."""
    return pickle.loads(path.read_bytes()) if path.exists() else {}


def replay_case(name: str, recorded: dict) -> list[str]:
    """Why this code does not compute what case ``name`` computed when ``recorded``; empty when it does."""
    if elsewhere := _pinned("replay_case", name, recorded):
        return elsewhere[0]
    failures = []
    try:
        with threadpool_limits(limits=1, user_api="blas"):
            refitted, future, fit_rows = CASES[name]()
            refitted_rows = serve(refitted, future)
    except Exception as exc:  # noqa: BLE001 - a case the code can no longer fit is a change
        return [f"{name}: the case no longer fits: {type(exc).__name__}: {exc}"]
    try:
        with threadpool_limits(limits=1, user_api="blas"):
            served = serve(pickle.loads(recorded["fitted"]), future)
    except Exception as exc:  # noqa: BLE001 - a stored object the code can no longer serve is a change
        failures.append(f"the recorded state no longer serves: {type(exc).__name__}: {exc}")
    else:
        if why := same_rows(served, _frame(recorded["served"])):
            failures.append(f"the recorded state serves different rows: {why}")
    if why := same_rows(fit_rows, _frame(recorded["fit"])):
        failures.append(f"a fresh fit computes different rows: {why}")
    if why := same_rows(refitted_rows, _frame(recorded["served"])):
        failures.append(f"a fresh fit serves different rows: {why}")
    return [f"{name}: {failure} (recorded by {recorded['version']})" for failure in failures]


@contextlib.contextmanager
def _tracing(prefix: str, executed: dict[str, set[int]]):
    """Record each line (and each function start) run in files under ``prefix``, in every thread.

    ``sys.monitoring`` disables an event at a location after its first report, so a hot loop
    costs nothing after its first pass.
    """
    monitoring = sys.monitoring
    tool = monitoring.COVERAGE_ID
    monitoring.use_tool_id(tool, "spforge.release_record")

    def line(code, number):
        if code.co_filename.startswith(prefix):
            executed.setdefault(code.co_filename, set()).add(number)
        return monitoring.DISABLE

    def start(code, _offset):
        if code.co_filename.startswith(prefix):
            executed.setdefault(code.co_filename, set()).add(code.co_firstlineno)
        return monitoring.DISABLE

    monitoring.register_callback(tool, monitoring.events.LINE, line)
    monitoring.register_callback(tool, monitoring.events.PY_START, start)
    monitoring.set_events(tool, monitoring.events.LINE | monitoring.events.PY_START)
    try:
        yield
    finally:
        monitoring.set_events(tool, 0)
        monitoring.register_callback(tool, monitoring.events.LINE, None)
        monitoring.register_callback(tool, monitoring.events.PY_START, None)
        monitoring.free_tool_id(tool)


def replay(path: Path = RECORD, *, trace: bool = False) -> dict:
    """Replay every recorded case on the spforge this process imports.

    ``{"spforge": <its package directory>, "cases": [...], "failures": [...], "executed":
    {<file from the package's parent>: [lines]}}``; ``executed`` (with ``trace``) holds every
    line of that spforge the replay ran. A compiled numba kernel runs no traceable line: trace
    with ``NUMBA_DISABLE_JIT=1`` (the kernels then run as Python and reproduce the recorded rows).
    """
    if elsewhere := _pinned("replay", path, trace=trace):
        return elsewhere[0]
    root = Path(spforge.__file__).resolve().parent
    prefix = f"{root}/"
    executed: dict[str, set[int]] = {}
    record = read_record(path)
    failures: list[str] = []
    with _tracing(prefix, executed) if trace else contextlib.nullcontext():
        for name, recorded in sorted(record.items()):
            if name not in CASES:
                failures.append(f"{name}: recorded but no longer a case")
                continue
            failures.extend(replay_case(name, recorded))
    return {
        "spforge": str(root),
        "cases": sorted(record),
        "failures": failures,
        "executed": {
            Path(filename).resolve().relative_to(root.parent).as_posix(): sorted(found)
            for filename, found in executed.items()
            if Path(filename).resolve().is_relative_to(root)
        },
    }


def _version() -> str:
    # The checkout's version, not installed metadata (a worktree runs the primary .venv).
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    if pyproject.exists():
        return tomllib.loads(pyproject.read_text())["project"]["version"]
    return version("spforge")


def record(path: Path = RECORD, corrected: tuple[str, ...] = ()) -> list[str]:
    """Record every case not recorded yet, and the ``corrected`` ones again; refuse when another
    recorded case's computation changed, a ``corrected`` one's did not, or its recorded state no
    longer loads."""
    if elsewhere := _pinned("record", path, corrected):
        return elsewhere[0]
    existing = read_record(path)
    failures = {name: replay_case(name, existing[name]) for name in sorted(existing)}
    if unchanged := [name for name in corrected if not failures.get(name)]:
        raise SystemExit(f"refused: not a recorded case this code changes: {unchanged}")
    # A fix changes rows; a recorded state or case that breaks stays refused, named or not.
    changed = [
        failure
        for name in failures
        for failure in failures[name]
        if name not in corrected or " no longer " in failure
    ]
    if changed:
        raise SystemExit(
            "refused: this code changes what recorded cases compute. A correctness fix names each "
            "case it corrects (--record CASE...); anything else is an option whose default "
            "reproduces today's output (AGENTS.md).\n" + "\n".join(changed)
        )
    added = []
    for name, build in sorted(CASES.items()):
        if name in existing and name not in corrected:
            continue
        with threadpool_limits(limits=1, user_api="blas"):
            fitted, future, fit_rows = build()
            stored = pickle.dumps(fitted)  # Pickled before serving, as a trainer stores it.
            served = serve(pickle.loads(stored), future)
        existing[name] = {
            "version": _version(),
            "fitted": stored,
            "fit": _frame_bytes(fit_rows),
            "served": _frame_bytes(served),
        }
        added.append(name)
    if added:
        path.write_bytes(pickle.dumps(existing))
    return added


if __name__ == "__main__":
    if sys.argv[1:2] == ["--record"]:
        print(f"recorded {record(corrected=tuple(sys.argv[2:])) or 'nothing new'} in {RECORD}")
    else:
        result = replay(trace="--trace" in sys.argv[1:])
        print(json.dumps(result))
        sys.exit(1 if result["failures"] else 0)
