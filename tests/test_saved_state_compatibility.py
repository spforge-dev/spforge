"""Fitted state saved by released spforge keeps loading and computing what it did.

``test_the_last_release_computes_what_it_did`` replays ``spforge/release_record.pkl``
(``spforge.release_record``): every recorded case's object, pickled by the release that
recorded it, must load and serve the rows it served, and a fresh fit must compute and serve
the same rows. What an existing configuration computes changes only by a correctness fix
(``AGENTS.md``, "What an agent may change"), which re-records the cases it corrects by name. A
consumer moving its pin runs the old pin's copy of the same replay on the new code. A new case is
added with ``python -m spforge.release_record --record`` (which refuses when a recorded case changed).

``test_every_constructor_option_loads_to_its_default`` is the generic loading half: every
spforge object a fitted case holds supplies, on load, any constructor parameter left at its
default (``spforge.saved_state.RestoresInitParameters``), so a new option needs no hand-written
``__setstate__`` line and cannot be forgotten. A stored pipeline equal to production's must
load equal; an equivalence check compares exactly this state.
"""

from __future__ import annotations

import copy
import dataclasses
import inspect
import pickle
from collections.abc import Iterator

import numpy as np
import pandas as pd
import polars as pl
import pytest

from spforge import release_record
from spforge.saved_state import (
    RestoresInitParameters,
    init_parameters_of_constructor,
)

AttributePath = tuple[str, ...]

# Fitted feature generators and pipelines whose constructor options must load to their
# default: the cases built straight from constructors (the estimator pipelines' loading has its
# own __setstate__; a coefficient search rebuilds its rating, the same class as player_rating).
FITTED = {name: release_record.CASES[name] for name in ("player_rating", "feature_pipeline")}


@pytest.mark.parametrize("case", sorted(release_record.CASES))
def test_the_last_release_computes_what_it_did(case):
    """A release may not change what an existing configuration computes, stored or refitted.

    The recorded object, loaded by this code, must serve the rows it served then; a fresh fit
    of the same configuration must compute and serve the rows recorded (module docstring).
    """
    recorded = release_record.read_record()
    assert case in recorded, (
        f"{case}: not recorded; record it with `python -m spforge.release_record --record`"
    )
    failures = release_record.replay_case(case, recorded[case])
    assert not failures, (
        "this code changes what released spforge computes (a correctness fix re-records the case "
        "by name, anything else is an option whose default reproduces it):\n" + "\n".join(failures)
    )


def test_only_a_named_case_that_changed_is_recorded_again(monkeypatch, tmp_path):
    """An unnamed change stays refused, and naming a case that did not change records nothing."""
    path = tmp_path / "record.pkl"
    value = {"fixed": 1.0, "other": 1.0}

    def case(name):
        frame = pl.DataFrame({"x": [value[name]]})
        return (name, value[name]), frame, frame

    monkeypatch.setattr(release_record, "CASES", {n: lambda n=n: case(n) for n in value})
    monkeypatch.setattr(release_record, "serve", lambda _fitted, future: future)
    monkeypatch.setattr(release_record, "_pinned", lambda *_, **__: None)
    assert release_record.record(path) == ["fixed", "other"]
    with pytest.raises(SystemExit, match="not a recorded case this code changes"):
        release_record.record(path, ("fixed",))
    value["fixed"] = 2.0
    before = path.read_bytes()
    with pytest.raises(SystemExit, match="names each case it corrects"):
        release_record.record(path)
    assert path.read_bytes() == before
    assert release_record.record(path, ("fixed",)) == ["fixed"]
    assert release_record.replay_case("fixed", release_record.read_record(path)["fixed"]) == []
    value["fixed"], value["other"] = 3.0, 3.0
    with pytest.raises(SystemExit, match="other"):
        release_record.record(path, ("fixed",))
    value["other"] = 1.0

    def serve(fitted, future):
        if fitted == ("fixed", 2.0):
            raise AttributeError("saved by an earlier release")
        return future

    monkeypatch.setattr(release_record, "serve", serve)
    with pytest.raises(SystemExit, match="no longer serves"):
        release_record.record(path, ("fixed",))


def _serve(fitted: object, future: pl.DataFrame) -> pl.DataFrame:
    return release_record.serve(fitted, future)


def _spforge_objects(root: object) -> Iterator[tuple[AttributePath, object]]:
    """Every spforge object reachable through instance attributes, with its path."""
    seen: set[int] = set()
    stack: list[tuple[AttributePath, object]] = [((), root)]
    while stack:
        path, obj = stack.pop()
        if id(obj) in seen or not hasattr(obj, "__dict__") or isinstance(obj, type):
            continue
        seen.add(id(obj))
        if type(obj).__module__.startswith("spforge"):
            yield path, obj
            stack.extend((path + (name,), value) for name, value in vars(obj).items())


def _class_name(obj: object) -> str:
    return f"{type(obj).__module__}.{type(obj).__qualname__}"


def _resolve(root: object, path: AttributePath) -> object:
    for name in path:
        root = getattr(root, name)
    return root


def _state_differences(a: object, b: object, path: str = "$") -> list[str]:
    """Where two saved states differ (attribute order aside), as an equivalence check sees it."""
    if type(a) is not type(b):
        return [f"{path}: {type(a).__name__} != {type(b).__name__}"]
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return [f"{path}: keys {sorted(map(str, a.keys() ^ b.keys()))}"]
        return [d for k in a for d in _state_differences(a[k], b[k], f"{path}.{k}")]
    if isinstance(a, list | tuple):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} != {len(b)}"]
        return [
            d
            for i, (x, y) in enumerate(zip(a, b, strict=True))
            for d in _state_differences(x, y, f"{path}[{i}]")
        ]
    if isinstance(a, np.ndarray):
        return [] if np.array_equal(a, b, equal_nan=a.dtype.kind == "f") else [path]
    if isinstance(a, pl.DataFrame | pl.Series):
        return [] if a.equals(b) else [path]
    if isinstance(a, pd.DataFrame | pd.Series):
        return [] if a.equals(b) else [path]
    if hasattr(a, "__dict__") and not isinstance(a, type):
        return _state_differences(vars(a), vars(b), path)
    if (slots := getattr(type(a), "__slots__", ())) and not isinstance(a, type):
        held = [{n: getattr(x, n) for n in slots if hasattr(x, n)} for x in (a, b)]
        return _state_differences(*held, path)
    try:
        if a == b:
            return []
    except Exception:
        pass
    return [] if pickle.dumps(a) == pickle.dumps(b) else [path]


def _fitted_with_explicit_parameters(build):
    """Build a fitted case, recording the constructor arguments each object was given."""
    explicit: dict[int, dict[str, object]] = {}

    def record(cls, *args, **kwargs):
        obj = object.__new__(cls)
        explicit[id(obj)] = dict(inspect.signature(cls).bind_partial(*args, **kwargs).arguments)
        return obj

    RestoresInitParameters.__new__ = record
    try:
        fitted, future, _ = build()
    finally:
        # Deleting an assigned __new__ leaves CPython's slot rejecting constructor
        # arguments; a plain object.__new__ is what the class had.
        RestoresInitParameters.__new__ = lambda cls, *args, **kwargs: object.__new__(cls)
    return fitted, future, explicit


def _stored_default_parameters(obj: object, explicit: dict[str, object]) -> list[str]:
    """Constructor parameters left at their default that the object stores, unfitted, by name.

    A parameter the fit overwrites (a predictor fitted in place, a calibrated start) is
    fitted state, not a default: the release-manifest test above covers it.
    """
    candidates = [
        name
        for name, parameter in init_parameters_of_constructor(type(obj)).items()
        if parameter.default is not inspect.Parameter.empty
        and name not in explicit
        and name in vars(obj)
    ]
    if not candidates:
        return []
    constructed = vars(type(obj)(**explicit))
    return [n for n in candidates if not _state_differences(vars(obj)[n], constructed[n])]


@pytest.mark.parametrize("fitted", sorted(FITTED))
def test_every_constructor_option_loads_to_its_default(fitted):
    """A state saved before any of its default-valued options existed loads as a fresh fit.

    spforge's rule is that a new option defaults to today's behaviour, so a state that
    predates it holds that default's configuration. Every object must supply it on load
    (``RestoresInitParameters``); a class that cannot is named here.
    """
    generator, future, explicit = _fitted_with_explicit_parameters(FITTED[fitted])
    # What the fit itself loads as: an attribute it does not save is no part of a saved state.
    fresh = pickle.loads(pickle.dumps(generator))
    unhandled = []
    for path, obj in list(_spforge_objects(generator)):
        if not isinstance(obj, RestoresInitParameters):
            if not dataclasses.is_dataclass(obj) and any(
                p.default is not inspect.Parameter.empty
                for p in init_parameters_of_constructor(type(obj)).values()
            ):
                unhandled.append(
                    f"{_class_name(obj)}: has constructor options; inherit RestoresInitParameters"
                )
            continue
        for name in _stored_default_parameters(obj, explicit[id(obj)]):
            released = copy.deepcopy(generator)
            object.__delattr__(_resolve(released, path), name)
            try:
                loaded = pickle.loads(pickle.dumps(released))
            except RuntimeError as exc:
                # The class's own refusal of a state it declares obsolete.
                if "obsolete" not in str(exc):
                    unhandled.append(f"{_class_name(obj)}.{name}: RuntimeError: {exc}")
                continue
            except Exception as exc:
                unhandled.append(f"{_class_name(obj)}.{name}: {type(exc).__name__}: {exc}")
                continue
            if differences := _state_differences(fresh, loaded):
                unhandled.append(
                    f"{_class_name(obj)}.{name}: loads unlike a fresh fit at {differences}"
                )
                continue
            _serve(loaded, future)
    assert not unhandled, (
        "constructor options a saved state may predate do not load to their default:\n"
        + "\n".join(unhandled)
    )
