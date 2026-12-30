from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from spforge.data_structures import PlayerRating

# Values ``copy.deepcopy`` returns as they are.
_ATOMS = frozenset({str, int, float, bool, type(None)})


def _atoms(values) -> bool:
    return set(map(type, values)) <= _ATOMS


def deepcopy_atom_containers(value, memo: dict):
    """``copy.deepcopy(value, memo)``, made fast for a list or dict of atoms (and a dict of such dicts): a copy of
    the container copies it deeply. Each container copied is recorded in ``memo`` as deepcopy records it."""
    if id(value) in memo:
        return memo[id(value)]
    if type(value) is list and _atoms(value):
        copied = list(value)
    elif type(value) is dict and _atoms(value) and _atoms(value.values()):
        copied = dict(value)
    elif (
        type(value) is dict
        and _atoms(value)
        and all(type(inner) is dict for inner in value.values())
    ):
        copied = {key: deepcopy_atom_containers(inner, memo) for key, inner in value.items()}
    else:
        return copy.deepcopy(value, memo)
    memo[id(value)] = copied
    return copied


def canonical_player_id(player_id: object) -> str:
    """Return the one identifier representation used by persisted rating state."""
    if player_id is None:
        raise ValueError("player_id cannot be null")
    return str(player_id)


@dataclass(slots=True)
class StartPoolSnapshot:
    """Start-relevant rating state as of the start of the latest fitted day.

    Newcomers start from the state before the day's first update, so a fit that
    ends mid-day must carry it for the rest of that day to start them the same.
    League-indexed values are keyed by population name, never by kernel slot.
    """

    day: int
    off_rating: np.ndarray
    def_rating: np.ndarray
    off_last_day: np.ndarray
    def_last_day: np.ndarray
    prior_stats: dict[object, list[float]]
    experience_offsets: dict[object, list[float]]
    defense_experience_offsets: dict[object, list[float]]
    leagues: list[object] | None = None

    def __getstate__(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__slots__}

    def __setstate__(self, state: object) -> None:
        if (
            isinstance(state, tuple)
            and len(state) == 2
            and state[0] is None
            and isinstance(state[1], Mapping)
        ):
            state = state[1]
        if not isinstance(state, Mapping):
            raise TypeError(f"Unsupported StartPoolSnapshot state: {type(state)!r}")
        for name in self.__slots__:
            if name == "leagues":
                object.__setattr__(self, name, state.get("leagues", None))
            else:
                object.__setattr__(self, name, state[name])


@dataclass(slots=True)
class ArrayPlayerRatingState:
    ids: list[str] = field(default_factory=list)
    id_to_index: dict[str, int] = field(default_factory=dict)
    most_recent_team_ids: list[str | None] = field(default_factory=list)
    leagues: list[str | None] = field(default_factory=list)
    capacity: int = 0
    off_rating: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    def_rating: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    off_confidence: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    def_confidence: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    off_games: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    def_games: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    off_last_day: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    def_last_day: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    # Offense participation weight accumulated since the entity entered.
    off_entry_weight: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))

    def __getstate__(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in self.__slots__}

    deepcopy_atom_containers = staticmethod(deepcopy_atom_containers)

    def __deepcopy__(self, memo: dict) -> ArrayPlayerRatingState:
        # The deepcopy the default protocol makes, without its per-element walk of the id lists and index: they
        # hold atoms. Arrays go through ``memo``, so defense arrays that are the offense arrays stay one array.
        copied = object.__new__(type(self))
        memo[id(self)] = copied
        for name in self.__slots__:
            object.__setattr__(copied, name, deepcopy_atom_containers(getattr(self, name), memo))
        return copied

    def __setstate__(self, state: object) -> None:
        if (
            isinstance(state, tuple)
            and len(state) == 2
            and isinstance(state[1], dict)
            and (state[0] is None or isinstance(state[0], dict))
        ):
            # Saved by the default slots protocol before named state:
            # (instance __dict__ or None, {slot: value}).
            state = {**(state[0] or {}), **state[1]}
        elif not isinstance(state, dict):
            # Saved positionally, in field order, before named state.
            state = dict(zip(self.__slots__, state, strict=False))
        for name, value in state.items():
            object.__setattr__(self, name, value)
        if "off_entry_weight" not in state:
            # Saved before entry evidence was tracked: unknown, which only the
            # default-off newcomer step could read; it refuses such a state.
            object.__setattr__(self, "off_entry_weight", np.full(self.off_games.shape[0], np.nan))

    @property
    def has_defense_state(self) -> bool:
        """A rating without an offense/defense split has one state per player.

        Its defense arrays are then the offense arrays themselves (not copies),
        so everything that reads a defense value reads the one rating and
        nothing can update it twice.
        """
        return self.def_rating is not self.off_rating

    def share_defense_with_offense(self) -> None:
        """Make the defense arrays the offense arrays: the rating has no defense state."""
        self.def_rating = self.off_rating
        self.def_confidence = self.off_confidence
        self.def_games = self.off_games
        self.def_last_day = self.off_last_day

    def reset(self, *, defense_state: bool = True) -> None:
        self.ids = []
        self.id_to_index = {}
        self.most_recent_team_ids = []
        self.leagues = []
        self.capacity = 0
        self.off_rating = np.empty(0, dtype=np.float64)
        self.def_rating = np.empty(0, dtype=np.float64)
        self.off_confidence = np.empty(0, dtype=np.float64)
        self.def_confidence = np.empty(0, dtype=np.float64)
        self.off_games = np.empty(0, dtype=np.float64)
        self.def_games = np.empty(0, dtype=np.float64)
        self.off_last_day = np.empty(0, dtype=np.int64)
        self.def_last_day = np.empty(0, dtype=np.int64)
        self.off_entry_weight = np.empty(0, dtype=np.float64)
        if not defense_state:
            self.share_defense_with_offense()

    def ensure_player(
        self,
        player_id: object,
        start_rating: float,
        league: str | None = None,
        defense_start_rating: float | None = None,
    ) -> int:
        canonical_id = canonical_player_id(player_id)
        existing_index = self.id_to_index.get(canonical_id)
        if existing_index is not None:
            if self.leagues[existing_index] is None and league is not None:
                self.leagues[existing_index] = league
            return existing_index

        index = len(self.ids)
        if index >= self.capacity:
            self._grow(max(16, self.capacity * 2 if self.capacity else 16))
        self.ids.append(canonical_id)
        self.id_to_index[canonical_id] = index
        self.most_recent_team_ids.append(None)
        self.leagues.append(league)
        self.off_rating[index] = float(start_rating)
        self.off_confidence[index] = 0.0
        self.off_games[index] = 0.0
        self.off_last_day[index] = -1
        self.off_entry_weight[index] = 0.0
        if self.has_defense_state:
            self.def_rating[index] = float(
                start_rating if defense_start_rating is None else defense_start_rating
            )
            self.def_confidence[index] = 0.0
            self.def_games[index] = 0.0
            self.def_last_day[index] = -1
        return index

    def player_index(self, player_id: object) -> int | None:
        return self.id_to_index.get(canonical_player_id(player_id))

    def known_player_ids(self) -> frozenset[str]:
        canonical_ids = tuple(canonical_player_id(player_id) for player_id in self.ids)
        if len(set(canonical_ids)) != len(canonical_ids):
            raise ValueError(
                "Rating state contains player identifiers that collide after canonicalization"
            )
        return frozenset(canonical_ids)

    def validate(self) -> None:
        """Read-only admission of the canonical state produced by historical fit.

        IDs are canonicalized when players enter the historical owner. Serving
        never rewrites an old representation or repairs its index.
        """
        if any(not isinstance(player_id, str) for player_id in self.ids):
            raise ValueError(
                "Persisted rating state has noncanonical player identifiers; rebuild the fitted state"
            )
        if len(set(self.ids)) != len(self.ids):
            raise ValueError(
                "Rating state contains player identifiers that collide after canonicalization"
            )

        expected_index = {player_id: index for index, player_id in enumerate(self.ids)}
        if self.id_to_index != expected_index:
            raise ValueError("Rating state player identifier index is inconsistent with its rows")

        player_count = len(self.ids)
        if len(self.most_recent_team_ids) != player_count or len(self.leagues) != player_count:
            raise ValueError("Rating state metadata length does not match its player identifiers")
        arrays = (
            self.off_rating,
            self.def_rating,
            self.off_confidence,
            self.def_confidence,
            self.off_games,
            self.def_games,
            self.off_last_day,
            self.def_last_day,
            self.off_entry_weight,
        )
        if any(values.shape[0] < player_count for values in arrays):
            raise ValueError("Rating state array capacity is smaller than its player population")

    def _grow(self, new_capacity: int) -> None:
        old_size = len(self.ids)
        defense_state = self.has_defense_state
        self.capacity = int(new_capacity)
        self.off_rating = self._grow_float_array(self.off_rating, old_size, self.capacity)
        self.off_confidence = self._grow_float_array(self.off_confidence, old_size, self.capacity)
        self.off_games = self._grow_float_array(self.off_games, old_size, self.capacity)
        self.off_entry_weight = self._grow_float_array(
            self.off_entry_weight, old_size, self.capacity
        )
        self.off_last_day = self._grow_int_array(
            self.off_last_day,
            old_size,
            self.capacity,
            fill_value=-1,
        )
        if not defense_state:
            self.share_defense_with_offense()
            return
        self.def_rating = self._grow_float_array(self.def_rating, old_size, self.capacity)
        self.def_confidence = self._grow_float_array(self.def_confidence, old_size, self.capacity)
        self.def_games = self._grow_float_array(self.def_games, old_size, self.capacity)
        self.def_last_day = self._grow_int_array(
            self.def_last_day,
            old_size,
            self.capacity,
            fill_value=-1,
        )

    @staticmethod
    def _grow_float_array(values: np.ndarray, old_size: int, new_capacity: int) -> np.ndarray:
        new_values = np.zeros(new_capacity, dtype=np.float64)
        if old_size:
            new_values[:old_size] = values[:old_size]
        return new_values

    @staticmethod
    def _grow_int_array(
        values: np.ndarray,
        old_size: int,
        new_capacity: int,
        fill_value: int = 0,
    ) -> np.ndarray:
        new_values = np.full(new_capacity, fill_value, dtype=np.int64)
        if old_size:
            new_values[:old_size] = values[:old_size]
        return new_values

    def to_rating_dicts(self) -> tuple[dict[str, PlayerRating], dict[str, PlayerRating]]:
        off_ratings: dict[str, PlayerRating] = {}
        def_ratings: dict[str, PlayerRating] = {}
        for index, player_id in enumerate(self.ids):
            off_last = int(self.off_last_day[index])
            def_last = int(self.def_last_day[index])
            team_id = self.most_recent_team_ids[index]
            off_ratings[player_id] = PlayerRating(
                id=player_id,
                rating_value=float(self.off_rating[index]),
                confidence_sum=float(self.off_confidence[index]),
                games_played=float(self.off_games[index]),
                last_match_day_number=None if off_last < 0 else off_last,
                most_recent_team_id=team_id,
            )
            def_ratings[player_id] = PlayerRating(
                id=player_id,
                rating_value=float(self.def_rating[index]),
                confidence_sum=float(self.def_confidence[index]),
                games_played=float(self.def_games[index]),
                last_match_day_number=None if def_last < 0 else def_last,
                most_recent_team_id=team_id,
            )
        return off_ratings, def_ratings


@dataclass(slots=True)
class ArrayRatingMapping(Mapping[str, PlayerRating]):
    state: ArrayPlayerRatingState
    use_defense_rating: bool = False

    def __getitem__(self, player_id: str) -> PlayerRating:
        canonical_id = canonical_player_id(player_id)
        index = self.state.id_to_index[canonical_id]
        last_day = (
            self.state.def_last_day[index]
            if self.use_defense_rating
            else self.state.off_last_day[index]
        )
        return PlayerRating(
            id=canonical_id,
            rating_value=float(
                self.state.def_rating[index]
                if self.use_defense_rating
                else self.state.off_rating[index]
            ),
            confidence_sum=float(
                self.state.def_confidence[index]
                if self.use_defense_rating
                else self.state.off_confidence[index]
            ),
            games_played=float(
                self.state.def_games[index]
                if self.use_defense_rating
                else self.state.off_games[index]
            ),
            last_match_day_number=None if int(last_day) < 0 else int(last_day),
            most_recent_team_id=self.state.most_recent_team_ids[index],
        )

    def __iter__(self):
        return iter(self.state.ids)

    def __len__(self) -> int:
        return len(self.state.ids)

    def __contains__(self, player_id: object) -> bool:
        try:
            return self.state.player_index(player_id) is not None
        except ValueError:
            return False
