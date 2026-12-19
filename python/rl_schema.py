"""Pure-Python builders and profile dictionaries for the RL policy-agnostic schema.

The C++ extension ``rocketsim_cuda_ext.TrainStepper`` accepts optional
``obs_spec``, ``reward_spec``, ``reset_spec`` and ``action_spec`` dictionaries
(or objects exposing ``to_dict()``) that mirror ``rsc::rl::ObsSpec``,
``RewardSpec``, ``ResetSpec`` and ``ActionSpec``.  This module is a thin,
stdlib-only mirror of those host structs: every dataclass has ``to_dict()``
(canonical dict with all keys and canonical enum strings) and ``from_dict()``
(strict reconstruction for round-tripping).  It never imports torch or the
compiled extension.

Canonical dict format
---------------------

* ``ActionSpec``: ``{"kind", "rows"}``.
  ``kind`` is ``"continuous8"`` or ``"discrete_lookup"``.
* ``ObsSpec``: ``{"outputs": [...], "sections": [...],
  "general_history_words": int}``.
* ``OutputSpec``: ``{"name", "layout", "shape"}`` where ``shape`` is
  ``OutputDimension``: ``{"rank": int, "sizes": [int, ...]}`` (``sizes`` has
  one entry per axis, up to rank 4).
* ``ObsField``: ``{"source", "property", "slot", "scale", "bias", "flags"}``.
  ``flags`` is an integer bitmask.
* Obs sections are discriminated by a required ``"kind"`` key:
  ``"scalar"`` (``ScalarBlockSection``: ``kind, output_id, start_offset,
  scope, team_mirror, frame, anchor, fields``),
  ``"entity_token"`` (``EntityTokenSection``: ``kind, output_id, token_count,
  features_per_token, scope, team_mirror, frame, anchor, tokens`` where each
  token is ``EntityTokenRow``: ``{"entity", "slot", "fields"}``),
  ``"pad_token"`` (``PadTokenSection``: ``kind, output_id, pad_order,
  feature_count, layout, scope`` with ``pad_order`` a permutation of 0..33),
  ``"action_history"`` (``ActionHistorySection``: ``kind, output_id,
  start_offset, lags, action_width, scope, reset_on_done``).
  Section kind aliases ``scalar_block``, ``entity``, ``pad`` and ``history``
  (and the full ``*_section`` names) are accepted by the parser; builders emit
  the canonical names above.
* ``RewardSpec``: ``{"terms": [...]}``; ``RewardTerm``: ``{"kind", "target",
  "weight", "params", "conditions", "modifier_mask"}`` with ``params`` a list
  of exactly 8 numbers, ``conditions`` a list of ``RewardCondition``
  ``{"kind", "threshold"}`` and ``modifier_mask`` an integer bitmask.
* ``ResetSpec``: ``{"scenarios": [...]}``; ``ResetScenario``: ``{"name",
  "kind", "weight", "params"}`` with ``params`` a list of exactly 16 numbers.
* Enum fields accept the canonical snake_case name, the exact C++ enumerator
  with or without the leading ``k`` (for example ``"kTeamMirror"`` or
  ``"TeamMirror"``), or the underlying integer value.  Unknown names/values
  are rejected.  ``flags`` and ``modifier_mask`` also accept a list of flag
  names: ``"none"``, ``"mirror"``, ``"mask"`` for field flags and ``"none"``,
  ``"aerial"``, ``"backboard"``, ``"direction"``, ``"own_half"``,
  ``"goal_side"``, ``"boost_burn"``, ``"flip_whiff"``, ``"event_edge"``,
  ``"action_absolute"``, ``"team_orient"``, ``"invert_condition"``,
  ``"touch_snapshot"``, ``"all"`` for reward modifiers (plus exact C++
  enumerator names).

Precedence and validation
-------------------------

For each component, passing the non-``None`` custom spec replaces the matching
``*_profile`` string entirely; that profile argument is ignored.  ``None``
keeps the built-in profile behavior unchanged.  Custom specs are parsed and
validated during ``TrainStepper`` construction only; the hot step path is
untouched.  Dict parsing is strict (unknown keys, missing keys, wrong types
and unknown enum names raise errors) and the resulting host structs go through
the same ``validate_*``/lowering/upload path as profiles.  With a custom
``action_spec``, the table is still supplied via ``action_table``:
``Continuous8`` requires ``action_table=None`` and ``DiscreteLookup`` requires
a CUDA float32 contiguous ``[rows, 8]`` table whose row count equals
``action_spec["rows"]`` (in ``[1, 1024]``); ``action_profile`` is ignored.

Example: custom obs and reward from generic builders
----------------------------------------------------

::

    from rl_schema import (
        ActionSpec,
        ObsField,
        ObsSpec,
        OutputDimension,
        OutputSpec,
        RewardSpec,
        RewardTerm,
        ScalarBlockSection,
    )

    obs = ObsSpec(
        outputs=[
            OutputSpec(
                name="custom",
                layout="scalar_flat",
                shape=OutputDimension(rank=2, sizes=[2, 8]),
            )
        ],
        sections=[
            ScalarBlockSection(
                output_id=0,
                start_offset=0,
                scope="per_player",
                frame="world",
                anchor="ball",
                fields=[
                    ObsField(source="ball", property="ball_pos_x"),
                    ObsField(source="ball", property="ball_pos_y"),
                    ObsField(source="ball", property="ball_pos_z"),
                    ObsField(source="ball", property="ball_vel_x"),
                    ObsField(source="ball", property="ball_vel_y"),
                    ObsField(source="ball", property="ball_vel_z"),
                    ObsField(source="self_car", property="boost", scale=0.01),
                    ObsField(source="self_car", property="on_ground"),
                ],
            )
        ],
    )
    reward = RewardSpec(
        terms=[
            RewardTerm(kind="goal_event", target="zero_sum", weight=10.0),
            RewardTerm(kind="touch_event", target="both", weight=1.0),
        ]
    )

    import rocketsim_cuda_ext

    env = rocketsim_cuda_ext.TrainStepper(
        "path/to/soccar",
        64,
        obs_profile="raw_flat",   # ignored: obs_spec wins
        reward_profile="nexto",   # ignored: reward_spec wins
        reset_profile="default",  # still used (no reset_spec)
        action_profile="continuous",
        action_table=None,
        obs_spec=obs,             # a dataclass with to_dict() is accepted
        reward_spec=reward.to_dict(),
        ticks=8,
        max_episode_steps=900,
        max_steps_since_touch=225,
    )

    # Discrete action example:
    # action_spec = ActionSpec(kind="discrete_lookup", rows=table.shape[0])
    # env = TrainStepper(..., action_table=table, action_spec=action_spec)

The built-in profiles are also available as fresh dictionaries through
``make_obs_profile("raw_flat" | "nexto" | "nexto_packed")``,
``make_reward_profile("nexto" | "zero")`` and
``make_reset_profile("default" | "none")``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

__all__ = [
    "ActionSpec",
    "ActionHistorySection",
    "EntityTokenRow",
    "EntityTokenSection",
    "ObsField",
    "ObsSpec",
    "OutputDimension",
    "OutputSpec",
    "PadTokenSection",
    "ResetScenario",
    "ResetSpec",
    "RewardCondition",
    "RewardSpec",
    "RewardTerm",
    "ScalarBlockSection",
    "normalize_enum",
    "normalize_mask",
    "make_obs_profile",
    "make_reward_profile",
    "make_reset_profile",
    "identity_pad_order",
]


# (canonical snake_case, exact C++ enumerator, underlying integer)
_ENUMS: dict[str, tuple[tuple[str, str, int], ...]] = {
    "ActionKind": (
        ("continuous8", "kContinuous8", 0),
        ("discrete_lookup", "kDiscreteLookup", 1),
    ),
    "OutputLayout": (
        ("scalar_flat", "kScalarFlat", 0),
        ("entity_token", "kEntityToken", 1),
        ("pad_token", "kPadToken", 2),
        ("action_history", "kActionHistory", 3),
    ),
    "PlayerScope": (
        ("shared", "kShared", 0),
        ("per_player", "kPerPlayer", 1),
    ),
    "ObsFrame": (
        ("world", "kWorld", 0),
        ("team_mirror", "kTeamMirror", 1),
        ("car_local3d", "kCarLocal3D", 2),
        ("yaw_local2d", "kYawLocal2D", 3),
        ("anchor_relative", "kAnchorRelative", 4),
    ),
    "AnchorKind": (
        ("ball", "kBall", 0),
        ("blue_goal", "kBlueGoal", 1),
        ("orange_goal", "kOrangeGoal", 2),
        ("self_car", "kSelfCar", 3),
        ("opponent_car", "kOpponentCar", 4),
    ),
    "ObsSource": (
        ("self_car", "kSelfCar", 0),
        ("opponent_car", "kOpponentCar", 1),
        ("car_slot", "kCarSlot", 2),
        ("ball", "kBall", 3),
        ("boost_pad", "kBoostPad", 4),
        ("event_context", "kEventContext", 5),
        ("previous_action", "kPreviousAction", 6),
        ("static_constant", "kStaticConstant", 7),
    ),
    "ObsProperty": (
        ("zero", "kZero", 0),
        ("one", "kOne", 1),
        ("pos_x", "kPosX", 2),
        ("pos_y", "kPosY", 3),
        ("pos_z", "kPosZ", 4),
        ("vel_x", "kVelX", 5),
        ("vel_y", "kVelY", 6),
        ("vel_z", "kVelZ", 7),
        ("ang_vel_x", "kAngVelX", 8),
        ("ang_vel_y", "kAngVelY", 9),
        ("ang_vel_z", "kAngVelZ", 10),
        ("basis_forward_x", "kBasisForwardX", 11),
        ("basis_forward_y", "kBasisForwardY", 12),
        ("basis_forward_z", "kBasisForwardZ", 13),
        ("basis_right_x", "kBasisRightX", 14),
        ("basis_right_y", "kBasisRightY", 15),
        ("basis_right_z", "kBasisRightZ", 16),
        ("basis_up_x", "kBasisUpX", 17),
        ("basis_up_y", "kBasisUpY", 18),
        ("basis_up_z", "kBasisUpZ", 19),
        ("boost", "kBoost", 20),
        ("on_ground", "kOnGround", 21),
        ("demoed", "kDemoed", 22),
        ("has_jump", "kHasJump", 23),
        ("has_flip", "kHasFlip", 24),
        ("is_flipping", "kIsFlipping", 25),
        ("is_jumping", "kIsJumping", 26),
        ("is_supersonic", "kIsSupersonic", 27),
        ("has_jumped", "kHasJumped", 28),
        ("has_flipped", "kHasFlipped", 29),
        ("has_double_jumped", "kHasDoubleJumped", 30),
        ("world_contact", "kWorldContact", 31),
        ("air_time", "kAirTime", 32),
        ("air_time_since_jump", "kAirTimeSinceJump", 33),
        ("jump_time", "kJumpTime", 34),
        ("flip_time", "kFlipTime", 35),
        ("time_spent_boosting", "kTimeSpentBoosting", 36),
        ("is_boosting", "kIsBoosting", 37),
        ("handbrake", "kHandbrake", 38),
        ("respawn_timer", "kRespawnTimer", 39),
        ("ball_pos_x", "kBallPosX", 40),
        ("ball_pos_y", "kBallPosY", 41),
        ("ball_pos_z", "kBallPosZ", 42),
        ("ball_vel_x", "kBallVelX", 43),
        ("ball_vel_y", "kBallVelY", 44),
        ("ball_vel_z", "kBallVelZ", 45),
        ("ball_ang_vel_x", "kBallAngVelX", 46),
        ("ball_ang_vel_y", "kBallAngVelY", 47),
        ("ball_ang_vel_z", "kBallAngVelZ", 48),
        ("pad_cooldown", "kPadCooldown", 49),
        ("pad_active", "kPadActive", 50),
        ("pad_size", "kPadSize", 51),
        ("pad_pos_x", "kPadPosX", 52),
        ("pad_pos_y", "kPadPosY", 53),
        ("pad_pos_z", "kPadPosZ", 54),
        ("episode_step", "kEpisodeStep", 55),
        ("steps_since_touch", "kStepsSinceTouch", 56),
        ("is_blue", "kIsBlue", 57),
        ("is_orange", "kIsOrange", 58),
        ("prev_action_0", "kPrevAction0", 59),
        ("prev_action_1", "kPrevAction1", 60),
        ("prev_action_2", "kPrevAction2", 61),
        ("prev_action_3", "kPrevAction3", 62),
        ("prev_action_4", "kPrevAction4", 63),
        ("prev_action_5", "kPrevAction5", 64),
        ("prev_action_6", "kPrevAction6", 65),
        ("prev_action_7", "kPrevAction7", 66),
    ),
    "TokenEntity": (
        ("zero_pad", "kZeroPad", 0),
        ("self_car", "kSelfCar", 1),
        ("opponent_car", "kOpponentCar", 2),
        ("car_slot", "kCarSlot", 3),
        ("ball", "kBall", 4),
        ("boost_pad", "kBoostPad", 5),
    ),
    "PadTokenLayout": (
        ("cooldown_active_size", "kCooldownActiveSize", 0),
        ("position_cooldown_active_size", "kPositionCooldownActiveSize", 1),
    ),
    "RewardKind": (
        ("goal_event", "kGoalEvent", 0),
        ("ball_velocity_to_goal", "kBallVelocityToGoal", 1),
        ("touch_event", "kTouchEvent", 2),
        ("boost_pickup", "kBoostPickup", 3),
        ("boost_burn_penalty", "kBoostBurnPenalty", 4),
        ("zone_position", "kZonePosition", 5),
        ("slow_ball_whiff", "kSlowBallWhiff", 6),
        ("event_count", "kEventCount", 7),
        ("state_difference", "kStateDifference", 8),
        ("distance_condition", "kDistanceCondition", 9),
        ("constant", "kConstant", 10),
        ("action_cost", "kActionCost", 11),
        ("player_to_ball", "kPlayerToBall", 12),
    ),
    "RewardTarget": (
        ("blue", "kBlue", 0),
        ("orange", "kOrange", 1),
        ("both", "kBoth", 2),
        ("zero_sum", "kZeroSum", 3),
    ),
    "RewardConditionKind": (
        ("always", "kAlways", 0),
        ("ball_above_height", "kBallAboveHeight", 1),
        ("ball_below_height", "kBallBelowHeight", 2),
        ("ball_speed_above", "kBallSpeedAbove", 3),
        ("ball_speed_below", "kBallSpeedBelow", 4),
        ("car_airborne", "kCarAirborne", 5),
        ("car_on_ground", "kCarOnGround", 6),
        ("car_is_flipping", "kCarIsFlipping", 7),
        ("touched_ball", "kTouchedBall", 8),
        ("no_touch", "kNoTouch", 9),
    ),
    "ResetKind": (
        ("kickoff", "kKickoff", 0),
        ("aerial", "kAerial", 1),
        ("backboard", "kBackboard", 2),
        ("slow_ball", "kSlowBall", 3),
        ("corner", "kCorner", 4),
        ("roof_ball", "kRoofBall", 5),
    ),
}


# (canonical name, exact C++ enumerator, bit value)
_FLAGS: dict[str, tuple[tuple[str, str, int], ...]] = {
    "ObsFieldFlag": (
        ("none", "kObsFieldNone", 0),
        ("mirror", "kObsFieldMirror", 1 << 0),
        ("mask", "kObsFieldMask", 1 << 1),
    ),
    "RewardModifier": (
        ("none", "kRewardModNone", 0),
        ("aerial", "kRewardModAerial", 1 << 0),
        ("backboard", "kRewardModBackboard", 1 << 1),
        ("direction", "kRewardModDirection", 1 << 2),
        ("own_half", "kRewardModOwnHalf", 1 << 3),
        ("goal_side", "kRewardModGoalSide", 1 << 4),
        ("boost_burn", "kRewardModBoostBurn", 1 << 5),
        ("flip_whiff", "kRewardModFlipWhiff", 1 << 6),
        ("event_edge", "kRewardModEventEdge", 1 << 7),
        ("action_absolute", "kRewardModActionAbsolute", 1 << 16),
        ("team_orient", "kRewardModTeamOrient", 1 << 17),
        ("invert_condition", "kRewardModInvertCondition", 1 << 18),
        ("touch_snapshot", "kRewardModTouchSnapshot", 1 << 19),
        ("all", "kAllRewardModifiers", 0xF00FF),
    ),
}

_SECTION_KINDS: dict[str, str] = {
    "scalar": "scalar",
    "scalar_block": "scalar",
    "scalar_block_section": "scalar",
    "entity_token": "entity_token",
    "entity": "entity_token",
    "entity_token_section": "entity_token",
    "pad_token": "pad_token",
    "pad": "pad_token",
    "pad_token_section": "pad_token",
    "action_history": "action_history",
    "history": "action_history",
    "action_history_section": "action_history",
}


def normalize_enum(enum_name: str, value: Any) -> str:
    """Return the canonical snake_case name for an enum value or C++ name."""

    table = _ENUMS[enum_name]
    if isinstance(value, bool):
        raise TypeError(
            f"{enum_name}: expected enum name (str) or int, got bool"
        )
    if isinstance(value, int):
        for canonical, _cpp, number in table:
            if number == value:
                return canonical
        expected = ", ".join(str(number) for _c, _cpp, number in table)
        raise ValueError(f"{enum_name}: unknown enum integer {value!r} (expected one of: {expected})")
    if isinstance(value, str):
        for canonical, cpp, _number in table:
            if value == canonical or value == cpp:
                return canonical
            if cpp.startswith("k") and value == cpp[1:]:
                return canonical
        expected = ", ".join(canonical for canonical, _cpp, _n in table)
        raise ValueError(
            f"{enum_name}: unknown enum name {value!r} (expected one of: {expected})"
        )
    raise TypeError(
        f"{enum_name}: expected enum name (str) or int, got {type(value).__name__}"
    )


def normalize_mask(flags_name: str, value: Any) -> int:
    """Return an unsigned 32-bit bitmask for an int or list of flag names."""

    table = _FLAGS[flags_name]
    if isinstance(value, bool):
        raise TypeError(
            f"{flags_name}: expected int bitmask or list of names, got bool"
        )
    if isinstance(value, int):
        if value < 0 or value > 0xFFFFFFFF:
            raise ValueError(
                f"{flags_name}: bitmask {value!r} out of uint32 range [0, 4294967295]"
            )
        return value
    if isinstance(value, (list, tuple)):
        mask = 0
        for index, item in enumerate(value):
            if not isinstance(item, str):
                raise TypeError(
                    f"{flags_name}[{index}]: expected str flag name, got {type(item).__name__}"
                )
            found = None
            for canonical, cpp, bit in table:
                if item == canonical or item == cpp or (
                    cpp.startswith("k") and item == cpp[1:]
                ):
                    found = bit
                    break
            if found is None:
                expected = ", ".join(canonical for canonical, _cpp, _b in table)
                raise ValueError(
                    f"{flags_name}[{index}]: unknown flag name {item!r} "
                    f"(expected one of: {expected})"
                )
            mask |= found
        return mask
    raise TypeError(
        f"{flags_name}: expected int bitmask or list of flag names, got {type(value).__name__}"
    )


def _norm_section_kind(value: Any, path: str) -> str:
    if not isinstance(value, str):
        raise TypeError(
            f"{path}: expected section kind name (str), got {type(value).__name__}"
        )
    canonical = _SECTION_KINDS.get(value)
    if canonical is None:
        raise ValueError(
            f"{path}: unknown section kind {value!r} "
            "(expected scalar, entity_token, pad_token or action_history)"
        )
    return canonical


def _require_dict(data: Any, path: str) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise TypeError(f"{path}: expected dict, got {type(data).__name__}")
    return data


def _check_keys(data: Any, path: str, keys: tuple[str, ...]) -> dict[str, Any]:
    table = _require_dict(data, path)
    allowed = set(keys)
    for key in table:
        if not isinstance(key, str):
            raise TypeError(
                f"{path}: dictionary keys must be str, got {type(key).__name__}"
            )
        if key not in allowed:
            raise ValueError(
                f"{path}: unknown key {key!r} (allowed: {', '.join(keys)})"
            )
    for key in keys:
        if key not in table:
            raise ValueError(f"{path}: missing required key {key!r}")
    return table


def _as_str(value: Any, path: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{path}: expected str, got {type(value).__name__}")
    return value


def _as_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{path}: expected bool, got {type(value).__name__}")
    return value


def _as_int32(value: Any, path: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{path}: expected int, got {type(value).__name__}")
    if value < -2147483648 or value > 2147483647:
        raise ValueError(f"{path}: int value out of int32 range")
    return value


def _as_float(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"{path}: expected number (int or float), got {type(value).__name__}"
        )
    return float(value)


def _as_list(value: Any, path: str) -> list[Any]:
    if not isinstance(value, list):
        raise TypeError(f"{path}: expected list, got {type(value).__name__}")
    return value


def _as_float_list(value: Any, path: str, length: int) -> list[float]:
    items = _as_list(value, path)
    if len(items) != length:
        raise ValueError(
            f"{path}: expected list of {length} numbers, got {len(items)}"
        )
    return [_as_float(item, f"{path}[{index}]") for index, item in enumerate(items)]


def _as_int32_list(
    value: Any, path: str, length: int | None = None
) -> list[int]:
    items = _as_list(value, path)
    if length is not None and len(items) != length:
        raise ValueError(
            f"{path}: expected list of {length} ints, got {len(items)}"
        )
    return [
        _as_int32(item, f"{path}[{index}]") for index, item in enumerate(items)
    ]


def _to_dicts(items: Any, cls: type[Any], path: str) -> list[dict[str, Any]]:
    values = _as_list(items, path)
    out: list[dict[str, Any]] = []
    for index, item in enumerate(values):
        if not isinstance(item, cls):
            raise TypeError(
                f"{path}[{index}]: expected {cls.__name__}, got {type(item).__name__}"
            )
        out.append(item.to_dict())
    return out


def _from_dicts(
    items: Any, cls: type[Any], path: str
) -> list[Any]:
    values = _as_list(items, path)
    return [
        cls.from_dict(item, f"{path}[{index}]")
        for index, item in enumerate(values)
    ]


@dataclass
class ActionSpec:
    kind: str = "continuous8"
    rows: int = 0

    def to_dict(self) -> dict[str, Any]:
        path = type(self).__name__
        return {
            "kind": normalize_enum("ActionKind", self.kind),
            "rows": _as_int32(self.rows, f"{path}.rows"),
        }

    @classmethod
    def from_dict(
        cls, data: Any, path: str | None = None
    ) -> "ActionSpec":
        path = path or "action_spec"
        table = _check_keys(data, path, ("kind", "rows"))
        return cls(
            kind=normalize_enum("ActionKind", table["kind"]),
            rows=_as_int32(table["rows"], f"{path}.rows"),
        )


@dataclass
class OutputDimension:
    rank: int = 0
    sizes: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        path = type(self).__name__
        rank = _as_int32(self.rank, f"{path}.rank")
        sizes = _as_int32_list(self.sizes, f"{path}.sizes")
        _check_dimension(rank, len(sizes), f"{path}.shape")
        return {"rank": rank, "sizes": sizes}

    @classmethod
    def from_dict(
        cls, data: Any, path: str | None = None
    ) -> "OutputDimension":
        path = path or "output_spec.shape"
        table = _check_keys(data, path, ("rank", "sizes"))
        rank = _as_int32(table["rank"], f"{path}.rank")
        sizes = _as_int32_list(table["sizes"], f"{path}.sizes")
        _check_dimension(rank, len(sizes), path)
        return cls(rank=rank, sizes=sizes)


def _check_dimension(rank: int, size_count: int, path: str) -> None:
    if size_count > 4:
        raise ValueError(
            f"{path}.sizes: expected at most 4 axis sizes, got {size_count}"
        )
    if 0 <= rank <= 4 and size_count != rank:
        raise ValueError(
            f"{path}.sizes: expected {rank} sizes for rank, got {size_count}"
        )


@dataclass
class OutputSpec:
    name: str = ""
    layout: str = "scalar_flat"
    shape: OutputDimension = field(default_factory=OutputDimension)

    def to_dict(self) -> dict[str, Any]:
        path = type(self).__name__
        if not isinstance(self.shape, OutputDimension):
            raise TypeError(
                f"{path}.shape: expected OutputDimension, got {type(self.shape).__name__}"
            )
        return {
            "name": _as_str(self.name, f"{path}.name"),
            "layout": normalize_enum("OutputLayout", self.layout),
            "shape": self.shape.to_dict(),
        }

    @classmethod
    def from_dict(
        cls, data: Any, path: str | None = None
    ) -> "OutputSpec":
        path = path or "output_spec"
        table = _check_keys(data, path, ("name", "layout", "shape"))
        return cls(
            name=_as_str(table["name"], f"{path}.name"),
            layout=normalize_enum("OutputLayout", table["layout"]),
            shape=OutputDimension.from_dict(table["shape"], f"{path}.shape"),
        )


@dataclass
class ObsField:
    source: str = "static_constant"
    property: str = "zero"
    slot: int = 0
    scale: float = 1.0
    bias: float = 0.0
    flags: int | list[str] | tuple[str, ...] = 0

    def to_dict(self) -> dict[str, Any]:
        path = type(self).__name__
        return {
            "source": normalize_enum("ObsSource", self.source),
            "property": normalize_enum("ObsProperty", self.property),
            "slot": _as_int32(self.slot, f"{path}.slot"),
            "scale": _as_float(self.scale, f"{path}.scale"),
            "bias": _as_float(self.bias, f"{path}.bias"),
            "flags": normalize_mask("ObsFieldFlag", self.flags),
        }

    @classmethod
    def from_dict(cls, data: Any, path: str | None = None) -> "ObsField":
        path = path or "obs_field"
        table = _check_keys(
            data, path, ("source", "property", "slot", "scale", "bias", "flags")
        )
        return cls(
            source=normalize_enum("ObsSource", table["source"]),
            property=normalize_enum("ObsProperty", table["property"]),
            slot=_as_int32(table["slot"], f"{path}.slot"),
            scale=_as_float(table["scale"], f"{path}.scale"),
            bias=_as_float(table["bias"], f"{path}.bias"),
            flags=normalize_mask("ObsFieldFlag", table["flags"]),
        )


@dataclass
class ScalarBlockSection:
    kind: ClassVar[str] = "scalar"
    output_id: int = 0
    start_offset: int = 0
    scope: str = "shared"
    team_mirror: bool = False
    frame: str = "world"
    anchor: str = "ball"
    fields: list[ObsField] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        path = type(self).__name__
        return {
            "kind": self.kind,
            "output_id": _as_int32(self.output_id, f"{path}.output_id"),
            "start_offset": _as_int32(
                self.start_offset, f"{path}.start_offset"
            ),
            "scope": normalize_enum("PlayerScope", self.scope),
            "team_mirror": _as_bool(self.team_mirror, f"{path}.team_mirror"),
            "frame": normalize_enum("ObsFrame", self.frame),
            "anchor": normalize_enum("AnchorKind", self.anchor),
            "fields": _to_dicts(self.fields, ObsField, f"{path}.fields"),
        }

    @classmethod
    def from_dict(
        cls, data: Any, path: str | None = None
    ) -> "ScalarBlockSection":
        path = path or "obs_spec.sections"
        table = _check_keys(
            data,
            path,
            (
                "kind",
                "output_id",
                "start_offset",
                "scope",
                "team_mirror",
                "frame",
                "anchor",
                "fields",
            ),
        )
        if _norm_section_kind(table["kind"], f"{path}.kind") != "scalar":
            raise ValueError(f"{path}.kind: expected 'scalar'")
        return cls(
            output_id=_as_int32(table["output_id"], f"{path}.output_id"),
            start_offset=_as_int32(
                table["start_offset"], f"{path}.start_offset"
            ),
            scope=normalize_enum("PlayerScope", table["scope"]),
            team_mirror=_as_bool(table["team_mirror"], f"{path}.team_mirror"),
            frame=normalize_enum("ObsFrame", table["frame"]),
            anchor=normalize_enum("AnchorKind", table["anchor"]),
            fields=_from_dicts(table["fields"], ObsField, f"{path}.fields"),
        )


@dataclass
class EntityTokenRow:
    entity: str = "zero_pad"
    slot: int = 0
    fields: list[ObsField] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        path = type(self).__name__
        return {
            "entity": normalize_enum("TokenEntity", self.entity),
            "slot": _as_int32(self.slot, f"{path}.slot"),
            "fields": _to_dicts(self.fields, ObsField, f"{path}.fields"),
        }

    @classmethod
    def from_dict(
        cls, data: Any, path: str | None = None
    ) -> "EntityTokenRow":
        path = path or "entity_token_row"
        table = _check_keys(data, path, ("entity", "slot", "fields"))
        return cls(
            entity=normalize_enum("TokenEntity", table["entity"]),
            slot=_as_int32(table["slot"], f"{path}.slot"),
            fields=_from_dicts(table["fields"], ObsField, f"{path}.fields"),
        )


@dataclass
class EntityTokenSection:
    kind: ClassVar[str] = "entity_token"
    output_id: int = 0
    token_count: int = 0
    features_per_token: int = 0
    scope: str = "shared"
    team_mirror: bool = False
    frame: str = "world"
    anchor: str = "ball"
    tokens: list[EntityTokenRow] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        path = type(self).__name__
        return {
            "kind": self.kind,
            "output_id": _as_int32(self.output_id, f"{path}.output_id"),
            "token_count": _as_int32(
                self.token_count, f"{path}.token_count"
            ),
            "features_per_token": _as_int32(
                self.features_per_token, f"{path}.features_per_token"
            ),
            "scope": normalize_enum("PlayerScope", self.scope),
            "team_mirror": _as_bool(self.team_mirror, f"{path}.team_mirror"),
            "frame": normalize_enum("ObsFrame", self.frame),
            "anchor": normalize_enum("AnchorKind", self.anchor),
            "tokens": _to_dicts(
                self.tokens, EntityTokenRow, f"{path}.tokens"
            ),
        }

    @classmethod
    def from_dict(
        cls, data: Any, path: str | None = None
    ) -> "EntityTokenSection":
        path = path or "obs_spec.sections"
        table = _check_keys(
            data,
            path,
            (
                "kind",
                "output_id",
                "token_count",
                "features_per_token",
                "scope",
                "team_mirror",
                "frame",
                "anchor",
                "tokens",
            ),
        )
        if _norm_section_kind(table["kind"], f"{path}.kind") != "entity_token":
            raise ValueError(f"{path}.kind: expected 'entity_token'")
        return cls(
            output_id=_as_int32(table["output_id"], f"{path}.output_id"),
            token_count=_as_int32(
                table["token_count"], f"{path}.token_count"
            ),
            features_per_token=_as_int32(
                table["features_per_token"], f"{path}.features_per_token"
            ),
            scope=normalize_enum("PlayerScope", table["scope"]),
            team_mirror=_as_bool(table["team_mirror"], f"{path}.team_mirror"),
            frame=normalize_enum("ObsFrame", table["frame"]),
            anchor=normalize_enum("AnchorKind", table["anchor"]),
            tokens=_from_dicts(
                table["tokens"], EntityTokenRow, f"{path}.tokens"
            ),
        )


def identity_pad_order() -> list[int]:
    """Return the host ``identity_pad_order()`` permutation [0, ..., 33]."""

    return list(range(34))


@dataclass
class PadTokenSection:
    kind: ClassVar[str] = "pad_token"
    output_id: int = 0
    pad_order: list[int] = field(default_factory=lambda: [0] * 34)
    feature_count: int = 0
    layout: str = "cooldown_active_size"
    scope: str = "shared"

    def to_dict(self) -> dict[str, Any]:
        path = type(self).__name__
        return {
            "kind": self.kind,
            "output_id": _as_int32(self.output_id, f"{path}.output_id"),
            "pad_order": _as_int32_list(
                self.pad_order, f"{path}.pad_order", 34
            ),
            "feature_count": _as_int32(
                self.feature_count, f"{path}.feature_count"
            ),
            "layout": normalize_enum("PadTokenLayout", self.layout),
            "scope": normalize_enum("PlayerScope", self.scope),
        }

    @classmethod
    def from_dict(
        cls, data: Any, path: str | None = None
    ) -> "PadTokenSection":
        path = path or "obs_spec.sections"
        table = _check_keys(
            data,
            path,
            (
                "kind",
                "output_id",
                "pad_order",
                "feature_count",
                "layout",
                "scope",
            ),
        )
        if _norm_section_kind(table["kind"], f"{path}.kind") != "pad_token":
            raise ValueError(f"{path}.kind: expected 'pad_token'")
        return cls(
            output_id=_as_int32(table["output_id"], f"{path}.output_id"),
            pad_order=_as_int32_list(
                table["pad_order"], f"{path}.pad_order", 34
            ),
            feature_count=_as_int32(
                table["feature_count"], f"{path}.feature_count"
            ),
            layout=normalize_enum("PadTokenLayout", table["layout"]),
            scope=normalize_enum("PlayerScope", table["scope"]),
        )


@dataclass
class ActionHistorySection:
    kind: ClassVar[str] = "action_history"
    output_id: int = 0
    start_offset: int = 0
    lags: int = 1
    action_width: int = 8
    scope: str = "per_player"
    reset_on_done: bool = True

    def to_dict(self) -> dict[str, Any]:
        path = type(self).__name__
        return {
            "kind": self.kind,
            "output_id": _as_int32(self.output_id, f"{path}.output_id"),
            "start_offset": _as_int32(
                self.start_offset, f"{path}.start_offset"
            ),
            "lags": _as_int32(self.lags, f"{path}.lags"),
            "action_width": _as_int32(
                self.action_width, f"{path}.action_width"
            ),
            "scope": normalize_enum("PlayerScope", self.scope),
            "reset_on_done": _as_bool(
                self.reset_on_done, f"{path}.reset_on_done"
            ),
        }

    @classmethod
    def from_dict(
        cls, data: Any, path: str | None = None
    ) -> "ActionHistorySection":
        path = path or "obs_spec.sections"
        table = _check_keys(
            data,
            path,
            (
                "kind",
                "output_id",
                "start_offset",
                "lags",
                "action_width",
                "scope",
                "reset_on_done",
            ),
        )
        if (
            _norm_section_kind(table["kind"], f"{path}.kind")
            != "action_history"
        ):
            raise ValueError(f"{path}.kind: expected 'action_history'")
        return cls(
            output_id=_as_int32(table["output_id"], f"{path}.output_id"),
            start_offset=_as_int32(
                table["start_offset"], f"{path}.start_offset"
            ),
            lags=_as_int32(table["lags"], f"{path}.lags"),
            action_width=_as_int32(
                table["action_width"], f"{path}.action_width"
            ),
            scope=normalize_enum("PlayerScope", table["scope"]),
            reset_on_done=_as_bool(
                table["reset_on_done"], f"{path}.reset_on_done"
            ),
        )


_SECTION_CLASSES = {
    "scalar": ScalarBlockSection,
    "entity_token": EntityTokenSection,
    "pad_token": PadTokenSection,
    "action_history": ActionHistorySection,
}

ObsSection = (
    ScalarBlockSection
    | EntityTokenSection
    | PadTokenSection
    | ActionHistorySection
)


def _section_to_dict(section: Any, path: str) -> dict[str, Any]:
    if not isinstance(
        section,
        (
            ScalarBlockSection,
            EntityTokenSection,
            PadTokenSection,
            ActionHistorySection,
        ),
    ):
        raise TypeError(
            f"{path}: expected an obs section dataclass, got {type(section).__name__}"
        )
    return section.to_dict()


def _section_from_dict(data: Any, path: str) -> Any:
    table = _require_dict(data, path)
    if "kind" not in table:
        raise ValueError(
            f"{path}: missing required key 'kind' (section discriminator)"
        )
    kind = _norm_section_kind(table["kind"], f"{path}.kind")
    return _SECTION_CLASSES[kind].from_dict(table, path)


@dataclass
class ObsSpec:
    outputs: list[OutputSpec] = field(default_factory=list)
    sections: list[ObsSection] = field(default_factory=list)
    general_history_words: int = 0

    def to_dict(self) -> dict[str, Any]:
        path = type(self).__name__
        sections = _as_list(self.sections, f"{path}.sections")
        return {
            "outputs": _to_dicts(self.outputs, OutputSpec, f"{path}.outputs"),
            "sections": [
                _section_to_dict(section, f"{path}.sections[{index}]")
                for index, section in enumerate(sections)
            ],
            "general_history_words": _as_int32(
                self.general_history_words, f"{path}.general_history_words"
            ),
        }

    @classmethod
    def from_dict(cls, data: Any, path: str | None = None) -> "ObsSpec":
        path = path or "obs_spec"
        table = _check_keys(
            data, path, ("outputs", "sections", "general_history_words")
        )
        outputs = _from_dicts(
            table["outputs"], OutputSpec, f"{path}.outputs"
        )
        raw_sections = _as_list(table["sections"], f"{path}.sections")
        sections = [
            _section_from_dict(section, f"{path}.sections[{index}]")
            for index, section in enumerate(raw_sections)
        ]
        return cls(
            outputs=outputs,
            sections=sections,
            general_history_words=_as_int32(
                table["general_history_words"],
                f"{path}.general_history_words",
            ),
        )


@dataclass
class RewardCondition:
    kind: str = "always"
    threshold: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        path = type(self).__name__
        return {
            "kind": normalize_enum("RewardConditionKind", self.kind),
            "threshold": _as_float(self.threshold, f"{path}.threshold"),
        }

    @classmethod
    def from_dict(
        cls, data: Any, path: str | None = None
    ) -> "RewardCondition":
        path = path or "reward_condition"
        table = _check_keys(data, path, ("kind", "threshold"))
        return cls(
            kind=normalize_enum("RewardConditionKind", table["kind"]),
            threshold=_as_float(table["threshold"], f"{path}.threshold"),
        )


@dataclass
class RewardTerm:
    kind: str = "constant"
    target: str = "both"
    weight: float = 0.0
    params: list[float] = field(default_factory=lambda: [0.0] * 8)
    conditions: list[RewardCondition] = field(default_factory=list)
    modifier_mask: int | list[str] | tuple[str, ...] = 0

    def to_dict(self) -> dict[str, Any]:
        path = type(self).__name__
        return {
            "kind": normalize_enum("RewardKind", self.kind),
            "target": normalize_enum("RewardTarget", self.target),
            "weight": _as_float(self.weight, f"{path}.weight"),
            "params": _as_float_list(self.params, f"{path}.params", 8),
            "conditions": _to_dicts(
                self.conditions, RewardCondition, f"{path}.conditions"
            ),
            "modifier_mask": normalize_mask(
                "RewardModifier", self.modifier_mask
            ),
        }

    @classmethod
    def from_dict(cls, data: Any, path: str | None = None) -> "RewardTerm":
        path = path or "reward_spec.terms"
        table = _check_keys(
            data,
            path,
            ("kind", "target", "weight", "params", "conditions", "modifier_mask"),
        )
        return cls(
            kind=normalize_enum("RewardKind", table["kind"]),
            target=normalize_enum("RewardTarget", table["target"]),
            weight=_as_float(table["weight"], f"{path}.weight"),
            params=_as_float_list(table["params"], f"{path}.params", 8),
            conditions=_from_dicts(
                table["conditions"], RewardCondition, f"{path}.conditions"
            ),
            modifier_mask=normalize_mask(
                "RewardModifier", table["modifier_mask"]
            ),
        )


@dataclass
class RewardSpec:
    terms: list[RewardTerm] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        path = type(self).__name__
        return {"terms": _to_dicts(self.terms, RewardTerm, f"{path}.terms")}

    @classmethod
    def from_dict(cls, data: Any, path: str | None = None) -> "RewardSpec":
        path = path or "reward_spec"
        table = _check_keys(data, path, ("terms",))
        return cls(
            terms=_from_dicts(table["terms"], RewardTerm, f"{path}.terms")
        )


@dataclass
class ResetScenario:
    name: str = ""
    kind: str = "kickoff"
    weight: float = 1.0
    params: list[float] = field(default_factory=lambda: [0.0] * 16)

    def to_dict(self) -> dict[str, Any]:
        path = type(self).__name__
        return {
            "name": _as_str(self.name, f"{path}.name"),
            "kind": normalize_enum("ResetKind", self.kind),
            "weight": _as_float(self.weight, f"{path}.weight"),
            "params": _as_float_list(self.params, f"{path}.params", 16),
        }

    @classmethod
    def from_dict(
        cls, data: Any, path: str | None = None
    ) -> "ResetScenario":
        path = path or "reset_spec.scenarios"
        table = _check_keys(data, path, ("name", "kind", "weight", "params"))
        return cls(
            name=_as_str(table["name"], f"{path}.name"),
            kind=normalize_enum("ResetKind", table["kind"]),
            weight=_as_float(table["weight"], f"{path}.weight"),
            params=_as_float_list(table["params"], f"{path}.params", 16),
        )


@dataclass
class ResetSpec:
    scenarios: list[ResetScenario] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        path = type(self).__name__
        return {
            "scenarios": _to_dicts(
                self.scenarios, ResetScenario, f"{path}.scenarios"
            )
        }

    @classmethod
    def from_dict(cls, data: Any, path: str | None = None) -> "ResetSpec":
        path = path or "reset_spec"
        table = _check_keys(data, path, ("scenarios",))
        return cls(
            scenarios=_from_dicts(
                table["scenarios"], ResetScenario, f"{path}.scenarios"
            )
        )


def _zero_condition_field() -> ObsField:
    return ObsField(source="static_constant", property="zero")


def _one_condition_field() -> ObsField:
    return ObsField(source="static_constant", property="one")


def _raw_flat_obs_spec() -> ObsSpec:
    fields: list[ObsField] = []
    for prop in (
        "ball_pos_x",
        "ball_pos_y",
        "ball_pos_z",
        "ball_vel_x",
        "ball_vel_y",
        "ball_vel_z",
        "ball_ang_vel_x",
        "ball_ang_vel_y",
        "ball_ang_vel_z",
    ):
        fields.append(ObsField(source="ball", property=prop))
    for source in ("self_car", "opponent_car"):
        for prop in (
            "pos_x",
            "pos_y",
            "pos_z",
            "vel_x",
            "vel_y",
            "vel_z",
            "basis_forward_x",
            "basis_forward_y",
            "basis_forward_z",
            "basis_up_x",
            "basis_up_y",
            "basis_up_z",
            "ang_vel_x",
            "ang_vel_y",
            "ang_vel_z",
            "boost",
            "demoed",
            "on_ground",
            "has_flip",
        ):
            fields.append(ObsField(source=source, property=prop))
    for slot in range(34):
        fields.append(ObsField(source="boost_pad", property="pad_cooldown", slot=slot))
    return ObsSpec(
        outputs=[
            OutputSpec(
                name="raw_flat",
                layout="scalar_flat",
                shape=OutputDimension(rank=2, sizes=[2, 81]),
            )
        ],
        sections=[
            ScalarBlockSection(
                output_id=0,
                start_offset=0,
                scope="per_player",
                team_mirror=False,
                frame="world",
                anchor="ball",
                fields=fields,
            )
        ],
    )


_NEXTO_PAD_LOCS: tuple[tuple[float, float, float], ...] = (
    (0.0, -4240.0, 70.0),
    (-1792.0, -4184.0, 70.0),
    (1792.0, -4184.0, 70.0),
    (-3072.0, -4096.0, 73.0),
    (3072.0, -4096.0, 73.0),
    (-940.0, -3308.0, 70.0),
    (940.0, -3308.0, 70.0),
    (0.0, -2816.0, 70.0),
    (-3584.0, -2484.0, 70.0),
    (3584.0, -2484.0, 70.0),
    (-1788.0, -2300.0, 70.0),
    (1788.0, -2300.0, 70.0),
    (-2048.0, -1036.0, 70.0),
    (0.0, -1024.0, 70.0),
    (2048.0, -1036.0, 70.0),
    (-3584.0, 0.0, 73.0),
    (-1024.0, 0.0, 70.0),
    (1024.0, 0.0, 70.0),
    (3584.0, 0.0, 73.0),
    (-2048.0, 1036.0, 70.0),
    (0.0, 1024.0, 70.0),
    (2048.0, 1036.0, 70.0),
    (-1788.0, 2300.0, 70.0),
    (1788.0, 2300.0, 70.0),
    (-3584.0, 2484.0, 70.0),
    (3584.0, 2484.0, 70.0),
    (0.0, 2816.0, 70.0),
    (-940.0, 3310.0, 70.0),
    (940.0, 3308.0, 70.0),
    (-3072.0, 4096.0, 73.0),
    (3072.0, 4096.0, 73.0),
    (-1792.0, 4184.0, 70.0),
    (1792.0, 4184.0, 70.0),
    (0.0, 4240.0, 70.0),
)

_PAD_LAYOUT_POS: tuple[tuple[float, float, float], ...] = (
    (-3584.0, 0.0, 73.0),
    (3584.0, 0.0, 73.0),
    (-3072.0, 4096.0, 73.0),
    (3072.0, 4096.0, 73.0),
    (-3072.0, -4096.0, 73.0),
    (3072.0, -4096.0, 73.0),
    (0.0, -4240.0, 70.0),
    (-1792.0, -4184.0, 70.0),
    (1792.0, -4184.0, 70.0),
    (-940.0, -3308.0, 70.0),
    (940.0, -3308.0, 70.0),
    (0.0, -2816.0, 70.0),
    (-3584.0, -2484.0, 70.0),
    (3584.0, -2484.0, 70.0),
    (-1788.0, -2300.0, 70.0),
    (1788.0, -2300.0, 70.0),
    (-2048.0, -1036.0, 70.0),
    (0.0, -1024.0, 70.0),
    (2048.0, -1036.0, 70.0),
    (-1024.0, 0.0, 70.0),
    (1024.0, 0.0, 70.0),
    (-2048.0, 1036.0, 70.0),
    (0.0, 1024.0, 70.0),
    (2048.0, 1036.0, 70.0),
    (-1788.0, 2300.0, 70.0),
    (1788.0, 2300.0, 70.0),
    (-3584.0, 2484.0, 70.0),
    (3584.0, 2484.0, 70.0),
    (0.0, 2816.0, 70.0),
    (-940.0, 3308.0, 70.0),
    (940.0, 3308.0, 70.0),
    (-1792.0, 4184.0, 70.0),
    (1792.0, 4184.0, 70.0),
    (0.0, 4240.0, 70.0),
)


def _nexto_pad_order() -> list[int]:
    order: list[int] = []
    for target_x, target_y, _target_z in _NEXTO_PAD_LOCS:
        best_d = 1e30
        best_j = 0
        for j, (x, y, _z) in enumerate(_PAD_LAYOUT_POS):
            dx = x - target_x
            dy = y - target_y
            d = dx * dx + dy * dy
            if d < best_d:
                best_d = d
                best_j = j
        order.append(best_j)
    return order


def _nexto_car_fields(
    slot: int, self_blue: bool, opponent_orange: bool
) -> list[ObsField]:
    fields = [_zero_condition_field() for _ in range(24)]
    fields[0] = ObsField(
        source="event_context", property="is_blue" if self_blue else "is_orange"
    )
    fields[1] = ObsField(
        source="event_context", property="is_blue" if self_blue else "is_orange"
    )
    fields[2] = ObsField(
        source="event_context",
        property="is_blue" if opponent_orange else "is_orange",
    )
    inv_pos = 1.0 / 2300.0
    inv_ang = 1.0 / 5.5
    for offset, prop in enumerate(
        ("pos_x", "pos_y", "pos_z", "vel_x", "vel_y", "vel_z")
    ):
        fields[5 + offset] = ObsField(
            source="car_slot", property=prop, slot=slot, scale=inv_pos
        )
    for offset, prop in enumerate(
        ("basis_forward_x", "basis_forward_y", "basis_forward_z")
    ):
        fields[11 + offset] = ObsField(
            source="car_slot", property=prop, slot=slot
        )
    for offset, prop in enumerate(("basis_up_x", "basis_up_y", "basis_up_z")):
        fields[14 + offset] = ObsField(
            source="car_slot", property=prop, slot=slot
        )
    for offset, prop in enumerate(("ang_vel_x", "ang_vel_y", "ang_vel_z")):
        fields[17 + offset] = ObsField(
            source="car_slot", property=prop, slot=slot, scale=inv_ang
        )
    fields[20] = ObsField(
        source="car_slot", property="boost", slot=slot, scale=1.0 / 100.0
    )
    fields[21] = ObsField(source="car_slot", property="demoed", slot=slot)
    fields[22] = ObsField(source="car_slot", property="on_ground", slot=slot)
    fields[23] = ObsField(source="car_slot", property="has_flip", slot=slot)
    return fields


def _nexto_ball_fields() -> list[ObsField]:
    fields = [_zero_condition_field() for _ in range(24)]
    fields[3] = _one_condition_field()
    inv_pos = 1.0 / 2300.0
    inv_ang = 1.0 / 5.5
    for offset, prop in enumerate(
        ("ball_pos_x", "ball_pos_y", "ball_pos_z")
    ):
        fields[5 + offset] = ObsField(source="ball", property=prop, scale=inv_pos)
    for offset, prop in enumerate(
        ("ball_vel_x", "ball_vel_y", "ball_vel_z")
    ):
        fields[8 + offset] = ObsField(source="ball", property=prop, scale=inv_pos)
    for offset, prop in enumerate(
        ("ball_ang_vel_x", "ball_ang_vel_y", "ball_ang_vel_z")
    ):
        fields[17 + offset] = ObsField(
            source="ball", property=prop, scale=inv_ang
        )
    return fields


def _nexto_pad_fields(physical_pad: int) -> list[ObsField]:
    fields = [_zero_condition_field() for _ in range(24)]
    fields[4] = _one_condition_field()
    inv_pos = 1.0 / 2300.0
    fields[5] = ObsField(
        source="boost_pad",
        property="pad_pos_x",
        slot=physical_pad,
        scale=inv_pos,
    )
    fields[6] = ObsField(
        source="boost_pad",
        property="pad_pos_y",
        slot=physical_pad,
        scale=inv_pos,
    )
    fields[7] = ObsField(
        source="boost_pad",
        property="pad_pos_z",
        slot=physical_pad,
        scale=inv_pos,
    )
    fields[20] = ObsField(
        source="boost_pad", property="pad_size", slot=physical_pad
    )
    fields[21] = ObsField(
        source="boost_pad", property="pad_active", slot=physical_pad
    )
    return fields


def _nexto_q_fields() -> list[ObsField]:
    fields = [_zero_condition_field() for _ in range(24)]
    fields[0] = _one_condition_field()
    fields[1] = _one_condition_field()
    inv_pos = 1.0 / 2300.0
    inv_ang = 1.0 / 5.5
    for offset, prop in enumerate(
        ("pos_x", "pos_y", "pos_z", "vel_x", "vel_y", "vel_z")
    ):
        fields[5 + offset] = ObsField(
            source="self_car", property=prop, scale=inv_pos
        )
    for offset, prop in enumerate(
        ("basis_forward_x", "basis_forward_y", "basis_forward_z")
    ):
        fields[11 + offset] = ObsField(source="self_car", property=prop)
    for offset, prop in enumerate(("basis_up_x", "basis_up_y", "basis_up_z")):
        fields[14 + offset] = ObsField(source="self_car", property=prop)
    for offset, prop in enumerate(("ang_vel_x", "ang_vel_y", "ang_vel_z")):
        fields[17 + offset] = ObsField(
            source="self_car", property=prop, scale=inv_ang
        )
    fields[20] = ObsField(source="self_car", property="boost", scale=1.0 / 100.0)
    fields[21] = ObsField(source="self_car", property="demoed")
    fields[22] = ObsField(source="self_car", property="on_ground")
    fields[23] = ObsField(source="self_car", property="has_flip")
    return fields


def _nexto_obs_spec() -> ObsSpec:
    outputs = [
        OutputSpec(
            name="q",
            layout="scalar_flat",
            shape=OutputDimension(rank=2, sizes=[2, 32]),
        ),
        OutputSpec(
            name="kv",
            layout="entity_token",
            shape=OutputDimension(rank=3, sizes=[2, 37, 24]),
        ),
    ]
    q_section = ScalarBlockSection(
        output_id=0,
        start_offset=0,
        scope="per_player",
        team_mirror=True,
        frame="team_mirror",
        anchor="ball",
        fields=_nexto_q_fields(),
    )
    history = ActionHistorySection(
        output_id=0,
        start_offset=24,
        lags=1,
        action_width=8,
        scope="per_player",
        reset_on_done=True,
    )
    tokens = [
        EntityTokenRow(
            entity="car_slot", slot=0, fields=_nexto_car_fields(0, True, False)
        ),
        EntityTokenRow(
            entity="car_slot", slot=1, fields=_nexto_car_fields(1, False, True)
        ),
        EntityTokenRow(entity="ball", slot=0, fields=_nexto_ball_fields()),
    ]
    for physical in _nexto_pad_order():
        tokens.append(
            EntityTokenRow(
                entity="boost_pad",
                slot=physical,
                fields=_nexto_pad_fields(physical),
            )
        )
    kv_section = EntityTokenSection(
        output_id=1,
        token_count=37,
        features_per_token=24,
        scope="per_player",
        team_mirror=False,
        frame="yaw_local2d",
        anchor="ball",
        tokens=tokens,
    )
    return ObsSpec(
        outputs=outputs,
        sections=[q_section, history, kv_section],
        general_history_words=0,
    )


def _nexto_packed_pad_fields() -> list[ObsField]:
    fields: list[ObsField] = []
    for physical in _nexto_pad_order():
        pad_fields = _nexto_pad_fields(physical)
        for index in (5, 6, 7, 20, 21):
            fields.append(pad_fields[index])
    return fields


def _nexto_packed_scalar_kvp_section(
    start_offset: int, fields: list[ObsField]
) -> ScalarBlockSection:
    return ScalarBlockSection(
        output_id=1,
        start_offset=start_offset,
        scope="per_player",
        team_mirror=False,
        frame="yaw_local2d",
        anchor="ball",
        fields=fields,
    )


def _nexto_packed_obs_spec() -> ObsSpec:
    outputs = [
        OutputSpec(
            name="q",
            layout="scalar_flat",
            shape=OutputDimension(rank=2, sizes=[2, 32]),
        ),
        OutputSpec(
            name="kvp",
            layout="scalar_flat",
            shape=OutputDimension(rank=2, sizes=[2, 242]),
        ),
    ]
    sections: list[ObsSection] = [
        ScalarBlockSection(
            output_id=0,
            start_offset=0,
            scope="per_player",
            team_mirror=True,
            frame="team_mirror",
            anchor="ball",
            fields=_nexto_q_fields(),
        ),
        ActionHistorySection(
            output_id=0,
            start_offset=24,
            lags=1,
            action_width=8,
            scope="per_player",
            reset_on_done=True,
        ),
    ]
    entity_fields = (
        _nexto_car_fields(0, True, False)
        + _nexto_car_fields(1, False, True)
        + _nexto_ball_fields()
    )
    kvp_fields = entity_fields + _nexto_packed_pad_fields()
    for start in range(0, len(kvp_fields), 128):
        sections.append(
            _nexto_packed_scalar_kvp_section(
                start, kvp_fields[start : start + 128]
            )
        )
    return ObsSpec(
        outputs=outputs,
        sections=sections,
        general_history_words=0,
    )


def _nexto_reward_spec() -> RewardSpec:
    def params(prefix: list[float]) -> list[float]:
        return prefix + [0.0] * (8 - len(prefix))

    return RewardSpec(
        terms=[
            RewardTerm(kind="goal_event", target="zero_sum", weight=10.0),
            RewardTerm(
                kind="ball_velocity_to_goal",
                target="both",
                weight=0.08,
                params=params([2300.0]),
            ),
            RewardTerm(
                kind="touch_event",
                target="both",
                weight=2.0,
                params=[250.0, 1400.0, 1.2, 0.4, 0.5, 2300.0, 0.15, 0.0],
                modifier_mask=["aerial", "direction"],
            ),
            RewardTerm(
                kind="touch_event",
                target="both",
                weight=1.5,
                params=[250.0, 1400.0, 1.2, 0.5, -3200.0, 200.0, 0.0, 0.0],
                modifier_mask=["aerial", "backboard"],
            ),
            RewardTerm(
                kind="boost_pickup",
                target="both",
                weight=0.15,
                params=params([100.0]),
            ),
            RewardTerm(
                kind="boost_burn_penalty",
                target="both",
                weight=-0.015,
                params=params([2200.0]),
                modifier_mask=["boost_burn"],
            ),
            RewardTerm(
                kind="zone_position",
                target="both",
                weight=0.004,
                params=params([800.0]),
                modifier_mask=["own_half", "goal_side"],
            ),
            RewardTerm(
                kind="slow_ball_whiff",
                target="both",
                weight=-0.35,
                params=[450.0, 220.0, 350.0, 900.0, 0.0, 0.0, 0.0, 0.0],
                modifier_mask=["flip_whiff"],
            ),
        ]
    )


def _default_reset_spec() -> ResetSpec:
    def scenario(
        name: str, kind: str, weight: float, prefix: list[float]
    ) -> ResetScenario:
        return ResetScenario(
            name=name,
            kind=kind,
            weight=weight,
            params=prefix + [0.0] * (16 - len(prefix)),
        )

    return ResetSpec(
        scenarios=[
            scenario("kickoff", "kickoff", 0.25, []),
            scenario("aerial", "aerial", 0.25, [0.4, 3750.0]),
            scenario("backboard", "backboard", 0.20, [3600.0]),
            scenario("slow_ball", "slow_ball", 0.15, [320.0]),
            scenario("corner", "corner", 0.15, [0.65, 0.5]),
        ]
    )


def make_obs_profile(name: str) -> dict[str, Any]:
    """Return a fresh dict for a built-in obs profile.

    ``raw_flat`` is the scalar 81-feature profile, ``nexto`` is the
    ``q``/``kv`` profile, and ``nexto_packed`` is the ``q``/``kvp`` profile
    where ``kvp`` flattens the first three full tokens and the five packed
    pad features in Nexto pad order.
    """

    if name == "raw_flat":
        return _raw_flat_obs_spec().to_dict()
    if name == "nexto":
        return _nexto_obs_spec().to_dict()
    if name == "nexto_packed":
        return _nexto_packed_obs_spec().to_dict()
    raise ValueError(
        f"unknown obs profile {name!r} "
        "(expected raw_flat, nexto or nexto_packed)"
    )


def make_reward_profile(name: str) -> dict[str, Any]:
    """Return a fresh dict for the built-in ``nexto`` or ``zero`` profile."""

    if name == "nexto":
        return _nexto_reward_spec().to_dict()
    if name == "zero":
        return RewardSpec().to_dict()
    raise ValueError(f"unknown reward profile {name!r} (expected nexto or zero)")


def make_reset_profile(name: str) -> dict[str, Any]:
    """Return a fresh dict for the built-in ``default`` or ``none`` profile."""

    if name == "default":
        return _default_reset_spec().to_dict()
    if name == "none":
        return ResetSpec().to_dict()
    raise ValueError(f"unknown reset profile {name!r} (expected default or none)")
