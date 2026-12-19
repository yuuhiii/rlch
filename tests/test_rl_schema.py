"""CPU-only tests for python/rl_schema.py and the custom-schema binding docs.

No CUDA device or compiled extension is required. The schema builders and
profile dictionaries are pure Python stdlib; extension tests only run when
``rocketsim_cuda_ext`` is importable and otherwise skip. Invalid custom specs
are parsed before geometry/device initialization, so those extension checks
exercise the C++ schema parser without touching the GPU.

Run directly with::

    python tests/test_rl_schema.py
"""

from __future__ import annotations

import json
import os
import py_compile
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PYTHON_DIR = str(_REPO_ROOT / "python")
if _PYTHON_DIR not in sys.path:
    sys.path.insert(0, _PYTHON_DIR)

import rl_schema as rs  # noqa: E402


def _param_list(length: int, prefix: list[float] | None = None) -> list[float]:
    values = list(prefix or [])
    return values + [0.0] * (length - len(values))


class SchemaBuilderTests(unittest.TestCase):
    def test_action_spec_serialization_and_enum_aliases(self):
        self.assertEqual(
            rs.ActionSpec().to_dict(), {"kind": "continuous8", "rows": 0}
        )
        self.assertEqual(
            rs.ActionSpec("kDiscreteLookup", 108).to_dict(),
            {"kind": "discrete_lookup", "rows": 108},
        )
        for alias in ("continuous8", "kContinuous8", "Continuous8", 0):
            self.assertEqual(rs.normalize_enum("ActionKind", alias), "continuous8")
        for alias in ("discrete_lookup", "kDiscreteLookup", "DiscreteLookup", 1):
            self.assertEqual(
                rs.normalize_enum("ActionKind", alias), "discrete_lookup"
            )
        with self.assertRaises(ValueError):
            rs.ActionSpec(kind="not_a_kind").to_dict()
        with self.assertRaises(ValueError):
            rs.normalize_enum("ActionKind", "kUnknownKind")
        with self.assertRaises(ValueError):
            rs.normalize_enum("ActionKind", 7)
        with self.assertRaises(TypeError):
            rs.normalize_enum("ActionKind", True)

    def test_output_spec_and_shape_keys(self):
        shape = rs.OutputDimension(rank=2, sizes=[2, 81])
        self.assertEqual(shape.to_dict(), {"rank": 2, "sizes": [2, 81]})
        self.assertEqual(
            rs.OutputSpec("q", "kEntityToken", shape).to_dict(),
            {
                "name": "q",
                "layout": "entity_token",
                "shape": {"rank": 2, "sizes": [2, 81]},
            },
        )
        for alias in (
            "scalar_flat",
            "kScalarFlat",
            "ScalarFlat",
            0,
        ):
            self.assertEqual(
                rs.normalize_enum("OutputLayout", alias), "scalar_flat"
            )
        with self.assertRaises(ValueError):
            rs.OutputDimension(rank=2, sizes=[2, 81, 3]).to_dict()
        with self.assertRaises(ValueError):
            rs.OutputDimension(rank=2, sizes=[2]).to_dict()
        with self.assertRaises(ValueError):
            rs.OutputDimension(rank=5, sizes=[1, 2, 3, 4, 5]).to_dict()
        with self.assertRaises(ValueError):
            rs.OutputSpec("q", "bogus_layout", shape).to_dict()

    def test_obs_field_serializes_canonical_enums_and_flags(self):
        field = rs.ObsField(
            source="kSelfCar",
            property="Boost",
            slot=2,
            scale=0.5,
            bias=-0.25,
            flags=["kObsFieldMirror", "mask"],
        )
        self.assertEqual(
            field.to_dict(),
            {
                "source": "self_car",
                "property": "boost",
                "slot": 2,
                "scale": 0.5,
                "bias": -0.25,
                "flags": 3,
            },
        )
        self.assertEqual(
            rs.ObsField(flags=["ObsFieldMask"]).to_dict()["flags"], 2
        )
        self.assertEqual(
            rs.ObsField(flags=["kObsFieldNone"]).to_dict()["flags"], 0
        )
        self.assertEqual(rs.ObsField(flags=0xFFFFFFFF).to_dict()["flags"], 0xFFFFFFFF)
        for prop, number in (
            ("zero", 0),
            ("is_blue", 57),
            ("kPrevAction7", 66),
            ("PrevAction0", 59),
        ):
            self.assertEqual(rs.normalize_enum("ObsProperty", prop), rs.normalize_enum("ObsProperty", number))
        with self.assertRaises(ValueError):
            rs.ObsField(flags=["bogus_flag"]).to_dict()
        with self.assertRaises(ValueError):
            rs.ObsField(flags=-1).to_dict()
        with self.assertRaises(TypeError):
            rs.ObsField(flags=True).to_dict()
        with self.assertRaises(TypeError):
            rs.ObsField(flags="mirror").to_dict()
        with self.assertRaises(ValueError):
            rs.ObsField(source="self_car", property="no_such_property").to_dict()

    def test_section_discriminators_and_keys(self):
        field = rs.ObsField(source="ball", property="ball_pos_x")
        scalar = rs.ScalarBlockSection(
            output_id=0,
            start_offset=0,
            scope="per_player",
            team_mirror=False,
            frame="world",
            anchor="ball",
            fields=[field],
        )
        scalar_dict = scalar.to_dict()
        self.assertEqual(
            set(scalar_dict),
            {
                "kind",
                "output_id",
                "start_offset",
                "scope",
                "team_mirror",
                "frame",
                "anchor",
                "fields",
            },
        )
        self.assertEqual(scalar_dict["kind"], "scalar")
        self.assertEqual(scalar_dict["fields"][0]["source"], "ball")
        self.assertIsInstance(scalar_dict["team_mirror"], bool)

        token_row = rs.EntityTokenRow(
            entity="car_slot",
            slot=1,
            fields=[rs.ObsField(source="car_slot", property="pos_x", slot=1)],
        )
        entity = rs.EntityTokenSection(
            output_id=1,
            token_count=1,
            features_per_token=1,
            scope="per_player",
            team_mirror=False,
            frame="yaw_local2d",
            anchor="ball",
            tokens=[token_row],
        )
        entity_dict = entity.to_dict()
        self.assertEqual(
            set(entity_dict),
            {
                "kind",
                "output_id",
                "token_count",
                "features_per_token",
                "scope",
                "team_mirror",
                "frame",
                "anchor",
                "tokens",
            },
        )
        self.assertEqual(entity_dict["kind"], "entity_token")
        self.assertEqual(entity_dict["frame"], "yaw_local2d")
        self.assertEqual(
            entity_dict["tokens"][0],
            {
                "entity": "car_slot",
                "slot": 1,
                "fields": [
                    {
                        "source": "car_slot",
                        "property": "pos_x",
                        "slot": 1,
                        "scale": 1.0,
                        "bias": 0.0,
                        "flags": 0,
                    }
                ],
            },
        )

        pad = rs.PadTokenSection(
            output_id=2,
            pad_order=rs.identity_pad_order(),
            feature_count=3,
            layout="cooldown_active_size",
            scope="shared",
        )
        pad_dict = pad.to_dict()
        self.assertEqual(
            set(pad_dict),
            {
                "kind",
                "output_id",
                "pad_order",
                "feature_count",
                "layout",
                "scope",
            },
        )
        self.assertEqual(pad_dict["kind"], "pad_token")
        self.assertEqual(pad_dict["layout"], "cooldown_active_size")
        self.assertEqual(pad_dict["pad_order"], list(range(34)))
        self.assertEqual(rs.identity_pad_order(), list(range(34)))

        history = rs.ActionHistorySection(
            output_id=0,
            start_offset=24,
            lags=2,
            action_width=8,
            scope="per_player",
            reset_on_done=False,
        )
        history_dict = history.to_dict()
        self.assertEqual(
            set(history_dict),
            {
                "kind",
                "output_id",
                "start_offset",
                "lags",
                "action_width",
                "scope",
                "reset_on_done",
            },
        )
        self.assertEqual(history_dict["kind"], "action_history")
        self.assertEqual(history_dict["action_width"], 8)
        self.assertIs(history_dict["reset_on_done"], False)

        for alias in (
            "scalar",
            "scalar_block",
            "scalar_block_section",
        ):
            modified = dict(scalar_dict, kind=alias)
            self.assertEqual(rs.ScalarBlockSection.from_dict(modified), scalar)
        for alias in ("entity_token", "entity", "entity_token_section"):
            modified = dict(entity_dict, kind=alias)
            self.assertEqual(rs.EntityTokenSection.from_dict(modified), entity)
        for alias in ("pad_token", "pad", "pad_token_section"):
            modified = dict(pad_dict, kind=alias)
            self.assertEqual(rs.PadTokenSection.from_dict(modified), pad)
        for alias in (
            "action_history",
            "history",
            "action_history_section",
        ):
            modified = dict(history_dict, kind=alias)
            self.assertEqual(
                rs.ActionHistorySection.from_dict(modified), history
            )

        full = rs.ObsSpec(
            outputs=[
                rs.OutputSpec(
                    "a", "scalar_flat", rs.OutputDimension(2, [2, 8])
                ),
                rs.OutputSpec(
                    "b", "entity_token", rs.OutputDimension(3, [2, 1, 1])
                ),
                rs.OutputSpec(
                    "c", "pad_token", rs.OutputDimension(2, [34, 3])
                ),
                rs.OutputSpec("d", "scalar_flat", rs.OutputDimension(2, [2, 8])),
                rs.OutputSpec(
                    "e",
                    "action_history",
                    rs.OutputDimension(3, [2, 2, 8]),
                ),
            ],
            sections=[
                scalar,
                history,
                rs.ActionHistorySection(output_id=4, lags=2, start_offset=0),
                entity,
                pad,
            ],
            general_history_words=4,
        )
        full_dict = full.to_dict()
        self.assertEqual(len(full_dict["sections"]), 5)
        self.assertEqual(rs.ObsSpec.from_dict(full_dict), full)
        alias_dict = json.loads(json.dumps(full_dict))
        alias_dict["sections"][0]["kind"] = "scalar_block_section"
        self.assertEqual(rs.ObsSpec.from_dict(alias_dict), full)
        with self.assertRaises(ValueError):
            bad = json.loads(json.dumps(full_dict))
            bad["sections"][0]["kind"] = "bogus_section"
            rs.ObsSpec.from_dict(bad)
        with self.assertRaises(ValueError):
            bad = json.loads(json.dumps(full_dict))
            del bad["sections"][0]["kind"]
            rs.ObsSpec.from_dict(bad)

    def test_reward_and_reset_keys_and_masks(self):
        condition = rs.RewardCondition(kind="ball_above_height", threshold=250.0)
        self.assertEqual(
            condition.to_dict(),
            {"kind": "ball_above_height", "threshold": 250.0},
        )
        term = rs.RewardTerm(
            kind="touch_event",
            target="both",
            weight=2.0,
            params=[250.0, 1400.0, 1.2, 0.4, 0.5, 2300.0, 0.15, 0.0],
            conditions=[condition],
            modifier_mask=["aerial", "kRewardModDirection"],
        )
        term_dict = term.to_dict()
        self.assertEqual(
            set(term_dict),
            {
                "kind",
                "target",
                "weight",
                "params",
                "conditions",
                "modifier_mask",
            },
        )
        self.assertEqual(term_dict["kind"], "touch_event")
        self.assertEqual(term_dict["target"], "both")
        self.assertEqual(term_dict["modifier_mask"], 5)
        self.assertEqual(len(term_dict["params"]), 8)
        self.assertEqual(
            term_dict["conditions"],
            [{"kind": "ball_above_height", "threshold": 250.0}],
        )
        self.assertEqual(
            rs.RewardTerm(modifier_mask=["all"]).to_dict()["modifier_mask"],
            0xF00FF,
        )
        self.assertEqual(
            rs.RewardTerm(modifier_mask=0xFFFFFFFF).to_dict()["modifier_mask"],
            0xFFFFFFFF,
        )
        extension_flags = {
            "action_absolute": ("kRewardModActionAbsolute", 1 << 16),
            "team_orient": ("kRewardModTeamOrient", 1 << 17),
            "invert_condition": ("kRewardModInvertCondition", 1 << 18),
            "touch_snapshot": ("kRewardModTouchSnapshot", 1 << 19),
        }
        combined = 0
        for canonical, (cpp_name, bit) in extension_flags.items():
            combined |= bit
            for alias in (
                [canonical],
                [cpp_name],
                [cpp_name[1:]],
                [canonical, cpp_name],
                bit,
            ):
                self.assertEqual(
                    rs.normalize_mask("RewardModifier", alias), bit
                )
            self.assertEqual(
                rs.normalize_mask("RewardModifier", ["aerial", canonical]),
                (1 << 0) | bit,
            )
        self.assertEqual(
            rs.normalize_mask("RewardModifier", ["all"]), combined | 0xFF
        )
        self.assertEqual(rs.normalize_mask("RewardModifier", ["all"]), 0xF00FF)
        self.assertEqual(
            rs.normalize_mask(
                "RewardModifier",
                [
                    "aerial",
                    "backboard",
                    "direction",
                    "own_half",
                    "goal_side",
                    "boost_burn",
                    "flip_whiff",
                    "event_edge",
                    "action_absolute",
                    "team_orient",
                    "invert_condition",
                    "touch_snapshot",
                ],
            ),
            combined | 0xFF,
        )
        for legacy_alias, canonical in (
            ("aerial", "aerial"),
            ("kRewardModEventEdge", "event_edge"),
            ("RewardModBoostBurn", "boost_burn"),
            ("flip_whiff", "flip_whiff"),
        ):
            self.assertEqual(
                rs.normalize_mask("RewardModifier", [legacy_alias]),
                rs.normalize_mask("RewardModifier", [canonical]),
            )
        extended_term = rs.RewardTerm(
            kind="action_cost",
            target="both",
            weight=-2.0,
            modifier_mask=[
                "action_absolute",
                "team_orient",
                "invert_condition",
                "touch_snapshot",
            ],
        )
        extended_dict = extended_term.to_dict()
        self.assertEqual(extended_dict["modifier_mask"], combined)
        self.assertEqual(
            rs.RewardTerm.from_dict(extended_dict).to_dict(), extended_dict
        )
        self.assertEqual(
            rs.RewardTerm.from_dict(
                {
                    **extended_dict,
                    "modifier_mask": combined | 0xFF,
                }
            ).to_dict()["modifier_mask"],
            combined | 0xFF,
        )
        with self.assertRaises(ValueError):
            rs.RewardTerm(params=[0.0] * 7).to_dict()
        with self.assertRaises(ValueError):
            rs.RewardTerm(modifier_mask=["bogus"]).to_dict()
        with self.assertRaises(ValueError):
            rs.RewardTerm(modifier_mask=["action_absolute_typo"]).to_dict()
        with self.assertRaises(TypeError):
            rs.RewardTerm(modifier_mask=False).to_dict()
        with self.assertRaises(ValueError):
            rs.RewardTerm(kind="bogus_kind").to_dict()

        spec = rs.RewardSpec(terms=[term])
        spec_dict = spec.to_dict()
        self.assertEqual(set(spec_dict), {"terms"})
        self.assertEqual(rs.RewardSpec.from_dict(spec_dict).to_dict(), spec_dict)
        canonical = rs.RewardSpec(
            terms=[
                rs.RewardTerm(
                    kind="touch_event",
                    target="both",
                    weight=2.0,
                    params=term_dict["params"],
                    conditions=[condition],
                    modifier_mask=5,
                )
            ]
        )
        self.assertEqual(rs.RewardSpec.from_dict(canonical.to_dict()), canonical)

        scenario = rs.ResetScenario(
            name="aerial",
            kind="aerial",
            weight=0.25,
            params=_param_list(16, [0.4, 3750.0]),
        )
        scenario_dict = scenario.to_dict()
        self.assertEqual(
            set(scenario_dict), {"name", "kind", "weight", "params"}
        )
        self.assertEqual(scenario_dict["kind"], "aerial")
        self.assertEqual(len(scenario_dict["params"]), 16)
        reset = rs.ResetSpec(scenarios=[scenario])
        reset_dict = reset.to_dict()
        self.assertEqual(set(reset_dict), {"scenarios"})
        self.assertEqual(rs.ResetSpec.from_dict(reset_dict), reset)
        with self.assertRaises(ValueError):
            rs.ResetScenario(params=[0.0] * 15).to_dict()
        with self.assertRaises(ValueError):
            rs.ResetScenario(kind="roof_ball_typo").to_dict()

    def test_strict_from_dict_errors(self):
        with self.assertRaises(ValueError) as ctx:
            rs.ActionSpec.from_dict({"kind": "continuous8", "rows": 0, "typo": 1})
        self.assertIn("unknown key 'typo'", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx:
            rs.ActionSpec.from_dict({"kind": "continuous8"})
        self.assertIn("missing required key 'rows'", str(ctx.exception))
        with self.assertRaises(TypeError):
            rs.ActionSpec.from_dict({"kind": "continuous8", "rows": True})
        with self.assertRaises(TypeError):
            rs.ActionSpec.from_dict({"kind": "continuous8", "rows": 1.5})
        with self.assertRaises(TypeError):
            rs.ActionSpec.from_dict([])
        with self.assertRaises(ValueError):
            rs.ActionSpec.from_dict({"kind": "continuous8", "rows": 2**40})
        with self.assertRaises(TypeError):
            rs.ObsSpec.from_dict("not a dict")
        with self.assertRaises(TypeError):
            rs.ObsSpec.from_dict(
                {
                    "outputs": (),
                    "sections": [],
                    "general_history_words": 0,
                }
            )
        with self.assertRaises(ValueError) as ctx:
            rs.RewardSpec.from_dict(
                {
                    "terms": [
                        {
                            "kind": "goal_event",
                            "target": "both",
                            "weight": 1.0,
                            "params": [0.0] * 8,
                            "conditions": [],
                            "modifier_mask": 0,
                            "extra": 1,
                        }
                    ]
                }
            )
        self.assertIn("unknown key 'extra'", str(ctx.exception))
        with self.assertRaises(ValueError):
            rs.RewardCondition.from_dict({"kind": "no_such_condition"})
        with self.assertRaises(TypeError):
            rs.RewardTerm.from_dict(
                {
                    "kind": "constant",
                    "target": "both",
                    "weight": 1.0,
                    "params": [0.0] * 8,
                    "conditions": [],
                    "modifier_mask": True,
                }
            )
        with self.assertRaises(ValueError):
            rs.PadTokenSection.from_dict(
                {
                    "kind": "pad_token",
                    "output_id": 0,
                    "pad_order": [0] * 33,
                    "feature_count": 3,
                    "layout": "cooldown_active_size",
                    "scope": "shared",
                }
            )

    def test_enum_tables_are_complete_and_contiguous(self):
        self.assertEqual(len(rs._ENUMS["ObsProperty"]), 67)
        self.assertEqual(len(rs._ENUMS["RewardKind"]), 13)
        self.assertEqual(len(rs._ENUMS["ObsSource"]), 8)
        for name, table in rs._ENUMS.items():
            values = [entry[2] for entry in table]
            self.assertEqual(values, list(range(len(table))), name)
            canonicals = [entry[0] for entry in table]
            self.assertEqual(len(set(canonicals)), len(canonicals), name)
            for canonical, cpp, number in table:
                self.assertTrue(cpp.startswith("k"), (name, cpp))
                self.assertEqual(rs.normalize_enum(name, canonical), canonical)
                self.assertEqual(rs.normalize_enum(name, cpp), canonical)
                self.assertEqual(rs.normalize_enum(name, cpp[1:]), canonical)
                self.assertEqual(rs.normalize_enum(name, number), canonical)

    def test_profiles_serialize_and_roundtrip(self):
        raw = rs.make_obs_profile("raw_flat")
        self.assertEqual(set(raw), {"outputs", "sections", "general_history_words"})
        self.assertEqual(len(raw["outputs"]), 1)
        self.assertEqual(
            raw["outputs"][0],
            {
                "name": "raw_flat",
                "layout": "scalar_flat",
                "shape": {"rank": 2, "sizes": [2, 81]},
            },
        )
        self.assertEqual(len(raw["sections"]), 1)
        raw_fields = raw["sections"][0]["fields"]
        self.assertEqual(len(raw_fields), 81)
        self.assertEqual(raw_fields[0]["source"], "ball")
        self.assertEqual(raw_fields[0]["property"], "ball_pos_x")
        self.assertEqual(raw_fields[9]["source"], "self_car")
        self.assertEqual(raw_fields[9]["property"], "pos_x")
        self.assertEqual(raw_fields[28]["source"], "opponent_car")
        self.assertEqual(raw_fields[47]["source"], "boost_pad")
        self.assertEqual(raw_fields[80]["slot"], 33)
        self.assertEqual(rs.ObsSpec.from_dict(raw).to_dict(), raw)

        nexto = rs.make_obs_profile("nexto")
        self.assertEqual(
            [output["shape"]["sizes"] for output in nexto["outputs"]],
            [[2, 32], [2, 37, 24]],
        )
        self.assertEqual(
            [section["kind"] for section in nexto["sections"]],
            ["scalar", "action_history", "entity_token"],
        )
        q_section, history, kv_section = nexto["sections"]
        self.assertEqual(len(q_section["fields"]), 24)
        self.assertTrue(q_section["team_mirror"])
        self.assertEqual(q_section["frame"], "team_mirror")
        self.assertEqual(history["start_offset"], 24)
        self.assertEqual(history["lags"], 1)
        self.assertEqual(kv_section["token_count"], 37)
        self.assertEqual(kv_section["features_per_token"], 24)
        tokens = kv_section["tokens"]
        self.assertEqual(len(tokens), 37)
        self.assertEqual(
            [(row["entity"], row["slot"]) for row in tokens[:3]],
            [("car_slot", 0), ("car_slot", 1), ("ball", 0)],
        )
        pad_slots = [row["slot"] for row in tokens[3:]]
        self.assertEqual(sorted(pad_slots), list(range(34)))
        self.assertTrue(all(row["entity"] == "boost_pad" for row in tokens[3:]))
        self.assertTrue(all(len(row["fields"]) == 24 for row in tokens))
        self.assertEqual(tokens[3]["fields"][5]["slot"], tokens[3]["slot"])
        self.assertEqual(tokens[3]["fields"][5]["property"], "pad_pos_x")
        self.assertEqual(rs.ObsSpec.from_dict(nexto).to_dict(), nexto)

        packed = rs.make_obs_profile("nexto_packed")
        self.assertEqual(
            [output["name"] for output in packed["outputs"]],
            ["q", "kvp"],
        )
        self.assertEqual(
            [output["layout"] for output in packed["outputs"]],
            ["scalar_flat", "scalar_flat"],
        )
        self.assertEqual(
            [output["shape"]["sizes"] for output in packed["outputs"]],
            [[2, 32], [2, 242]],
        )
        self.assertEqual(
            [section["kind"] for section in packed["sections"]],
            ["scalar", "action_history", "scalar", "scalar"],
        )
        packed_q, packed_history = packed["sections"][:2]
        self.assertEqual(packed_q, q_section)
        self.assertEqual(packed_history, history)
        kvp_sections = packed["sections"][2:]
        self.assertEqual(
            [section["start_offset"] for section in kvp_sections],
            [0, 128],
        )
        self.assertEqual(
            [len(section["fields"]) for section in kvp_sections],
            [128, 114],
        )
        self.assertTrue(
            all(section["output_id"] == 1 for section in kvp_sections)
        )
        self.assertTrue(
            all(section["scope"] == "per_player" for section in kvp_sections)
        )
        self.assertTrue(
            all(not section["team_mirror"] for section in kvp_sections)
        )
        self.assertTrue(
            all(section["frame"] == "yaw_local2d" for section in kvp_sections)
        )
        self.assertTrue(
            all(section["anchor"] == "ball" for section in kvp_sections)
        )
        self.assertTrue(
            all(
                len(section["fields"]) <= 128
                for section in kvp_sections
            )
        )
        expected_kvp_fields = []
        for row in tokens[:3]:
            expected_kvp_fields.extend(row["fields"])
        for row in tokens[3:]:
            expected_kvp_fields.extend(
                row["fields"][index] for index in (5, 6, 7, 20, 21)
            )
        packed_kvp_fields = []
        for section in kvp_sections:
            packed_kvp_fields.extend(section["fields"])
        self.assertEqual(len(expected_kvp_fields), 242)
        self.assertEqual(packed_kvp_fields, expected_kvp_fields)
        self.assertEqual(rs.ObsSpec.from_dict(packed).to_dict(), packed)

        reward = rs.make_reward_profile("nexto")
        self.assertEqual(
            [term["kind"] for term in reward["terms"]],
            [
                "goal_event",
                "ball_velocity_to_goal",
                "touch_event",
                "touch_event",
                "boost_pickup",
                "boost_burn_penalty",
                "zone_position",
                "slow_ball_whiff",
            ],
        )
        self.assertEqual(
            [term["modifier_mask"] for term in reward["terms"]],
            [0, 0, 5, 3, 0, 32, 24, 64],
        )
        self.assertEqual(reward["terms"][0]["weight"], 10.0)
        self.assertEqual(reward["terms"][0]["target"], "zero_sum")
        self.assertEqual(reward["terms"][1]["params"][0], 2300.0)
        self.assertEqual(len(reward["terms"][7]["params"]), 8)
        self.assertEqual(rs.RewardSpec.from_dict(reward).to_dict(), reward)
        self.assertEqual(rs.make_reward_profile("zero"), {"terms": []})

        default_reset = rs.make_reset_profile("default")
        self.assertEqual(
            [item["name"] for item in default_reset["scenarios"]],
            ["kickoff", "aerial", "backboard", "slow_ball", "corner"],
        )
        self.assertEqual(
            [item["kind"] for item in default_reset["scenarios"]],
            ["kickoff", "aerial", "backboard", "slow_ball", "corner"],
        )
        self.assertEqual(
            [item["weight"] for item in default_reset["scenarios"]],
            [0.25, 0.25, 0.20, 0.15, 0.15],
        )
        self.assertEqual(default_reset["scenarios"][1]["params"][:2], [0.4, 3750.0])
        self.assertEqual(rs.ResetSpec.from_dict(default_reset).to_dict(), default_reset)
        self.assertEqual(rs.make_reset_profile("none"), {"scenarios": []})

        for name in ("raw_flat", "nexto", "nexto_packed"):
            first = rs.make_obs_profile(name)
            second = rs.make_obs_profile(name)
            self.assertIsNot(first, second)
            self.assertEqual(first, second)
            json.dumps(first)
        with self.assertRaisesRegex(
            ValueError, "expected raw_flat, nexto or nexto_packed"
        ):
            rs.make_obs_profile("missing")
        with self.assertRaises(ValueError):
            rs.make_reward_profile("missing")
        with self.assertRaises(ValueError):
            rs.make_reset_profile("missing")

    def test_docstring_example_builders_roundtrip(self):
        obs = rs.ObsSpec(
            outputs=[
                rs.OutputSpec(
                    name="custom",
                    layout="scalar_flat",
                    shape=rs.OutputDimension(rank=2, sizes=[2, 8]),
                )
            ],
            sections=[
                rs.ScalarBlockSection(
                    output_id=0,
                    start_offset=0,
                    scope="per_player",
                    frame="world",
                    anchor="ball",
                    fields=[
                        rs.ObsField(source="ball", property="ball_pos_x"),
                        rs.ObsField(source="ball", property="ball_pos_y"),
                        rs.ObsField(source="ball", property="ball_pos_z"),
                        rs.ObsField(source="ball", property="ball_vel_x"),
                        rs.ObsField(source="ball", property="ball_vel_y"),
                        rs.ObsField(source="ball", property="ball_vel_z"),
                        rs.ObsField(
                            source="self_car", property="boost", scale=0.01
                        ),
                        rs.ObsField(source="self_car", property="on_ground"),
                    ],
                )
            ],
        )
        reward = rs.RewardSpec(
            terms=[
                rs.RewardTerm(kind="goal_event", target="zero_sum", weight=10.0),
                rs.RewardTerm(kind="touch_event", target="both", weight=1.0),
            ]
        )
        obs_dict = obs.to_dict()
        reward_dict = reward.to_dict()
        self.assertEqual(len(obs_dict["sections"][0]["fields"]), 8)
        self.assertEqual(rs.ObsSpec.from_dict(obs_dict), obs)
        self.assertEqual(rs.RewardSpec.from_dict(reward_dict), reward)
        self.assertEqual(
            rs.ActionSpec(kind="discrete_lookup", rows=16).to_dict(),
            {"kind": "discrete_lookup", "rows": 16},
        )
        json.dumps({"obs_spec": obs_dict, "reward_spec": reward_dict})

    def test_module_is_stdlib_only_and_py_compiles(self):
        script = (
            "import sys; "
            f"sys.path.insert(0, {str(_REPO_ROOT / 'python')!r}); "
            "sys.modules['torch'] = None; "
            "import rl_schema; "
            "print(rl_schema.ActionSpec().to_dict()['kind'])"
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.stdout.strip(), "continuous8")
        with tempfile.TemporaryDirectory() as tmp:
            for relative in ("python/rl_schema.py", "tests/test_rl_schema.py"):
                source = _REPO_ROOT / relative
                cfile = os.path.join(
                    tmp, source.name + "c"
                )
                py_compile.compile(str(source), cfile=cfile, doraise=True)


class ExtensionSchemaTests(unittest.TestCase):
    def _extension(self):
        try:
            import rocketsim_cuda_ext as ext
        except Exception as exc:  # pragma: no cover - GPU build only
            self.skipTest(f"rocketsim_cuda_ext not importable: {exc}")
        return ext

    def test_invalid_custom_specs_fail_before_cuda_initialization(self):
        ext = self._extension()
        bad_cases = [
            (
                {"obs_spec": {"outputs": [], "sections": [], "bogus": 0}},
                "unknown key 'bogus'",
            ),
            (
                {"obs_spec": {"outputs": [], "sections": []}},
                "missing required key 'general_history_words'",
            ),
            (
                {
                    "obs_spec": {
                        "outputs": "not-a-list",
                        "sections": [],
                        "general_history_words": 0,
                    }
                },
                "expected list",
            ),
            (
                {
                    "reward_spec": {
                        "terms": [
                            {
                                "kind": "goal_event",
                                "target": "both",
                                "weight": 10.0,
                                "params": [0.0] * 8,
                                "conditions": [],
                                "modifier_mask": 0,
                                "extra": 1,
                            }
                        ]
                    }
                },
                "unknown key 'extra'",
            ),
            (
                {
                    "reward_spec": {
                        "terms": [
                            {
                                "kind": "goal_event",
                                "target": "both",
                                "weight": True,
                                "params": [0.0] * 8,
                                "conditions": [],
                                "modifier_mask": 0,
                            }
                        ]
                    }
                },
                "expected number",
            ),
            (
                {
                    "reset_spec": {
                        "scenarios": [
                            {
                                "name": "x",
                                "kind": "not_a_reset_kind",
                                "weight": 1.0,
                                "params": [0.0] * 16,
                            }
                        ]
                    }
                },
                "unknown ResetKind",
            ),
            (
                {"action_spec": {"kind": "discrete_lookup", "rows": 4, "bogus": 1}},
                "unknown key 'bogus'",
            ),
            (
                {"action_spec": {"kind": "no_such_action", "rows": 0}},
                "unknown ActionKind",
            ),
            (
                {"action_spec": {"kind": "discrete_lookup", "rows": "4"}},
                "expected int",
            ),
            ({"obs_spec": 123}, "must be a dict or a schema object"),
        ]
        for kwargs, needle in bad_cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(RuntimeError) as ctx:
                    ext.TrainStepper("", 1, **kwargs)
                self.assertIn(needle, str(ctx.exception))

        class BadSchemaObject:
            def to_dict(self):
                return {"terms": [{"extra": 1}]}

        with self.assertRaises(RuntimeError) as ctx:
            ext.TrainStepper("", 1, reward_spec=BadSchemaObject())
        self.assertIn("unknown key 'extra'", str(ctx.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
