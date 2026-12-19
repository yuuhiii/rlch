# Universal RL Training Profile

`python/rl_profile.py` defines one user-specified, serializable training
profile (`TrainingProfile`, version 1) that covers the environment, action
space, observation, reward, reset, PPO/trainer hyperparameters, logging,
checkpointing, custom architecture, data types, and extension data. It is
stdlib-only at import time: torch is imported lazily only when a discrete
action table is materialized, and PyYAML only for YAML.

Related pieces:

* `python/rl_trainer.py` — `RLTrainEnv` (env construction, live weight
  setters, `from_profile`, `apply_profile_runtime`).
* `python/rl_profile_schedule.py` — `ProfileSchedule`, `LiveProfileFile`,
  `apply_update` for scheduled and hot-reloaded live changes.
* `tools/train_nexto_rl.py` — `--profile PATH`, `--profile-dump-json PATH`,
  and `build_policy(profile, args, obs_dim, device)`.
* Schema dictionaries for custom specs: see
  [`RL_HARNESS.md`](RL_HARNESS.md) (§4.2, `python/rl_schema.py`,
  `cuda/rl_binding.h`).

## 1. Canonical shape and defaults

Top-level keys: `version` (must be `1`), `env`, `action`, `observation`,
`reward`, `reset`, `train`, `logging`, `checkpoint`, `extra`, `schedule`,
`data`, `architecture`, `policy`, `data_types`, `custom`. A partial dict is
accepted; missing fields are filled with defaults. Unknown keys/sections are
rejected unless `strict=False` or placed under `extra`.

| Section | Fields (defaults) |
| --- | --- |
| `env` | `soccar_dir` (`"collision_meshes/soccar"`, alias `soccar`), `count` (16, 1..2^31-1), `device_index` (0), `seed` (0, 0..2^32-1), `ticks` (8, 1..255), `max_episode_steps` (900, >=1), `max_steps_since_touch` (225, >=0, 0 disables), `collect_final_obs` (`true` here; note `RLTrainEnv`/`TrainStepper` default is `False`) |
| `action` | `profile` (`"continuous"` or `"discrete"`, aliases `kind`), `table_rows` (0 for continuous; discrete default 27; `rows` alias), `table` (`null`; `table_data`/`action_table` aliases), `tolerances` (`null`) |
| `observation` | `profile` (`"raw_flat"`, `"nexto"`, `"custom"`; default `"nexto"` here, while `RLTrainEnv` defaults to `"raw_flat"`), `obs_spec` (`null`; alias `spec`) |
| `reward` | `profile` (`"nexto"`, `"zero"`, `"custom"`; default `"nexto"`), `reward_spec` (`null`; alias `spec`), `weights` (`null`) |
| `reset` | `profile` (`"default"`, `"none"`, `"custom"`; default `"default"`), `reset_spec` (`null`; alias `spec`), `kickoff_weight` (`null`), `weights` (`null`) |
| `train` | `rollout_steps` 16, `updates` 4, `epochs` 2, `minibatch_size` 128, `hidden` 128 (all ints >=1); `lr` 3e-4 (>0); `gamma` 0.99, `lam` 0.95 (in [0,1]); `clip_eps` 0.2, `vf_coef` 0.5, `ent_coef` 0.01, `grad_clip` 0.5 (>=0); `device_index` 0 |
| `logging` | `enabled` true, `log_dir` null (`path` alias), `interval` 1 (>=1; aliases `every`, `save_every`, `log_interval`), `tensorboard` false, `wandb` false |
| `checkpoint` | `enabled` false, `checkpoint_dir` null (aliases `dir`, `path`), `interval` 0 (>=0; aliases `every`, `save_every`), `keep_last` 1 (>=1), `save_optimizer` true |
| `extra`, `schedule`, `data` | Free-form JSON-compatible mappings/lists/scalars; finite floats only. `schedule.data` are used by the schedule/live helpers |
| `architecture`, `policy` | Construction spec for a user policy/critic factory; canonical `{type, args, kwargs, factory}` (§6) |
| `data_types` | Custom data-type declarations, a dict or list preserved verbatim (§7) |
| `custom` | Free-form custom section; opaque, round-trips, may hold callables in memory (not serializable then) |

Custom specs are only allowed with `profile: "custom"`: a non-null spec with a
built-in profile name is rejected, as is `custom` without a spec. If `profile`
is omitted and a spec is supplied, the profile is inferred as `"custom"`.
Specs may be `rl_schema` dataclasses (`.to_dict()`) or raw dicts; they are
canonicalized through `rl_schema.<Obs|Reward|Reset|Action>Spec.from_dict` and
stored as canonical dicts. Built-in profile strings remain `"raw_flat"`,
`"nexto"`, `"zero"`, `"default"`, `"none"`.

## 2. Full annotated example

JSON has no comments, so the commented source of truth is Python; save it to
canonical JSON/TOML/YAML afterwards. This example starts from the built-in
profiles and overrides the rest.

```python
from python.rl_profile import (
    TrainingProfile, build_policy, data_type_specs, materialize_action_table,
)

profile = TrainingProfile.from_dict({
    "version": 1,
    "env": {
        "soccar_dir": "/content/collision_meshes/soccar",
        "count": 64,              # parallel arenas N
        "device_index": 0,
        "seed": 0,
        "ticks": 8,               # physics ticks per env step, 1..255
        "max_episode_steps": 900,
        "max_steps_since_touch": 225,  # 0 disables the touch timeout
        "collect_final_obs": True,     # pre-reset terminal_obs for GAE bootstrap
    },
    "action": {
        "profile": "continuous",  # or "discrete" (see below)
        "table_rows": 0,          # must be 0 for continuous
        "table": None,            # must be null for continuous
        "tolerances": None,       # null, a scalar, or 8 nonnegative floats
    },
    "observation": {
        # "raw_flat": one [N,2,81] output; "nexto": q [N,2,32] + kv [N,2,37,24]
        "profile": "raw_flat",
        "obs_spec": None,
    },
    "reward": {
        "profile": "nexto",       # "zero" emits zeros but still terminates/truncates
        "reward_spec": None,
        "weights": None,          # optional live override, length = term_count
    },
    "reset": {
        "profile": "default",     # "none" falls back to kickoff
        "reset_spec": None,
        "kickoff_weight": None,   # optional live override, 0..1e6
        "weights": None,          # optional live override, <= 8 entries in 0..1e6
    },
    "train": {
        "rollout_steps": 16,      # T per PPO update
        "updates": 4,
        "epochs": 2,
        "minibatch_size": 128,
        "hidden": 128,            # width of the built-in ActorCritic MLP
        "lr": 3.0e-4,
        "gamma": 0.99,
        "lam": 0.95,
        "clip_eps": 0.2,
        "vf_coef": 0.5,
        "ent_coef": 0.01,
        "grad_clip": 0.5,
        "device_index": 0,
    },
    "logging": {
        "enabled": True, "log_dir": "runs/example", "interval": 1,
        "tensorboard": False, "wandb": False,
    },
    "checkpoint": {
        "enabled": False, "checkpoint_dir": None, "interval": 0,
        "keep_last": 1, "save_optimizer": True,
    },
    "extra": {"note": "extension data is round-tripped"},
    "schedule": {"stages": []},   # normalized stages for ProfileSchedule
    "data": {"notes": "free-form"},
    "architecture": {},           # empty => built-in ActorCritic in the example CLI
    "policy": {},
    "data_types": {"packed_obs_v2": {
        "dtype": "uint8", "bit_width": 8, "byte_order": "little",
        "fields": [{"name": "ball", "offset_bits": 0, "width_bits": 96}],
        "shape": ["count", 2, 76],
    }},
    "custom": {"notes": ["declarations are opaque"]},
})
```

### Built-in Nexto observation

```python
nexto = profile.merge({
    "observation": {"profile": "nexto", "obs_spec": None},
    # nexto is the default observation; explicit form is shown for clarity
})
```

`raw_flat` and `nexto` configs store `obs_spec: null`; the C++ binding
materializes them. Flat policy features via `RLTrainEnv.flatten_obs` are
81 (`raw_flat`) or 920 = 32 + 37*24 (`nexto`, one GPU concat).

### Custom schema specs

```python
from python.rl_schema import (
    ObsField, ObsSpec, OutputDimension, OutputSpec, RewardSpec, RewardTerm,
    ScalarBlockSection, make_obs_profile,
)

custom_obs = ObsSpec(
    outputs=[OutputSpec(name="custom", layout="scalar_flat",
                        shape=OutputDimension(rank=2, sizes=[2, 8]))],
    sections=[ScalarBlockSection(
        output_id=0, start_offset=0, scope="per_player", frame="world",
        anchor="ball", fields=[
            ObsField(source="ball", property="ball_pos_x"),
            ObsField(source="ball", property="ball_pos_y"),
            ObsField(source="ball", property="ball_pos_z"),
            ObsField(source="self_car", property="boost", scale=0.01),
            ObsField(source="self_car", property="on_ground"),
            ObsField(source="self_car", property="has_flip"),
            ObsField(source="ball", property="ball_vel_z"),
            ObsField(source="opponent_car", property="pos_x"),
        ])],
)
custom_reward = {
    "terms": [
        {"kind": "goal_event", "target": "zero_sum", "weight": 10.0,
         "params": [0.0] * 8, "conditions": [], "modifier_mask": 0},
        {"kind": "touch_event", "target": "both", "weight": 1.0,
         "params": [0.0] * 8, "conditions": [],
         "modifier_mask": ["aerial", "direction"]},
    ]
}
custom_reset = {
    "scenarios": [
        {"name": "kickoff", "kind": "kickoff", "weight": 0.5,
         "params": [0.0] * 16},
        {"name": "aerial", "kind": "aerial", "weight": 0.5,
         "params": [0.4, 3750.0] + [0.0] * 14},
    ]
}
custom = profile.merge({
    "observation": {"profile": "custom", "obs_spec": custom_obs},
    "reward": {"profile": "custom", "reward_spec": custom_reward},
    "reset": {"profile": "custom", "reset_spec": custom_reset},
})
# For a spec identical to a built-in, make_obs_profile("raw_flat") returns the
# full canonical dictionary; reward/reset equivalents are make_reward_profile
# and make_reset_profile in python.rl_schema.
```

Canonical spec keys (strict: all required, no unknown keys): `ObsSpec`
`{outputs, sections, general_history_words}`; `OutputSpec` `{name, layout,
shape}` with `shape {rank, sizes}`; `ObsField` `{source, property, slot,
scale, bias, flags}`; scalar section `{kind:"scalar", output_id,
start_offset, scope, team_mirror, frame, anchor, fields}`; entity-token
section `{kind:"entity_token", output_id, token_count, features_per_token,
scope, team_mirror, frame, anchor, tokens:[{entity, slot, fields}]}`;
pad-token section `{kind:"pad_token", output_id, pad_order (34-int
permutation), feature_count, layout, scope}`; action-history section
`{kind:"action_history", output_id, start_offset, lags, action_width,
scope, reset_on_done}`. `RewardSpec` `{terms}` with each term `{kind,
target, weight, params (8 numbers), conditions:[{kind, threshold}],
modifier_mask}`. `ResetSpec` `{scenarios}` with each scenario `{name, kind,
weight, params (16 numbers)}`. Enum names accept snake_case, C++ enumerator
(with/without `k`) or integer; masks accept ints or flag-name lists; section
aliases `scalar_block`, `entity`, `pad`, `history` and `*_section` are
accepted. See [`RL_HARNESS.md`](RL_HARNESS.md) for the vocabulary and
lowering/validation rules.

### Discrete action table

```python
discrete = profile.merge({
    "action": {
        "profile": "discrete",
        "table_rows": 8,
        "table": [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0, 0.25, 0.0, 0.0, 0.0, 1.0],
            [-0.5, -1.0, 0.2, -0.3, 0.0, 1.0, 1.0, 0.0],
        ],
        "tolerances": [0.05] * 8,
    },
})
```

Table format: 1..512 rows, each exactly 8 finite floats in channel order
`[throttle, steer, pitch, yaw, roll, jump, boost, handbrake]`. If `table` is
given and `table_rows` omitted it is inferred; if both are given they must
agree. With `profile: "discrete"` and no table, `table_rows` may be just a
count (default 27): `materialize_action_table(profile, device=None,
torch_module=None)` then generates the deterministic bounded table used by
`tools/bench_rl_colab.py` (`_generated_action_rows`). It returns `None` for
continuous and otherwise a contiguous float32 torch tensor `[rows, 8]` on the
requested device (default CPU), importing torch lazily. At runtime the
extension requires `action_table` to be a **CUDA** contiguous float32
`[rows, 8]` tensor with rows matching `action_spec.rows`, and actions are
contiguous CUDA int32 or int64 `[N, 2]` row indices (out-of-range indices on
GPU decode to zero controls). `table`/`tolerances` are stored in the profile,
not consumed by the CUDA binding beyond materializing `table`.

### Saving

```python
profile.save("profiles/example.json")           # suffix-inferred
profile.save("profiles/example.toml")
profile.save("profiles/example.yaml")           # needs PyYAML
profile.save("profiles/example.out", format="json")
```

## 3. Conversion, loading, saving, merging

| Operation | API / behavior |
| --- | --- |
| Dict | `TrainingProfile.from_dict(data, strict=True)` (partial dict, `TrainingProfile`, or dataclass via `asdict`); `to_dict(strict=True)` returns a deep-copied canonical dict with all defaults/keys; `validate(strict=True)` |
| Dataclass | `from_dataclass(obj)` accepts any dataclass with profile fields; `to_dataclass()` returns an independent validated copy |
| JSON | `to_json(indent=2)` / `from_json(text, strict=True)`; stdlib; `allow_nan=False`; `ensure_ascii=False`; accepts `str`/`bytes`; malformed input raises `ProfileFormatError` |
| TOML | `to_toml()` / `from_toml(text, strict=True)`; reading uses Python 3.11+ `tomllib` (older Python raises `ImportError`); writing is a small stdlib emitter |
| YAML | `to_yaml()` / `from_yaml(text, strict=True)`; requires optional PyYAML (`pip install pyyaml`), otherwise `ImportError`; uses `safe_dump`/`safe_load`; an empty document raises `ProfileFormatError` |
| Files | `save(path, format=None)` returns the `Path`, creates parent dirs, writes UTF-8 with LF. `from_file(path, format=None, strict=True)` (alias `TrainingProfile.load = from_file`). Format is inferred from `.json`/`.toml`/`.yaml`/`.yml` (case-insensitive) unless `format=` is given; unknown/missing suffix or unsupported format raises `ProfileFormatError` |
| Merge | `base.merge(overrides, strict=True)` returns a new validated profile without mutating `base`; `overrides` is a `TrainingProfile` or partial dict. Nested dicts merge recursively; scalars and **lists replace** the old value. Deep-copied values. Switching `action.profile` to `"discrete"` with no table fields sets `table_rows` to 27 when the base was continuous; switching to continuous resets `table_rows` to 0 |

Format caveats:

* **JSON** is the reference format and supports every serializable field.
* **TOML cannot represent null.** The emitter omits `None` values in ordinary
  tables (so optional null sections/keys are absent and restored by defaults
  on load), but raises `ProfileFormatError` for nulls inside `extra`,
  `schedule`, or `data` (including inside lists). TOML integers must fit
  signed 64-bit; non-finite floats are rejected.
* **YAML** requires PyYAML; loading uses `safe_load`, so only safe plain data
  round-trips. The example CLI advertises JSON/TOML for `--profile`; use JSON
  or TOML there for the supported path.
* **Callables are runtime-only.** `to_json`, `to_toml`, `to_yaml`, `save` and
  `_ensure_serializable` reject any Python callable (including in
  `architecture`/`policy` `type` or `kwargs`, or `custom`) with
  `ProfileFormatError` telling you to use an import-path string such as
  `"my_pkg.module:MyNet"`. Use import paths in files; in-memory profiles may
  hold callables and `to_dict()` preserves them.
* Unknown keys: `strict=True` rejects them at top level and in `env`,
  `action`, `observation`, `reward`, `reset`, `train`, `logging`,
  `checkpoint`; `strict=False` stores unknown top-level sections/keys under
  `extra` (namespaced by section name) and refuses duplicate namespaces.
  `extra`, `schedule`, `data`, `data_types`, `custom` are free-form and never
  interpreted beyond JSON-compatible value checks (finite floats; tuples
  become lists; `custom` also accepts callables in memory).

## 4. Building environments

```python
from python.rl_profile import TrainingProfile, train_stepper_kwargs, trainer_kwargs, train_args
from python.rl_trainer import RLTrainEnv

profile = TrainingProfile.from_file("profiles/example.json")

# Preferred wrapper path (profile may be TrainingProfile, dict, or duck-typed):
env = RLTrainEnv.from_profile(profile)
# Explicit keyword overrides take precedence over profile values:
env = RLTrainEnv.from_profile(profile, count=32, seed=7, device_index=0)
# Equivalent constructor form:
env = RLTrainEnv(profile=profile)

# Exact kwargs for the extension / wrapper:
kw = train_stepper_kwargs(profile, action_table=None)   # == trainer_kwargs(profile)
env = RLTrainEnv(**kw)
```

`train_stepper_kwargs(profile, action_table=None)` returns exactly the 17
`TrainStepper`/`RLTrainEnv` keyword names: `soccar_dir`, `count`,
`device_index`, `seed`, `obs_profile`, `reward_profile`, `reset_profile`,
`action_profile`, `action_table`, `ticks`, `max_episode_steps`,
`max_steps_since_touch`, `collect_final_obs`, `obs_spec`, `reward_spec`,
`reset_spec`, `action_spec`. Custom observation/reward/reset specs are passed
as canonical dicts with their matching `*_profile` set to a valid built-in
placeholder that the binding ignores because the spec is non-None.
`action_spec` is always emitted: `{"kind":"continuous8","rows":0}` for
continuous (requires `action_table=None`) or `{"kind":"discrete_lookup",
"rows":table_rows}` for discrete. For discrete, an explicit `action_table=`
argument is passed through unchanged; otherwise `materialize_action_table`
produces a CPU tensor (move/copy it to CUDA before handing it to the CUDA
extension, or pass `action_table=cuda_table`). `RLTrainEnv.from_profile`
accepts extra constructor-name overrides; nested list tables are materialized
with `torch.as_tensor(..., dtype=torch.float32)` and tensors are forwarded
as-is.

`train_args(profile, out_dir=None)` maps the profile to a `TrainArgs`
namespace compatible with `tools/train_nexto_rl.py:train` (attributes and
`args["lr"]`-style access). It raises `ProfileValidationError` if
`observation`, `reward`, or `reset` uses `profile: "custom"` because the
legacy CLI cannot represent custom specs directly.

### Example CLI (`tools/train_nexto_rl.py`)

```bash
python tools/train_nexto_rl.py --profile profiles/example.json \
    --soccar /content/collision_meshes/soccar
python tools/train_nexto_rl.py --profile profiles/example.json --smoke \
    --profile-dump-json /tmp/effective.json
```

`--profile PATH` loads a JSON/TOML (or YAML if PyYAML is installed) profile
and supplies defaults for flags not passed explicitly; explicit CLI flags
override profile values. `--profile-dump-json PATH` writes the effective
profile after CLI overrides. When a profile is supplied, `train()` builds the
env with `RLTrainEnv.from_profile(profile_obj, ...)` plus the effective CLI
values and calls `env.apply_profile_runtime(profile_obj)` for live weights.
Without a profile the CLI behaves as before (continuous actions only).

## 5. Live customization during training

Only these profile fields are live:

* `reward.weights` → `env.set_reward_weights(weights)`
* `reset.weights` → `env.set_reset_weights(weights=...)`
* `reset.kickoff_weight` → `env.set_reset_weights(kickoff_weight=...)`

`RLTrainEnv.set_reward_weights(weights)` requires an iterable of exactly
`reward_weights()["term_count"]` finite float32-range numbers; negative and
zero weights are allowed. `RLTrainEnv.set_reset_weights(kickoff_weight=None,
weights=None)` accepts finite nonnegative values up to `1e6`: optional
`kickoff_weight`, optional iterable of at most 8 weights (updates
`params.weights[0..len-1]`, leaves trailing entries untouched). A
Kickoff-kind scenario slot ignores its `weights` entry and uses
`kickoff_weight` (the effective weight for every Kickoff slot; the built-in
default profile has a Kickoff slot 0 and five weighted scenarios total).
Both setters validate everything before modifying anything, copy the updated
POD asynchronously on the current stream, and are picked up by already
captured CUDA graphs without recapture. **Do not call them inside an active
CUDA stream capture.** Reward/reset getters: `reward_weights()` returns
`{"term_count": int, "weights": [...]}`; `reset_weights()` returns
`{"kickoff_weight": float, "weights": [8 floats]}`.

Profile-level helpers:

```python
p = TrainingProfile.from_file("profiles/example.json")
p.apply_runtime(env, reward_weights=[10.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
                reset_weights=[0.3, 0.3, 0.2], kickoff_weight=0.2)
# validates all values first (same ranges as profile), calls
# env.set_reward_weights / env.set_reset_weights only for non-None args,
# then updates p's live fields; returns p. Setter errors propagate. Before any
# setter runs the profile is unchanged; if a later setter raises, the update
# may be partial on env, and p is not updated.
p.runtime_overrides        # {"reward_weights": ..., "reset_weights": ..., "kickoff_weight": ...}
                          # deep copies; None = not specified in profile

live_kwargs, needs_rebuild = p.split_live_update(new_profile_or_partial_dict)
if needs_rebuild:
    env = RLTrainEnv.from_profile(merged)   # rebuild required
p.apply_runtime(env, **live_kwargs)         # only changed, non-None live fields
p.rebuild_required(other_profile)           # True iff structural difference
```

`split_live_update` never mutates either profile. A `TrainingProfile`
argument is compared as-is; a partial dict is merged over `self` (same rules
as `merge`). `live_kwargs` uses keys `reward_weights`, `reset_weights`,
`kickoff_weight` and only includes values that are non-None and changed.
`rebuild_required`/`needs_rebuild` ignores exactly the three live fields;
**anything else requires rebuilding the environment/trainer**: env settings
(including `ticks`, `count`, limits, `collect_final_obs`), action profile/table
and `action_spec`, `observation.profile`/`obs_spec`, `reward.profile`/
`reward_spec` (term kinds, targets, params, thresholds, conditions, masks)
and `reset.profile`/`reset_spec` (scenario kinds/ranges/probabilities),
`train.*` hyperparameters, `logging.*`, `checkpoint.*`, `architecture`,
`policy`, `data_types`, `custom`, `extra`, `schedule`, `data`, `version`, and
even zero-valued reward weight overrides count as structural changes (the
live field itself is ignored only when unchanged/unspecified). `reward.weights`
and `reset.*` stored in a profile are declarations for applying to a fresh
env via `apply_profile_runtime`; they are not auto-applied by
`train_stepper_kwargs`.

`RLTrainEnv.apply_profile_runtime(updates_or_profile=None,
reward_weights=None, reset_weights=None, kickoff_weight=None)` extracts live
values from a profile/mapping (via `split_live_update`, `runtime_kwargs`/
attributes or aliases), explicit keywords override, and applies only live
weights through the stepper setters. If the source indicates a structural
change (`rebuild_required` and aliases), it raises `ValueError` **before** any
stepper call. On success returns `{"updated": [...], "rebuild_required":
False, "rebuilt": False, "reward_weights": <getter dict or None>,
"reset_weights": <getter dict or None>, "kickoff_weight": ..., "weights":
...}`.

### Schedules and hot reload (`python/rl_profile_schedule.py`)

```python
from python.rl_profile_schedule import (
    ProfileSchedule, LiveProfileFile, RebuildRequired, apply_update,
)

p = TrainingProfile.from_file("profiles/example.json").merge({
    "schedule": {"stages": [
        {"at_update": 0, "name": "warmup", "lr": 1e-4, "reward_scale": 0.5,
         "reward_weights": [10.0, 1.0]},
        {"at_update": 5, "lr": 3e-4, "gamma": 0.995,
         "reset": {"kickoff_weight": 0.1, "weights": [0.1, 0.3, 0.25, 0.2, 0.15]}},
    ]}
})
sched = ProfileSchedule.from_profile(p)       # or ProfileSchedule(path/list/dict)
info = apply_update(env, update_index, live_file="profiles/live.json",
                    schedule=sched)
# info["hyperparams"] holds suggestions; info["live"], info["schedule"], ...
```

* `ProfileSchedule` accepts a stages list, a profile (or dict) with
  `schedule`/`stages`, a JSON/TOML file, or a `TrainingProfile`. Stages are
  validated (unknown keys rejected) and stably sorted by `at_update` (required
  int >= 0). Allowed stage keys: `at_update`, `name`, `reward_weights`,
  `reset` (`{kickoff_weight?, weights?}`), and trainer hyperparameter
  suggestions `reward_scale`, `lr`, `gamma`, `lam`. `apply(env,
  current_update)` applies stages with `last_applied < at_update <=
  current_update` in order after validating reward weight length against the
  env and reset weight length; on failure it restores the env snapshot and
  raises `StageValidationError`. It is monotonic/idempotent: regressing or
  repeating an index returns status `"unchanged"`. Only environment-live
  weights are applied to env; hyperparameters are returned in
  `info["hyperparams"]` for the caller to apply, never written to env.
  Helpers: `.stages`, `.last_applied`, `.last_update`, `.reset()`,
  `.updates_due(n)`, `.pending_updates(n)`, `.cumulative_override(n)`.
* `LiveProfileFile(path)` watches a JSON/TOML profile (suffix parsed or via
  `TrainingProfile.from_file`). Initialization raises `ProfileFileError` for
  unreadable/malformed files. `poll(env)` returns `None` when content is
  unchanged (content hash; touching mtime alone does not reload), an info
  dict with `status: "updated"`, `changed`, `applied`, `changes`,
  `profile`/`snapshot`, `mtime`, `last_mtime`, and the applied
  `reward_weights`/`reset_weights`/`kickoff_weight` when only live weights
  changed. A structural change raises `RebuildRequired` (attributes `reason`,
  `changes`) **without mutating env or the accepted snapshot**. Malformed or
  invalid files raise `ProfileFileError` preserving the snapshot. Live updates
  that fail validation/application raise `StageValidationError` and leave env
  and snapshot unchanged. Properties/methods: `.profile
  .current_profile/.snapshot()`, `.profile_obj`, `.last_mtime`,
  `.last_mtime_ns`.
* `apply_update(env, update_index, live_file=None, schedule=None)` accepts
  path/object forms, polls the live file first, applies due schedule stages,
  and returns `{hyperparams, status, changed, applied, live_applied, schedule,
  live, last_applied, update_index}`. Exceptions propagate; `RebuildRequired`
  should trigger rebuilding the env from the new profile, then a fresh
  `apply_profile_runtime`/`LiveProfileFile.poll` for any live values.

## 6. Custom architecture, policy, and critic

`architecture` and `policy` both accept an import path string, a callable, or
a spec dict. They are canonicalized to `{type, args, kwargs, factory}`:
string shorthand or callable → `{"type": <str|callable>, "args": [], "kwargs":
{}, "factory": True}`; dict keys `type` (aliases `target`, `path`, `import`,
`class`, `cls`, `object`, `entrypoint`), `args` (list, default `[]`), `kwargs`
(dict, default `{}`; aliases `parameters`, `options`), `factory` (bool,
default `True`). `type` is required for a non-empty dict. Unknown or duplicate
keys are rejected. In files `type` and nested kwargs must be JSON/TOML/YAML
data (use import-path strings, not callables); in memory callables are
accepted and preserved by `to_dict()` but serialization raises
`ProfileFormatError`.

```json
{
  "architecture": {
    "type": "my_pkg.models:make_actor_critic",
    "args": [],
    "kwargs": {"hidden": 256, "reward_scale": 1.0},
    "factory": true
  },
  "policy": {}
}
```

```python
from python.rl_profile import resolve_object, build_policy, ProfileResolutionError

resolve_object("my_pkg.models:make_actor_critic")   # module:attr, attr may be dotted
resolve_object("my_pkg.models.make_actor_critic")   # module.Attribute convenience
resolve_object(my_callable)                         # callables returned unchanged
resolve_object({"type": "my_pkg.models:TinyPolicy"})# resolves spec["type"] only

p = TrainingProfile.from_file("profiles/example.json")
model = build_policy(p, obs_shapes=env.obs_shapes, action_shape=(8,))
```

* `resolve_object(spec)` returns callables unchanged, resolves a mapping's
  `type`, and resolves strings as `"package.module:Attribute"` (preferred,
  dotted attribute path allowed after `:`) or `"package.module.Attribute"`
  (split at last dot). Empty/invalid path raises `ProfileValidationError`;
  import/attribute failures raise `ProfileResolutionError` (subclass of both
  `ProfileValidationError` and `ImportError`); non-str/callable/mapping raises
  `TypeError`. `resolve_object` does not apply `args`/`kwargs`/`factory`.
* `build_policy(profile, obs_shapes, action_shape=None, extra=None)` reads
  `profile.architecture` or `profile.policy`; if both are non-empty and
  differ, or if neither is specified, it raises `ProfileValidationError`.
  With `factory=True` (default) the resolved callable goes through
  `construct_policy(target, args, kwargs, obs_shapes, action_shape, extra)`:
  `obs_shapes` and `action_shape` are injected when the signature accepts
  them (by name or `**kwargs`), each `extra` entry only when the signature
  names it, and explicit `kwargs` always win. With `factory=False` the
  resolved object (e.g. a registered singleton, referenced by import path) is
  returned unchanged and must not carry `args`/`kwargs`. Resolution/type
  errors raise `ProfileValidationError`/`ProfileResolutionError`; exceptions
  from the factory call are wrapped as `ProfileResolutionError`.
  `has_policy_spec(profile)` reports whether either key is set.
* The example CLI uses the same contract: its `build_policy(profile, args,
  obs_dim, device, obs_shapes=..., action_space=...)` delegates to
  `rl_profile.build_policy` for TrainingProfile/mapping profiles (duck-typed
  profiles are resolved locally from `architecture`/`policy` or a
  `get_policy_factory`/`policy_factory`/`build_policy` attribute, then
  invoked through `construct_policy`). Without a spec it builds
  `ActorCritic(obs_dim, action_dim, hidden, discrete)`. `extra` carries
  `obs_dim` (flattened width), `action_dim`, `action_width` (8),
  `action_spec` (`{"kind", "shape", "num_actions"}`), `discrete`, `hidden`,
  `device`, `args`, `profile`, profile metadata (`data_types`, `dtypes`,
  `metadata`) and resolved hooks. `action_shape` is `(8,)` for continuous
  controls and `(rows,)` for a discrete lookup table. `nn.Module` results are
  moved to `device`.
* Trainer policy interface: `model.value(obs)` plus either
  `model.distribution(obs)` (a `Normal` over pre-tanh controls, or a
  `Categorical` over table rows) or `act(obs) -> (stored, logp)` and
  `evaluate_actions(obs, stored) -> (logp, entropy)`. `stored` is the pre-tanh
  `[B, 8]` sample or the int64 `[B]` row index. `obs` is one row per agent:
  the flattened `[N*P, F]` (all outputs in `obs_names` order, shared outputs
  repeated per seat), or, when the model sets `accepts_dict_obs = True`, a
  dict `name -> [N*P, ...]` built from `env.obs` with shared outputs
  repeated per seat (rollout buffers then keep each output at its native
  shape). There is no separate critic slot in the profile: return a
  composite actor-critic from one factory, or store extra critic
  configuration under `extra`/`custom` and interpret it in your factory.
* Observation/action adapters: the example CLI looks for callable hooks
  under profile hooks/extras named `obs_adapter`/`adapt_obs`/`obs_hook`/
  `obs_transform`/`prepare_obs`, `action_adapter`/`adapt_action`/
  `action_hook`/`action_transform`/`postprocess_action`/`decode_action`, and
  `action_sampler`/`sample_actions`/`action_sampler_hook`; strings are
  resolved through `python.rl_trainer.resolve_profile_object` (callable or
  `module:attr`/`module.attr`, resolved lazily). The first two are applied in
  the example rollout (`obs_adapter(feat)` on the flattened `[N, P, F]` or
  the output dict for dict-native models, `action_adapter(controls)` on the
  float32 `[N, P, 8]` or int64 `[N, P]` actions); `action_sampler(dist)`
  replaces `dist.sample()` and must return the stored action. `resolve_profile_object(profile, spec)` in
  `python.rl_trainer` resolves string specs (offering them to
  `profile.resolve_object` if present, else importing), and returns
  callables/mappings unchanged. To use
  a fully custom trainer beyond the default MLP, call `build_policy` (or your
  own factory) and write your own update loop against `RLTrainEnv`.

## 7. Custom data types and custom section

`data_types` is a dict or list of JSON-compatible declarations; `custom` is a
free-form custom section (typically a dict) for anything else. Both are
preserved through `from_dict`, `merge`, JSON/TOML/YAML round-trips and
`to_dict()`. No interpretation, validation of dtype names, or coercion is
applied to the declarations.

```python
p = TrainingProfile.from_dict({
    "data_types": {
        "packed_obs_v2": {
            "dtype": "uint8", "bit_width": 8, "byte_order": "little",
            "fields": [
                {"name": "ball", "offset_bits": 0, "width_bits": 96},
                {"name": "self_car", "offset_bits": 96, "width_bits": 512},
            ],
            "shape": ["count", 2, 76],
        },
        "tiny_mask": {"format": "bitfield", "bits": 5,
                      "fields": {"jump": 0, "boost": 1}},
    },
    "custom": {
        "registered_types": {"packed": "my_pkg.dtypes:PackedObs"},
        "notes": ["preserved", 3, 1.5, True],
    },
})
declarations = data_type_specs(p)   # deep copy; mutate freely
```

`data_type_specs(profile)` returns a fresh deep copy of `profile.data_types`;
if `data_types` is empty and `custom` is a dict containing `"data_types"`,
that value is returned instead. `data_types` must be a dict or list (other
types raise `TypeError`) with finite numbers only; `custom` values must be
JSON-compatible (or callables in memory, which then fail serialization).
`tools/train_nexto_rl.py` forwards `data_types`/`dtypes`/`metadata` from the
profile to a custom policy factory that accepts those keyword names, and
available as `args.profile_metadata`. To connect a real custom dtype, write
your own converter in a policy/obs adapter hook using `data_type_specs(p)`;
the RL environment/CUDA kernels only produce the built-in float32 obs/reward
tensors described in [`RL_HARNESS.md`](RL_HARNESS.md).

## 8. Validation and errors

* `ProfileValidationError(ValueError)` — invalid profile value/key (schema
  path-prefixed messages like `env.count`, `reward.weights[0]`,
  `observation.obs_spec`), unknown profile/section keys in strict mode, bad
  custom specs, invalid live weights, `resolve_object` empty/malformed path,
  incompatible architecture/policy, `train_args` rejecting custom specs.
* `TypeError` — wrong Python type (bool where int expected, wrong container
  type, non-number where float expected, bool float). Profile range checks:
  ints are range-checked; floats must be finite; bools are never numbers.
* `ProfileFormatError(ValueError)` — serialization/parse failures: malformed
  JSON/TOML/YAML, empty YAML, unknown file suffix/format, TOML nulls/overflow,
  callables in serializable profiles, action table materialization errors.
* `ProfileResolutionError(ProfileValidationError, ImportError)` — missing
  module/attribute/import path or factory construction failure.
* Extension validation at construction: specs are strict dicts with all
  required keys (unknown/missing keys, wrong types, unknown enums raise);
  host `validate_*`/lowering checks names, shapes, overlaps, source/property
  categories, scope/frame compatibility, pad permutations, finite values,
  capacity limits, reward modifier combinations and parameter bounds, reset
  ranges. Built-in `*_profile` strings are checked by the binding
  (`unknown obs_profile ...`), and ticks must be in `[1,255]`; the binding
  raises `RuntimeError`/`ValueError` (pybind/TORCH_CHECK) for these
  construction errors. `action_table` must be CUDA contiguous float32
  `[rows,8]` with 1..512 rows matching `action_spec.rows`; continuous actions
  require `action_table=None`.
* Schedule module: `ScheduleError(ValueError)` base with
  `StageValidationError`, `ProfileFileError`, `RebuildRequired` subclasses;
  invalid stage values/keys/lengths, bad update indexes, malformed live files
  and structural live changes all reject without silently mutating state (see
  §5 for rollback/reload details).
* `reward.weights` profile validation only requires a list of finite numbers
  within ±max float32; the environment enforces exact length `term_count` and
  configuration validity on `set_reward_weights`. `reset.weights` profile
  validation allows at most 8 entries in `[0, 1e6]`; `kickoff_weight` in
  `[0, 1e6]`.

## 9. Tests

Run from the worktree root (CPU-only for profile logic; no GPU needed):

```bash
python tests/test_rl_profile.py
python tests/test_rl_trainer.py
python tests/test_rl_profile_schedule.py   # schedule / hot-reload helpers
```

At the time of writing `python tests/test_rl_profile.py` ran 20 tests passing
(including JSON/TOML/YAML for YAML when available, merge, validation,
`train_stepper_kwargs`/`train_args`, `apply_runtime`/`split_live_update`,
action-table materialization, custom policy resolution/factory,
`data_types`/`custom`, and serialization rejection of callables). For GPU
verification of the extension itself use `tools/verify_rl_colab.py` as
described in [`RL_HARNESS.md`](RL_HARNESS.md); custom profile fields stored in
`logging`, `checkpoint`, `extra`, `schedule`, `data`, `architecture`, and
`data_types` are not consumed by the CUDA binding or the example PPO loop
(except as noted above for the CLI factory/adapters).
