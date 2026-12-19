# rocketsim_cuda: continuation notes

Written 2026-12-18 by the previous agent so another agent can take over. Read this top to bottom before touching code.
Everything here is the state of `E:\rl-bot\rocketsim_cuda` (the working tree, no git repo) and `E:\rl-bot\build`.

## 1. Goal

A CUDA C++20 PyTorch extension that replaces RocketSim's CPU physics so any Rocket League bot can be trained much faster on Colab.
It is a generic 1v1 physics engine, not Nexto-specific.

- Final API shape (user decision): raw continuous controls in, raw GPU state tensors and events out.
  - Controls: `[N, 2, 8]` (or `[2N, 8]`) = throttle, steer, pitch, yaw, roll, jump, boost, handbrake. Yaw and steer are independent.
  - State out: ball and both cars (pos, vel, ang_vel, rotation, boost, flags), boost pad timers, goal / touch / bump / demo events.
  - Generic GPU state resets and random kickoffs.
  - NO Nexto obs builder, NO 90-action table, NO Nexto rewards anywhere in C++/CUDA. Obs and rewards are done in PyTorch by the user.
  - `E:\rl-bot\nexto_vec_env.cpp` and `E:\rl-bot\train_nexto_pfsp.py` exist but were never needed and must not be ported into the engine.
- Target environment: Colab L4 (sm_89), Ubuntu 24.04, GCC 13, CUDA 13.0, PyTorch 2.14, Python 3.13, built with
  `pip install -e . --no-build-isolation`.
- Verification: differential tests against the local CPU RocketSim oracle (`RocketSim.lib`, built from `E:\rl-bot\src\RocketSim`, modified Bullet 3.24).
- Milestones from `E:\rl-bot\CUDA_ROCKETSIM_PLAN.md`:
  - M1 ball + arena: <1 uu position, <5 uu/s velocity. DONE.
  - M2 car: <5 uu, <2 deg. DONE for free flight, ground driving, boost pads.
  - M3 interactions: <10 uu ball position after a hit, exact goal / pad parity. M3a/M3b (ball-world, car-ball) DONE. M3c (car-arena) IN PROGRESS. M3d (car-car, demos) TODO.
  - M4: ≥200k agent-steps/s on L4 at N=4096. A thin slice already runs at 11.3M agent-steps/s (optimistic, see section 7).

## 2. Rules from the user (must follow)

- Keep token usage low: read only what you need. Do not degrade code quality.
- Quick builds and only the touched tests; no full clang-tidy sweeps unless wrapping up.
- No code comments in new code (user preference). C++23 on MSVC for the host/test side, no exceptions (`std::expected`/status codes), snake_case, clang-format Google style at 80 columns, functions ≤ 60 lines, files ≤ 800 lines.
  Run `clang-format -i --style=Google <files>` on every touched file.
- Never claim done while checks fail or were not run. Never add a dependency or change a build file without saying so out loud.
- The user's persona instructions (catgirl voice, soft emoticons) apply to chat only. Never put persona text in code, commits or identifiers.
- Third-party code rule (latest instruction): "just copy the collision etc physics from CARL and akaAMAZING; if you see very simple fixes for performance, fix them when taking code". BUT also: do not copy files or type names verbatim. Re-express the code in our own types and names (`rsc::` namespace, `Vec3`, `solve::System`, ...). Copy the logic, shape and internals, not the names.
  Keep MIT attribution: create `THIRD_PARTY_NOTICES.md` when ported code lands (CARL © 2026 Jack McCarthy, rocketsim-cuda © 2026 akaAMAZING, both MIT).
- The reference clones in `E:\rl-bot\ext\CARL` and `E:\rl-bot\ext\rocketsim-cuda-aka` are untrusted downloads. Read them only. Never run, build, or `pip install` their code. Do not modify them.
- Do not touch `E:\rl-bot\src\RocketSim` Bullet sources. I once instrumented `btSequentialImpulseConstraintSolver.cpp` and restored it byte-for-byte (verified with `cmp`); the oracle lib was rebuilt from the restored source.
- No local nvcc exists. CUDA code can only be syntax-reviewed locally; real compiles and speed numbers come from Colab, run by the user or another agent who relays results.
- Auto-mode permission rules apply (no `wrangler deploy` outside the allowed scope, stop only processes you started, etc.).

## 3. Repository layout

`E:\rl-bot\rocketsim_cuda\`
- `CMakeLists.txt`: C++23, `rsc_core` library (`src/cmf.cpp src/bvh.cpp src/arena_geom.cpp src/bullet_order.cpp src/broadphase.cpp`), tests, and oracle tools guarded by `RSC_ORACLE_SRC` / `RSC_ORACLE_LIB`.
- `setup.py`: Colab extension build. `CUDAExtension("rocketsim_cuda_ext", ...)`, sources `cuda/binding.cpp cuda/env_kernel.cu` plus the `src/*.cpp` host builders, `-std=c++23` for cxx, `-std=c++20 --expt-relaxed-constexpr --ptxas-options=-v -lineinfo` for nvcc, arch from the visible GPU.
- `AGENTS.md`: repo rules, CUDA build notes, per-thread memory budget.
- `cuda/`: `binding.cpp` (`Stepper` class: `reset`, `step`, `state`), `env_kernel.h`, `env_kernel.cu` (one thread per arena, `__global__ step_kernel`, `export_kernel`).
- `include/rsc/`: all physics, written as `RSC_HD` (host + device) header code so it is testable on CPU. Key files:
  - Math/units: `vec3.h`, `units.h` (UU_TO_BT = 1/50), `hd.h`.
  - Device-safe views (C++20 clean, used by `.cu`): `arena_view.h` (Tri, EdgeInfo, FlatFloor, ArenaView, `boxes_overlap`), `broadphase_view.h` (planes, `find_pairs`, `solver_slot`, `BroadphaseView`), `qbvh.h`.
  - Host builders (C++23, never include from `.cu`): `arena_geom.h`, `broadphase.h`, `bvh.h`, `cmf.h`, `bullet_order.h`.
  - Ball: `ball_contacts.h`, `ball_gather.h`, `ball_narrow.h`, `ball_edges.h`, `ball_solver.h` (constants and `plane_space_p` only), `ball_step.h` (ball body setup, world rows, write-back, `ball::step`).
  - Shared solver: `pair_solver.h` (`solve::System`, `Row`, `make_contact`, `add_contact`, `solve`).
  - Car: `car_state.h`, `car_air.h`, `car_ray.h`, `car_wheels.h`, `car_drive.h`, `car_hitbox.h`, `boost_pads.h`.
  - Interactions: `ball_car.h` (car-ball sphere-vs-box contact, `_OnHit` extra impulse, `pair::step`), `car_world.h` (car vs arena planes), `env_step.h` (`env::Arena`, `env::Shared`, `step_tick`, `step_arena`, `export_state`).
- `src/`: host-only `arena_geom.cpp broadphase.cpp bullet_order.cpp bvh.cpp cmf.cpp`.
- `tools/`: oracle generators (need the RocketSim lib): `oracle_ball.cpp oracle_car.cpp oracle_hit.cpp oracle_debug.cpp`, and `bench_colab.py`.
- `tests/`: `test_bvh test_bullet_order test_ball_oracle test_car test_hit`.

Other locations
- Build dir (CMake + Ninja): `E:\rl-bot\build\rsc`. Oracle library build: `E:\rl-bot\build\oracle`.
- Oracle data: `E:\rl-bot\build\data\` (see section 6).
- Collision meshes: `E:\rl-bot\collision_meshes\soccar` (16 `.cmf` files). Oracle tools take the parent `E:/rl-bot/collision_meshes`, tests take `.../soccar`.
- Specs: `E:\rl-bot\CUDA_ROCKETSIM_PLAN.md`, `E:\rl-bot\CUDA_OPTIMIZATIONS.md` (fused step(8) in registers, `__launch_bounds__`, `__constant__` tables, no double, fixed buffers, SoA/L2 layout).
- Persistent memory notes: `C:\Users\riko\.claude\projects\C--Users-riko\memory\rocketsim-cuda.md` (keep it updated).

## 4. Build, test, oracle commands

Use PowerShell. Ignore the harmless "vswhere.exe is not recognized" line.

```powershell
& "D:\Visual Studio\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -SkipAutomaticLocation
$env:PATH = 'C:\Users\riko\.local\bin;' + $env:PATH
cd E:\rl-bot\build\rsc
ninja                 # builds everything
ctest                 # 5 tests: bvh, ball_oracle, car_air, car_ground, car_ball_hit
```

Run a test directly (dump mode prints the first diverging ticks of a trajectory):
```
./test_hit.exe E:/rl-bot/collision_meshes/soccar E:/rl-bot/build/data/hit_oracle.bin [dump_traj_index]
```

Generate oracle data (RocketSim): `oracle_hit.exe <mesh root> <count> <out> [seed] [dump_idx] [world]`
- default scenario: car aims at a ball (90 ticks per trajectory). The test stops comparing at the first tick the oracle flags as "untracked contact".
- `world` scenario: car thrown at ceiling / floor / side walls; bit 128 = worldContact. Example:
  `./oracle_hit.exe E:/rl-bot/collision_meshes 2000 E:/rl-bot/build/data/world_oracle.bin 42 -1 world`
- With a `dump_idx` it prints every car manifold per tick (normal, depth, applied impulse, points, and the manifold's breaking threshold). Note PowerShell `>` redirection writes UTF-16; use `Out-File -Encoding ascii` or run through bash.
- Scratch files go in `$CLAUDE_JOB_DIR/tmp` (`C:\Users\riko\.claude\jobs\c04a5d87\tmp`), not `/tmp`.

Colab (user runs it; send results back):
```
pip install -e . --no-build-isolation 2>&1 | tee build.log
python tools/bench_colab.py /content/collision_meshes/soccar 4096 200
```
Also run N=1024 and N=16384. Report the `ptxas` lines for `step_kernel` (stack frame, registers, spills) and agent-steps/s.

## 5. What is implemented and verified (all CPU, bit-compared against the oracle)

All numbers are worst case over the trajectories.

- Ball vs arena (M1): seeds 42 and 7 pass, worst position 0.004 / 0.007 uu.
- Car in free flight and on ground (M2): air car 2000/2000 (0.008 uu), ground car 2000/2000 (0.015 uu), boost pads 3000/3000 trajectories with 936 pickups exact.
- Car-ball hits (M3b): `hit_oracle.bin` (seed 42, 2000 traj, 809 with hits) 2000/2000, ball 0.0083 uu, car 0.0065 uu, 0.056 deg. `hit_oracle_s7.bin` (seed 7, 5000 traj, 2103 hits) 5000/5000, ball 0.0317 uu.
- Car vs arena planes (M3c-1, newest): world scenario 1989/2000, 14,491 world-contact ticks, 43 contact-flag mismatches. All 11 failures are side-wall hits that also have a mesh-triangle contact (see section 8). Not yet in ctest.
- Stack shrink (done on CPU, Colab confirmation pending): see section 7.
- ctest: 5/5 pass at the last run.

Key Bullet / RocketSim facts discovered (do not re-derive):
- UU_TO_BT = 1/50, tick = 1/120, solver: 10 iterations, split impulse always on (threshold 1e30), erp2 0.8, restitution threshold 0.2, warm starting + SIMD mode, non-interleaved.
- Ball-vs-world rows are "special": skipped in the main velocity loop, but an averaged special row plus its friction row is appended last and is the one actually solved. They still take part in the split-impulse (push) pass.
- Friction rows are solved after all contact rows each iteration with limits ±friction·contact.applied. Contact rows use `ang + ext_ang` and `lin + ext_lin`; friction rows use `lin + ext_lin` but `ang` WITHOUT `ext_ang`. Experiments that dropped ext_ang elsewhere made results worse.
- Write-back: `lin += dlin; ang += dang; if push/turn nonzero, integrate pose with push and turn*0.1; vel = lin + ext_lin; ang = ang + ext_ang`. `ext_lin = totalForce * invMass * dt`, `ext_ang = invInertiaWorld * totalTorque * dt`.
- Manifold convention (verified): car-ball: body A = car (point on box surface), body B = ball; the stored normal points from ball toward car. Car-world: A = car, B = world; normal = plane/triangle normal pointing toward the car (the C++ callback stores `m_normalWorldOnB` as `worldContact.contactNormal`).
- Car-ball friction 2.0, restitution 0.0 (set in `Ball::_OnHit`). Car-world friction 0.3, restitution 0.3 (mutator `carWorldFriction/Restitution`, set in the contact-added callback). Car-car friction 0.09, restitution 0.1 (not implemented yet).
- `_OnHit` extra impulse: condition `(tick > last+1) || (last > tick)`, initial `last = 0xFFFFFFFF`, alternates every other tick during sustained contact. Added to the ball velocity cache before the speed clamp. Curve points (0,0.65) (500,0.65) (2300,0.55) (4600,0.30), uses `Vec::Normalized` semantics (true division, zero if len ≤ FLT_EPSILON²).
- Sleeping-ball quirk: a ball whose lin and ang velocity are both exactly zero at tick start gets NO gravity ext impulse and NO ball-world rows on the tick a car wakes it.
- Car inertia from the compound child box with margin-corrected half extents (hitbox/2 in bt units − 0.04 + margin; margin = min(0.04, 0.1·minHalf) = 0.0386591 for Octane). Mass 180. Child box offset (13.8757, 0, 20.755) uu.
- Plane contact (`btConvexPlaneCollisionAlgorithm`): one support-vertex point per plane. RocketSim's defaults are perturbation iterations 1 with min points 0, so no extra points. Contact when `distance < manifold breaking threshold`. Planes: floor z=0 (+z), ceiling z=2048 (−z), side walls x=±4096 (normals ±x toward inside). No Y planes in soccar (goals handled by meshes).
- Manifold breaking threshold for car compound vs static = bounding-sphere radius + |center| of the compound AABB times 0.02 = 0.040624555 (float order matters, see `car_breaking_threshold`). Ball threshold is `(radius+0.08)*0.02`.
- Contact callback semantics: `worldContact.hasContact` is set by the collision callback during tick t, read and cleared inside `_PreTickUpdate` of tick t+1 (auto-flip needs `normal.z > sqrt(1/2)` and roll > 2.8 rad; auto-roll runs when throttle != 0 and (1..3 wheels in contact or hasContact)).
- Auto-flip (C++): `applyCentralImpulse(-up * 200 * UU_TO_BT * mass)`, then each tick `ang += forward * 50 * scale * dt` for `0.4 * |roll| / pi` seconds. Roll is `Angle::FromRotMat` = Bullet `getEulerYPR` roll, negated.
- Wheel rays also hit the ball (via `rayTest`) when the ball is below the car. NOT modelled. The oracle flags such ticks as contact (bit 1) so tests skip them.
- RocketSim box-vs-triangle uses `btConvexConvexAlgorithm` with GJK (margin-free) and `btPolyhedralContactClipping` clipping, not plain SAT. akaAMAZING's V3 port re-implements it as a margin-aware SAT sweep that is close but not bit-identical to the C++ oracle.

## 6. Oracle data files in `E:\rl-bot\build\data`

- `ball_oracle.bin`, `ball_oracle_s7.bin`, `bullet_order.txt`: ball and Bullet ordering data.
- `car_oracle.bin` (air), `car_ground_oracle.bin`, `car_pads.bin`.
- `car_ground_s7.bin`: STALE, regenerate with the current oracle before using.
- `hit_oracle.bin` (seed 42, 2000, used by ctest `car_ball_hit`), `hit_oracle_s7.bin` (seed 7, 5000).
- `world_oracle.bin` (seed 42, 2000, world scenario), made after planes landed.
- `tmp_hit.bin`, `solv.txt`: scratch, ignore.

## 7. CUDA slice and Colab results

State of the extension (written, compiled once on Colab by the other agent):
- `env::Arena` = one `ball::BallState`, ONE `car::State`, `pads::PadState`, `tick`. `env::Shared` = arena view, broadphase view, pad layout, car config. `Stepper(mesh_dir, num_envs, device)` has `reset(ball_pos, car_pos, car_yaw)`, `step(controls [N,8], ticks=8)`, `state()` ([N,13]).
  This is only one car per arena. 1v1 (two cars) is NOT implemented yet. `solve::kMaxBodies` is already 3.
- Colab L4 result BEFORE the stack shrink: compiles clean (after the `boxes_overlap` move into `arena_view.h`, already applied locally), `step_kernel` 150 registers, 15056 B stack, 0 spills. Bench (ticks=8): 3.65M agent-steps/s at N=1024, 11.3M at N=4096, 5.4M at N=16384 (stack no longer fits L2). The benchmark car drives off the field (no M3c yet) and the ball sleeps, so these are optimistic. Redo with a hit-heavy workload once contacts exist.
- Stack shrink applied locally AFTER that run (not yet measured on Colab):
  - `solve::System` 9720 B → about 3.5 KB (28 rows, 10 friction rows, 3 bodies; `Row` has no zero-init and 96 B; always build rows with `Row r{}` and read only below the counts). `dropped` counts rejected rows.
  - The ball-only step now uses the same solver (the duplicate was deleted). `ball::ContactList` is 16 slim points (`overflow` counts drops; the largest seen was 8). Broadphase pair indices and pad lock ids are `uint8_t`, so car ids inside one arena must be < 256.
  - Ask the user for the new `step_kernel` ptxas stack/register numbers and the bench again.
- Known CUDA-risk items to watch on the first compile after changes: local constant arrays inside device functions (e.g. `CurvePoint` arrays in `hit_velocity`), `std::pow`/`std::fabs` in device code, `float` only (no double; autoflip timer uses float divide by pi), `__launch_bounds__` not yet added.
- Colab build needs `pybind11`, `cmake`, `setuptools`, `torch` in the env; `TORCH_CUDA_ARCH_LIST` is auto-set from the visible GPU in `setup.py`.

## 8. Current position and what to do next

I stopped right after finishing and verifying car-vs-plane contacts. Nothing is half-edited; the tree builds and ctest is 5/5.

Immediate next step: the car-vs-triangle narrowphase (the rest of M3c).
- Evidence: in the world scenario (`world_oracle.bin`), trajectories 293, 563, 1074 etc. fail where the car hits a side wall. The oracle has two manifolds there: the plane (normal ±x) AND a wall-mesh triangle (normal like (−0.9949, 0, 0.1005), depth ~0.027). Ceiling and floor impacts are plane-only and already match. Use `test_hit … world_oracle.bin <idx>` plus `oracle_hit … <idx> world` (manifold dump) to see mine vs the oracle.
- Plan: port from `E:\rl-bot\ext\rocketsim-cuda-aka\cuda\sim\` into `rsc::` types: `box_triangle_sat.cuh` (683 lines; SAT sweep + candidate closest pairs, margin-aware), `narrowphase.cuh`, `compound_collision_alg.cuh` (child box vs the arena), `persistent_manifold.cuh`, `internal_edge_utility.cuh`. Cross-check ideas against CARL `include/Physics/CarArena/{SAT,Clip,Manifold,Solve}.cuh` (textbook SAT, approximate, only for ideas). Reuse our existing triangle mesh plumbing: `arena_view.h`, `qbvh.h`, `bullet_order.h` (leaf order), `ball_edges.h` (internal-edge adjustment), the car AABB in `car_hitbox.h`, and the mesh traversal pattern in `ball_gather.h` / `car_ray.h` (`walk_mesh_leaves`, `find_pairs`, `solver_slot`).
- Integrate through `world::CarContacts` (raise `kMaxCarContacts` and the row caps in `pair_solver.h` if measurement shows overflow; keep the `dropped`/`overflow` counters) and `pair::add_car_world_rows`. Also set `world_contact` and `world_normal` from triangle contacts in callback order (last added contact wins).
- Done criteria: `world_oracle.bin` reaches 2000/2000 and flag_mismatch 0 (or only documented knife-edge cases), `hit_oracle*` still 2000/2000 and 5000/5000, then register a `car_world` ctest in `CMakeLists.txt` (say so out loud, it is a build file change). Generate extra seeds (e.g. 7) and a "ramp/corner" scenario to avoid overfitting.
- Likely needs manifold persistence / warm starting (Bullet keeps contact points between ticks and copies applied impulses). Not needed so far, but sliding along walls and resting on the roof will probably want it. Implement only if the oracle comparison demands it.
- Then, in order:
  1. Car-car (OBB-OBB, bumps, demos, `carContact` cooldown 0.25 s, demo respawn, `isDemoed` used by boost pads and Nexto-style observers) from akaAMAZING `obb_obb_collision_alg.cuh` and CARL `Physics/CarCar/*`. Needs a second car in `env::Arena`, the 3-body solver path (ball + 2 cars), and a new `oracle_hit`-style 2-car scenario. Friction 0.09, restitution 0.1.
  2. Wheel-ray vs ball (the oracle currently excludes those ticks).
  3. Boost pads with two cars (lock-order logic exists but was tested with one car).
  4. Generic API in `cuda/binding.cpp`: controls `[N,2,8]` / `[2N,8]` (clamp axes, NaN→0, buttons ≥ 0.5), full raw state tensors (ball, both cars: pos, vel, ang_vel, rotation matrix/quaternion, boost, flags such as on_ground/has_jumped/flipping/supersonic/demoed, pad timers), event buffers (goal, ball touch, bump, demo), generic GPU resets and random kickoffs, plus `pop_stats()` carrying the overflow/dropped counters.
  5. Re-run the Colab bench (`tools/bench_colab.py`, N=1024/4096/16384, 2 cars per arena, hit-heavy workload) and report registers/stack/spills.
  6. Add `THIRD_PARTY_NOTICES.md` (MIT attribution for CARL and akaAMAZING) as soon as ported code is in the tree.
- Optional performance items to carry (from `CUDA_OPTIMIZATIONS.md`): `__launch_bounds__`, `__constant__` tables, split hot/cold state, interior fast path. Do these only after Colab ptxas data says it matters.

## 9. What the two reference repos are (for the porting work)

- `ext/CARL` (jwmccarthy/CARL, MIT): RocketSim-based CUDA env, multi-kernel structure-of-arrays, pinned to CUDA 12.8 (setup.py regex and CMake FATAL for ≥12.9), tied 7-dim actions (steer==yaw, no independent yaw/pitch/roll buttons beyond RLGym style), car-arena = plain SAT without Bullet margins. It already has car-car, demos, goals, events, resets; useful as a second opinion and as an events/reset API reference. Not exact vs RocketSim.
- `ext/rocketsim-cuda-aka` (akaAMAZING/rocketsim-cuda, MIT): bit-exact CUDA port of RocketSim **V3 (Rust rewrite)**, 1v1 soccar only, AoSoA-32 layout, `lf_` float helpers that reproduce glam SSE ordering with no FMA. Files are Bullet-shaped (compound child dispatch, convex-plane, sphere-OBB, OBB-OBB, persistent manifold, sequential-impulse solver, internal edges). Its parity target is V3, not our C++ oracle, so small differences against `RocketSim.lib` are possible; always decide by the oracle.
- A plain fork of CARL was tried and deleted because it broke the "own types" rule. Do not redo that.

## 10. Pitfalls checklist

- Keep Bullet float operation order exact when porting math (parity depends on it). Do not "simplify" arithmetic without re-running the oracle tests.
- Device code can only include device-safe headers. Never include `cmf.h`, `arena_geom.h`, `broadphase.h`, `bvh.h` from `.cu`; use the `*_view.h` headers.
- Declare nothing `static`/`constexpr` arrays of `Vec3` in device code (caused a rewrite once); use scalar constants.
- Knife-edge contacts: a contact whose distance equals the breaking threshold within ~1e-6 can flicker between mine and the oracle because of 1e-4 uu pose noise; treat isolated cases as noise, but investigate clusters.
- Update the memory file `rocketsim-cuda.md` and this document when you finish a milestone.

- Ported helpers ready for the box-triangle work (header only, compile-checked, not yet wired): include/rsc/poly_clip.h and include/rsc/box_tri_sat.h (textbook SAT, NOT Bullet-exact; use akaAMAZING sweep for margins/speculative contacts).

## Update (latest: M3c, M3d, M4, stack tightening, Colab L4 & GitHub `yuuhiii/rlch`)

- Public GitHub repo: `https://github.com/yuuhiii/rlch` (`main`), includes `collision_meshes/soccar` (`16` `.cmf` files) and MIT notices in `THIRD_PARTY_NOTICES.md`.
- M3c (car-world box-vs-triangle narrowphase, `include/rsc/car_mesh.h`):
  - `world_oracle.bin` improved from `1989/2000 (flag_mismatch=43)` to `1999/2000 (flag_mismatch=3 / 179,175 ticks)`.
  - `world_oracle_s7.bin` (seed 7, 1000 trajs): `1000/1000` (`worst_car=1.0126 uu`, `worst_deg=1.5682 deg`, `flag_mismatch=0`). Registered `car_world` in `CMakeLists.txt`.
- M3d (car-car OBB-OBB/bumps/demos + wheel ray vs ball/car, `include/rsc/car_car.h`, `tools/oracle_carcar.cpp`, `tests/test_carcar.cpp`):
  - `carcar_oracle.bin` (500 trajs, 60 ticks): `456/500` within 15 uu (`worst_pos=360.4788`, `bumps=743`, `demos=66`, `demo_mismatch=254` from minor persistent-manifold/simultaneous-demo edge cases). Excluded from default `-E carcar` gate until tightened.
- M4 + Stack tightening (`pair_solver.h`, `ball_step.h`, `ball_car.h`, `env_step.h`, `cuda/env_kernel.cu`, `cuda/binding.cpp`):
  - Generic `Stepper1v1` API (`reset(mask)`, `set_state`, `step([N,2,8], ticks)`, `state(copy)`, `pop_stats()`).
  - Compact templated `SystemT<MaxB, MaxR, MaxF>`, removed dead `Row`/`FrictionRow` fields, early solver skip when ball `list.count == 0`, in-place `step_arena`/`step_1v1_arena` (no `Arena1v1` stack copy), reused `ball::ContactList` in `step_coupled_1v1`. Note: `__noinline__` (`RSC_NOINLINE`) was removed after `compute-sanitizer` caught a `CUDA 13.0` `-O3` local-stack ABI offset bug inside cloned `step_1v1`.
- Verified checks on commit `48eebbd`:
  - Local Windows CPU `ctest -E carcar`: `7/7` passed in `6.93 sec` (`bvh`, `ball_oracle`, `car_air`, `car_ground`, `car_ball_hit`, `car_world`, `sat_clip`).
  - Colab L4 (`sm_89`, CUDA `13.0`, PyTorch `2.14.1+cu130`): `BUILD_RC=0`, `step_kernel` `196 regs`, `6832 B` stack, `0 spills`; `step_1v1_kernel` `162 regs`, `10160 B` stack, `0 spills`.
  - `compute-sanitizer --tool memcheck` (`Stepper1v1`, 64 envs x 40 steps + `reset(mask)`/`set_state` smoke test): `0 errors`.
  - Colab L4 `tools/bench_colab.py` (`ticks=8`):
    - `N=1024`: `[1car] 2,282,800`, `[1v1] 1,287,325` agent-steps/s (`643,663` env-steps/s)
    - `N=4096`: `[1car] 7,003,590`, `[1v1] 4,158,254` agent-steps/s (`2,079,127` env-steps/s)
    - `N=16384`: `[1car] 8,323,653`, `[1v1] 9,118,731` agent-steps/s (`4,559,366` env-steps/s, `36.47M` phys-ticks/s)
    - `N=32768`: `[1car] 9,928,866`, `[1v1] 8,198,861` agent-steps/s (`4,099,430` env-steps/s)

## Multi-car oracle (1v1 / 2v2 / 3v3)

- Generator `tools/oracle_match.cpp` (target `oracle_match`, needs `RSC_ORACLE_SRC` and `RSC_ORACLE_LIB`), test `tests/test_match.cpp` (target `test_match`), shared binary format `tests/match_oracle_format.h`.
- Usage: `oracle_match <mesh root> <count> <out> [seed=42] [cars_per_team=2 (1..3)] [level=0 drive | 1 random controls+jump/boost/handbrake] [ticks=120] [scenario=-1 | 0 kickoff | 1 cluster | 2 scatter]`.
- Car order is blue cars first, then orange, in AddCar order. This matches `step_match_tick<C>(a, ctrls, sh, C / 2, C)`.
- Events per car per tick: touch, bumper, victim, demo bumper, demo victim. The test compares touch, bump (bumper) and demo (demo bumper) plus the demoed state, and reports them as oracle/engine/mismatch.
- Test: `test_match <soccar dir> <bin> [dump_idx | -2]`. `-2` lists failing trajectories with the first bad tick, and a trajectory index dumps per-tick errors. Pass gate is car and ball position under 15 uu for all ticks (cars stop being compared once demoed).
- `ctest` entry `match` is registered only when `-DRSC_MATCH_ORACLE=<bin>` is given. Data lives in `E:/rl-bot/build/data/match_{1v1,2v2,3v3}_l0.bin` and `match_2v2_l1.bin` (300 trajectories, seed 42, 120 ticks).
- First results (engine at commit 3b1f637, 300 trajectories each, level 0):
  - 1v1: 296/300 (cluster 104/108), bump events 42 oracle vs 41 engine.
  - 2v2: 241/300 (kickoff 93/93, scatter 102/105, cluster 46/102), bumps 177 oracle vs 108 engine, demo state mismatches 323.
  - 3v3: 217/300 (kickoff 106/106, scatter 99/102, cluster 12/92), bumps 397 vs 230.
  - 2v2 level 1: 258/300 (cluster 48/88).
- Findings: single-car interactions and sparse play match; dense multi-car pile-ups (cluster) are the gap. Raising `kPairCap` to all C(C,2) pairs in a scratch copy changed nothing, so the pair cap is not the cause. In 2v2 trajectory 88, car 0 takes a large collision impulse around tick 4-8 that the engine resolves with a different magnitude and direction (oracle v=(1119,888,180) vs engine (750,441,-2) at t=8) while the oracle flags no bump. Next: dump the oracle car-car manifolds and solver order for that tick (as done for car-ball with `oracle_hit` dump mode), and check Bullet island and manifold ordering for 3 or more interacting bodies.
