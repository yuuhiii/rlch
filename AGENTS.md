# rocketsim_cuda

GPU port of RocketSim physics (ball, Octane car, arena, boost pads) as a
CUDA C++20 PyTorch extension. Physics is written as `RSC_HD` (host+device)
headers so it is differential-tested on CPU against RocketSim; CUDA itself
only builds on Colab (sm_89 target, no local nvcc).

## Build and test (Windows, MSVC, Ninja)

Configure with `-DRSC_MESH_DIR=E:/rl-bot/collision_meshes/soccar
-DRSC_ORACLE_SRC=E:/rl-bot/src/RocketSim
-DRSC_ORACLE_LIB=E:/rl-bot/build/oracle/RocketSim.lib` plus the oracle data
paths `RSC_BALL_ORACLE`, `RSC_CAR_ORACLE`, `RSC_CAR_GROUND_ORACLE`.

Oracle data comes from `oracle_ball` and `oracle_car` (mesh root is
`E:/rl-bot/collision_meshes`, the parent of `soccar`). Tests: `test_bvh`,
`test_bullet_order`, `test_ball_oracle`, `test_car` (air and ground files).

## Rules

- Standard from the global AGENTS.md: C++, snake_case, no exceptions,
  clang-format Google 80 columns, functions up to 60 lines, no comments.
- Device-friendly code: float only, no dynamic allocation, no recursion,
  fixed-size buffers.
- Keep Bullet float operation order and leaf/contact order exact; parity is
  the milestone gate.

## CUDA extension (Colab only)

Device-safe headers are `arena_view.h`, `broadphase_view.h`, `env_step.h` and
everything they include; host builders (`arena_geom.h`, `broadphase.h`,
`cmf.h`) stay out of `.cu` files because they need C++23. `cuda/binding.cpp`
is built with `-std=c++23`, `cuda/env_kernel.cu` with `-std=c++20`.

Build: `pip install -e . --no-build-isolation` (sets `TORCH_CUDA_ARCH_LIST`
from the visible GPU). Smoke test and speed: `python tools/bench_colab.py
<soccar dir> 4096 200`. The `ptxas -v` lines in the build log give register
and spill counts for `step_kernel`.

## Per-thread memory budget

The step kernel keeps everything in one thread's frame, so struct sizes are
the stack. Keep them small:

- `solve::System` holds `kMaxBodies` bodies, `kMaxRows` contact rows and
  `kMaxFrictions` friction rows. Rows are not zero-initialised; always build
  them with `Row r{}` and read only indices below the counts. A full table
  increments `System::dropped` instead of writing out of bounds; surface it in
  the stats and raise the constants if it is ever non-zero.
- `ball::ContactList` holds `kMaxContacts` slim points; `overflow` counts
  drops. The largest count seen across the oracle tests is 8.
- Boost-pad lock ids are `uint8_t`, so car ids inside one arena must be < 256.
- The ball-only step and the car-ball step share one solver; do not add a
  second copy of the row code.
