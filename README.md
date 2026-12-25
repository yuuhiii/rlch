# rlch

`rlch` (rocket league cuda harness) is a GPU-parallel 1v1 RocketSim physics simulation and PyTorch CUDA extension that steps one arena per CUDA thread. It exposes generic batched control inputs and raw state tensors (`Stepper`, `Stepper1v1`) with no bot-specific observations, rewards, or training logic coupled in. Supply your own `.cmf` arena collision meshes at runtime, and see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for MIT attributions.

## Speed

Measured on one NVIDIA L4 (72 W) with 1v1 arenas and 8 physics ticks per agent step. One arena tick moves both cars and the ball by 1/120 s.

| Arenas (N) | Physics only, ticks/s | Physics only, agent steps/s | Playing with a policy, ticks/s | Full training, agent steps/s |
|---:|---:|---:|---:|---:|
| 1,024 | – | – | 1.6M | 0.31M |
| 2,048 | 4.5M | 1.1M | 3.0M | 0.51M |
| 4,096 | – | – | 5.2M | 0.70M |
| 8,192 | 11.7M | 2.9M | 7.9M | 0.86M |
| 16,384 | – | – | 10.4M | 0.94M |
| 32,768 | 22.3M | 5.6M | 12.1M | 0.99M |

- **Physics only** times environment steps alone, with random actions in arenas already in open play. It includes observations, rewards, and resets. A dash means that size was not measured.
- **Playing with a policy** adds a policy network that picks every action for both cars, plus storing the rollout.
- **Full training** is end to end: a 32-step rollout plus two PPO epochs on the same GPU, with a 1.27M-parameter actor and critic. Minibatches are 32,768 rows, or 4 × N below 8,192 arenas. The tuned PPO trainer used here is separate from this repository, so your speed depends on your own trainer.

Measured in December 2026 at commit `3e222a1` with the default RocketSim physics.

### Fun facts

- At 32,768 arenas, the physics alone plays about 52 hours of Rocket League every second. That is roughly 620 five-minute matches per second.
- With the policy and PPO included, one real second still covers about 9 hours of play, so one day of training is about 90 years of matches.
- Going from 1,024 to 32,768 arenas is 32 times more games, but the rollout takes only 4.3 times longer.
- The state a car needs on every tick fits in 188 bytes. All 65,536 cars together take about 12 MB, roughly the size of a few phone photos.
- At the L4's 72 W limit, simulating an hour of Rocket League takes about 1.4 joules. That would power a 10 W light bulb for about 0.14 seconds.

## Setup

`main` is the fastest version and the one to use. You need an NVIDIA GPU, the CUDA toolkit, PyTorch with CUDA, and `pybind11`.

```bash
git clone https://github.com/yuuhiii/rlch.git
cd rlch
python setup.py build_ext --inplace
```

For reinforcement learning only, this shorter build skips the match-mode step kernels:

```bash
ROCKETSIM_RL_ONLY=1 python setup.py build_ext --inplace
```

The training environment is `RLTrainEnv` in `python/rl_trainer.py`; see [docs/RL_HARNESS.md](docs/RL_HARNESS.md).
