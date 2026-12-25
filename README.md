# rlch

`rlch` (rocket league cuda harness) is a GPU-parallel 1v1 RocketSim physics simulation and PyTorch CUDA extension that steps one arena per CUDA thread. It exposes generic batched control inputs and raw state tensors (`Stepper`, `Stepper1v1`) with no bot-specific observations, rewards, or training logic coupled in. Supply your own `.cmf` arena collision meshes at runtime, and see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for MIT attributions.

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
