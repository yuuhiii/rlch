# rlch

`rlch` (rocket league cuda harness) is a GPU-parallel 1v1 RocketSim physics simulation and PyTorch CUDA extension that steps one arena per CUDA thread. It exposes generic batched control inputs and raw state tensors (`Stepper`, `Stepper1v1`) with no bot-specific observations, rewards, or training logic coupled in. Supply your own `.cmf` arena collision meshes at runtime, and see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for MIT attributions.
