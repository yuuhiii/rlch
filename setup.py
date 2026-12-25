import os

import torch
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT = os.path.dirname(os.path.abspath(__file__))
if "MAX_JOBS" not in os.environ:
    os.environ["MAX_JOBS"] = str(os.cpu_count() or 4)
if "TORCH_CUDA_ARCH_LIST" not in os.environ and torch.cuda.is_available():
    major, minor = torch.cuda.get_device_capability()
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"

rl_only = os.environ.get("ROCKETSIM_RL_ONLY", "0") == "1"
rl_flags = ["-DRSC_RL_ONLY"] if rl_only else []
match_sources = [] if rl_only else ["cuda/env_kernel_4.cu", "cuda/env_kernel_6.cu"]

sources = [
    "cuda/binding.cpp",
    "cuda/rl_binding.cpp",
    "cuda/env_kernel.cu",
    "cuda/env_kernel_2.cu",
    *match_sources,
    "cuda/rl_kernel.cu",
    "cuda/rl_move_kernel.cu",
    "cuda/rl_contact_kernel.cu",
    "cuda/rl_solve_kernel.cu",
    "cuda/rl_obs_kernel_opt.cu",
    "src/cmf.cpp",
    "src/bvh.cpp",
    "src/arena_geom.cpp",
    "src/bullet_order.cpp",
    "src/broadphase.cpp",
    "src/rl_spec.cpp",
    "src/rl_obs_lower.cpp",
    "src/rl_reward_lower.cpp",
]

setup(
    name="rocketsim_cuda",
    version="0.1.0",
    ext_modules=[
        CUDAExtension(
            "rocketsim_cuda_ext",
            sources,
            include_dirs=[os.path.join(ROOT, "include"), os.path.join(ROOT, "cuda")],
            extra_compile_args={
                "cxx": ["-O1", "-g0", "-std=c++23", *rl_flags],
                "nvcc": [
                    "-O3",
                    "-std=c++20",
                    "--expt-relaxed-constexpr",
                    "--ptxas-options=-v",
                    "--threads=0",
                    "-lineinfo",
                    *rl_flags,
                ],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=True)},
)
