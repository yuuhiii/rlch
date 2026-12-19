import os

import torch
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

if "TORCH_CUDA_ARCH_LIST" not in os.environ and torch.cuda.is_available():
    major, minor = torch.cuda.get_device_capability()
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"

sources = [
    "cuda/binding.cpp",
    "cuda/rl_binding.cpp",
    "cuda/env_kernel.cu",
    "cuda/rl_kernel.cu",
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
            include_dirs=["include", "cuda"],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++23"],
                "nvcc": [
                    "-O3",
                    "-std=c++20",
                    "--expt-relaxed-constexpr",
                    "--ptxas-options=-v",
                    "-lineinfo",
                ],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
