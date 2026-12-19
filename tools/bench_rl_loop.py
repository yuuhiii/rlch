import sys
import time
import torch
import rocketsim_cuda_ext as ext


def build_obs(st: dict[str, torch.Tensor]) -> torch.Tensor:
  return torch.cat(
      [
          st["ball"],
          st["cars"][:, 0, :19],
          st["cars"][:, 1, :19],
          st["pads"],
      ],
      dim=1,
  )


def bench_loop(
    soccar: str,
    n: int,
    iters: int,
    ticks: int,
    num_blue: int = 1,
    num_orange: int = 1,
    fused_obs: bool = False,
) -> None:
  num_cars = num_blue + num_orange
  env = ext.Stepper1v1(soccar, n, 0, 42, num_blue, num_orange)
  obs_dim = env.obs_dim
  policy = (
      torch.nn.Sequential(
          torch.nn.Linear(obs_dim, 256),
          torch.nn.SiLU(),
          torch.nn.Linear(256, 256),
          torch.nn.SiLU(),
          torch.nn.Linear(256, 8 * num_cars),
          torch.nn.Tanh(),
      )
      .cuda()
      .eval()
  )
  with torch.inference_mode():
    for _ in range(10):
      obs = env.export_obs(False) if fused_obs else build_obs(env.state(False))
      act = policy(obs).view(n, num_cars, 8).contiguous()
      env.step(act, ticks)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
      obs = env.export_obs(False) if fused_obs else build_obs(env.state(False))
      act = policy(obs).view(n, num_cars, 8).contiguous()
      env.step(act, ticks)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
  sps = (num_cars * n * iters) / dt
  tag = "export_obs" if fused_obs else "state+cat"
  print(
      f"[RL loop fp32 {num_blue}v{num_orange} {tag}] N={n} "
      f"agent_steps/s={sps:,.0f} env_steps/s={(n*iters)/dt:,.0f}"
  )


if __name__ == "__main__":
  soccar = sys.argv[1] if len(sys.argv) > 1 else "collision_meshes/soccar"
  for n in [1024, 4096, 16384]:
    bench_loop(soccar, n, 200, 8, 1, 1, False)
  for n in [1024, 4096, 16384]:
    bench_loop(soccar, n, 200, 8, 1, 1, True)
  for nb, no in [(2, 2), (3, 3)]:
    bench_loop(soccar, 8192, 200, 8, nb, no, True)
