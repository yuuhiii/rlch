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


def bench_loop(soccar: str, n: int, iters: int, ticks: int) -> None:
  env = ext.Stepper1v1(soccar, n, 0, 42)
  obs_dim = 9 + 19 + 19 + 34
  policy = (
      torch.nn.Sequential(
          torch.nn.Linear(obs_dim, 256),
          torch.nn.SiLU(),
          torch.nn.Linear(256, 256),
          torch.nn.SiLU(),
          torch.nn.Linear(256, 16),
          torch.nn.Tanh(),
      )
      .cuda()
      .eval()
  )
  with torch.inference_mode():
    for _ in range(10):
      st = env.state(False)
      obs = build_obs(st)
      act = policy(obs).view(n, 2, 8).contiguous()
      env.step(act, ticks)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
      st = env.state(False)
      obs = build_obs(st)
      act = policy(obs).view(n, 2, 8).contiguous()
      env.step(act, ticks)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
  sps = (2 * n * iters) / dt
  print(f"[RL loop fp32] N={n} agent_steps/s={sps:,.0f} env_steps/s={(n*iters)/dt:,.0f}")


if __name__ == "__main__":
  soccar = sys.argv[1] if len(sys.argv) > 1 else "collision_meshes/soccar"
  for n in [1024, 4096, 16384]:
    bench_loop(soccar, n, 200, 8)
