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


def bench_mixed(soccar: str, n: int, iters: int, ticks: int) -> None:
  modes = torch.arange(n, device="cuda") % 3 + 1
  env = ext.Stepper1v1(soccar, n, 0, 42, modes=modes)
  active = int((modes * 2).sum().item())
  policy = (
      torch.nn.Sequential(
          torch.nn.Linear(env.obs_dim, 256),
          torch.nn.SiLU(),
          torch.nn.Linear(256, 256),
          torch.nn.SiLU(),
          torch.nn.Linear(256, 8 * env.num_cars),
          torch.nn.Tanh(),
      )
      .cuda()
      .eval()
  )
  with torch.inference_mode():
    for warm in (True, False):
      if not warm:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
      for _ in range(10 if warm else iters):
        act = policy(env.export_obs(False)).view(n, env.num_cars, 8)
        env.step(act.contiguous(), ticks)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
  print(
      f"[RL loop fp32 mixed 1v1/2v2/3v3 export_obs] N={n} "
      f"agent_steps/s={(active * iters) / dt:,.0f} "
      f"env_steps/s={(n * iters) / dt:,.0f}"
  )


def bench_step_obs(
    soccar: str,
    n: int,
    iters: int,
    ticks: int,
    num_blue: int = 1,
    num_orange: int = 1,
    half: bool = False,
) -> None:
  num_cars = num_blue + num_orange
  env = ext.Stepper1v1(soccar, n, 0, 42, num_blue, num_orange)
  policy = (
      torch.nn.Sequential(
          torch.nn.Linear(env.obs_dim, 256),
          torch.nn.SiLU(),
          torch.nn.Linear(256, 256),
          torch.nn.SiLU(),
          torch.nn.Linear(256, 8 * num_cars),
          torch.nn.Tanh(),
      )
      .cuda()
      .eval()
  )
  if half:
    policy = policy.half()
  with torch.inference_mode():
    obs = env.export_obs(False)
    if half:
      obs = obs.half()
    for _ in range(10):
      act = policy(obs).float().view(n, num_cars, 8).contiguous()
      obs = env.step_obs(act, ticks, False, half)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
      act = policy(obs).float().view(n, num_cars, 8).contiguous()
      obs = env.step_obs(act, ticks, False, half)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
  sps = (num_cars * n * iters) / dt
  prec = "fp16" if half else "fp32"
  print(
      f"[RL loop {prec} {num_blue}v{num_orange} step_obs] N={n} "
      f"agent_steps/s={sps:,.0f} env_steps/s={(n*iters)/dt:,.0f}"
  )


if __name__ == "__main__":
  soccar = sys.argv[1] if len(sys.argv) > 1 else "collision_meshes/soccar"
  for n in [1024, 4096, 16384]:
    bench_loop(soccar, n, 200, 8, 1, 1, False)
  for n in [1024, 4096, 16384]:
    bench_loop(soccar, n, 200, 8, 1, 1, True)
  for n in [1024, 4096, 16384]:
    bench_step_obs(soccar, n, 200, 8, 1, 1, False)
  for n in [1024, 4096, 16384]:
    bench_step_obs(soccar, n, 200, 8, 1, 1, True)
  for nb, no in [(2, 2), (3, 3)]:
    bench_loop(soccar, 8192, 200, 8, nb, no, True)
    bench_step_obs(soccar, 8192, 200, 8, nb, no, True)
  for n in [1024, 4096, 16384, 32768]:
    bench_mixed(soccar, n, 200, 8)
