import sys
import time
import torch
import rocketsim_cuda_ext as ext


def bench_1car(soccar: str, n: int, iters: int, ticks: int) -> None:
  s = ext.Stepper(soccar, n, 0)
  bp = torch.zeros((n, 3), dtype=torch.float32)
  bp[:, 2] = 93.15
  cp = torch.zeros((n, 3), dtype=torch.float32)
  cp[:, 0] = -1500.0
  cp[:, 2] = 17.0
  s.reset(bp, cp, torch.zeros(n, dtype=torch.float32))
  ctrl = torch.zeros((n, 8), dtype=torch.float32, device="cuda")
  ctrl[:, 0] = 1.0
  ctrl[:, 6] = 1.0
  for _ in range(10):
    s.step(ctrl, ticks)
  torch.cuda.synchronize()
  t0 = time.perf_counter()
  for _ in range(iters):
    s.step(ctrl, ticks)
  torch.cuda.synchronize()
  dt = time.perf_counter() - t0
  sps = (n * iters) / dt
  st = s.state().cpu()[-1]
  print(f"[1car] N={n} agent_steps/s={sps:,.0f} phys_ticks/s={sps * ticks:,.0f}")
  print("  last:", [round(float(x), 3) for x in st])


def bench_1v1(soccar: str, n: int, iters: int, ticks: int) -> None:
  s = ext.Stepper1v1(soccar, n, 0, 42)
  ctrl = torch.zeros((n, 2, 8), dtype=torch.float32, device="cuda")
  ctrl[:, :, 0] = 1.0
  ctrl[:, :, 6] = 1.0
  for _ in range(10):
    s.step(ctrl, ticks)
  torch.cuda.synchronize()
  s.pop_stats()
  t0 = time.perf_counter()
  for _ in range(iters):
    s.step(ctrl, ticks)
  torch.cuda.synchronize()
  dt = time.perf_counter() - t0
  sps = (2 * n * iters) / dt
  st = s.state()
  stats = s.pop_stats()
  print(
      f"[1v1 kickoff] N={n} agent_steps/s={sps:,.0f} "
      f"env_steps/s={(n * iters) / dt:,.0f} phys_ticks/s={(n * iters * ticks) / dt:,.0f}"
  )
  print(f"  stats={stats}")
  print("  ball[0]:", [round(float(x), 2) for x in st["ball"][0].cpu()])
  print("  car0[0]:", [round(float(x), 2) for x in st["cars"][0, 0, :7].cpu()])


def main() -> None:
  soccar = sys.argv[1]
  n = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
  iters = int(sys.argv[3]) if len(sys.argv) > 3 else 200
  ticks = int(sys.argv[4]) if len(sys.argv) > 4 else 8
  bench_1car(soccar, n, iters, ticks)
  bench_1v1(soccar, n, iters, ticks)


if __name__ == "__main__":
  main()
