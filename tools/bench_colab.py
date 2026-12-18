import sys
import time

import torch

import rocketsim_cuda_ext as rs

mesh_dir = sys.argv[1] if len(sys.argv) > 1 else "/content/collision_meshes/soccar"
num_envs = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
iters = int(sys.argv[3]) if len(sys.argv) > 3 else 200

stepper = rs.Stepper(mesh_dir, num_envs, 0)
ball = torch.zeros(num_envs, 3)
ball[:, 2] = 93.15
car = torch.zeros(num_envs, 3)
car[:, 0] = -1500.0
car[:, 2] = 17.0
stepper.reset(ball, car, torch.zeros(num_envs))

controls = torch.zeros(num_envs, 8, device="cuda")
controls[:, 0] = 1.0
controls[:, 6] = 1.0

for _ in range(10):
    stepper.step(controls, 8)
torch.cuda.synchronize()

start = time.perf_counter()
for _ in range(iters):
    stepper.step(controls, 8)
torch.cuda.synchronize()
elapsed = time.perf_counter() - start

print(f"agent-steps/s: {num_envs * iters / elapsed:,.0f}")
print(f"physics ticks/s: {num_envs * iters * 8 / elapsed:,.0f}")
print(stepper.state()[0].tolist())
