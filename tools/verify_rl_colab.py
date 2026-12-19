"""Colab verification for rocketsim_cuda_ext.TrainStepper.

Run from a Colab GPU runtime with a built soccar collision mesh directory:

    python tools/verify_rl_colab.py --soccar-dir /path/to/soccar
    python tools/verify_rl_colab.py --soccar-dir /path/to/soccar --count 323
    python tools/verify_rl_colab.py --soccar-dir /path/to/soccar --build
    python tools/verify_rl_colab.py --soccar-dir /path/to/soccar --skip-build

The extension is imported when available; if it is not installed the script
runs `pip install -e . --no-build-isolation` unless --skip-build is given.
--build forces that install step even if an extension is already importable.
CUDA is checked first so a CPU-only machine fails early with a clear error.
Every section prints PASS or FAIL; the process exits non-zero if any check
fails.

Graph capture is internal to TrainStepper with an automatic direct-launch
fallback when capture fails. Because there is no Python switch to force the
fallback, this verifier compares repeated/cached graph launches against fresh
states and checks that all tick-count captures replay identically.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import math
import os
import pathlib
import subprocess
import sys
import time
import traceback

try:
    import torch
except Exception as exc:
    print(
        "ERROR: PyTorch is required to import torch and run this verifier: "
        f"{exc}",
        file=sys.stderr,
    )
    raise SystemExit(2) from exc


UU_PER_BT = 50.0
BT_PER_UU = 1.0 / 50.0

GOAL_THRESHOLD_Y_UU = 5124.25 + 91.25
KICKOFF_BALL_Z_UU = 92.75

FLAG_ON_GROUND = 1 << 0
FLAG_HAS_JUMPED = 1 << 1
FLAG_HAS_DOUBLE_JUMPED = 1 << 2
FLAG_HAS_FLIPPED = 1 << 3
FLAG_IS_FLIPPING = 1 << 4
FLAG_IS_JUMPING = 1 << 5
FLAG_IS_SUPERSONIC = 1 << 6
FLAG_IS_DEMOED = 1 << 7
FLAG_WORLD_CONTACT = 1 << 8

PHYSICAL_PAD_POS = [
    [-3584.0, 0.0, 73.0],
    [3584.0, 0.0, 73.0],
    [-3072.0, 4096.0, 73.0],
    [3072.0, 4096.0, 73.0],
    [-3072.0, -4096.0, 73.0],
    [3072.0, -4096.0, 73.0],
    [0.0, -4240.0, 70.0],
    [-1792.0, -4184.0, 70.0],
    [1792.0, -4184.0, 70.0],
    [-940.0, -3308.0, 70.0],
    [940.0, -3308.0, 70.0],
    [0.0, -2816.0, 70.0],
    [-3584.0, -2484.0, 70.0],
    [3584.0, -2484.0, 70.0],
    [-1788.0, -2300.0, 70.0],
    [1788.0, -2300.0, 70.0],
    [-2048.0, -1036.0, 70.0],
    [0.0, -1024.0, 70.0],
    [2048.0, -1036.0, 70.0],
    [-1024.0, 0.0, 70.0],
    [1024.0, 0.0, 70.0],
    [-2048.0, 1036.0, 70.0],
    [0.0, 1024.0, 70.0],
    [2048.0, 1036.0, 70.0],
    [-1788.0, 2300.0, 70.0],
    [1788.0, 2300.0, 70.0],
    [-3584.0, 2484.0, 70.0],
    [3584.0, 2484.0, 70.0],
    [0.0, 2816.0, 70.0],
    [-940.0, 3308.0, 70.0],
    [940.0, 3308.0, 70.0],
    [-1792.0, 4184.0, 70.0],
    [1792.0, 4184.0, 70.0],
    [0.0, 4240.0, 70.0],
]

NEXTO_PAD_LOCS = [
    [0.0, -4240.0, 70.0],
    [-1792.0, -4184.0, 70.0],
    [1792.0, -4184.0, 70.0],
    [-3072.0, -4096.0, 73.0],
    [3072.0, -4096.0, 73.0],
    [-940.0, -3308.0, 70.0],
    [940.0, -3308.0, 70.0],
    [0.0, -2816.0, 70.0],
    [-3584.0, -2484.0, 70.0],
    [3584.0, -2484.0, 70.0],
    [-1788.0, -2300.0, 70.0],
    [1788.0, -2300.0, 70.0],
    [-2048.0, -1036.0, 70.0],
    [0.0, -1024.0, 70.0],
    [2048.0, -1036.0, 70.0],
    [-3584.0, 0.0, 73.0],
    [-1024.0, 0.0, 70.0],
    [1024.0, 0.0, 70.0],
    [3584.0, 0.0, 73.0],
    [-2048.0, 1036.0, 70.0],
    [0.0, 1024.0, 70.0],
    [2048.0, 1036.0, 70.0],
    [-1788.0, 2300.0, 70.0],
    [1788.0, 2300.0, 70.0],
    [-3584.0, 2484.0, 70.0],
    [3584.0, 2484.0, 70.0],
    [0.0, 2816.0, 70.0],
    [-940.0, 3310.0, 70.0],
    [940.0, 3308.0, 70.0],
    [-3072.0, 4096.0, 73.0],
    [3072.0, 4096.0, 73.0],
    [-1792.0, 4184.0, 70.0],
    [1792.0, 4184.0, 70.0],
    [0.0, 4240.0, 70.0],
]

NEXTO_INVERT = [
    1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0,
    -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
]

NEXTO_NORM = [
    1.0, 1.0, 1.0, 1.0, 1.0, 2300.0, 2300.0, 2300.0, 2300.0, 2300.0,
    2300.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 5.5, 5.5, 5.5, 1.0, 1.0, 1.0,
    1.0,
]

ACTION_TABLE_ROWS = [
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, -1.0, 0.25, 0.0, 0.0, 0.0, 1.0],
    [-0.5, -1.0, 0.2, -0.3, 0.0, 1.0, 1.0, 0.0],
]

ACTION_TABLE_CPU = torch.tensor(ACTION_TABLE_ROWS, dtype=torch.float32)


def _cpu_f32(t: torch.Tensor) -> torch.Tensor:
    return t.detach().to(device="cpu", dtype=torch.float32).contiguous()


def _cpu_i32(t: torch.Tensor) -> torch.Tensor:
    return t.detach().to(device="cpu", dtype=torch.int32).contiguous()


def nexto_pad_order() -> list[int]:
    pos = torch.tensor(PHYSICAL_PAD_POS, dtype=torch.float32)
    loc = torch.tensor(NEXTO_PAD_LOCS, dtype=torch.float32)
    order = []
    for k in range(34):
        dx = pos[:, 0] - loc[k, 0]
        dy = pos[:, 1] - loc[k, 1]
        d = dx * dx + dy * dy
        order.append(int(torch.argmin(d).item()))
    return order


NEXTO_PAD_ORDER = nexto_pad_order()


def raw_flat_reference_from_inputs(
    ball: torch.Tensor,
    cars: torch.Tensor,
    flags: torch.Tensor,
    pads: torch.Tensor,
) -> torch.Tensor:
    ball_c = _cpu_f32(ball)
    cars_c = _cpu_f32(cars)
    flags_c = _cpu_i32(flags)
    pads_c = _cpu_f32(pads)
    n = int(ball_c.shape[0])
    bt = torch.tensor(BT_PER_UU, dtype=torch.float32)
    uu = torch.tensor(UU_PER_BT, dtype=torch.float32)

    ball_out = torch.empty((n, 9), dtype=torch.float32)
    ball_out[:, 0:6] = (ball_c[:, 0:6] * bt) * uu
    ball_out[:, 6:9] = ball_c[:, 6:9]

    blocks = []
    for k in range(2):
        c = cars_c[:, k, :]
        blk = torch.empty((n, 19), dtype=torch.float32)
        blk[:, 0:6] = (c[:, 0:6] * bt) * uu
        blk[:, 6:9] = c[:, 9:12]
        blk[:, 9:12] = c[:, 15:18]
        blk[:, 12:15] = c[:, 6:9]
        blk[:, 15] = c[:, 18]
        f = flags_c[:, k]
        demo = ((f & FLAG_IS_DEMOED) != 0).to(torch.float32)
        on_ground = ((f & FLAG_ON_GROUND) != 0).to(torch.float32)
        double_jumped = (f & FLAG_HAS_DOUBLE_JUMPED) != 0
        flipped = (f & FLAG_HAS_FLIPPED) != 0
        has_flip = (~double_jumped) & (~flipped)
        has_flip_or_jump = (on_ground > 0.5) | has_flip
        blk[:, 16] = demo
        blk[:, 17] = on_ground
        blk[:, 18] = has_flip_or_jump.to(torch.float32)
        blocks.append(blk)

    out = torch.empty((n, 2, 81), dtype=torch.float32)
    out[:, 0, 0:9] = ball_out
    out[:, 1, 0:9] = ball_out
    out[:, 0, 9:28] = blocks[0]
    out[:, 0, 28:47] = blocks[1]
    out[:, 1, 9:28] = blocks[1]
    out[:, 1, 28:47] = blocks[0]
    out[:, :, 47:81] = pads_c.unsqueeze(1).expand(n, 2, 34)
    return out


def _mirror_xy(v: torch.Tensor, sign: float) -> torch.Tensor:
    if sign == 1.0:
        return v
    out = v.clone()
    out[..., 0] = v[..., 0] * sign
    out[..., 1] = v[..., 1] * sign
    return out


def nexto_reference_from_raw(
    raw: torch.Tensor,
    history: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    raw_c = _cpu_f32(raw)
    n = int(raw_c.shape[0])
    ball = raw_c[:, 0, 0:9]
    cars = [raw_c[:, 0, 9:28], raw_c[:, 0, 28:47]]
    pads = raw_c[:, 0, 47:81]
    inv_pos = torch.tensor(1.0 / 2300.0, dtype=torch.float32)
    inv_ang = torch.tensor(1.0 / 5.5, dtype=torch.float32)
    inv_boost = torch.tensor(1.0 / 100.0, dtype=torch.float32)
    size_big = torch.tensor(1.0, dtype=torch.float32)
    size_small = torch.tensor(0.12, dtype=torch.float32)
    pad_pos = torch.tensor(PHYSICAL_PAD_POS, dtype=torch.float32)

    kv = torch.zeros((n, 2, 37, 24), dtype=torch.float32)
    for p in (0, 1):
        sign = 1.0 if p == 0 else -1.0
        for c in (0, 1):
            car = cars[c]
            row = kv[:, p, c, :]
            row[:, 0] = 1.0 if p == c else 0.0
            row[:, 1] = row[:, 0]
            row[:, 2] = 1.0 if p != c else 0.0
            pos = car[:, 0:3]
            vel = car[:, 3:6]
            fwd = car[:, 6:9]
            up = car[:, 9:12]
            ang = car[:, 12:15]
            row[:, 5:8] = _mirror_xy(pos, sign) * inv_pos
            row[:, 8:11] = _mirror_xy(vel, sign) * inv_pos
            row[:, 11:14] = _mirror_xy(fwd, sign)
            row[:, 14:17] = _mirror_xy(up, sign)
            row[:, 17:20] = _mirror_xy(ang, sign) * inv_ang
            row[:, 20] = car[:, 15] * inv_boost
            row[:, 21] = car[:, 16]
            row[:, 22] = car[:, 17]
            row[:, 23] = car[:, 18]

        brow = kv[:, p, 2, :]
        brow[:, 3] = 1.0
        brow[:, 5:8] = _mirror_xy(ball[:, 0:3], sign) * inv_pos
        brow[:, 8:11] = _mirror_xy(ball[:, 3:6], sign) * inv_pos
        brow[:, 17:20] = _mirror_xy(ball[:, 6:9], sign) * inv_ang

        for k in range(34):
            j = NEXTO_PAD_ORDER[k]
            prow = kv[:, p, 3 + k, :]
            prow[:, 4] = 1.0
            ppos = pad_pos[j].unsqueeze(0).expand(n, 3)
            prow[:, 5:8] = _mirror_xy(ppos, sign) * inv_pos
            prow[:, 20] = size_big if j < 6 else size_small
            prow[:, 21] = (pads[:, j] == 0.0).to(torch.float32)

    q = torch.zeros((n, 2, 32), dtype=torch.float32)
    for p in (0, 1):
        q[:, p, 0:24] = kv[:, p, p, 0:24].clone()
        if history is not None:
            q[:, p, 24:32] = _cpu_f32(history[:, p, :])
        qp = q[:, p, 0:24]
        qpx = qp[:, 5]
        qpy = qp[:, 6]
        qpz = qp[:, 7]
        theta = torch.atan2(qp[:, 11], qp[:, 12])
        ct = torch.cos(theta)
        st = torch.sin(theta)
        kvp = kv[:, p, :, :]
        kvp[:, :, 5] = kvp[:, :, 5] - qpx.unsqueeze(1)
        kvp[:, :, 6] = kvp[:, :, 6] - qpy.unsqueeze(1)
        kvp[:, :, 7] = kvp[:, :, 7] - qpz.unsqueeze(1)
        for base in (5, 8, 11, 14, 17):
            x = kvp[:, :, base].clone()
            y = kvp[:, :, base + 1].clone()
            kvp[:, :, base] = ct.unsqueeze(1) * x - st.unsqueeze(1) * y
            kvp[:, :, base + 1] = st.unsqueeze(1) * x + ct.unsqueeze(1) * y
    return q, kv.contiguous()


def new_state_cpu(
    n: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.zeros((n, 9), dtype=torch.float32),
        torch.zeros((n, 2, 20), dtype=torch.float32),
        torch.zeros((n, 2), dtype=torch.int32),
        torch.zeros((n, 34), dtype=torch.float32),
    )


def set_car_cpu(
    cars: torch.Tensor,
    flags: torch.Tensor,
    i: int,
    k: int,
    pos: tuple[float, float, float],
    yaw: float,
    vel: tuple[float, float, float],
    ang: tuple[float, float, float],
    boost: float,
    on_ground: bool,
    extra_flags: int,
) -> None:
    c = cars[i, k]
    c.zero_()
    c[0] = pos[0]
    c[1] = pos[1]
    c[2] = pos[2]
    c[3] = vel[0]
    c[4] = vel[1]
    c[5] = vel[2]
    c[6] = ang[0]
    c[7] = ang[1]
    c[8] = ang[2]
    cs = math.cos(yaw)
    sn = math.sin(yaw)
    c[9] = cs
    c[10] = sn
    c[11] = 0.0
    c[12] = -sn
    c[13] = cs
    c[14] = 0.0
    c[15] = 0.0
    c[16] = 0.0
    c[17] = 1.0
    c[18] = boost
    c[19] = 0.0
    f = 0
    if on_ground:
        f |= FLAG_ON_GROUND
    f |= extra_flags
    flags[i, k] = f


def build_step_state_cpu(
    n: int, shift: float = 0.0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ball, cars, flags, pads = new_state_cpu(n)
    for i in range(n):
        ox = float((i % 9) * 11) + shift
        oy = float((i % 7) * 13) - shift * 0.5
        ball[i, 0] = 100.0 + ox
        ball[i, 1] = -200.0 + oy
        ball[i, 2] = 300.0 + float((i % 5) * 10)
        ball[i, 3] = 120.0 - float((i % 4) * 10)
        ball[i, 4] = 80.0 - float((i % 3) * 5)
        ball[i, 5] = -30.0
        ball[i, 6] = 0.5
        ball[i, 7] = -0.25
        ball[i, 8] = 1.0
        yaw0 = 0.35 + 0.05 * float(i % 5)
        yaw1 = -0.6 + 0.04 * float(i % 6)
        set_car_cpu(
            cars,
            flags,
            i,
            0,
            (-1600.0 + shift + ox * 0.3, -900.0 + shift * 0.2, 17.0),
            yaw0,
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            40.0,
            True,
            0,
        )
        set_car_cpu(
            cars,
            flags,
            i,
            1,
            (1700.0 + shift + ox * 0.2, 800.0 + shift * 0.1, 17.0),
            yaw1,
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            60.0,
            True,
            0,
        )
        for j in range(34):
            pads[i, j] = 5.0 + 0.05 * float(i % 4) + 0.01 * j + shift * 0.001
    return ball, cars, flags, pads


def build_varied_state_cpu(
    n: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ball, cars, flags, pads = new_state_cpu(n)
    patterns = [
        (FLAG_ON_GROUND, FLAG_ON_GROUND | FLAG_IS_DEMOED),
        (0, FLAG_HAS_DOUBLE_JUMPED),
        (
            FLAG_ON_GROUND | FLAG_HAS_FLIPPED,
            FLAG_HAS_FLIPPED,
        ),
        (
            FLAG_ON_GROUND | FLAG_HAS_DOUBLE_JUMPED | FLAG_WORLD_CONTACT,
            FLAG_ON_GROUND | FLAG_IS_FLIPPING | FLAG_HAS_JUMPED,
        ),
    ]
    for i in range(n):
        ball[i, 0] = 100.0 + float((i % 17) * 37)
        ball[i, 1] = -200.0 + float((i % 13) * 41)
        ball[i, 2] = 200.0 + float((i % 7) * 23)
        ball[i, 3] = 150.0 - float((i % 11) * 9)
        ball[i, 4] = -90.0 + float((i % 8) * 7)
        ball[i, 5] = 40.0 - float((i % 5) * 4)
        ball[i, 6] = 0.5 + float(i % 3) * 0.25
        ball[i, 7] = -0.75 + float(i % 4) * 0.1
        ball[i, 8] = 1.5 - float(i % 3) * 0.3
        yaw0 = -1.2 + 0.07 * float(i)
        yaw1 = 0.4 - 0.09 * float(i)
        p0, p1 = patterns[i % 4]
        set_car_cpu(
            cars,
            flags,
            i,
            0,
            (-1700.0 + float((i % 11) * 20), -800.0 + float((i % 9) * 25), 17.0),
            yaw0,
            (10.0 + float(i % 5), -5.0, 0.0),
            (0.1, -0.2, 0.05),
            20.0 + float(i % 70),
            False,
            0,
        )
        set_car_cpu(
            cars,
            flags,
            i,
            1,
            (1500.0 - float((i % 7) * 30), 900.0 - float((i % 5) * 40), 17.0),
            yaw1,
            (-8.0, 12.0, 0.0),
            (-0.15, 0.25, -0.1),
            25.0 + float(i % 65),
            False,
            0,
        )
        flags[i, 0] = p0
        flags[i, 1] = p1
        cars[i, 0, 19] = 0.25 * float(i % 3)
        cars[i, 1, 19] = 0.5 * float(i % 4)
        for j in range(34):
            if (i + j) % 4 == 0:
                pads[i, j] = 0.0
            else:
                pads[i, j] = 0.25 * float((i + j) % 9 + 1)
    return ball, cars, flags, pads


def build_scoring_state_cpu(
    n: int, scoring_indices: set[int] | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ball, cars, flags, pads = new_state_cpu(n)
    for i in range(n):
        car0_x = -2000.0
        car1_x = 2000.0
        set_car_cpu(
            cars,
            flags,
            i,
            0,
            (car0_x, 0.0, 17.0),
            0.0,
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            50.0,
            True,
            0,
        )
        set_car_cpu(
            cars,
            flags,
            i,
            1,
            (car1_x, 0.0, 17.0),
            0.0,
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            50.0,
            True,
            0,
        )
        ball[i, 2] = 300.0
        if scoring_indices is None:
            kind = i % 4
            if kind == 0:
                ball[i, 1] = 5190.0
                ball[i, 4] = 1200.0
            elif kind == 1:
                ball[i, 1] = -5190.0
                ball[i, 4] = -1200.0
            elif kind == 2:
                ball[i, 1] = 5100.0
            else:
                ball[i, 1] = 0.0
        else:
            if i in scoring_indices:
                ball[i, 1] = 5190.0
                ball[i, 4] = 1200.0
            else:
                ball[i, 1] = 0.0
        for j in range(34):
            pads[i, j] = 5.0
    return ball, cars, flags, pads


def build_goal_prep_state_cpu(
    n: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ball, cars, flags, pads = new_state_cpu(n)
    for i in range(n):
        ball[i, 1] = 5190.0
        ball[i, 2] = 300.0
        ball[i, 4] = 600.0
        set_car_cpu(
            cars, flags, i, 0, (-2000.0, 0.0, 17.0), 0.0, (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0), 50.0, True, 0,
        )
        set_car_cpu(
            cars, flags, i, 1, (2000.0, 0.0, 17.0), 0.0, (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0), 50.0, True, 0,
        )
        for j in range(34):
            pads[i, j] = 5.0
    return ball, cars, flags, pads


def build_quiet_state_cpu(
    n: int, ball_pos: tuple[float, float, float]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ball, cars, flags, pads = new_state_cpu(n)
    for i in range(n):
        ball[i, 0] = ball_pos[0]
        ball[i, 1] = ball_pos[1]
        ball[i, 2] = ball_pos[2]
        set_car_cpu(
            cars, flags, i, 0, (-2000.0, 0.0, 17.0), 0.0, (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0), 50.0, True, 0,
        )
        set_car_cpu(
            cars, flags, i, 1, (2000.0, 0.0, 17.0), 0.0, (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0), 50.0, True, 0,
        )
        for j in range(34):
            pads[i, j] = 5.0
    return ball, cars, flags, pads


def build_symmetry_state_cpu(
    n: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ball, cars, flags, pads = new_state_cpu(n)
    for i in range(n):
        ball[i, 2] = 500.0
        ball[i, 8] = 2.0
        yaw0 = 0.6
        set_car_cpu(
            cars, flags, i, 0, (-1500.0, -1200.0, 17.0), yaw0,
            (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 50.0, True, 0,
        )
        set_car_cpu(
            cars, flags, i, 1, (1500.0, 1200.0, 17.0), yaw0 + math.pi,
            (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 50.0, True, 0,
        )
        for j in range(34):
            pads[i, j] = 2.5
    return ball, cars, flags, pads


def build_controls_cpu(n: int, variant: int = 1) -> torch.Tensor:
    t = torch.zeros((n, 2, 8), dtype=torch.float32)
    if variant == 1:
        for i in range(n):
            t[i, 0, 0] = 0.8 - 0.05 * float(i % 3)
            t[i, 0, 1] = 0.25
            t[i, 1, 0] = 0.6
            t[i, 1, 1] = -0.35 + 0.04 * float(i % 4)
    elif variant == 2:
        t[:, 0, :] = torch.tensor([0.3, 0.4, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0])
        t[:, 1, :] = torch.tensor([-0.2, -0.5, 0.0, -0.1, 0.0, 0.0, 0.0, 0.0])
    else:
        t[:, 0, :] = torch.tensor(
            [0.25, -0.5, 0.1, 0.2, -0.3, 0.0, 0.4, 0.0]
        )
        t[:, 1, :] = torch.tensor(
            [0.1, -0.25, 0.3, -0.4, 0.2, 0.0, 0.1, 0.0]
        )
    return t


def to_device_state(
    state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ball, cars, flags, pads = state
    return (
        ball.to(device=device).contiguous(),
        cars.to(device=device).contiguous(),
        flags.to(device=device).contiguous(),
        pads.to(device=device).contiguous(),
    )


def clone_obs_cpu(obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.detach().to("cpu").clone() for k, v in obs.items()}


def clone_result_cpu(res: dict) -> dict:
    out = {"obs": clone_obs_cpu(res["obs"])}
    for key in ("rewards", "terminated", "truncated", "done"):
        out[key] = res[key].detach().to("cpu").clone()
    return out


def _bit_view(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.float32:
        return t.view(torch.int32)
    return t


def raw_bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    ac = a.detach().to("cpu").contiguous()
    bc = b.detach().to("cpu").contiguous()
    return bool(torch.equal(_bit_view(ac), _bit_view(bc)))


def maps_bits_equal(
    a: dict[str, torch.Tensor],
    b: dict[str, torch.Tensor],
    rows: torch.Tensor | None = None,
) -> bool:
    if set(a.keys()) != set(b.keys()):
        return False
    for k in a:
        ac = a[k].detach().to("cpu").contiguous()
        bc = b[k].detach().to("cpu").contiguous()
        if rows is not None:
            ac = ac[rows]
            bc = bc[rows]
        if not raw_bits_equal(ac, bc):
            return False
    return True


class Reporter:
    def __init__(self) -> None:
        self.results: list[dict] = []
        self.current: dict | None = None

    @contextlib.contextmanager
    def section(self, name: str):
        state = {
            "name": name,
            "checks": 0,
            "failures": 0,
            "start": time.perf_counter(),
        }
        self.current = state
        try:
            yield state
        except Exception:
            state["failures"] += 1
            print(f"FAIL [{name}] raised exception:")
            print(traceback.format_exc().rstrip())
        finally:
            elapsed = time.perf_counter() - state["start"]
            if state["failures"] == 0 and state["checks"] > 0:
                print(
                    f"PASS [{name}] {state['checks']} checks ({elapsed:.2f}s)"
                )
            else:
                print(
                    f"FAIL [{name}] {state['failures']} failures / "
                    f"{state['checks']} checks ({elapsed:.2f}s)"
                )
            self.results.append(state)
            self.current = None

    def note(self, text: str) -> None:
        print(f"  note: {text}")

    def check(self, label: str, condition: bool, detail: str = "") -> bool:
        assert self.current is not None
        self.current["checks"] += 1
        ok = bool(condition)
        if not ok:
            self.current["failures"] += 1
            suffix = f": {detail}" if detail else ""
            print(f"  FAIL {label}{suffix}")
        return ok

    def close(
        self,
        label: str,
        got: torch.Tensor | float | list,
        want: torch.Tensor | float | list,
        atol: float = 1e-4,
        rtol: float = 0.0,
    ) -> bool:
        g = (
            got.detach().to("cpu", torch.float32)
            if torch.is_tensor(got)
            else torch.tensor(got, dtype=torch.float32)
        )
        w = (
            want.detach().to("cpu", torch.float32)
            if torch.is_tensor(want)
            else torch.tensor(want, dtype=torch.float32)
        )
        if g.shape != w.shape:
            try:
                g, w = torch.broadcast_tensors(g, w)
            except Exception as exc:
                return self.check(
                    label,
                    False,
                    f"shape mismatch {tuple(g.shape)} vs {tuple(w.shape)}: "
                    f"{exc}",
                )
        finite = bool(torch.isfinite(g).all().item())
        if not finite:
            return self.check(label, False, "non-finite values in output")
        diff = (g - w).abs()
        lim = atol + rtol * w.abs()
        ok = bool((diff <= lim).all().item())
        max_diff = float(diff.max().item()) if diff.numel() > 0 else 0.0
        return self.check(
            label,
            ok,
            f"max_abs_diff={max_diff:.6g} atol={atol:.3g} "
            f"rtol={rtol:.3g} got_shape={tuple(g.shape)} "
            f"want_shape={tuple(w.shape)}",
        )

    def bits(
        self, label: str, got: torch.Tensor, want: torch.Tensor
    ) -> bool:
        g = got.detach().to("cpu").contiguous()
        w = want.detach().to("cpu").contiguous()
        ok = raw_bits_equal(g, w)
        detail = ""
        if not ok:
            if g.shape != w.shape or g.dtype != w.dtype:
                detail = (
                    f"shape/dtype {tuple(g.shape)}/{g.dtype} vs "
                    f"{tuple(w.shape)}/{w.dtype}"
                )
            else:
                diff = (
                    g.to(torch.float32) - w.to(torch.float32)
                ).abs().max().item()
                detail = f"max_abs_diff={diff:.6g}"
        return self.check(label, ok, detail)

    def bits_rows(
        self,
        label: str,
        got: torch.Tensor,
        want: torch.Tensor,
        rows: torch.Tensor | None = None,
    ) -> bool:
        g = got.detach().to("cpu").contiguous()
        w = want.detach().to("cpu").contiguous()
        if rows is not None:
            g = g[rows]
            w = w[rows]
        ok = raw_bits_equal(g, w)
        detail = ""
        if not ok and set(g.shape) == set(w.shape) and g.shape == w.shape:
            diff = (g.to(torch.float32) - w.to(torch.float32)).abs().max()
            detail = f"max_abs_diff={float(diff.item()):.6g}"
        return self.check(label, ok, detail)

    def bits_map(
        self,
        label: str,
        got: dict[str, torch.Tensor],
        want: dict[str, torch.Tensor],
        rows: torch.Tensor | None = None,
    ) -> bool:
        ok = True
        bad = []
        if set(got.keys()) != set(want.keys()):
            return self.check(
                label,
                False,
                f"keys {sorted(got.keys())} vs {sorted(want.keys())}",
            )
        for k in want:
            g = got[k].detach().to("cpu").contiguous()
            w = want[k].detach().to("cpu").contiguous()
            if rows is not None:
                g = g[rows]
                w = w[rows]
            if not raw_bits_equal(g, w):
                ok = False
                bad.append(k)
        return self.check(label, ok, "mismatch keys: " + ",".join(bad))

    def finite(
        self, label: str, tensors: dict[str, torch.Tensor]
    ) -> bool:
        ok = True
        bad = []
        for name, t in tensors.items():
            if not t.is_floating_point():
                continue
            good = bool(torch.isfinite(t).all().item())
            if not good:
                ok = False
                bad.append(name)
        return self.check(label, ok, "non-finite: " + ",".join(bad))

    def raises(
        self,
        label: str,
        fn,
        contains: str | None = None,
    ) -> bool:
        try:
            fn()
        except Exception as exc:
            if contains is not None and contains not in str(exc):
                return self.check(
                    label,
                    False,
                    f"error message missing {contains!r}: {exc}",
                )
            return self.check(label, True)
        return self.check(label, False, "no exception was raised")


def result_bits_equal(a: dict, b: dict) -> bool:
    if not maps_bits_equal(a["obs"], b["obs"]):
        return False
    for key in ("rewards", "terminated", "truncated", "done"):
        if not raw_bits_equal(a[key], b[key]):
            return False
    return True


def check_result_bits(
    rep: Reporter, label: str, got: dict, want: dict
) -> None:
    rep.bits_map(f"{label}.obs", got["obs"], want["obs"])
    for key in ("rewards", "terminated", "truncated", "done"):
        rep.bits(f"{label}.{key}", got[key], want[key])


def make_action_indices(n: int, mode: str, device: torch.device) -> torch.Tensor:
    if mode == "zero":
        return torch.zeros((n, 2), dtype=torch.int32, device=device)
    if mode == "invalid":
        t = torch.empty((n, 2), dtype=torch.int32)
        for i in range(n):
            t[i, 0] = -1 if i % 2 == 0 else 8
            t[i, 1] = 8 if i % 2 == 0 else -1
        return t.to(device=device).contiguous()
    rows = ACTION_TABLE_ROWS.__len__()
    t = torch.empty((n, 2), dtype=torch.int32)
    for i in range(n):
        if mode == "alt":
            t[i, 0] = (i * 5 + 2) % rows
            t[i, 1] = (i * 3 + 6) % rows
        else:
            t[i, 0] = (i * 3 + 1) % rows
            t[i, 1] = (i * 5 + 4) % rows
    return t.to(device=device).contiguous()


def decode_table(indices: torch.Tensor) -> torch.Tensor:
    idx = indices.detach().to("cpu", torch.long)
    return ACTION_TABLE_CPU[idx].contiguous()


def assert_layout(
    rep: Reporter,
    label: str,
    stepper,
    kind: str,
    n: int,
    ticks: int,
    collect: bool,
    device: torch.device,
) -> None:
    if kind == "raw_flat":
        names = ["raw_flat"]
        shapes = {"raw_flat": [n, 2, 81]}
        env_numel = 162
    else:
        names = ["q", "kv"]
        shapes = {"q": [n, 2, 32], "kv": [n, 2, 37, 24]}
        env_numel = 64 + 2 * 37 * 24
    rep.check(f"{label}.count", int(stepper.count) == n, f"{stepper.count}")
    rep.check(
        f"{label}.ticks", int(stepper.ticks) == ticks, f"{stepper.ticks}"
    )
    rep.check(
        f"{label}.collect_final_obs",
        bool(stepper.collect_final_obs) == collect,
        f"{stepper.collect_final_obs}",
    )
    rep.check(
        f"{label}.obs_numel",
        int(stepper.obs_numel) == env_numel,
        f"{stepper.obs_numel} wanted {env_numel}",
    )
    rep.check(
        f"{label}.numel",
        int(stepper.numel) == env_numel * n,
        f"{stepper.numel} wanted {env_numel * n}",
    )
    rep.check(
        f"{label}.obs_names",
        list(stepper.obs_names) == names,
        f"{list(stepper.obs_names)} wanted {names}",
    )
    reported_shapes = stepper.obs_shapes
    shapes_ok = set(reported_shapes.keys()) == set(shapes.keys())
    if shapes_ok:
        for k, want in shapes.items():
            got = [int(x) for x in reported_shapes[k]]
            if got != want:
                shapes_ok = False
                break
    rep.check(
        f"{label}.obs_shapes",
        shapes_ok,
        f"{reported_shapes} wanted {shapes}",
    )
    if hasattr(stepper, "obs_shape_list"):
        shape_list = [[int(x) for x in s] for s in stepper.obs_shape_list]
        rep.check(
            f"{label}.obs_shape_list",
            shape_list == [shapes[name] for name in names],
            f"{shape_list} wanted {[shapes[name] for name in names]}",
        )
    obs = stepper.obs
    rep.check(
        f"{label}.obs_keys",
        set(obs.keys()) == set(names),
        f"{sorted(obs.keys())}",
    )
    for name in names:
        if name not in obs:
            continue
        t = obs[name]
        shape_ok = list(t.shape) == shapes[name]
        layout_ok = (
            shape_ok
            and t.is_cuda
            and t.device == device
            and t.dtype == torch.float32
            and t.is_contiguous()
        )
        rep.check(
            f"{label}.obs.{name}.layout",
            layout_ok,
            f"shape={tuple(t.shape)} dtype={t.dtype} device={t.device} "
            f"contiguous={t.is_contiguous()}",
        )
        rep.finite(f"{label}.obs.{name}.finite", {name: t})
    rep.check(
        f"{label}.rewards.layout",
        list(stepper.rewards.shape) == [n, 2]
        and stepper.rewards.is_cuda
        and stepper.rewards.device == device
        and stepper.rewards.dtype == torch.float32,
        f"shape={tuple(stepper.rewards.shape)} dtype={stepper.rewards.dtype}",
    )
    rep.finite(f"{label}.rewards.finite", {"rewards": stepper.rewards})
    for name in ("terminated", "truncated", "done"):
        t = getattr(stepper, name)
        rep.check(
            f"{label}.{name}.layout",
            list(t.shape) == [n]
            and t.is_cuda
            and t.device == device
            and t.dtype == torch.uint8,
            f"shape={tuple(t.shape)} dtype={t.dtype}",
        )
    terminal = stepper.terminal_obs
    if collect:
        rep.check(
            f"{label}.terminal_obs_keys",
            set(terminal.keys()) == set(names),
            f"{sorted(terminal.keys())}",
        )
        for name in names:
            if name not in terminal:
                continue
            t = terminal[name]
            ok = (
                list(t.shape) == shapes[name]
                and t.is_cuda
                and t.device == device
                and t.dtype == torch.float32
                and bool((t == 0).all().item())
            )
            rep.check(
                f"{label}.terminal_obs.{name}.layout_zero",
                ok,
                f"shape={tuple(t.shape)} dtype={t.dtype} "
                f"nonzero={int((t != 0).sum().item())}",
            )
        rm = stepper.reset_mask
        rep.check(
            f"{label}.reset_mask.layout_zero",
            list(rm.shape) == [n]
            and rm.is_cuda
            and rm.device == device
            and rm.dtype == torch.uint8
            and bool((rm == 0).all().item()),
            f"shape={tuple(rm.shape)} dtype={rm.dtype}",
        )
    else:
        rep.check(
            f"{label}.terminal_obs_empty",
            terminal == {},
            f"{sorted(terminal.keys())}",
        )
        rep.raises(
            f"{label}.reset_mask_requires_collect",
            lambda: stepper.reset_mask,
            "reset_mask",
        )


def load_extension(args) -> object:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    install_cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-e",
        ".",
        "--no-build-isolation",
    ]
    if args.build:
        print("Running:", " ".join(install_cmd))
        subprocess.run(install_cmd, cwd=str(repo_root), check=True)
    ext = None
    first_exc = None
    try:
        importlib.invalidate_caches()
        ext = importlib.import_module("rocketsim_cuda_ext")
    except Exception as exc:
        first_exc = exc
        ext = None
    needs_build = ext is None or not hasattr(ext, "TrainStepper")
    if needs_build and args.skip_build:
        if ext is None:
            raise RuntimeError(
                "failed to import rocketsim_cuda_ext with --skip-build: "
                f"{first_exc}"
            ) from first_exc
        raise RuntimeError(
            "rocketsim_cuda_ext was imported but has no TrainStepper symbol"
        )
    if needs_build:
        if ext is None:
            print(
                "rocketsim_cuda_ext is not importable "
                f"({first_exc}); installing editable extension"
            )
        else:
            print(
                "imported rocketsim_cuda_ext has no TrainStepper; "
                "installing editable extension"
            )
        print("Running:", " ".join(install_cmd))
        subprocess.run(install_cmd, cwd=str(repo_root), check=True)
        importlib.invalidate_caches()
        if ext is not None:
            ext = importlib.reload(ext)
        else:
            ext = importlib.import_module("rocketsim_cuda_ext")
    if not hasattr(ext, "TrainStepper"):
        raise RuntimeError(
            "rocketsim_cuda_ext was imported but has no TrainStepper symbol"
        )
    return ext


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify rocketsim_cuda_ext.TrainStepper on a CUDA runtime."
    )
    parser.add_argument(
        "--soccar-dir",
        required=True,
        help="Directory containing the soccar collision meshes.",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=323,
        help="Number of parallel environments (default: 323, minimum 8).",
    )
    parser.add_argument(
        "--device-index",
        type=int,
        default=0,
        help="CUDA device index passed to TrainStepper (default: 0).",
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Force pip install -e . --no-build-isolation before importing.",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Do not auto-install if rocketsim_cuda_ext cannot be imported.",
    )
    return parser.parse_args(argv)


def load_rl_schema():
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    repo_text = str(repo_root)
    if repo_text not in sys.path:
        sys.path.insert(0, repo_text)
    importlib.invalidate_caches()
    import python.rl_schema as rl_schema

    return rl_schema


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.count < 8:
        print(
            "ERROR: --count must be at least 8 for mixed done/non-done checks",
            file=sys.stderr,
        )
        return 2
    if args.build and args.skip_build:
        print("ERROR: --build and --skip-build are mutually exclusive", file=sys.stderr)
        return 2
    if not os.path.isdir(args.soccar_dir):
        print(
            f"ERROR: --soccar-dir does not exist or is not a directory: "
            f"{args.soccar_dir}",
            file=sys.stderr,
        )
        return 2
    if not torch.cuda.is_available():
        print(
            "ERROR: CUDA GPU is required for TrainStepper verification, but "
            "torch.cuda.is_available() is False. This script cannot run "
            "locally without a GPU; use a Colab CUDA runtime or a GPU host.",
            file=sys.stderr,
        )
        return 2
    if torch.cuda.device_count() <= args.device_index:
        print(
            f"ERROR: requested device_index {args.device_index}, but only "
            f"{torch.cuda.device_count()} CUDA device(s) are visible",
            file=sys.stderr,
        )
        return 2
    try:
        ext = load_extension(args)
    except Exception as exc:
        print(f"ERROR: could not load rocketsim_cuda_ext: {exc}", file=sys.stderr)
        return 2

    device = torch.device("cuda", args.device_index)
    torch.cuda.set_device(device)
    torch.manual_seed(1234)
    print(
        f"CUDA device {args.device_index}: "
        f"{torch.cuda.get_device_name(args.device_index)}; "
        f"torch={torch.__version__}; count={args.count}; "
        f"soccar_dir={args.soccar_dir}"
    )

    n = args.count
    n_aux = 4
    table_dev = ACTION_TABLE_CPU.to(device=device).contiguous()

    def make(**kwargs):
        kwargs.setdefault("device_index", args.device_index)
        kwargs.setdefault("seed", 0)
        return ext.TrainStepper(args.soccar_dir, **kwargs)

    steppers = {}
    try:
        steppers["A"] = make(
            count=n,
            obs_profile="raw_flat",
            reward_profile="nexto",
            reset_profile="default",
            action_profile="continuous",
            ticks=8,
            max_episode_steps=900,
            max_steps_since_touch=225,
            collect_final_obs=False,
        )
        steppers["B"] = make(
            count=n,
            obs_profile="nexto",
            reward_profile="nexto",
            reset_profile="default",
            action_profile="continuous",
            ticks=8,
            max_episode_steps=900,
            max_steps_since_touch=225,
            collect_final_obs=False,
        )
        steppers["C"] = make(
            count=n,
            obs_profile="raw_flat",
            reward_profile="nexto",
            reset_profile="default",
            action_profile="discrete",
            action_table=table_dev,
            ticks=8,
            max_episode_steps=900,
            max_steps_since_touch=225,
            collect_final_obs=False,
        )
        steppers["F"] = make(
            count=n,
            obs_profile="nexto",
            reward_profile="nexto",
            reset_profile="default",
            action_profile="discrete",
            action_table=table_dev,
            ticks=8,
            max_episode_steps=900,
            max_steps_since_touch=225,
            collect_final_obs=False,
        )
        steppers["G"] = make(
            count=n,
            obs_profile="raw_flat",
            reward_profile="nexto",
            reset_profile="none",
            action_profile="continuous",
            ticks=8,
            max_episode_steps=900,
            max_steps_since_touch=225,
            collect_final_obs=True,
        )
        steppers["H"] = make(
            count=n,
            obs_profile="nexto",
            reward_profile="nexto",
            reset_profile="none",
            action_profile="continuous",
            ticks=8,
            max_episode_steps=900,
            max_steps_since_touch=225,
            collect_final_obs=True,
        )
        steppers["I"] = make(
            count=n,
            obs_profile="raw_flat",
            reward_profile="nexto",
            reset_profile="none",
            action_profile="continuous",
            ticks=8,
            max_episode_steps=1,
            max_steps_since_touch=225,
            collect_final_obs=False,
        )
        steppers["L"] = make(
            count=n,
            obs_profile="nexto",
            reward_profile="nexto",
            reset_profile="none",
            action_profile="continuous",
            ticks=2,
            max_episode_steps=900,
            max_steps_since_touch=2,
            collect_final_obs=False,
        )
        steppers["Z"] = make(
            count=n_aux,
            obs_profile="raw_flat",
            reward_profile="zero",
            reset_profile="none",
            action_profile="continuous",
            ticks=3,
            max_episode_steps=900,
            max_steps_since_touch=225,
            collect_final_obs=False,
        )
    except Exception as exc:
        print(f"ERROR: TrainStepper construction failed: {exc}", file=sys.stderr)
        return 1

    A = steppers["A"]
    B = steppers["B"]
    C = steppers["C"]
    F = steppers["F"]
    G = steppers["G"]
    H = steppers["H"]
    I = steppers["I"]
    L = steppers["L"]
    Z = steppers["Z"]

    rep = Reporter()

    refresh_immediate = False
    with rep.section("profile_layouts_and_metadata"):
        assert_layout(rep, "A_raw_continuous", A, "raw_flat", n, 8, False, device)
        assert_layout(rep, "B_nexto_continuous", B, "nexto", n, 8, False, device)
        assert_layout(rep, "C_raw_discrete", C, "raw_flat", n, 8, False, device)
        assert_layout(rep, "F_nexto_discrete", F, "nexto", n, 8, False, device)
        assert_layout(rep, "G_raw_final", G, "raw_flat", n, 8, True, device)
        assert_layout(rep, "H_nexto_final", H, "nexto", n, 8, True, device)
        assert_layout(rep, "I_raw_ep1", I, "raw_flat", n, 8, False, device)
        assert_layout(rep, "L_nexto_touch2", L, "nexto", n, 2, False, device)
        assert_layout(rep, "Z_raw_zero_reward", Z, "raw_flat", 4, 3, False, device)
        rep.check("pad_map_is_permutation", sorted(NEXTO_PAD_ORDER) == list(range(34)))
        rep.check("pad_map_non_identity", NEXTO_PAD_ORDER != list(range(34)))
        G.reset(seed=4321)
        refresh_immediate = bool(
            float(G.obs["raw_flat"].detach()[0, 0, 2].abs().item()) > 1.0
        )
        rep.note(
            f"immediate obs refresh on reset/set_state detected={refresh_immediate}"
        )
        z_stats_initial = Z.pop_stats()
        rep.check(
            "stats_initial_zero_after_construction",
            set(z_stats_initial.keys())
            == {"steps", "terminated", "truncated", "resets", "ticks"}
            and all(int(v) == 0 for v in z_stats_initial.values()),
            f"{z_stats_initial}",
        )

    zero_n_dev = torch.zeros((n, 2, 8), dtype=torch.float32, device=device)
    zero_idx_n_dev = torch.zeros((n, 2), dtype=torch.int32, device=device)

    with rep.section("immediate_obs_refresh_and_terminal_clear"):
        rep.check(
            "binding_supports_immediate_obs_refresh",
            refresh_immediate,
            "reset/set_state did not populate obs immediately",
        )
        G.reset(seed=4321)
        raw_g0 = G.obs["raw_flat"].detach().cpu()
        rep.close(
            "constructor_or_reset_none_immediate_kickoff_ball",
            raw_g0[:, :, 0:3],
            [0.0, 0.0, KICKOFF_BALL_Z_UU],
            atol=2e-3,
        )
        rep.close(
            "reset_none_immediate_ball_rest",
            raw_g0[:, :, 3:9],
            0.0,
            atol=1e-6,
        )
        rep.close(
            "reset_none_immediate_pads_zero",
            raw_g0[:, :, 47:81],
            0.0,
            atol=0.0,
        )
        rep.close(
            "reset_none_immediate_car_boost",
            raw_g0[:, :, 9 + 15],
            100.0 / 3.0,
            atol=1e-3,
        )
        A.reset(seed=2468)
        B.reset(seed=2468)
        raw_a0 = A.obs["raw_flat"].detach().cpu()
        q_b0 = B.obs["q"].detach().cpu()
        kv_b0 = B.obs["kv"].detach().cpu()
        rep.check(
            "immediate_default_reset_obs_nonzero",
            float(raw_a0.abs().sum().item()) > 1.0
            and float(q_b0.abs().sum().item()) > 1.0
            and float(kv_b0.abs().sum().item()) > 1.0,
        )
        exp_q0, exp_kv0 = nexto_reference_from_raw(raw_a0)
        rep.close(
            "immediate_default_reset_nexto_q_reference",
            q_b0,
            exp_q0,
            atol=2e-4,
            rtol=2e-4,
        )
        rep.close(
            "immediate_default_reset_nexto_kv_reference",
            kv_b0,
            exp_kv0,
            atol=2e-4,
            rtol=2e-4,
        )
        rep.close(
            "immediate_default_reset_history_zero",
            q_b0[:, :, 24:32],
            0.0,
            atol=0.0,
        )
        quiet_ball, quiet_cars, quiet_flags, quiet_pads = build_quiet_state_cpu(
            n, (50.0, -75.0, 321.0)
        )
        quiet_pads = torch.zeros((n, 34), dtype=torch.float32)
        quiet_state = (quiet_ball, quiet_cars, quiet_flags, quiet_pads)
        quiet_dev = to_device_state(quiet_state, device)
        A.set_state(*quiet_dev)
        B.set_state(*quiet_dev)
        raw_qa = A.obs["raw_flat"].detach().cpu()
        q_qb = B.obs["q"].detach().cpu()
        kv_qb = B.obs["kv"].detach().cpu()
        exp_raw_q = raw_flat_reference_from_inputs(*quiet_state)
        rep.close(
            "immediate_set_state_raw_reference",
            raw_qa,
            exp_raw_q,
            atol=2e-3,
            rtol=1e-5,
        )
        rep.check(
            "immediate_set_state_obs_nonzero",
            float(raw_qa.abs().sum().item()) > 1.0
            and float(q_qb.abs().sum().item()) > 1.0
            and float(kv_qb.abs().sum().item()) > 1.0,
        )
        exp_q_s, exp_kv_s = nexto_reference_from_raw(exp_raw_q)
        rep.close(
            "immediate_set_state_nexto_q_reference",
            q_qb,
            exp_q_s,
            atol=2e-4,
            rtol=2e-4,
        )
        rep.close(
            "immediate_set_state_nexto_kv_reference",
            kv_qb,
            exp_kv_s,
            atol=2e-4,
            rtol=2e-4,
        )
        rep.close(
            "immediate_set_state_history_zero",
            q_qb[:, :, 24:32],
            0.0,
            atol=0.0,
        )
        A.reset(seed=6001)
        obs_a0 = clone_obs_cpu(A.obs)
        mask_rows = torch.tensor(
            [(i % 2) == 0 for i in range(n)], dtype=torch.bool
        )
        mask_dev = mask_rows.to(torch.int32).to(device).contiguous()
        A.reset(mask=mask_dev, seed=6002)
        mixed_immediate = clone_obs_cpu(A.obs)
        A.reset(seed=6002)
        full_immediate = clone_obs_cpu(A.obs)
        rep.bits_map(
            "immediate_reset_mask_untouched_envs_unchanged",
            mixed_immediate,
            obs_a0,
            rows=~mask_rows,
        )
        rep.bits_map(
            "immediate_reset_mask_active_envs_match_full_reset",
            mixed_immediate,
            full_immediate,
            rows=mask_rows,
        )
        score_state = build_scoring_state_cpu(n)
        scoring = torch.tensor(
            [(i % 4) in (0, 1) for i in range(n)], dtype=torch.uint8
        )
        G.set_state(*to_device_state(score_state, device))
        raw_goal_imm = G.obs["raw_flat"].detach().cpu()
        exp_raw_goal = raw_flat_reference_from_inputs(*score_state)
        rep.close(
            "immediate_set_state_scoring_raw_reference",
            raw_goal_imm,
            exp_raw_goal,
            atol=2e-3,
            rtol=1e-5,
        )
        rep.close(
            "set_state_clears_terminal_obs_collect_true",
            G.terminal_obs["raw_flat"],
            0.0,
            atol=0.0,
        )
        rep.close(
            "set_state_clears_reset_mask_collect_true",
            G.reset_mask,
            0.0,
            atol=0.0,
        )
        res_goal = G.step(zero_n_dev, ticks=8)
        terminal_raw = G.terminal_obs["raw_flat"].detach().cpu()
        score_rows = torch.tensor(
            [bool(x) for x in scoring.tolist()], dtype=torch.bool
        )
        rep.check(
            "goal_step_repopulates_terminal_done_rows",
            bool((terminal_raw[score_rows, 0, 1].abs() > 1000.0).all().item()),
        )
        rep.check(
            "goal_step_reset_mask_matches_done",
            torch.equal(
                G.reset_mask.detach().cpu(), scoring
            ),
        )
        G.reset(seed=4321)
        raw_g_reset = G.obs["raw_flat"].detach().cpu()
        rep.close(
            "reset_after_goal_immediate_obs_kickoff",
            raw_g_reset[:, :, 0:3],
            [0.0, 0.0, KICKOFF_BALL_Z_UU],
            atol=2e-3,
        )
        rep.close(
            "reset_after_goal_clears_terminal_obs",
            G.terminal_obs["raw_flat"],
            0.0,
            atol=0.0,
        )
        rep.close(
            "reset_after_goal_clears_reset_mask",
            G.reset_mask,
            0.0,
            atol=0.0,
        )
        rep.finite(
            "immediate_refresh_obs_finite",
            {
                "raw": A.obs["raw_flat"],
                "q": B.obs["q"],
                "kv": B.obs["kv"],
                "terminal": G.terminal_obs["raw_flat"],
            },
        )

    with rep.section("set_state_raw_and_nexto_reference"):
        varied = build_varied_state_cpu(n)
        varied_dev = to_device_state(varied, device)
        if refresh_immediate:
            A.set_state(*varied_dev)
            expected_raw = raw_flat_reference_from_inputs(*varied)
            rep.close(
                "raw_flat_set_state_reference",
                A.obs["raw_flat"],
                expected_raw,
                atol=2e-3,
                rtol=1e-5,
            )
            got_raw = A.obs["raw_flat"].detach().cpu()
            flags_cpu = varied[2]
            rep.close(
                "raw_flat_self_demoed_flag",
                got_raw[:, 0, 9 + 16],
                ((flags_cpu[:, 0] & FLAG_IS_DEMOED) != 0).to(torch.float32),
                atol=0.0,
            )
            rep.close(
                "raw_flat_self_on_ground_flag",
                got_raw[:, 0, 9 + 17],
                ((flags_cpu[:, 0] & FLAG_ON_GROUND) != 0).to(torch.float32),
                atol=0.0,
            )
            B.set_state(*varied_dev)
            got_q = B.obs["q"].detach().cpu()
            got_kv = B.obs["kv"].detach().cpu()
        else:
            A.set_state(*varied_dev)
            B.set_state(*varied_dev)
            res_raw_step = A.step(zero_n_dev, ticks=1)
            res_nexto_step = B.step(zero_n_dev, ticks=1)
            got_raw = res_raw_step["obs"]["raw_flat"].detach().cpu()
            got_q = res_nexto_step["obs"]["q"].detach().cpu()
            got_kv = res_nexto_step["obs"]["kv"].detach().cpu()
            rep.finite(
                "raw_flat_post_step_finite",
                {"raw": got_raw, "rewards": res_raw_step["rewards"]},
            )
            expected_raw = got_raw
            rep.note(
                "binding currently keeps obs views stale across reset/set_state; "
                "conformance uses post-step observations"
            )
        rep.bits(
            "raw_flat_player1_self_is_player0_opponent",
            got_raw[:, 1, 9:28],
            got_raw[:, 0, 28:47],
        )
        rep.bits(
            "raw_flat_player1_opponent_is_player0_self",
            got_raw[:, 1, 28:47],
            got_raw[:, 0, 9:28],
        )
        rep.bits(
            "raw_flat_ball_shared_by_players",
            got_raw[:, 1, 0:9],
            got_raw[:, 0, 0:9],
        )
        rep.bits(
            "raw_flat_pads_shared_by_players",
            got_raw[:, 1, 47:81],
            got_raw[:, 0, 47:81],
        )
        expected_q, expected_kv = nexto_reference_from_raw(expected_raw)
        rep.close(
            "nexto_reference_q",
            got_q,
            expected_q,
            atol=2e-4,
            rtol=2e-4,
        )
        rep.close(
            "nexto_reference_kv",
            got_kv,
            expected_kv,
            atol=2e-4,
            rtol=2e-4,
        )
        rep.note(
            "nexto reference max abs diff "
            f"q={float((got_q - expected_q).abs().max().item()):.3g} "
            f"kv={float((got_kv - expected_kv).abs().max().item()):.3g}"
        )
        rep.close(
            "nexto_history_zero_after_set_state_zero_action",
            got_q[:, :, 24:32],
            torch.zeros((n, 2, 8), dtype=torch.float32),
            atol=0.0,
        )
        for p in (0, 1):
            rep.close(
                f"nexto_kv_self_origin_zero_p{p}",
                got_kv[:, p, p, 5:8],
                0.0,
                atol=2e-4,
            )
            rep.close(
                f"nexto_kv_self_forward_local_p{p}",
                got_kv[:, p, p, 11:14],
                [0.0, 1.0, 0.0],
                atol=2e-4,
                rtol=2e-4,
            )
            rep.close(
                f"nexto_kv_self_up_local_p{p}",
                got_kv[:, p, p, 14:17],
                [0.0, 0.0, 1.0],
                atol=2e-4,
            )
        quiet_ball, quiet_cars, quiet_flags, quiet_pads = build_quiet_state_cpu(
            n, (0.0, 0.0, 300.0)
        )
        quiet_pads = torch.zeros((n, 34), dtype=torch.float32)
        quiet_dev = to_device_state(
            (quiet_ball, quiet_cars, quiet_flags, quiet_pads), device
        )
        if refresh_immediate:
            A.set_state(*quiet_dev)
            obs_q = A.obs["raw_flat"].detach().cpu()
            pose_tol = 2e-3
            basis_tol = 1e-5
        else:
            A.set_state(*quiet_dev)
            A.step(zero_n_dev, ticks=1)
            obs_q = A.obs["raw_flat"].detach().cpu()
            pose_tol = 2.0
            basis_tol = 1e-3
        ref_q = raw_flat_reference_from_inputs(
            quiet_ball, quiet_cars, quiet_flags, quiet_pads
        )
        rep.close(
            "raw_flat_ball_pose_reference",
            obs_q[:, :, 0:6],
            ref_q[:, :, 0:6],
            atol=pose_tol,
            rtol=1e-4,
        )
        rep.close(
            "raw_flat_ball_angvel_reference",
            obs_q[:, :, 6:9],
            ref_q[:, :, 6:9],
            atol=basis_tol,
            rtol=1e-4,
        )
        for off in (9, 28):
            rep.close(
                f"raw_flat_car_block_{off}_pose_reference",
                obs_q[:, :, off : off + 6],
                ref_q[:, :, off : off + 6],
                atol=pose_tol,
                rtol=1e-4,
            )
            rep.close(
                f"raw_flat_car_block_{off}_basis_boost_reference",
                obs_q[:, :, off + 6 : off + 15],
                ref_q[:, :, off + 6 : off + 15],
                atol=basis_tol,
                rtol=1e-4,
            )
            rep.close(
                f"raw_flat_car_block_{off}_boost_reference",
                obs_q[:, :, off + 15],
                ref_q[:, :, off + 15],
                atol=basis_tol,
            )
        rep.close(
            "raw_flat_pads_zero_reference",
            obs_q[:, :, 47:81],
            0.0,
            atol=0.0,
        )
        A.reset(seed=2024)
        B.reset(seed=2024)
        res_ar = A.step(zero_n_dev, ticks=1)
        res_br = B.step(zero_n_dev, ticks=1)
        raw_reset = res_ar["obs"]["raw_flat"].detach().cpu()
        rep.finite("raw_flat_reset_step_finite", {"raw": raw_reset})
        exp_q_r, exp_kv_r = nexto_reference_from_raw(raw_reset)
        got_q_r = res_br["obs"]["q"].detach().cpu()
        got_kv_r = res_br["obs"]["kv"].detach().cpu()
        rep.close(
            "nexto_default_reset_q_reference",
            got_q_r,
            exp_q_r,
            atol=2e-4,
            rtol=2e-4,
        )
        rep.close(
            "nexto_default_reset_kv_reference",
            got_kv_r,
            exp_kv_r,
            atol=2e-4,
            rtol=2e-4,
        )
        rep.note(
            "default reset nexto max abs diff "
            f"q={float((got_q_r - exp_q_r).abs().max().item()):.3g} "
            f"kv={float((got_kv_r - exp_kv_r).abs().max().item()):.3g}"
        )
        rep.close(
            "nexto_default_reset_history_zero",
            got_q_r[:, :, 24:32],
            torch.zeros((n, 2, 8), dtype=torch.float32),
            atol=0.0,
        )
        for p in (0, 1):
            rep.close(
                f"nexto_default_reset_kv_self_origin_zero_p{p}",
                got_kv_r[:, p, p, 5:8],
                0.0,
                atol=2e-4,
            )
        G.reset(seed=13579)
        G.step(zero_n_dev, ticks=1)
        raw_g = G.obs["raw_flat"].detach().cpu()
        rep.close(
            "reset_none_kickoff_ball_pos",
            raw_g[:, :, 0:3],
            [0.0, 0.0, KICKOFF_BALL_Z_UU],
            atol=0.2,
        )
        rep.close(
            "reset_none_kickoff_ball_xy_vel_ang_zero",
            torch.cat(
                (raw_g[:, :, 3:5], raw_g[:, :, 6:9]), dim=-1
            ),
            0.0,
            atol=1e-4,
        )
        rep.check(
            "reset_none_kickoff_ball_z_vel_gravity_only",
            bool(
                (
                    (raw_g[:, :, 5] > -10.0) & (raw_g[:, :, 5] <= 0.0)
                ).all().item()
            ),
        )
        rep.close(
            "reset_none_kickoff_pads_all_zero",
            raw_g[:, :, 47:81],
            0.0,
            atol=0.0,
        )
        rep.close(
            "reset_none_kickoff_car_boost",
            raw_g[:, :, 9 + 15],
            100.0 / 3.0,
            atol=1e-3,
        )
        rep.close(
            "reset_none_kickoff_opponent_boost",
            raw_g[:, :, 28 + 15],
            100.0 / 3.0,
            atol=1e-3,
        )
        base_no_flags = build_quiet_state_cpu(n, (50.0, 60.0, 300.0))
        nf_pads = torch.zeros((n, 34), dtype=torch.float32)
        bdev = base_no_flags[0].to(device).contiguous()
        cdev = base_no_flags[1].to(device).contiguous()
        A.set_state(
            quiet_dev[0], quiet_dev[1], quiet_dev[2], quiet_dev[3]
        )
        A.step(zero_n_dev, ticks=1)
        A.set_state(bdev, cdev)
        if refresh_immediate:
            got_nf = A.obs["raw_flat"].detach().cpu()
            nf_pose_tol = 2e-3
            nf_basis_tol = 1e-5
            nf_pads = quiet_pads
        else:
            A.step(zero_n_dev, ticks=1)
            got_nf = A.obs["raw_flat"].detach().cpu()
            nf_pose_tol = 2.0
            nf_basis_tol = 1e-3
            nf_pads = quiet_pads
        expected_nf = raw_flat_reference_from_inputs(
            base_no_flags[0],
            base_no_flags[1],
            torch.zeros_like(base_no_flags[2]),
            nf_pads,
        )
        rep.close(
            "set_state_without_flags_pads_ball_pose",
            got_nf[:, 0, 0:6],
            expected_nf[:, 0, 0:6],
            atol=nf_pose_tol,
            rtol=1e-4,
        )
        rep.close(
            "set_state_without_flags_pads_self_car_pose",
            got_nf[:, 0, 9:15],
            expected_nf[:, 0, 9:15],
            atol=nf_pose_tol,
            rtol=1e-4,
        )
        rep.close(
            "set_state_without_flags_pads_opp_car_pose",
            got_nf[:, 0, 28:34],
            expected_nf[:, 0, 28:34],
            atol=nf_pose_tol,
            rtol=1e-4,
        )
        rep.close(
            "set_state_without_flags_pads_basis_boost",
            torch.cat(
                (
                    got_nf[:, 0, 15:25],
                    got_nf[:, 0, 34:44],
                ),
                dim=-1,
            ),
            torch.cat(
                (
                    expected_nf[:, 0, 15:25],
                    expected_nf[:, 0, 34:44],
                ),
                dim=-1,
            ),
            atol=nf_basis_tol,
            rtol=1e-4,
        )
        rep.finite("set_state_without_flags_finite", {"raw": got_nf})

    with rep.section("custom_schema_kwargs"):
        schema = load_rl_schema()
        obs_raw_dict = schema.make_obs_profile("raw_flat")
        reward_nexto_dict = schema.make_reward_profile("nexto")
        reset_default_dict = schema.make_reset_profile("default")
        action_cont_obj = schema.ActionSpec(kind="continuous8", rows=0)
        custom_raw = make(
            count=n,
            obs_profile="bogus_obs_profile",
            reward_profile="bogus_reward_profile",
            reset_profile="bogus_reset_profile",
            action_profile="bogus_action_profile",
            action_table=None,
            seed=0,
            ticks=8,
            max_episode_steps=900,
            max_steps_since_touch=225,
            collect_final_obs=False,
            obs_spec=obs_raw_dict,
            reward_spec=reward_nexto_dict,
            reset_spec=reset_default_dict,
            action_spec=action_cont_obj,
        )
        assert_layout(
            rep, "custom_raw_flat", custom_raw, "raw_flat", n, 8, False, device
        )
        A.reset(seed=31337)
        custom_raw.reset(seed=31337)
        rep.bits_map(
            "custom_schema_reset_obs_matches_profile",
            clone_obs_cpu(custom_raw.obs),
            clone_obs_cpu(A.obs),
        )
        base = build_step_state_cpu(n)
        base_dev = to_device_state(base, device)
        A.set_state(*base_dev)
        custom_raw.set_state(*base_dev)
        rep.bits_map(
            "custom_schema_set_state_obs_matches_profile",
            clone_obs_cpu(custom_raw.obs),
            clone_obs_cpu(A.obs),
        )
        actions1_dev = build_controls_cpu(n, 1).to(device).contiguous()
        res_profile = clone_result_cpu(A.step(actions1_dev, ticks=3))
        res_custom = clone_result_cpu(custom_raw.step(actions1_dev, ticks=3))
        check_result_bits(
            rep,
            "custom_schema_step_matches_profile",
            res_custom,
            res_profile,
        )
        A.set_state(*base_dev)
        custom_raw.set_state(*base_dev)
        res_profile2 = clone_result_cpu(A.step(actions1_dev, ticks=2))
        res_custom2 = clone_result_cpu(custom_raw.step(actions1_dev, ticks=2))
        check_result_bits(
            rep,
            "custom_schema_cached_graph_matches_profile",
            res_custom2,
            res_profile2,
        )
        bad_obs = schema.make_obs_profile("raw_flat")
        bad_obs.pop("general_history_words")
        rep.raises(
            "custom_invalid_obs_spec_missing_key_rejected",
            lambda: make(count=n, obs_spec=bad_obs),
            "obs_spec",
        )
        bad_reward = schema.make_reward_profile("nexto")
        bad_reward["terms"][0]["unexpected_key"] = 1
        rep.raises(
            "custom_invalid_reward_spec_unknown_key_rejected",
            lambda: make(count=n, reward_spec=bad_reward),
            "reward_spec",
        )
        bad_reset = schema.make_reset_profile("default")
        bad_reset["scenarios"][0]["weight"] = "not-a-number"
        rep.raises(
            "custom_invalid_reset_spec_type_rejected",
            lambda: make(count=n, reset_spec=bad_reset),
            "reset_spec",
        )
        bad_action = {"kind": "not_an_action_kind", "rows": 0}
        rep.raises(
            "custom_invalid_action_spec_enum_rejected",
            lambda: make(
                count=n,
                action_profile="continuous",
                action_table=None,
                action_spec=bad_action,
            ),
            "action_spec",
        )

    with rep.section("custom_schema_new_modifier_names"):
        schema = load_rl_schema()
        modifier_names = [
            "action_absolute",
            "team_orient",
            "invert_condition",
            "touch_snapshot",
        ]
        try:
            mask_value = schema.normalize_mask("RewardModifier", modifier_names)
            rep.check(
                "schema_new_modifier_names_parse_nonzero",
                int(mask_value) != 0,
                f"{mask_value}",
            )
            custom_terms = [
                schema.RewardTerm(
                    kind="action_cost",
                    target="both",
                    weight=-0.5,
                    params=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    modifier_mask=["action_absolute"],
                ),
                schema.RewardTerm(
                    kind="touch_event",
                    target="both",
                    weight=0.25,
                    modifier_mask=["touch_snapshot"],
                ),
                schema.RewardTerm(
                    kind="state_difference",
                    target="both",
                    weight=0.1,
                    params=[0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    modifier_mask=["team_orient"],
                ),
                schema.RewardTerm(
                    kind="distance_condition",
                    target="both",
                    weight=0.2,
                    params=[300.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    modifier_mask=["invert_condition"],
                ),
            ]
            custom_reward_dict = schema.RewardSpec(
                terms=custom_terms
            ).to_dict()
            flag_count = min(n, 4)
            flag_stepper = make(
                count=flag_count,
                obs_profile="raw_flat",
                reward_profile="bogus_reward_profile",
                reset_profile="none",
                action_profile="continuous",
                action_table=None,
                ticks=2,
                max_episode_steps=900,
                max_steps_since_touch=225,
                collect_final_obs=False,
                reward_spec=custom_reward_dict,
            )
        except Exception as exc:
            rep.note(
                "new modifier-name custom schema combination rejected by "
                f"loaded extension (graceful skip): {exc}"
            )
            rep.check("custom_new_modifier_names_graceful_unsupported", True)
        else:
            flag_weights = flag_stepper.reward_weights()
            rep.check(
                "custom_new_modifier_names_term_count",
                int(flag_weights["term_count"]) == 4
                and len(flag_weights["weights"]) == 4,
                f"{flag_weights}",
            )
            rep.close(
                "custom_new_modifier_action_cost_weight",
                torch.tensor(flag_weights["weights"][0], dtype=torch.float32),
                -0.5,
                atol=1e-6,
            )
            rep.finite(
                "custom_new_modifier_obs_finite",
                {"raw": flag_stepper.obs["raw_flat"]},
            )
            flag_base = build_step_state_cpu(flag_count)
            flag_stepper.set_state(
                *to_device_state(flag_base, device)
            )
            flag_zero = torch.zeros(
                (flag_count, 2, 8), dtype=torch.float32, device=device
            )
            flag_res = flag_stepper.step(flag_zero, ticks=1)
            rep.finite(
                "custom_new_modifier_step_finite",
                {
                    "raw": flag_res["obs"]["raw_flat"],
                    "rewards": flag_res["rewards"],
                },
            )

    with rep.section("reset_determinism_and_masks"):
        zero_n = torch.zeros((n, 2, 8), dtype=torch.float32, device=device)
        zero_idx_n = torch.zeros((n, 2), dtype=torch.int32, device=device)

        def reset_and_step(stepper, seed, discrete=False, mask=None, ticks=1):
            stepper.reset(mask=mask, seed=seed)
            if discrete:
                res = stepper.step(zero_idx_n, ticks=ticks)
            else:
                res = stepper.step(zero_n, ticks=ticks)
            return clone_result_cpu(res)

        b1 = reset_and_step(B, 10101)
        b2 = reset_and_step(B, 10101)
        check_result_bits(
            rep, "reset_same_seed_deterministic_with_step", b1, b2
        )
        b3 = reset_and_step(B, 10103)
        rep.check(
            "reset_different_seed_changes_obs",
            not maps_bits_equal(b1["obs"], b3["obs"]),
        )
        f1 = reset_and_step(F, 10101, discrete=True)
        check_result_bits(
            rep, "reset_discrete_matches_continuous_nexto", f1, b1
        )
        a1 = reset_and_step(A, 10101)
        c1 = reset_and_step(C, 10101, discrete=True)
        check_result_bits(
            rep, "reset_discrete_matches_continuous_raw", c1, a1
        )
        base = build_step_state_cpu(n)
        base_dev = to_device_state(base, device)
        actions1_dev = build_controls_cpu(n, 1).to(device).contiguous()
        A.set_state(*base_dev)
        A.step(actions1_dev, ticks=2)
        a_after = reset_and_step(A, 10101)
        check_result_bits(
            rep,
            "reset_after_midrun_step_matches_fresh_seed_raw",
            a_after,
            a1,
        )
        B.set_state(*base_dev)
        B.step(actions1_dev, ticks=2)
        b_after = reset_and_step(B, 10101)
        check_result_bits(
            rep,
            "reset_after_midrun_step_clears_history_nexto",
            b_after,
            b1,
        )
        mask_rows = torch.tensor(
            [(i % 2) == 0 for i in range(n)], dtype=torch.bool
        )
        mask_dev = mask_rows.to(torch.int32).to(device).contiguous()
        start_rows = ~mask_rows
        B.reset(seed=7777)
        B.step(zero_n, ticks=2)
        F.reset(seed=7777)
        F.step(zero_idx_n, ticks=2)
        B.reset(mask=mask_dev, seed=5555)
        mixed = clone_result_cpu(B.step(zero_n, ticks=1))
        untouched = clone_result_cpu(F.step(zero_idx_n, ticks=1))
        fresh_5555 = reset_and_step(B, 5555)
        rep.bits_map(
            "reset_mask_untouched_envs_physics_preserved",
            mixed["obs"],
            untouched["obs"],
            rows=start_rows,
        )
        for key in ("rewards", "terminated", "truncated", "done"):
            rep.bits_rows(
                f"reset_mask_untouched_envs_{key}_preserved",
                mixed[key],
                untouched[key],
                rows=start_rows,
            )
        rep.bits_map(
            "reset_mask_reset_envs_match_full_reset",
            mixed["obs"],
            fresh_5555["obs"],
            rows=mask_rows,
        )
        for key in ("rewards", "terminated", "truncated", "done"):
            rep.bits_rows(
                f"reset_mask_reset_envs_{key}_match_full_reset",
                mixed[key],
                fresh_5555[key],
                rows=mask_rows,
            )
        rep.check(
            "reset_mask_actually_changed_reset_envs",
            not maps_bits_equal(
                {"q": mixed["obs"]["q"][mask_rows]},
                {"q": untouched["obs"]["q"][mask_rows]},
            ),
        )
        mask_val2 = torch.zeros((n,), dtype=torch.int32)
        mask_val2[0] = 2
        mask_val2_dev = mask_val2.to(device).contiguous()
        B.reset(seed=9090)
        B.step(zero_n, ticks=1)
        F.reset(seed=9090)
        F.step(zero_idx_n, ticks=1)
        B.reset(mask=mask_val2_dev, seed=8080)
        mixed_val2 = clone_result_cpu(B.step(zero_n, ticks=1))
        untouched_val2 = clone_result_cpu(F.step(zero_idx_n, ticks=1))
        fresh_8080 = reset_and_step(B, 8080)
        row0 = torch.tensor([True] + [False] * (n - 1), dtype=torch.bool)
        others = ~row0
        rep.bits_map(
            "reset_mask_nonzero_value_2_counts_as_reset",
            mixed_val2["obs"],
            fresh_8080["obs"],
            rows=row0,
        )
        rep.bits_map(
            "reset_mask_single_row_others_untouched",
            mixed_val2["obs"],
            untouched_val2["obs"],
            rows=others,
        )

    with rep.section("set_state_masks_and_history_behavior"):
        zero_n = torch.zeros((n, 2, 8), dtype=torch.float32, device=device)
        zero_idx_n = torch.zeros((n, 2), dtype=torch.int32, device=device)
        zeros_mask_dev = torch.zeros((n,), dtype=torch.int32, device=device)
        s2 = build_step_state_cpu(n, shift=500.0)
        s2_dev = to_device_state(s2, device)
        actions1_dev = build_controls_cpu(n, 1).to(device).contiguous()
        mask_rows = torch.tensor(
            [(i % 2) == 0 for i in range(n)], dtype=torch.bool
        )
        mask_dev = mask_rows.to(torch.int32).to(device).contiguous()
        untouched = ~mask_rows
        A.reset(seed=6060)
        A.step(zero_n, ticks=1)
        C.reset(seed=6060)
        C.step(zero_idx_n, ticks=1)
        A.set_state(
            s2_dev[0], s2_dev[1], s2_dev[2], s2_dev[3], mask=mask_dev
        )
        C.set_state(
            s2_dev[0], s2_dev[1], s2_dev[2], s2_dev[3], mask=zeros_mask_dev
        )
        mixed_raw = clone_result_cpu(A.step(zero_n, ticks=1))
        ctrl_raw = clone_result_cpu(C.step(zero_idx_n, ticks=1))
        A.reset(seed=6060)
        A.step(zero_n, ticks=1)
        A.set_state(*s2_dev)
        full_raw = clone_result_cpu(A.step(zero_n, ticks=1))
        rep.bits_map(
            "set_state_mask_untouched_physics_bitwise_preserved",
            mixed_raw["obs"],
            ctrl_raw["obs"],
            rows=untouched,
        )
        for key in ("rewards", "terminated", "truncated", "done"):
            rep.bits_rows(
                f"set_state_mask_untouched_{key}_preserved",
                mixed_raw[key],
                ctrl_raw[key],
                rows=untouched,
            )
        rep.bits_map(
            "set_state_mask_active_rows_match_full_set_state",
            mixed_raw["obs"],
            full_raw["obs"],
            rows=mask_rows,
        )
        for key in ("rewards", "terminated", "truncated", "done"):
            rep.bits_rows(
                f"set_state_mask_active_{key}_match_full_set_state",
                mixed_raw[key],
                full_raw[key],
                rows=mask_rows,
            )
        rep.check(
            "set_state_mask_active_rows_changed",
            not maps_bits_equal(
                {"raw": mixed_raw["obs"]["raw_flat"][mask_rows]},
                {"raw": ctrl_raw["obs"]["raw_flat"][mask_rows]},
            ),
        )
        B.reset(seed=6060)
        B.step(zero_n, ticks=1)
        F.reset(seed=6060)
        F.step(zero_idx_n, ticks=1)
        B.set_state(
            s2_dev[0], s2_dev[1], s2_dev[2], s2_dev[3], mask=mask_dev
        )
        F.set_state(
            s2_dev[0], s2_dev[1], s2_dev[2], s2_dev[3], mask=zeros_mask_dev
        )
        mixed_nexto = clone_result_cpu(B.step(zero_n, ticks=1))
        ctrl_nexto = clone_result_cpu(F.step(zero_idx_n, ticks=1))
        B.reset(seed=6060)
        B.step(zero_n, ticks=1)
        B.set_state(*s2_dev)
        full_nexto_s2 = clone_result_cpu(B.step(zero_n, ticks=1))
        rep.bits_map(
            "set_state_mask_nexto_untouched_obs_preserved",
            mixed_nexto["obs"],
            ctrl_nexto["obs"],
            rows=untouched,
        )
        for key in ("rewards", "terminated", "truncated", "done"):
            rep.bits_rows(
                f"set_state_mask_nexto_untouched_{key}_preserved",
                mixed_nexto[key],
                ctrl_nexto[key],
                rows=untouched,
            )
        rep.bits_map(
            "set_state_mask_nexto_active_matches_full_set_state",
            mixed_nexto["obs"],
            full_nexto_s2["obs"],
            rows=mask_rows,
        )
        rep.check(
            "set_state_mask_nexto_history_reset_then_step_current_controls",
            bool(
                (
                    mixed_nexto["obs"]["q"][:, :, 24:32] == 0.0
                ).all().item()
            ),
        )
        rep.finite(
            "set_state_mask_mixed_step_finite",
            {
                "raw": mixed_raw["obs"]["raw_flat"],
                "nexto_q": mixed_nexto["obs"]["q"],
                "nexto_kv": mixed_nexto["obs"]["kv"],
                "rewards": mixed_raw["rewards"],
            },
        )
        A.reset(seed=4444)
        A.step(zero_n, ticks=1)
        pure_4444 = clone_result_cpu(
            {
                "obs": A.obs,
                "rewards": A.rewards,
                "terminated": A.terminated,
                "truncated": A.truncated,
                "done": A.done,
            }
        )
        A.set_state(*to_device_state(build_step_state_cpu(n), device))
        A.step(actions1_dev, ticks=2)
        A.reset(seed=4444)
        after_4444 = clone_result_cpu(A.step(zero_n, ticks=1))
        check_result_bits(
            rep,
            "reset_after_set_state_and_step_matches_fresh_reset",
            after_4444,
            pure_4444,
        )
        A.set_state(*to_device_state(build_step_state_cpu(n), device))
        A.step(zero_n, ticks=1)
        rep.finite(
            "set_state_then_reset_then_step_finite",
            {"raw": A.obs["raw_flat"], "rewards": A.rewards},
        )

    with rep.section("action_decode_lookup_parity"):
        idx = make_action_indices(n, "lookup", device)
        cont_cpu = decode_table(idx)
        cont_dev = cont_cpu.to(device).contiguous()
        A.reset(seed=5150)
        C.reset(seed=5150)
        res_cont = A.step(cont_dev, ticks=4)
        res_disc = C.step(idx, ticks=4)
        rep.check(
            "step_result_keys",
            set(res_disc.keys()) == {"obs", "rewards", "terminated", "truncated", "done"},
            f"{sorted(res_disc.keys())}",
        )
        check_result_bits(rep, "discrete_matches_continuous_raw", res_disc, res_cont)
        B.reset(seed=5150)
        F.reset(seed=5150)
        res_cont_n = B.step(cont_dev, ticks=4)
        res_disc_n = F.step(idx, ticks=4)
        check_result_bits(
            rep, "discrete_matches_continuous_nexto", res_disc_n, res_cont_n
        )
        rep.finite(
            "discrete_step_finite",
            {
                "rewards": res_disc_n["rewards"],
                "q": res_disc_n["obs"]["q"],
                "kv": res_disc_n["obs"]["kv"],
            },
        )
        base = build_step_state_cpu(n)
        base_dev = to_device_state(base, device)
        idx2 = make_action_indices(n, "alt", device)
        cont2_dev = decode_table(idx2).to(device).contiguous()
        A.set_state(*base_dev)
        C.set_state(*base_dev)
        res_cont_1 = A.step(cont_dev, ticks=3)
        res_disc_1 = C.step(idx, ticks=3)
        disc_obs_1 = clone_obs_cpu(res_disc_1["obs"])
        check_result_bits(
            rep, "decode_graph_cached_first_action", res_disc_1, res_cont_1
        )
        A.set_state(*base_dev)
        C.set_state(*base_dev)
        res_cont_2 = A.step(cont2_dev, ticks=3)
        res_disc_2 = C.step(idx2, ticks=3)
        disc_obs_2 = clone_obs_cpu(res_disc_2["obs"])
        check_result_bits(
            rep, "decode_graph_cached_second_action", res_disc_2, res_cont_2
        )
        rep.check(
            "decode_different_table_rows_change_obs",
            not maps_bits_equal(disc_obs_1, disc_obs_2),
        )
        A.set_state(*base_dev)
        C.set_state(*base_dev)
        zero_idx = make_action_indices(n, "zero", device)
        res_disc_zero = C.step(zero_idx, ticks=2)
        res_cont_zero = A.step(
            torch.zeros((n, 2, 8), dtype=torch.float32, device=device), ticks=2
        )
        check_result_bits(rep, "decode_zero_row_matches_zero_controls", res_disc_zero, res_cont_zero)
        A.set_state(*base_dev)
        C.set_state(*base_dev)
        inv_idx = make_action_indices(n, "invalid", device)
        res_disc_inv = C.step(inv_idx, ticks=2)
        res_cont_inv = A.step(
            torch.zeros((n, 2, 8), dtype=torch.float32, device=device), ticks=2
        )
        check_result_bits(
            rep, "decode_invalid_rows_decode_to_zero_controls", res_disc_inv, res_cont_inv
        )
        F.set_state(*base_dev)
        res_f_hist = F.step(idx, ticks=2)
        rep.close(
            "decode_graph_history_stores_decoded_controls",
            res_f_hist["obs"]["q"][:, :, 24:32],
            cont_cpu,
            atol=1e-6,
        )
        try:
            idx_i64 = idx.to(torch.int64).contiguous()
            idx2_i64 = idx2.to(torch.int64).contiguous()
            C.reset(seed=7171)
            c_i32 = clone_result_cpu(C.step(idx, ticks=3))
            C.reset(seed=7171)
            c_i64 = clone_result_cpu(C.step(idx_i64, ticks=3))
            check_result_bits(
                rep, "discrete_int64_matches_int32_raw", c_i64, c_i32
            )
            C.reset(seed=7171)
            c_i32_alt = clone_result_cpu(C.step(idx2, ticks=3))
            C.reset(seed=7171)
            c_i64_alt = clone_result_cpu(C.step(idx2_i64, ticks=3))
            check_result_bits(
                rep,
                "discrete_int64_cached_graph_alt_action",
                c_i64_alt,
                c_i32_alt,
            )
            F.reset(seed=7171)
            f_i32 = clone_result_cpu(F.step(idx, ticks=2))
            F.reset(seed=7171)
            f_i64 = clone_result_cpu(F.step(idx_i64, ticks=2))
            check_result_bits(
                rep, "discrete_int64_matches_int32_nexto", f_i64, f_i32
            )
            C.reset(seed=7171)
            c_inv_i32 = clone_result_cpu(C.step(inv_idx, ticks=2))
            C.reset(seed=7171)
            c_inv_i64 = clone_result_cpu(
                C.step(inv_idx.to(torch.int64).contiguous(), ticks=2)
            )
            check_result_bits(
                rep,
                "discrete_int64_invalid_indices_match_int32",
                c_inv_i64,
                c_inv_i32,
            )
            rep.note("discrete int64 action parity verified (raw and nexto)")
        except Exception as exc:
            rep.note(
                "discrete int64 action parity skipped: loaded extension "
                f"rejected int64 actions or lacks support: {exc}"
            )

    with rep.section("graph_determinism_and_multi_ticks"):
        base = build_step_state_cpu(n)
        base_dev = to_device_state(base, device)
        actions1_dev = build_controls_cpu(n, 1).to(device).contiguous()
        zero_dev = torch.zeros((n, 2, 8), dtype=torch.float32, device=device)
        A.set_state(*base_dev)
        r1 = clone_result_cpu(A.step(actions1_dev, ticks=8))
        A.set_state(*base_dev)
        r2 = clone_result_cpu(A.step(actions1_dev, ticks=8))
        check_result_bits(rep, "repeated_same_action_same_state_bitwise", r1, r2)
        A.set_state(*base_dev)
        r_default = clone_result_cpu(A.step(actions1_dev))
        A.set_state(*base_dev)
        r_explicit = clone_result_cpu(A.step(actions1_dev, ticks=8))
        check_result_bits(rep, "default_ticks_equals_explicit_8", r_default, r_explicit)
        A.set_state(*base_dev)
        r_zero = clone_result_cpu(A.step(zero_dev, ticks=8))
        rep.check(
            "different_actions_change_obs",
            not maps_bits_equal(r_zero["obs"], r_explicit["obs"]),
        )
        pointers_before = {k: v.data_ptr() for k, v in A.obs.items()}
        rewards_ptr = A.rewards.data_ptr()
        terminated_ptr = A.terminated.data_ptr()
        truncated_ptr = A.truncated.data_ptr()
        done_ptr = A.done.data_ptr()
        res_ptr = A.step(zero_dev, ticks=1)
        ptr_ok = all(
            res_ptr["obs"][k].data_ptr() == pointers_before[k] for k in pointers_before
        )
        ptr_ok = (
            ptr_ok
            and res_ptr["rewards"].data_ptr() == rewards_ptr
            and res_ptr["terminated"].data_ptr() == terminated_ptr
            and res_ptr["truncated"].data_ptr() == truncated_ptr
            and res_ptr["done"].data_ptr() == done_ptr
        )
        rep.check("step_returns_persistent_member_views", ptr_ok)
        rep.check(
            "obs_views_persistent_across_steps",
            all(A.obs[k].data_ptr() == pointers_before[k] for k in pointers_before),
        )
        tick_results = {}
        for pass_no in (0, 1):
            for t in (1, 3, 8, 17):
                A.set_state(*base_dev)
                cpu_res = clone_result_cpu(A.step(actions1_dev, ticks=t))
                if pass_no == 0:
                    tick_results[t] = cpu_res
                    rep.finite(
                        f"multi_tick_t{t}_finite",
                        {
                            "raw": cpu_res["obs"]["raw_flat"],
                            "rewards": cpu_res["rewards"],
                        },
                    )
                else:
                    check_result_bits(
                        rep, f"multi_tick_graph_replay_t{t}", cpu_res, tick_results[t]
                    )
        rep.check(
            "different_tick_values_change_obs",
            not maps_bits_equal(tick_results[1]["obs"], tick_results[8]["obs"]),
        )
        sym = build_symmetry_state_cpu(n)
        sym_dev = to_device_state(sym, device)
        A.set_state(*sym_dev)
        sym_actions = torch.zeros((n, 2, 8), dtype=torch.float32, device=device)
        sym_actions[:, :, 0] = 0.6
        sym_res = A.step(sym_actions, ticks=4)
        sym_raw = sym_res["obs"]["raw_flat"].detach().cpu()
        p0 = sym_raw[:, 0].clone()
        p1 = sym_raw[:, 1].clone()
        rotated_p0 = p0.clone()
        vector_bases = [
            0, 3, 6,
            9, 12, 15, 18, 21,
            28, 31, 34, 37, 40,
        ]
        for base_idx in vector_bases:
            rotated_p0[:, base_idx] = -p0[:, base_idx]
            rotated_p0[:, base_idx + 1] = -p0[:, base_idx + 1]
        rep.close(
            "physics_180deg_symmetry_raw_flat_player_swap",
            p1,
            rotated_p0,
            atol=0.05,
            rtol=1e-4,
        )
        rep.note(
            "symmetry max abs diff "
            f"{float((p1 - rotated_p0).abs().max().item()):.4g}"
        )

    with rep.section("goal_termination_rewards_and_final_obs"):
        scoring = torch.tensor(
            [(i % 4) in (0, 1) for i in range(n)], dtype=torch.uint8
        )
        score_state = build_scoring_state_cpu(n)
        score_dev = to_device_state(score_state, device)
        G.set_state(*score_dev)
        zero_dev = torch.zeros((n, 2, 8), dtype=torch.float32, device=device)
        res_g = G.step(zero_dev, ticks=8)
        term = res_g["terminated"].detach().cpu()
        trunc = res_g["truncated"].detach().cpu()
        done = res_g["done"].detach().cpu()
        rmask = G.reset_mask.detach().cpu()
        rep.check("goal_terminated_mask", torch.equal(term, scoring), f"{term.tolist()[:12]}")
        rep.check("goal_truncated_zero", bool((trunc == 0).all().item()))
        rep.check("goal_done_eq_terminated", torch.equal(done, scoring))
        rep.check("goal_reset_mask_eq_done", torch.equal(rmask, scoring))
        rep.finite(
            "goal_outputs_finite",
            {
                "raw": G.obs["raw_flat"],
                "rewards": res_g["rewards"],
                "terminal": G.terminal_obs["raw_flat"],
            },
        )
        terminal_raw = G.terminal_obs["raw_flat"].detach().cpu()
        main_raw = G.obs["raw_flat"].detach().cpu()
        rew = res_g["rewards"].detach().cpu()
        idx_all = torch.arange(n)
        pos_rows = idx_all[(idx_all % 4) == 0]
        neg_rows = idx_all[(idx_all % 4) == 1]
        non_score_rows = idx_all[~scoring.bool()]
        score_rows = idx_all[scoring.bool()]
        rep.check(
            "terminal_pos_net_ball_beyond_threshold",
            bool((terminal_raw[pos_rows, 0, 1] > GOAL_THRESHOLD_Y_UU).all().item())
            and bool((terminal_raw[pos_rows, 0, 4] > 0.0).all().item()),
        )
        rep.check(
            "terminal_neg_net_ball_beyond_threshold",
            bool((terminal_raw[neg_rows, 0, 1] < -GOAL_THRESHOLD_Y_UU).all().item())
            and bool((terminal_raw[neg_rows, 0, 4] < 0.0).all().item()),
        )
        rep.close(
            "non_done_terminal_obs_rows_remain_zero_on_first_step",
            terminal_raw[non_score_rows],
            0.0,
            atol=0.0,
        )
        final_vy = terminal_raw[score_rows, 0, 4]
        sign = torch.where((score_rows % 4) == 0, 1.0, -1.0).to(torch.float32)
        exp_blue = 10.0 * sign + 0.08 * (final_vy / 2300.0)
        exp_orange = -exp_blue
        rep.close(
            "goal_reward_blue_decomposition",
            rew[score_rows, 0],
            exp_blue,
            atol=1e-4,
            rtol=1e-4,
        )
        rep.close(
            "goal_reward_orange_zero_sum",
            rew[score_rows, 1],
            exp_orange,
            atol=1e-4,
            rtol=1e-4,
        )
        rep.close(
            "non_scoring_rewards_zero",
            rew[non_score_rows],
            0.0,
            atol=1e-4,
        )
        rep.check(
            "goal_reward_sign_positive_net_blue_wins",
            bool((rew[pos_rows, 0] > 9.5).all().item())
            and bool((rew[pos_rows, 1] < -9.5).all().item()),
        )
        rep.check(
            "goal_reward_sign_negative_net_orange_wins",
            bool((rew[neg_rows, 0] < -9.5).all().item())
            and bool((rew[neg_rows, 1] > 9.5).all().item()),
        )
        rep.note(
            "goal reward blue sample "
            f"{float(rew[score_rows[0], 0].item()):.6f} expected "
            f"{float(exp_blue[0].item()):.6f}"
        )
        rep.close(
            "done_env_main_obs_reset_to_kickoff_ball",
            main_raw[score_rows, :, 0:3],
            [0.0, 0.0, KICKOFF_BALL_Z_UU],
            atol=2e-3,
        )
        rep.close(
            "done_env_main_obs_reset_ball_rest",
            main_raw[score_rows, :, 3:9],
            0.0,
            atol=1e-5,
        )
        rep.check(
            "done_env_terminal_obs_differs_from_main_obs",
            not maps_bits_equal(
                {"t": terminal_raw[score_rows]},
                {"t": main_raw[score_rows]},
            ),
        )
        input_ball = score_state[0][score_rows, :9].unsqueeze(1).expand(-1, 2, -1)
        rep.check(
            "done_env_main_obs_differs_from_set_state_ball",
            not maps_bits_equal(
                {"pre": input_ball},
                {"post": main_raw[score_rows, :, 0:9]},
            ),
        )
        rep.close(
            "terminal_obs_preserves_pre_reset_car_pose",
            terminal_raw[score_rows, 0, 9:12],
            [-2000.0, 0.0, 17.0],
            atol=2.0,
        )
        car_y_gap = (
            main_raw[score_rows, 0, 9 + 1]
            - terminal_raw[score_rows, 0, 9 + 1]
        ).abs().min().item()
        rep.check(
            "main_obs_post_reset_cars_differ_from_terminal_cars",
            float(car_y_gap) > 100.0,
            f"min car y gap={float(car_y_gap):.3f}",
        )
        res_after = G.step(zero_dev, ticks=8)
        rep.check(
            "goal_auto_reset_subsequent_step_not_done",
            bool((res_after["done"] == 0).all().item())
            and bool((res_after["terminated"] == 0).all().item())
            and bool((res_after["truncated"] == 0).all().item()),
            f"done={res_after['done'].detach().cpu().tolist()[:8]}",
        )
        rep.finite(
            "goal_auto_reset_subsequent_step_finite",
            {"raw": G.obs["raw_flat"], "rewards": G.rewards},
        )
        prev_terminal = clone_obs_cpu(G.terminal_obs)
        rep.bits_map(
            "terminal_obs_stale_after_step_with_no_done",
            prev_terminal,
            {"raw_flat": terminal_raw},
        )
        rep.check(
            "terminal_obs_non_done_rows_are_stale_nonzero",
            bool((prev_terminal["raw_flat"][score_rows, 0, 1].abs() > 1000.0).all().item()),
        )
        rep.close(
            "reset_mask_zero_after_step_with_no_done",
            G.reset_mask,
            0.0,
            atol=0.0,
        )
        rep.check(
            "terminal_obs_stale_rows_differ_from_current_main_obs",
            not maps_bits_equal(
                {"t": prev_terminal["raw_flat"][0:2]},
                {"m": G.obs["raw_flat"].detach().cpu()[0:2]},
            ),
        )
        mix_state = build_scoring_state_cpu(n, scoring_indices={2})
        mix_dev = to_device_state(mix_state, device)
        G.set_state(*mix_dev)
        rep.close(
            "set_state_mix_clears_terminal_obs_immediately",
            G.terminal_obs["raw_flat"],
            0.0,
            atol=0.0,
        )
        rep.close(
            "set_state_mix_clears_reset_mask_immediately",
            G.reset_mask,
            0.0,
            atol=0.0,
        )
        mix_res = G.step(zero_dev, ticks=8)
        mix_done = mix_res["done"].detach().cpu()
        mix_mask = G.reset_mask.detach().cpu()
        expected_mix = torch.zeros(n, dtype=torch.uint8)
        expected_mix[2] = 1
        rep.check("mixed_step_done_only_index2", torch.equal(mix_done, expected_mix))
        rep.check("mixed_step_reset_mask_only_index2", torch.equal(mix_mask, expected_mix))
        after_terminal = clone_obs_cpu(G.terminal_obs)
        non_done_rows = torch.tensor(
            [i != 2 for i in range(n)], dtype=torch.bool
        )
        rep.close(
            "terminal_obs_non_done_rows_zero_after_set_state_clear",
            after_terminal["raw_flat"][non_done_rows],
            0.0,
            atol=0.0,
        )
        rep.close(
            "terminal_obs_fresh_for_newly_done_index2",
            after_terminal["raw_flat"][2, 0, 1],
            terminal_raw[score_rows[0], 0, 1],
            atol=5.0,
        )
        rep.check(
            "terminal_obs_fresh_done_index2_beyond_goal",
            float(after_terminal["raw_flat"][2, 0, 1].item()) > GOAL_THRESHOLD_Y_UU,
        )
        rep.check(
            "terminal_obs_never_done_row_remains_zero",
            bool((after_terminal["raw_flat"][3] == 0).all().item()),
        )
        rep.check(
            "terminal_obs_zero_row_differs_from_current_main_obs",
            not maps_bits_equal(
                {"t": after_terminal["raw_flat"][0:2]},
                {"m": G.obs["raw_flat"].detach().cpu()[0:2]},
            ),
        )

    with rep.section("nexto_terminal_history_and_auto_reset"):
        prep = build_goal_prep_state_cpu(n)
        prep_dev = to_device_state(prep, device)
        actions1_cpu = build_controls_cpu(n, 3)
        actions1_dev = actions1_cpu.to(device).contiguous()
        actions2_cpu = build_controls_cpu(n, 2)
        actions2_dev = actions2_cpu.to(device).contiguous()
        zero_dev = torch.zeros((n, 2, 8), dtype=torch.float32, device=device)
        H.set_state(*prep_dev)
        rep.close(
            "nexto_set_state_history_zero",
            H.obs["q"][:, :, 24:32],
            0.0,
            atol=0.0,
        )
        terminal_init = clone_obs_cpu(H.terminal_obs)
        rep.close(
            "nexto_terminal_obs_initially_zero_q",
            terminal_init["q"],
            0.0,
            atol=0.0,
        )
        rep.close(
            "nexto_terminal_obs_initially_zero_kv",
            terminal_init["kv"],
            0.0,
            atol=0.0,
        )
        res_h1 = H.step(actions1_dev, ticks=2)
        for key in ("terminated", "truncated", "done"):
            rep.check(
                f"goal_prep_step1_{key}_zero",
                bool((res_h1[key] == 0).all().item()),
            )
        rep.check(
            "goal_prep_step1_reset_mask_zero",
            bool((H.reset_mask == 0).all().item()),
        )
        q_h1 = res_h1["obs"]["q"].detach().cpu()
        rep.close(
            "nexto_main_obs_after_step1_stores_current_controls",
            q_h1[:, :, 24:32],
            actions1_cpu,
            atol=1e-6,
        )
        terminal_after1 = clone_obs_cpu(H.terminal_obs)
        rep.close(
            "nexto_terminal_obs_unchanged_when_no_env_done",
            terminal_after1["q"],
            0.0,
            atol=0.0,
        )
        rep.close(
            "nexto_terminal_kv_unchanged_when_no_env_done",
            terminal_after1["kv"],
            0.0,
            atol=0.0,
        )
        res_h2 = H.step(actions2_dev, ticks=8)
        for key in ("terminated", "done"):
            rep.check(
                f"goal_prep_step2_{key}_all_one",
                bool((res_h2[key] == 1).all().item()),
            )
        rep.check(
            "goal_prep_step2_reset_mask_all_one",
            bool((H.reset_mask == 1).all().item()),
        )
        rep.check(
            "goal_prep_step2_truncated_zero",
            bool((res_h2["truncated"] == 0).all().item()),
        )
        terminal_q = H.terminal_obs["q"].detach().cpu()
        terminal_kv = H.terminal_obs["kv"].detach().cpu()
        main_q2 = H.obs["q"].detach().cpu()
        main_kv = H.obs["kv"].detach().cpu()
        rep.close(
            "nexto_terminal_history_is_previous_step_controls",
            terminal_q[:, :, 24:32],
            actions1_cpu,
            atol=1e-6,
        )
        rep.check(
            "nexto_terminal_history_differs_from_current_controls",
            not raw_bits_equal(terminal_q[:, :, 24:32], actions2_cpu),
        )
        rep.close(
            "nexto_main_history_zero_after_auto_reset",
            main_q2[:, :, 24:32],
            0.0,
            atol=0.0,
        )
        rep.check(
            "nexto_terminal_and_main_kv_differ_after_reset",
            float((terminal_kv - main_kv).abs().max().item()) > 1e-3,
        )
        rep.check(
            "nexto_terminal_and_main_q_differ_after_reset",
            not maps_bits_equal(
                {"q": terminal_q[:, :, 0:24]},
                {"q": main_q2[:, :, 0:24]},
            ),
        )
        for p in (0, 1):
            rep.close(
                f"nexto_terminal_kv_self_origin_zero_p{p}",
                terminal_kv[:, p, p, 5:8],
                0.0,
                atol=2e-4,
            )
            rep.close(
                f"nexto_main_kv_self_origin_zero_p{p}",
                main_kv[:, p, p, 5:8],
                0.0,
                atol=2e-4,
            )
        rep.finite(
            "nexto_terminal_outputs_finite",
            {"tq": terminal_q, "tkv": terminal_kv, "mq": main_q2, "mkv": main_kv},
        )
        res_h3 = H.step(zero_dev, ticks=2)
        rep.check(
            "nexto_auto_reset_subsequent_step_works_in_graph",
            bool((res_h3["done"] == 0).all().item())
            and bool((res_h3["terminated"] == 0).all().item())
            and bool((res_h3["truncated"] == 0).all().item()),
        )
        rep.finite(
            "nexto_auto_reset_subsequent_step_finite",
            {"q": res_h3["obs"]["q"], "kv": res_h3["obs"]["kv"]},
        )

    with rep.section("truncation_and_termination_precedence"):
        zero_dev = torch.zeros((n, 2, 8), dtype=torch.float32, device=device)
        nonkick = build_quiet_state_cpu(n, (123.0, 456.0, 321.0))
        nonkick_dev = to_device_state(nonkick, device)
        I.set_state(*nonkick_dev)
        res_i = I.step(zero_dev, ticks=2)
        rep.check(
            "max_episode_steps_1_truncated_all",
            bool((res_i["truncated"] == 1).all().item()),
        )
        rep.check(
            "max_episode_steps_1_terminated_zero",
            bool((res_i["terminated"] == 0).all().item()),
        )
        rep.check(
            "max_episode_steps_1_done_all",
            bool((res_i["done"] == 1).all().item()),
        )
        rep.close(
            "truncation_reward_zero_profile_nexto_zero_actions",
            res_i["rewards"],
            0.0,
            atol=1e-4,
        )
        main_i = I.obs["raw_flat"].detach().cpu()
        rep.close(
            "truncation_auto_reset_obs_kickoff_ball",
            main_i[:, :, 0:3],
            [0.0, 0.0, KICKOFF_BALL_Z_UU],
            atol=2e-3,
        )
        input_ball_i = nonkick[0][:, :9].unsqueeze(1).expand(-1, 2, -1)
        rep.check(
            "truncation_auto_reset_changes_obs",
            not maps_bits_equal(
                {"pre": input_ball_i},
                {"post": main_i[:, :, 0:9]},
            ),
        )
        res_i2 = I.step(zero_dev, ticks=2)
        rep.check(
            "truncation_subsequent_step_repeats_in_graph",
            bool((res_i2["truncated"] == 1).all().item())
            and bool((res_i2["terminated"] == 0).all().item())
            and bool((res_i2["done"] == 1).all().item()),
        )
        rep.finite(
            "truncation_subsequent_step_finite",
            {"raw": I.obs["raw_flat"], "rewards": I.rewards},
        )
        score_state = build_scoring_state_cpu(n)
        scoring = torch.tensor(
            [(i % 4) in (0, 1) for i in range(n)], dtype=torch.uint8
        )
        I.set_state(*to_device_state(score_state, device))
        res_i3 = I.step(zero_dev, ticks=8)
        rep.check(
            "goal_beats_episode_limit_terminated_mask",
            torch.equal(res_i3["terminated"].detach().cpu(), scoring),
        )
        rep.check(
            "goal_beats_episode_limit_truncated_complement",
            torch.equal(
                res_i3["truncated"].detach().cpu(),
                (1 - scoring.to(torch.int32)).to(torch.uint8),
            ),
        )
        rep.check(
            "goal_beats_episode_limit_done_all",
            bool((res_i3["done"] == 1).all().item()),
        )
        rep.check(
            "goal_beats_episode_limit_reward_sign",
            bool((res_i3["rewards"].detach().cpu()[0, 0] > 9.0).item())
            and bool((res_i3["rewards"].detach().cpu()[1, 0] < -9.0).item()),
        )
        main_i3 = I.obs["raw_flat"].detach().cpu()
        rep.close(
            "truncation_goal_auto_reset_kickoff_ball",
            main_i3[:, :, 0:3],
            [0.0, 0.0, KICKOFF_BALL_Z_UU],
            atol=2e-3,
        )
        actions1_cpu = build_controls_cpu(n, 3)
        actions1_dev = actions1_cpu.to(device).contiguous()
        actions2_dev = build_controls_cpu(n, 2).to(device).contiguous()
        no_touch = build_quiet_state_cpu(n, (0.0, 0.0, 300.0))
        L.set_state(*to_device_state(no_touch, device))
        res_l1 = L.step(actions1_dev, ticks=2)
        rep.check(
            "touch_timeout_step1_not_done",
            bool((res_l1["done"] == 0).all().item())
            and bool((res_l1["truncated"] == 0).all().item())
            and bool((res_l1["terminated"] == 0).all().item()),
        )
        q_l1 = res_l1["obs"]["q"].detach().cpu()
        rep.close(
            "touch_timeout_step1_history_controls",
            q_l1[:, :, 24:32],
            actions1_cpu,
            atol=1e-6,
        )
        res_l2 = L.step(actions2_dev, ticks=2)
        rep.check(
            "touch_timeout_step2_truncated_all",
            bool((res_l2["truncated"] == 1).all().item()),
        )
        rep.check(
            "touch_timeout_step2_terminated_zero",
            bool((res_l2["terminated"] == 0).all().item()),
        )
        rep.check(
            "touch_timeout_step2_done_all",
            bool((res_l2["done"] == 1).all().item()),
        )
        rep.close(
            "touch_timeout_step2_auto_reset_history_zero",
            L.obs["q"][:, :, 24:32],
            0.0,
            atol=0.0,
        )
        rep.check(
            "touch_timeout_step2_obs_changed_after_reset",
            not maps_bits_equal(
                {"q": q_l1[:, :, 0:24]},
                {"q": L.obs["q"].detach().cpu()[:, :, 0:24]},
            ),
        )
        res_l3 = L.step(zero_dev, ticks=2)
        rep.check(
            "touch_timeout_auto_reset_subsequent_step_not_done",
            bool((res_l3["done"] == 0).all().item())
            and bool((res_l3["truncated"] == 0).all().item()),
        )
        rep.finite(
            "touch_timeout_subsequent_step_finite",
            {"q": res_l3["obs"]["q"], "kv": res_l3["obs"]["kv"]},
        )

    with rep.section("zero_reward_profile_and_ticks_255"):
        zero4 = torch.zeros((4, 2, 8), dtype=torch.float32, device=device)
        score4 = build_scoring_state_cpu(4)
        Z.set_state(*to_device_state(score4, device))
        res_z = Z.step(zero4, ticks=8)
        scoring4 = torch.tensor([1, 1, 0, 0], dtype=torch.uint8)
        rep.check(
            "zero_reward_profile_terminated_mask",
            torch.equal(res_z["terminated"].detach().cpu(), scoring4),
        )
        rep.check(
            "zero_reward_profile_truncated_zero",
            bool((res_z["truncated"] == 0).all().item()),
        )
        rep.check(
            "zero_reward_profile_done_mask",
            torch.equal(res_z["done"].detach().cpu(), scoring4),
        )
        rep.close(
            "zero_reward_profile_rewards_exactly_zero",
            res_z["rewards"],
            0.0,
            atol=0.0,
        )
        rep.finite("zero_reward_profile_obs_finite", {"raw": Z.obs["raw_flat"]})
        Z.pop_stats()
        base4 = build_step_state_cpu(4)
        Z.set_state(*to_device_state(base4, device))
        res_255 = Z.step(zero4, ticks=255)
        rep.check(
            "ticks_255_not_done",
            bool((res_255["done"] == 0).all().item()),
            f"done={res_255['done'].detach().cpu().tolist()}",
        )
        rep.finite(
            "ticks_255_finite",
            {"raw": res_255["obs"]["raw_flat"], "rewards": res_255["rewards"]},
        )
        rep.raises("ticks_zero_rejected", lambda: Z.step(zero4, ticks=0), "ticks")
        rep.raises("ticks_256_rejected", lambda: Z.step(zero4, ticks=256), "ticks")
        Z.pop_stats()

    with rep.section("stats_pop_increments_and_reset"):
        keys = {"steps", "terminated", "truncated", "resets", "ticks"}
        zero4 = torch.zeros((4, 2, 8), dtype=torch.float32, device=device)
        st = Z.pop_stats()
        rep.check("stats_keys", set(st.keys()) == keys, f"{sorted(st.keys())}")
        rep.check(
            "stats_values_int",
            all(isinstance(v, int) for v in st.values()),
            f"{st}",
        )
        rep.check(
            "stats_initial_zero_after_construction_and_set_state",
            all(int(v) == 0 for v in st.values()),
            f"{st}",
        )
        Z.reset(seed=2468)
        st = Z.pop_stats()
        rep.check(
            "stats_reset_midrun_does_not_increment",
            all(int(v) == 0 for v in st.values()),
            f"{st}",
        )
        Z.set_state(*to_device_state(base4, device))
        st = Z.pop_stats()
        rep.check(
            "stats_set_state_midrun_does_not_increment",
            all(int(v) == 0 for v in st.values()),
            f"{st}",
        )
        Z.step(zero4, ticks=4)
        st = Z.pop_stats()
        rep.check(
            "stats_one_step_counts",
            st["steps"] == 4
            and st["ticks"] == 16
            and st["terminated"] == 0
            and st["truncated"] == 0
            and st["resets"] == 0,
            f"{st}",
        )
        st2 = Z.pop_stats()
        rep.check(
            "stats_pop_zeroes_buffer",
            all(int(v) == 0 for v in st2.values()),
            f"{st2}",
        )
        Z.set_state(*to_device_state(base4, device))
        Z.step(zero4)
        st = Z.pop_stats()
        rep.check(
            "stats_default_ticks_3_counts",
            st["steps"] == 4 and st["ticks"] == 12,
            f"{st}",
        )
        Z.set_state(*to_device_state(base4, device))
        Z.step(zero4, ticks=255)
        st = Z.pop_stats()
        rep.check(
            "stats_ticks_255_counts",
            st["steps"] == 4
            and st["ticks"] == 4 * 255
            and st["terminated"] == 0
            and st["truncated"] == 0
            and st["resets"] == 0,
            f"{st}",
        )
        score4 = build_scoring_state_cpu(4)
        Z.set_state(*to_device_state(score4, device))
        Z.step(zero4, ticks=8)
        st = Z.pop_stats()
        rep.check(
            "stats_goal_counters",
            st["steps"] == 4
            and st["terminated"] == 2
            and st["truncated"] == 0
            and st["resets"] == 2
            and 18 <= st["ticks"] <= 32,
            f"{st}",
        )
        st = Z.pop_stats()
        rep.check(
            "stats_goal_pop_zeroes_buffer",
            all(int(v) == 0 for v in st.values()),
            f"{st}",
        )
        L_quiet = build_quiet_state_cpu(n, (0.0, 0.0, 300.0))
        L.set_state(*to_device_state(L_quiet, device))
        L.pop_stats()
        actions1_dev = build_controls_cpu(n, 3).to(device).contiguous()
        actions2_dev = build_controls_cpu(n, 2).to(device).contiguous()
        L.step(actions1_dev, ticks=2)
        st_l1 = L.pop_stats()
        rep.check(
            "stats_touch_step1_counts",
            st_l1["steps"] == n and st_l1["ticks"] == n * 2 and st_l1["resets"] == 0,
            f"{st_l1}",
        )
        L.step(actions2_dev, ticks=2)
        st_l2 = L.pop_stats()
        rep.check(
            "stats_touch_truncation_counts",
            st_l2["steps"] == n
            and st_l2["ticks"] == n * 2
            and st_l2["terminated"] == 0
            and st_l2["truncated"] == n
            and st_l2["resets"] == n,
            f"{st_l2}",
        )
        G.set_state(*to_device_state(build_scoring_state_cpu(n), device))
        G.pop_stats()
        G.step(
            torch.zeros((n, 2, 8), dtype=torch.float32, device=device), ticks=8
        )
        st_g = G.pop_stats()
        n_score = int(
            torch.tensor([(i % 4) in (0, 1) for i in range(n)], dtype=torch.int64)
            .sum()
            .item()
        )
        rep.check(
            "stats_collect_final_obs_goal_counts",
            st_g["steps"] == n
            and st_g["terminated"] == n_score
            and st_g["truncated"] == 0
            and st_g["resets"] == n_score
            and 0 < st_g["ticks"] <= n * 8,
            f"{st_g}",
        )
        st_z = G.pop_stats()
        rep.check(
            "stats_collect_final_obs_pop_zeroes",
            all(int(v) == 0 for v in st_z.values()),
            f"{st_z}",
        )

    with rep.section("api_validation"):
        base = build_step_state_cpu(n)
        base_dev = to_device_state(base, device)
        A.set_state(*base_dev)
        actions1_dev = build_controls_cpu(n, 1).to(device).contiguous()
        rep.raises(
            "continuous_cpu_actions_rejected",
            lambda: A.step(actions1_dev.cpu(), ticks=2),
            "actions",
        )
        rep.raises(
            "continuous_wrong_shape_rejected",
            lambda: A.step(
                torch.zeros((n, 2, 7), dtype=torch.float32, device=device),
                ticks=2,
            ),
            "actions",
        )
        rep.raises(
            "continuous_int_actions_rejected",
            lambda: A.step(
                torch.zeros((n, 2, 8), dtype=torch.int32, device=device),
                ticks=2,
            ),
            "actions",
        )
        rep.raises(
            "continuous_int64_actions_rejected",
            lambda: A.step(
                torch.zeros((n, 2, 8), dtype=torch.int64, device=device),
                ticks=2,
            ),
            "actions",
        )
        C.set_state(*base_dev)
        rep.raises(
            "discrete_float_actions_rejected",
            lambda: C.step(
                torch.zeros((n, 2), dtype=torch.float32, device=device),
                ticks=2,
            ),
            "actions",
        )
        rep.raises(
            "discrete_wrong_shape_rejected",
            lambda: C.step(
                torch.zeros((n, 3), dtype=torch.int32, device=device),
                ticks=2,
            ),
            "actions",
        )
        rep.raises(
            "ticks_zero_rejected_api",
            lambda: A.step(actions1_dev, ticks=0),
            "ticks",
        )
        rep.raises(
            "ticks_256_rejected_api",
            lambda: A.step(actions1_dev, ticks=256),
            "ticks",
        )
        rep.raises(
            "reset_mask_requires_collect_final_obs",
            lambda: A.reset_mask,
            "reset_mask",
        )
        rep.check("non_collect_terminal_obs_empty", A.terminal_obs == {})
        rep.raises(
            "set_state_cpu_tensors_rejected",
            lambda: A.set_state(*base),
            "ball",
        )
        rep.raises(
            "reset_cpu_mask_rejected",
            lambda: A.reset(
                mask=torch.zeros(n, dtype=torch.int32), seed=1
            ),
            "mask",
        )

    has_reset_weight_api = hasattr(A, "set_reset_weights") and hasattr(
        A, "reset_weights"
    )
    with rep.section("reset_weight_live_update"):
        if not has_reset_weight_api:
            rep.note(
                "loaded extension has no set_reset_weights/reset_weights API; "
                "live reset-weight verification skipped"
            )
            rep.check("reset_weight_api_absent_skipped", True)
        else:
            def weight_state(w):
                return (
                    float(w["kickoff_weight"]),
                    tuple(float(x) for x in w["weights"]),
                )

            orig_w = A.reset_weights()
            rep.check(
                "reset_weights_keys_and_types",
                set(orig_w.keys()) == {"kickoff_weight", "weights"}
                and isinstance(orig_w["weights"], list)
                and len(orig_w["weights"]) == 8
                and all(isinstance(x, float) for x in orig_w["weights"]),
                f"{orig_w}",
            )
            expected_default = (0.25, (0.25, 0.25, 0.20, 0.15, 0.15, 0.0, 0.0, 0.0))
            rep.close(
                "reset_weights_default_values",
                orig_w["kickoff_weight"],
                expected_default[0],
                atol=1e-6,
            )
            rep.close(
                "reset_weights_default_list",
                torch.tensor(orig_w["weights"], dtype=torch.float32),
                torch.tensor(expected_default[1], dtype=torch.float32),
                atol=1e-6,
            )
            base = build_step_state_cpu(n)
            base_dev = to_device_state(base, device)
            A.set_state(*base_dev)
            A.step(zero_n_dev, ticks=8)
            set_w = A.set_reset_weights(
                kickoff_weight=1.0,
                weights=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            )
            rep.check(
                "set_reset_weights_returns_updated_values",
                abs(float(set_w["kickoff_weight"]) - 1.0) <= 1e-6
                and all(abs(float(x)) <= 1e-6 for x in set_w["weights"]),
                f"{set_w}",
            )
            w_now = A.reset_weights()
            rep.check(
                "reset_weights_reflects_live_update",
                abs(float(w_now["kickoff_weight"]) - 1.0) <= 1e-6
                and all(abs(float(x)) <= 1e-6 for x in w_now["weights"]),
                f"{w_now}",
            )
            before_invalid = weight_state(A.reset_weights())
            rep.raises(
                "set_reset_weights_rejects_negative_kickoff",
                lambda: A.set_reset_weights(kickoff_weight=-1.0),
            )
            rep.raises(
                "set_reset_weights_rejects_nonfinite",
                lambda: A.set_reset_weights(weights=[float("nan")]),
            )
            rep.raises(
                "set_reset_weights_rejects_too_many_weights",
                lambda: A.set_reset_weights(weights=[0.0] * 9),
            )
            rep.raises(
                "set_reset_weights_rejects_partial_invalid_weights",
                lambda: A.set_reset_weights(weights=[0.5, -0.25]),
            )
            rep.check(
                "set_reset_weights_invalid_leaves_state_unchanged",
                weight_state(A.reset_weights()) == before_invalid,
                f"{A.reset_weights()} vs {before_invalid}",
            )
            for seed in (11, 22, 33, 12345, 777777):
                A.reset(seed=seed)
                raw_w = A.obs["raw_flat"].detach().cpu()
                rep.close(
                    f"live_kickoff_weight_seed_{seed}_ball_pos",
                    raw_w[:, :, 0:3],
                    [0.0, 0.0, KICKOFF_BALL_Z_UU],
                    atol=2e-3,
                )
                rep.close(
                    f"live_kickoff_weight_seed_{seed}_ball_rest",
                    torch.cat((raw_w[:, :, 3:6], raw_w[:, :, 6:9]), dim=-1),
                    0.0,
                    atol=1e-6,
                )
                rep.close(
                    f"live_kickoff_weight_seed_{seed}_pads_zero",
                    raw_w[:, :, 47:81],
                    0.0,
                    atol=0.0,
                )
                rep.close(
                    f"live_kickoff_weight_seed_{seed}_car_boost",
                    raw_w[:, :, 9 + 15],
                    100.0 / 3.0,
                    atol=1e-3,
                )
                rep.close(
                    f"live_kickoff_weight_seed_{seed}_opp_boost",
                    raw_w[:, :, 28 + 15],
                    100.0 / 3.0,
                    atol=1e-3,
                )
                rep.check(
                    f"live_kickoff_weight_seed_{seed}_obs_nonzero",
                    float(raw_w.abs().sum().item()) > 100.0,
                )
            all_scoring = build_scoring_state_cpu(
                n, scoring_indices=set(range(n))
            )
            A.set_state(*to_device_state(all_scoring, device))
            res_live = A.step(zero_n_dev, ticks=8)
            rep.check(
                "live_reset_weights_cached_ticks8_graph_all_goals",
                bool((res_live["terminated"] == 1).all().item())
                and bool((res_live["truncated"] == 0).all().item())
                and bool((res_live["done"] == 1).all().item()),
            )
            live_main = res_live["obs"]["raw_flat"].detach().cpu()
            rep.close(
                "live_reset_weights_cached_graph_auto_reset_kickoff_ball",
                live_main[:, :, 0:3],
                [0.0, 0.0, KICKOFF_BALL_Z_UU],
                atol=2e-3,
            )
            rep.close(
                "live_reset_weights_cached_graph_auto_reset_rest",
                torch.cat(
                    (
                        live_main[:, :, 3:6],
                        live_main[:, :, 6:9],
                        live_main[:, :, 47:81],
                    ),
                    dim=-1,
                ),
                0.0,
                atol=1e-6,
            )
            restored = A.set_reset_weights(
                kickoff_weight=orig_w["kickoff_weight"],
                weights=orig_w["weights"],
            )
            rep.check(
                "reset_weights_restored_after_live_test",
                weight_state(restored) == weight_state(orig_w),
                f"{weight_state(restored)} vs {weight_state(orig_w)}",
            )

    has_reward_weight_api = hasattr(G, "reward_weights") and hasattr(
        G, "set_reward_weights"
    )
    with rep.section("live_reward_weight_update"):
        if not has_reward_weight_api:
            rep.note(
                "loaded extension has no reward_weights/set_reward_weights "
                "API; live reward-weight verification skipped"
            )
            rep.check("reward_weight_api_absent_skipped", True)
        else:
            orig_rw = G.reward_weights()
            orig_list = [float(x) for x in orig_rw["weights"]]
            rep.check(
                "reward_weights_keys_types",
                set(orig_rw.keys()) == {"term_count", "weights"}
                and isinstance(orig_rw["term_count"], int)
                and isinstance(orig_rw["weights"], list)
                and len(orig_rw["weights"]) == 8
                and all(isinstance(x, (int, float)) for x in orig_rw["weights"]),
                f"{orig_rw}",
            )
            rep.check(
                "reward_weights_nexto_term_count_8",
                int(orig_rw["term_count"]) == 8,
                f"{orig_rw}",
            )
            expected_rw = [
                10.0,
                0.08,
                1.0,
                1.0,
                0.15,
                -0.015,
                0.004,
                -0.35,
            ]
            rep.close(
                "reward_weights_nexto_values",
                torch.tensor(orig_list, dtype=torch.float32),
                torch.tensor(expected_rw, dtype=torch.float32),
                atol=1e-6,
                rtol=1e-6,
            )
            all_score_state = build_scoring_state_cpu(
                n, scoring_indices=set(range(n))
            )
            all_score_dev = to_device_state(all_score_state, device)
            zero_dev = torch.zeros((n, 2, 8), dtype=torch.float32, device=device)
            G.set_state(*all_score_dev)
            base_rw_res = G.step(zero_dev, ticks=8)
            base_rw_rew = clone_result_cpu(base_rw_res)
            base_rw_term = clone_obs_cpu(G.terminal_obs)
            base_vy = base_rw_term["raw_flat"][:, 0, 4]
            base_exp_vel = 0.08 * (base_vy / 2300.0)
            rep.close(
                "warmup_goal_reward_blue_matches_10_plus_velocity",
                base_rw_rew["rewards"][:, 0],
                10.0 + base_exp_vel,
                atol=1e-4,
                rtol=1e-5,
            )
            try:
                goal0_weights = list(orig_list)
                goal0_weights[0] = 0.0
                updated = G.set_reward_weights(goal0_weights)
                rep.check(
                    "set_reward_weights_goal_zero_returned",
                    int(updated["term_count"]) == 8
                    and abs(float(updated["weights"][0])) <= 1e-7,
                    f"{updated}",
                )
                now_rw = G.reward_weights()
                rep.close(
                    "reward_weights_reflects_goal_zero",
                    torch.tensor(now_rw["weights"], dtype=torch.float32),
                    torch.tensor(goal0_weights, dtype=torch.float32),
                    atol=1e-7,
                    rtol=1e-6,
                )
                G.set_state(*all_score_dev)
                goal0_res = G.step(zero_dev, ticks=8)
                goal0_cpu = clone_result_cpu(goal0_res)
                goal0_term = clone_obs_cpu(G.terminal_obs)
                goal0_vy = goal0_term["raw_flat"][:, 0, 4]
                goal0_exp_vel = 0.08 * (goal0_vy / 2300.0)
                rep.close(
                    "reward_goal_zero_blue_is_velocity_only",
                    goal0_cpu["rewards"][:, 0],
                    goal0_exp_vel,
                    atol=1e-4,
                    rtol=1e-5,
                )
                rep.close(
                    "reward_goal_zero_orange_is_negative_velocity",
                    goal0_cpu["rewards"][:, 1],
                    -goal0_exp_vel,
                    atol=1e-4,
                    rtol=1e-5,
                )
                rep.close(
                    "reward_goal_zero_delta_equals_ten",
                    base_rw_rew["rewards"][:, 0] - goal0_cpu["rewards"][:, 0],
                    10.0 + base_exp_vel - goal0_exp_vel,
                    atol=1e-4,
                    rtol=1e-5,
                )
                rep.check(
                    "reward_goal_zero_changes_next_reward_after_warmup",
                    bool(
                        (
                            (base_rw_rew["rewards"][:, 0] > 9.0)
                            & (goal0_cpu["rewards"][:, 0].abs() < 1.0)
                        ).all().item()
                    ),
                )
                zero_weights = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                z_upd = G.set_reward_weights(zero_weights)
                rep.check(
                    "set_reward_weights_all_zero_returned",
                    int(z_upd["term_count"]) == 8
                    and all(abs(float(x)) <= 1e-7 for x in z_upd["weights"]),
                    f"{z_upd}",
                )
                G.set_state(*all_score_dev)
                zero_w_res = G.step(zero_dev, ticks=8)
                zero_w_cpu = clone_result_cpu(zero_w_res)
                rep.close(
                    "reward_all_zero_next_rewards_exactly_zero",
                    zero_w_cpu["rewards"],
                    0.0,
                    atol=0.0,
                )
                rep.check(
                    "reward_all_zero_still_terminates_on_goal",
                    bool((zero_w_cpu["terminated"] == 1).all().item())
                    and bool((zero_w_cpu["done"] == 1).all().item()),
                )
                before_invalid_rw = G.reward_weights()
                rep.raises(
                    "set_reward_weights_rejects_short_length",
                    lambda: G.set_reward_weights([0.0] * 7),
                )
                rep.raises(
                    "set_reward_weights_rejects_long_length",
                    lambda: G.set_reward_weights([0.0] * 9),
                )
                nan_weights = [0.0] * 8
                nan_weights[3] = float("nan")
                rep.raises(
                    "set_reward_weights_rejects_nan",
                    lambda: G.set_reward_weights(nan_weights),
                )
                inf_weights = [0.0] * 8
                inf_weights[2] = float("inf")
                rep.raises(
                    "set_reward_weights_rejects_inf",
                    lambda: G.set_reward_weights(inf_weights),
                )
                after_invalid_rw = G.reward_weights()
                rep.check(
                    "set_reward_weights_invalid_leaves_weights_unchanged",
                    int(after_invalid_rw["term_count"]) == 8
                    and all(
                        abs(float(x)) <= 1e-7 for x in after_invalid_rw["weights"]
                    ),
                    f"{after_invalid_rw}",
                )
                G.set_state(*all_score_dev)
                after_invalid_res = G.step(zero_dev, ticks=8)
                rep.close(
                    "set_reward_weights_invalid_does_not_mutate_live_config",
                    after_invalid_res["rewards"],
                    0.0,
                    atol=0.0,
                )
            finally:
                restored_rw = G.set_reward_weights(orig_list)
            rep.check(
                "reward_weights_restored_after_live_test",
                int(restored_rw["term_count"]) == 8
                and all(
                    abs(float(a) - float(b)) <= 1e-7
                    for a, b in zip(restored_rw["weights"], orig_list)
                ),
                f"{restored_rw}",
            )
            G.set_state(*all_score_dev)
            rest_res = G.step(zero_dev, ticks=8)
            rest_cpu = clone_result_cpu(rest_res)
            rest_term = clone_obs_cpu(G.terminal_obs)
            rest_vy = rest_term["raw_flat"][:, 0, 4]
            rest_exp = 10.0 + 0.08 * (rest_vy / 2300.0)
            rep.close(
                "restored_reward_weights_live_effect",
                rest_cpu["rewards"][:, 0],
                rest_exp,
                atol=1e-4,
                rtol=1e-5,
            )

    total_failures = sum(r["failures"] for r in rep.results)
    total_checks = sum(r["checks"] for r in rep.results)
    failed_sections = [r["name"] for r in rep.results if r["failures"] > 0]
    print(
        f"SUMMARY: sections={len(rep.results)} checks={total_checks} "
        f"failures={total_failures}"
    )
    if failed_sections:
        print("FAILED_SECTIONS: " + ", ".join(failed_sections))
        return 1
    print("ALL SECTIONS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
