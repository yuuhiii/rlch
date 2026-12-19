"""First-order throughput model for the D3 1v1 PPO trainer on L4 / T4 / A100.

NOT a measurement. The baseline split is estimated from:
  * the measured L4 update time implied by the user's log
    (roll ~1.0M/s, e2e ~0.49M/s, batch = 32 * 32768 * 2 = 2.097M rows
     -> ~4.2 s/update, rollout ~2.05 s, PPO ~2.15 s), and
  * exact StrikerNet matmul FLOPs (forward 2.508 MFLOPs/row; actor 0.841,
    critic 1.667) at plausible effective throughputs per GPU.
All numbers are meant as planning ranges and are rounded in the report.
"""

from copy import deepcopy

BASE = {
    "L4": dict(m=0.351, t=0.233, s=0.090, n=0.080, other=1.296, U=2.150),
    "T4": dict(m=1.169, t=0.777, s=0.234, n=0.150, other=1.270, U=7.000),
    "A100": dict(m=0.150, t=0.100, s=0.030, n=0.050, other=1.100, U=0.900),
}
ROWS = 65536
SEATS_ACTIVE = 55706  # blue all + orange self-play only (valid_idx)

SYNC_SAVE = {"L4": 0.30, "T4": 0.30, "A100": 0.35}
REWARD_SAVE = {"L4": 0.12, "T4": 0.10, "A100": 0.10}
CAST_SAVE = {"L4": 0.10, "T4": 0.12, "A100": 0.07}
GRAPH_SAVE = {"L4": 0.25, "T4": 0.20, "A100": 0.30}
SNAP_RATIO = 0.40  # eager full forward -> compiled actor-only
NEXTO_RATIO = 0.50


def total(c):
    return c["m"] + c["t"] + c["s"] + c["n"] + c["other"] + c["U"]


def pct(before, after):
    return 100.0 * (before / after - 1.0)


def speedup(c0, c):
    return (c["_k"] / c0["_k"]) * total(c0) / total(c)


def terminal_bootstrap(c, g):
    c["t"] *= 0.03
    c["other"] -= SYNC_SAVE[g]


def rewards(c, g):
    c["other"] -= REWARD_SAVE[g]


def buffers_casts_launch(c, g):
    c["other"] -= CAST_SAVE[g]
    c["other"] -= GRAPH_SAVE[g]


def opponents(c, g):
    c["s"] *= SNAP_RATIO
    c["n"] *= NEXTO_RATIO


def skip_opponent_rows(c, g):
    c["m"] *= SEATS_ACTIVE / ROWS


def autotune_ppo(c, g):
    c["U"] *= 0.92


def critic256(c, g):
    for k, ratio in (("m", 0.652), ("t", 0.477), ("s", 0.652), ("U", 0.652)):
        c[k] *= ratio


def critic_1block(c, g):
    for k, ratio in (("m", 0.765), ("t", 0.646), ("s", 0.765), ("U", 0.765)):
        c[k] *= ratio


def mb_4x(c, g):
    c["U"] *= 0.85


def epochs1(c, g):
    c["U"] *= 0.50


def t4_fp16(c, g):
    if g == "T4":
        for k in ("m", "t", "s", "U"):
            c[k] *= 0.375


def larger_n(c, g):
    k = {"L4": 2.0, "T4": 1.5, "A100": 4.0}[g]
    for key in ("m", "t", "s", "n", "U"):
        c[key] *= k
    c["_k"] *= k


CHANGES = [
    ("terminal bootstrap: subset critic + no per-step host sync", terminal_bootstrap),
    ("skip zero-weight reward terms", rewards),
    ("packed bf16 buffer / fewer casts / full-step graph or C++ loop", buffers_casts_launch),
    ("compile actor-only snapshot opponent, trim Nexto wrapper", opponents),
    ("skip learner forward on opponent-controlled rows", skip_opponent_rows),
    ("max-autotune compiled PPO / fixed graph inputs", autotune_ppo),
    ("critic 384x2 -> 256x2 (separate)", critic256),
    ("critic 384x2 -> 384x1", critic_1block),
    ("minibatch 32k -> 128k (same epochs)", mb_4x),
    ("PPO epochs 2 -> 1 (same batch/minibatch)", epochs1),
    ("T4 only: fp16 autocast + GradScaler instead of fp32 fallback", t4_fp16),
    ("larger arena batch (L4 x2, T4 x1.5, A100 x4)", larger_n),
]

if __name__ == "__main__":
    print("individual change, predicted e2e % (positive = faster):")
    print(f"{'change':70s} {'L4':>8s} {'T4':>8s} {'A100':>8s}")
    for name, fn in CHANGES:
        cells = []
        for g in ("L4", "T4", "A100"):
            c = deepcopy(BASE[g])
            c["_k"] = 1.0
            c0 = deepcopy(c)
            fn(c, g)
            cells.append(f"{100.0 * (speedup(c0, c) - 1.0):+8.1f}")
        print(f"{name:70s} " + " ".join(cells))

    scenarios = {
        "S1 low-risk, no architecture/epoch change": [
            terminal_bootstrap, rewards, buffers_casts_launch, opponents,
            skip_opponent_rows, autotune_ppo, larger_n,
        ],
        "S2 S1 + critic 256x2": [
            terminal_bootstrap, rewards, buffers_casts_launch, opponents,
            skip_opponent_rows, autotune_ppo, critic256, larger_n,
        ],
        "S3 S2 + minibatch 128k": [
            terminal_bootstrap, rewards, buffers_casts_launch, opponents,
            skip_opponent_rows, autotune_ppo, critic256, mb_4x, larger_n,
        ],
        "S4 S2 + epochs 1": [
            terminal_bootstrap, rewards, buffers_casts_launch, opponents,
            skip_opponent_rows, autotune_ppo, critic256, epochs1, larger_n,
        ],
        "S5 S2 + epochs 1 + minibatch 128k": [
            terminal_bootstrap, rewards, buffers_casts_launch, opponents,
            skip_opponent_rows, autotune_ppo, critic256, epochs1, mb_4x, larger_n,
        ],
        "T4: fp16 AMP + S2": [
            t4_fp16, terminal_bootstrap, rewards, buffers_casts_launch, opponents,
            skip_opponent_rows, autotune_ppo, critic256, larger_n,
        ],
    }
    print("\ncumulative scenarios:")
    for name, fns in scenarios.items():
        out = []
        for g in ("L4", "T4", "A100"):
            c = deepcopy(BASE[g])
            c["_k"] = 1.0
            c0 = deepcopy(c)
            for fn in fns:
                fn(c, g)
            out.append(f"{g}: {speedup(c0, c):.2f}x ({100.0 * (speedup(c0, c) - 1.0):+.0f}%)")
        print(f"  {name:45s} " + " | ".join(out))
