"""Benchmark CPU vs MPS for CableCatch PPO network sizes (2x256 tanh).

    uv run python -m train.bench_device
"""

import time

import torch

from ppo.networks import ActorCritic


def benchmark_device(device_name: str, obs_dim: int = 35, act_dim: int = 4, warmup: int = 3, repeats: int = 10) -> dict:
    device = torch.device(device_name)
    model = ActorCritic(obs_dim=obs_dim, act_dim=act_dim, hidden_sizes=(256, 256)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4, eps=1e-5)

    # One rollout: 128 inference steps of batch 512, then 10 epochs over 16 minibatches of 4096.
    rollout_obs = torch.randn((128, 512, obs_dim), device=device)
    b_obs = torch.randn((65536, obs_dim), device=device)
    b_act = torch.randn((65536, act_dim), device=device)
    b_logp = torch.randn(65536, device=device)
    b_adv = torch.randn(65536, device=device)
    b_ret = torch.randn(65536, device=device)

    def sync():
        if device.type == "mps":
            torch.mps.synchronize()

    def run_one():
        model.eval()
        with torch.no_grad():
            for t in range(128):
                model.get_action_and_value(rollout_obs[t])
        sync()

        model.train()
        for _ in range(10):
            for start in range(0, 65536, 4096):
                sl = slice(start, start + 4096)
                _, newlogp, ent, val = model.get_action_and_value(b_obs[sl], b_act[sl])
                ratio = (newlogp - b_logp[sl]).exp()
                pg = torch.max(-b_adv[sl] * ratio, -b_adv[sl] * ratio.clamp(0.8, 1.2)).mean()
                vf = 0.5 * ((val - b_ret[sl]) ** 2).mean()
                loss = pg - 0.005 * ent.mean() + 0.5 * vf
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()
        sync()

    for _ in range(warmup):
        run_one()

    infer_times = []
    update_times = []
    total_times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model.eval()
        with torch.no_grad():
            for t in range(128):
                model.get_action_and_value(rollout_obs[t])
        sync()
        t1 = time.perf_counter()

        model.train()
        for _ in range(10):
            for start in range(0, 65536, 4096):
                sl = slice(start, start + 4096)
                _, newlogp, ent, val = model.get_action_and_value(b_obs[sl], b_act[sl])
                ratio = (newlogp - b_logp[sl]).exp()
                pg = torch.max(-b_adv[sl] * ratio, -b_adv[sl] * ratio.clamp(0.8, 1.2)).mean()
                vf = 0.5 * ((val - b_ret[sl]) ** 2).mean()
                loss = pg - 0.005 * ent.mean() + 0.5 * vf
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()
        sync()
        t2 = time.perf_counter()

        infer_times.append(t1 - t0)
        update_times.append(t2 - t1)
        total_times.append(t2 - t0)

    return {
        "device": device_name,
        "rollout_infer_ms": float(1000.0 * sum(infer_times) / len(infer_times)),
        "update_ms": float(1000.0 * sum(update_times) / len(update_times)),
        "total_ms": float(1000.0 * sum(total_times) / len(total_times)),
    }


def main():
    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    else:
        print("MPS not available in current runtime (torch.backends.mps.is_available() == False).")

    for dev in devices:
        res = benchmark_device(dev)
        print(
            f"{res['device']:>4s} | rollout infer (128x512): {res['rollout_infer_ms']:7.1f} ms | "
            f"update (10 epochs x 16 mb): {res['update_ms']:7.1f} ms | total: {res['total_ms']:7.1f} ms"
        )


if __name__ == "__main__":
    main()
