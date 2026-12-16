"""Run from the PlanOREnv repo root before starting a long PPO run."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
import torch
from ot_ppo.env.plan_env import F_PLAN
from ot_ppo import config
from ot_ppo.ppo.agent import PPOAgent
from ot_ppo.ppo.config_ppo import PPOConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    device = parser.parse_args().device
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable in this Python environment.")
    torch.manual_seed(0)
    cfg = PPOConfig()
    agent = PPOAgent(F_PLAN + 3, 202, cfg, device=device, n_strategies=1)
    # Representative real minibatch shapes; disposable weights only.
    rows = torch.randn(cfg.minibatch_size, config.MAX_PLANS, F_PLAN + 3, device=device)
    valid = torch.ones(rows.shape[:2], device=device)
    disruption = torch.randn(cfg.minibatch_size, 202, device=device)
    actions = torch.zeros(cfg.minibatch_size, dtype=torch.long, device=device)
    lp, values, entropy = agent.evaluate_actions(rows, valid, disruption, valid, actions)
    loss = values.square().mean() - lp.mean() - cfg.entropy_coef * entropy.mean()
    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite preflight loss")
    loss.backward()
    agent.actor_optimizer.step()
    agent.critic_optimizer.step()
    if device == "cuda":
        torch.cuda.synchronize()
        print(torch.cuda.get_device_name(), "peak allocated MiB", torch.cuda.max_memory_allocated() / 2**20)
    print("PASS",device,"batch",rows.shape,"loss",loss.item())

if __name__ == "__main__":
    main()

