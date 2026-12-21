from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Common_Task"))
from car_env import CarEnv, evaluate
from common_task import summary, write_csv
import json
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
import matplotlib
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)
TRAIN_SEEDS = [20, 21, 22]
EVAL_SEEDS = list(range(200, 210))
SEED = 42


class NeuralPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(7, 32), nn.Tanh(),
                                 nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 2))

    def forward(self, obs):
        return torch.clamp(self.net(obs), -1.0, 1.0)

    @torch.inference_mode()
    def act(self, obs):
        return self(torch.as_tensor(obs, dtype=torch.float32)).numpy()


def get_weights(policy):
    return parameters_to_vector(policy.parameters()).detach().clone()


def set_weights(policy, vector):
    with torch.no_grad():
        vector_to_parameters(vector.clone(), policy.parameters())


def train_es(generations=35, population=12):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    policy = NeuralPolicy()
    parent = get_weights(policy)
    steps = 0
    history = []
    start = time.perf_counter()

    def fitness(vector):
        nonlocal steps
        set_weights(policy, vector)
        rows = evaluate(policy.act, TRAIN_SEEDS)
        steps += sum(r["episode_length"] for r in rows)
        return summary(rows)["average_reward"]

    def record(generation, train_fitness=None):
        set_weights(policy, parent)
        stats = summary(evaluate(policy.act, EVAL_SEEDS))
        history.append({"generation": generation, "steps": steps,
                        "training_fitness": train_fitness, **stats})
        print(f"ES gen {generation:2d} | steps {steps:6d} | held-out {stats['average_reward']:8.2f}", flush=True)

    record(0)
    parent_fitness = fitness(parent)
    for generation in range(1, generations + 1):


        sigma = 0.12 if generation <= generations // 2 else 0.055
        candidates = [parent + sigma * torch.from_numpy(
            rng.standard_normal(parent.numel()).astype(np.float32))
            for _ in range(population)]
        candidate_fitness = [fitness(candidate) for candidate in candidates]
        winner = int(np.argmax(candidate_fitness))
        if candidate_fitness[winner] > parent_fitness:
            parent, parent_fitness = candidates[winner], candidate_fitness[winner]
        record(generation, parent_fitness)

    elapsed = time.perf_counter() - start
    set_weights(policy, parent)
    torch.save(policy.state_dict(), OUT / "es_policy.pth")
    write_csv(OUT / "es_curve.csv", history)
    write_csv(OUT / "es_episodes.csv", evaluate(policy.act, EVAL_SEEDS))
    return policy, history, elapsed

class EvalCurve(BaseCallback):
    def __init__(self, interval=4096):
        super().__init__()
        self.interval = interval
        self.history = []

    def record(self, steps):
        if self.history and self.history[-1]["steps"] == steps:
            return
        rows = evaluate(lambda obs: self.model.predict(obs, deterministic=True)[0], EVAL_SEEDS)
        stats = summary(rows)
        self.history.append({"steps": int(steps), **stats})
        print(f"PPO steps {steps:6d} | held-out {stats['average_reward']:8.2f}", flush=True)

    def _on_training_start(self):
        self.record(self.num_timesteps)

    def _on_step(self):

        if self.num_timesteps % self.interval == 0:
            self.record(self.num_timesteps)
        return True

    def _on_training_end(self):

        if self.history and self.history[-1]["steps"] == self.num_timesteps:
            self.history.pop()
        self.record(self.num_timesteps)


def train_ppo(steps, pretrained=None):
    env = Monitor(CarEnv())
    model = PPO("MlpPolicy", env, seed=SEED, device="cpu",
                learning_rate=3e-4, n_steps=512, batch_size=64, n_epochs=10,
                gamma=.99, gae_lambda=.95, ent_coef=.01,
                policy_kwargs={"net_arch": {"pi": [32, 32], "vf": [32, 32]},
                               "activation_fn": nn.Tanh},
                verbose=0)
    name = "ppo_scratch" if pretrained is None else "es_to_ppo"
    if pretrained is not None:


        with torch.no_grad():
            model.policy.mlp_extractor.policy_net[0].load_state_dict(pretrained.net[0].state_dict())
            model.policy.mlp_extractor.policy_net[2].load_state_dict(pretrained.net[2].state_dict())
            model.policy.action_net.load_state_dict(pretrained.net[4].state_dict())

            model.policy.log_std.fill_(-1.0)
        obs, _ = CarEnv().reset(seed=123)
        assert np.allclose(model.predict(obs, deterministic=True)[0], pretrained.act(obs), atol=1e-6)

    cb = EvalCurve()
    start = time.perf_counter()
    model.learn(total_timesteps=steps, callback=cb)
    elapsed = time.perf_counter() - start
    model.save(str(OUT / name))
    rows = evaluate(lambda obs: model.predict(obs, deterministic=True)[0], EVAL_SEEDS)
    write_csv(OUT / (name + "_episodes.csv"), rows)
    write_csv(OUT / (name + "_curve.csv"), cb.history)
    env.close()
    return cb.history, elapsed


def compare(generations=35, population=12, bonus=True):
    torch.set_num_threads(1)
    print("Training Evolution Strategy...", flush=True)
    policy, es, es_time = train_es(generations, population)

    ppo_steps = math.ceil(es[-1]["steps"] / 512) * 512
    print(f"Training PPO from scratch for {ppo_steps:,} environment steps...", flush=True)
    ppo, ppo_time = train_ppo(ppo_steps)
    results = {
        "ES": {"training_seconds": es_time, **es[-1]},
        "PPO-Scratch": {"training_seconds": ppo_time, **ppo[-1]},
    }
    curves = {"ES": es, "PPO-Scratch": ppo}
    if bonus:
        print("Training PPO initialized from ES...", flush=True)
        hybrid, hybrid_time = train_ppo(ppo_steps, pretrained=policy)
        curves["ES → PPO (total steps)"] = [
            {"steps": es[-1]["steps"] + row["steps"], **{k: v for k, v in row.items() if k != "steps"}}
            for row in hybrid]
        results["ES→PPO"] = {"fine_tuning_seconds": hybrid_time,
                             "total_training_seconds": es_time + hybrid_time,
                             "total_steps": es[-1]["steps"] + hybrid[-1]["steps"], **hybrid[-1]}
    (OUT / "task1_summary.json").write_text(json.dumps(results, indent=2))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for method, history in curves.items():
        ax.plot([r["steps"] for r in history], [r["average_reward"] for r in history],
                marker="o", ms=3, label=method)
    ax.set(xlabel="Training environment steps (evaluation excluded)", ylabel="Mean held-out episodic reward",
           title="Evolution Strategy vs PPO")
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(OUT / "es_vs_ppo.png", dpi=160); plt.close(fig)
    print(json.dumps(results, indent=2), flush=True)

if __name__ == "__main__":
    compare()
