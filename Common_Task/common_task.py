from car_env import CarEnv, evaluate, run_episode
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from gymnasium.utils.env_checker import check_env

OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)
HILL_TRAIN_SEEDS = [10, 11, 12]
HILL_EVAL_SEEDS = list(range(100, 110))


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summary(rows):
    return {
        "average_reward": float(np.mean([r["reward"] for r in rows])),
        "average_episode_length": float(np.mean([r["episode_length"] for r in rows])),
        "completion_rate": float(np.mean([r["completed"] for r in rows])),
        "collision_rate": float(np.mean([r["collision"] for r in rows])),
        "average_track_progress": float(np.mean([r["track_progress"] for r in rows])),
    }


def linear_policy(weights):
    W = weights.reshape(2, 8)
    return lambda obs: np.tanh(W[:, :7] @ obs + W[:, 7]).astype(np.float32)


def common_task():
    env = CarEnv()
    check_env(env, skip_render_check=True)
    a, _ = env.reset(seed=123)
    b, _ = env.reset(seed=123)
    assert np.array_equal(a, b)
    env.reset(seed=123)
    first_state = (env.x, env.y, env.heading, env.speed)
    env.reset(seed=123)
    assert first_state == (env.x, env.y, env.heading, env.speed)
    print("Gymnasium environment and seeded reset checks passed.")

    env.x, env.y = 16., 0.
    assert np.isclose(env.ray_distance(0), 4.)
    assert np.isclose(env.ray_distance(np.pi), 4.)
    env.reset(seed=123)
    plt.imsave(OUT / "track.png", env.render())

    random_rows = [run_episode(lambda obs: env.action_space.sample(), seed, env)
                   for seed in HILL_EVAL_SEEDS]
    write_csv(OUT / "random_episodes.csv", random_rows)
    random_stats = summary(random_rows)
    print("Random baseline:", json.dumps(random_stats, indent=2))

    rng = np.random.default_rng(42)
    best = np.zeros(16, dtype=np.float32)
    def score(w):
        return summary(evaluate(linear_policy(w), HILL_TRAIN_SEEDS))["average_reward"]

    best_score = score(best)
    history = []
    for iteration in range(121):
        if iteration:

            sigma = 0.35 if iteration <= 70 else 0.12
            candidate = best + sigma * rng.standard_normal(best.shape).astype(np.float32)
            candidate_score = score(candidate)
            if candidate_score > best_score:
                best, best_score = candidate, candidate_score
        heldout = summary(evaluate(linear_policy(best), HILL_EVAL_SEEDS))
        history.append({"iteration": iteration, "training_reward": best_score, **heldout})
        if iteration % 20 == 0:
            print(f"Hill {iteration:3d}: training reward {best_score:8.2f}; held-out {heldout['average_reward']:8.2f}")
    write_csv(OUT / "hill_history.csv", history)
    np.save(OUT / "hill_weights.npy", best)
    hill_rows = evaluate(linear_policy(best), HILL_EVAL_SEEDS)
    write_csv(OUT / "hill_episodes.csv", hill_rows)
    hill_stats = summary(hill_rows)
    report = {"random": random_stats, "hill_climbing": hill_stats}
    (OUT / "common_summary.json").write_text(json.dumps(report, indent=2))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([r["iteration"] for r in history], [r["training_reward"] for r in history], label="Training fitness")
    ax.plot([r["iteration"] for r in history], [r["average_reward"] for r in history], label="Held-out reward")
    ax.axhline(random_stats["average_reward"], ls="--", color="gray", label="Random baseline")
    ax.set(xlabel="Iteration", ylabel="Mean episodic reward", title="Hill climbing: learning to drive")
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(OUT / "hill_curve.png", dpi=160)
    plt.close(fig)
    print("Hill climbing:", json.dumps(hill_stats, indent=2))
    env.close()

if __name__ == "__main__":
    common_task()
