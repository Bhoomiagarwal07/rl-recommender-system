"""
evaluate.py

Loads the trained DQN agent and evaluates it over a fixed number of
episodes using a deterministic (greedy) policy. Saves a plot of the
per-episode reward to plots/evaluation_rewards.png.

A random baseline is included for comparison: since item feature vectors
and the user preference vector are all unit-norm random directions, a
policy that recommends at random should average close to zero cosine
similarity, while a policy that has actually learned the user's
preferences should average well above zero.

Usage:
    python evaluate.py
"""

import os

import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import DQN

from recommender_env import RecommenderEnv

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
N_ITEMS = 50
N_FEATURES = 10
EPISODE_LENGTH = 10
N_EVAL_EPISODES = 50
SEED = 123  # different from training seed's user-sampling stream

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
PLOTS_DIR = os.path.join(os.path.dirname(__file__), "..", "plots")
MODEL_PATH = os.path.join(MODELS_DIR, "dqn_recommender")
EVAL_PLOT_PATH = os.path.join(PLOTS_DIR, "evaluation_rewards.png")


def run_episodes(env: RecommenderEnv, policy_fn, n_episodes: int):
    """Runs n_episodes and returns the list of total rewards per episode."""
    totals = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=SEED + ep)
        done = False
        total_reward = 0.0
        while not done:
            action = policy_fn(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            done = terminated or truncated
        totals.append(total_reward)
    return totals


def main():
    env = RecommenderEnv(
        n_items=N_ITEMS,
        n_features=N_FEATURES,
        episode_length=EPISODE_LENGTH,
        seed=42,  # same catalog seed used in training
    )

    model = DQN.load(MODEL_PATH)

    def trained_policy(obs):
        action, _ = model.predict(obs, deterministic=True)
        return int(action)

    rng = np.random.default_rng(0)

    def random_policy(obs):
        return int(rng.integers(0, N_ITEMS))

    trained_rewards = run_episodes(env, trained_policy, N_EVAL_EPISODES)
    random_rewards = run_episodes(env, random_policy, N_EVAL_EPISODES)

    trained_mean = float(np.mean(trained_rewards))
    trained_std = float(np.std(trained_rewards))
    random_mean = float(np.mean(random_rewards))
    random_std = float(np.std(random_rewards))

    print(f"Trained agent  -- mean reward: {trained_mean:.3f} (+/- {trained_std:.3f})")
    print(f"Random baseline -- mean reward: {random_mean:.3f} (+/- {random_std:.3f})")

    os.makedirs(PLOTS_DIR, exist_ok=True)

    plt.figure(figsize=(8, 5))
    episodes = np.arange(1, N_EVAL_EPISODES + 1)
    plt.plot(episodes, trained_rewards, marker="o", label="Trained DQN agent")
    plt.plot(episodes, random_rewards, marker="x", label="Random baseline")
    plt.axhline(trained_mean, color="tab:blue", linestyle="--", alpha=0.6,
                label=f"Trained mean ({trained_mean:.2f})")
    plt.axhline(random_mean, color="tab:orange", linestyle="--", alpha=0.6,
                label=f"Random mean ({random_mean:.2f})")
    plt.xlabel("Evaluation episode")
    plt.ylabel("Total reward (summed cosine similarity)")
    plt.title("Evaluation: Trained Agent vs Random Baseline")
    plt.legend()
    plt.tight_layout()
    plt.savefig(EVAL_PLOT_PATH)
    print(f"Evaluation reward plot saved to {EVAL_PLOT_PATH}")


if __name__ == "__main__":
    main()
