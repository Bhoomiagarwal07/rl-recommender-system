"""
train_dqn.py

Trains a DQN agent (Stable-Baselines3) on the custom RecommenderEnv.

The action space is discrete (pick one item out of N), which is exactly
the setting DQN is designed for -- the same algorithm family used for
CartPole and LunarLander generalizes directly to this problem, just with
a different observation/reward structure.

Usage:
    cd src
    python train_dqn.py
"""

import os

import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback

from recommender_env import RecommenderEnv

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
N_ITEMS = 50
N_FEATURES = 10
EPISODE_LENGTH = 10
TOTAL_TIMESTEPS = 100_000
SEED = 42

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
PLOTS_DIR = os.path.join(os.path.dirname(__file__), "..", "plots")
MODEL_PATH = os.path.join(MODELS_DIR, "dqn_recommender")
TRAINING_PLOT_PATH = os.path.join(PLOTS_DIR, "training_rewards.png")


class EpisodeRewardLogger(BaseCallback):
    """Collects per-episode total reward during training for plotting."""

    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self.episode_rewards = []
        self._current_reward = 0.0

    def _on_step(self) -> bool:
        reward = self.locals["rewards"][0]
        done = self.locals["dones"][0]
        self._current_reward += reward
        if done:
            self.episode_rewards.append(self._current_reward)
            self._current_reward = 0.0
        return True


def make_env():
    env = RecommenderEnv(
        n_items=N_ITEMS,
        n_features=N_FEATURES,
        episode_length=EPISODE_LENGTH,
        seed=SEED,
    )
    return Monitor(env)


def moving_average(values, window: int = 50):
    if len(values) < window:
        return np.array(values)
    weights = np.ones(window) / window
    return np.convolve(values, weights, mode="valid")


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    env = make_env()

    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=1e-3,
        buffer_size=50_000,
        learning_starts=1_000,
        batch_size=64,
        gamma=0.95,
        train_freq=4,
        target_update_interval=500,
        exploration_fraction=0.3,
        exploration_final_eps=0.05,
        verbose=1,
        seed=SEED,
    )

    reward_logger = EpisodeRewardLogger()
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=reward_logger)

    model.save(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}.zip")

    # Plot training reward curve (raw + smoothed moving average).
    rewards = reward_logger.episode_rewards
    plt.figure(figsize=(8, 5))
    plt.plot(rewards, alpha=0.3, label="Episode reward")
    if len(rewards) >= 50:
        smoothed = moving_average(rewards, window=50)
        plt.plot(
            range(len(rewards) - len(smoothed), len(rewards)),
            smoothed,
            label="Moving average (50 episodes)",
            linewidth=2,
        )
    plt.xlabel("Episode")
    plt.ylabel("Total reward")
    plt.title("DQN Training Reward on RecommenderEnv")
    plt.legend()
    plt.tight_layout()
    plt.savefig(TRAINING_PLOT_PATH)
    print(f"Training reward plot saved to {TRAINING_PLOT_PATH}")


if __name__ == "__main__":
    main()
