# RL-Based Recommendation System

A reinforcement learning approach to item recommendation, built with a custom
Gymnasium environment and trained using Deep Q-Networks (DQN). Developed as
part of RL coursework alongside CartPole and LunarLander implementations.

## Problem Framing

Traditional recommendation systems treat each recommendation as an isolated
prediction problem. This project instead frames recommendation as a
sequential decision-making task: an agent interacts with a simulated user
across a session, and each recommendation influences what the agent learns
about that user's preferences going forward.

- **State**: a running average of the feature vectors of items recommended
  so far in the session, representing the agent's evolving read on the user
- **Action**: which item (out of a fixed catalog) to recommend next
- **Reward**: cosine similarity between the recommended item's feature
  vector and the user's true (hidden) preference vector
- **Episode**: one simulated user session of 10 recommendations

The user's true preference vector is never directly observable -- the agent
has to infer it indirectly through the reward signal, similar to how a real
system only sees clicks/ratings, not the user's actual internal preferences.

## Why DQN

The action space here is discrete (choose one item from N), which maps
naturally to DQN. The same algorithm family used in the CartPole and
LunarLander benchmarks generalizes here, showing that the same core
learning approach applies across different problem domains and reward
structures.

## Project Structure

```
rl-recommender-system/
├── src/
│   ├── recommender_env.py   # Custom Gymnasium environment
│   ├── train_dqn.py         # DQN training script
│   └── evaluate.py          # Evaluation and plotting
├── models/                  # Saved trained models (gitignored)
├── plots/                   # Evaluation reward plots
├── requirements.txt
└── README.md
```

## Setup

```
python -m venv venv
venv\Scripts\activate
pip install gymnasium stable-baselines3 numpy matplotlib torch
```

On macOS/Linux, activate the virtual environment with `source venv/bin/activate`
instead.

## Usage

Train the agent:

```
cd src
python train_dqn.py
```

This trains a DQN agent for 100,000 timesteps, saves the model to
`models/dqn_recommender.zip`, and saves a training reward curve to
`plots/training_rewards.png`.

Evaluate the trained agent:

```
python evaluate.py
```

This runs 50 evaluation episodes with a deterministic policy, compares the
trained agent against a random-recommendation baseline, prints mean/std
reward for both, and saves a comparison plot to `plots/evaluation_rewards.png`.

## Results

The trained agent consistently achieves a positive average reward across
evaluation episodes, indicating it learns to recommend items aligned with
each simulated user's hidden preferences rather than recommending at random
(which averages near zero reward, since item and preference vectors are
random unit directions).

## Possible Extensions

- Replace the synthetic user model with a real dataset (e.g. MovieLens)
- Add a decaying epsilon-greedy or noisy-network exploration strategy
- Compare against PPO or A2C on the same environment
- Model multiple user "types" instead of a single random preference vector
  per episode
