"""
recommender_env.py

Custom Gymnasium environment that frames item recommendation as a
sequential decision-making problem.

Each episode simulates a single user session:
    - A hidden "true preference vector" is sampled for the user at the
      start of the episode. The agent never observes this directly.
    - At each step, the agent picks one item (out of a fixed catalog) to
      recommend.
    - The reward is the cosine similarity between the recommended item's
      feature vector and the user's hidden preference vector -- a stand-in
      for the kind of implicit signal (click/rating) a real system would see.
    - The observation is a running average of the feature vectors of every
      item recommended so far in the session, representing the agent's
      evolving read on the user based on what it has recommended and
      (implicitly) how well those recommendations have been received.
    - An episode ends after a fixed number of recommendations (default 10).
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class RecommenderEnv(gym.Env):
    """A simulated recommendation environment for reinforcement learning.

    Parameters
    ----------
    n_items : int
        Number of items in the catalog.
    n_features : int
        Dimensionality of each item's feature vector (and of the user's
        hidden preference vector).
    episode_length : int
        Number of recommendations made per episode (session length).
    seed : int, optional
        Seed used to generate the fixed item catalog, for reproducibility.
    """

    metadata = {"render_modes": []}

    def __init__(self, n_items: int = 50, n_features: int = 10,
                 episode_length: int = 10, seed: int | None = 42):
        super().__init__()

        self.n_items = n_items
        self.n_features = n_features
        self.episode_length = episode_length

        # Fixed item catalog: each row is a unit-norm feature vector for
        # one item. Generated once (with its own RNG) so the catalog stays
        # constant across episodes and across training/evaluation runs.
        catalog_rng = np.random.default_rng(seed)
        raw_catalog = catalog_rng.normal(size=(n_items, n_features))
        norms = np.linalg.norm(raw_catalog, axis=1, keepdims=True)
        self.item_catalog = raw_catalog / norms

        # Action space: choose one item index from the catalog.
        self.action_space = spaces.Discrete(n_items)

        # Observation space: running average of recommended items'
        # feature vectors so far. Bounded in [-1, 1] since it is an
        # average of unit vectors.
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(n_features,), dtype=np.float32
        )

        # Episode-local state, set in reset().
        self._user_pref = None
        self._recommended_vectors = []
        self._step_count = 0

        # RNG for sampling user preferences each episode; reseeded properly
        # via reset(seed=...) so runs are reproducible when desired.
        self._rng = np.random.default_rng()

    def _get_obs(self) -> np.ndarray:
        if len(self._recommended_vectors) == 0:
            return np.zeros(self.n_features, dtype=np.float32)
        return np.mean(self._recommended_vectors, axis=0).astype(np.float32)

    def _get_info(self) -> dict:
        return {"step": self._step_count}

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        # Sample a new hidden preference vector for this user/session.
        raw_pref = self._rng.normal(size=self.n_features)
        self._user_pref = raw_pref / np.linalg.norm(raw_pref)

        self._recommended_vectors = []
        self._step_count = 0

        return self._get_obs(), self._get_info()

    def step(self, action: int):
        assert self.action_space.contains(action), f"Invalid action: {action}"

        item_vector = self.item_catalog[action]

        # Reward: cosine similarity between the recommended item and the
        # user's hidden true preference. Both vectors are unit-norm, so
        # this is just their dot product.
        reward = float(np.dot(item_vector, self._user_pref))

        self._recommended_vectors.append(item_vector)
        self._step_count += 1

        terminated = self._step_count >= self.episode_length
        truncated = False

        return self._get_obs(), reward, terminated, truncated, self._get_info()

    def render(self):
        # No rendering needed for this environment.
        pass

    def close(self):
        pass
