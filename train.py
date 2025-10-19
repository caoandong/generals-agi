#!/usr/bin/env python
"""
Minimal PPO training loop for a single learning agent that plays against a masked
random opponent inside the GymnasiumGenerals wrapper.
"""
import argparse
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor

from generals.envs.gymnasium_generals import GymnasiumGenerals
from generals.core.grid import GridFactory
from generals.core.action import Action
from generals.core.rewards import FrequentAssetRewardFn
from generals.core.config import DIRECTIONS


class MaskedRandomOpponent:
    """Samples a random valid move using the action mask exposed by the base env."""

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)

    def __call__(self, action_mask: np.ndarray) -> Action:
        valid_moves = np.argwhere(action_mask)
        if len(valid_moves) == 0:
            return Action(to_pass=True)
        row, col, direction = valid_moves[self.rng.integers(len(valid_moves))]
        return Action(to_pass=False, row=int(row), col=int(col), direction=int(direction), to_split=False)


class GeneralsSelfPlayEnv(gym.Env):
    """Single-agent wrapper that supplies the opponent action automatically."""

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        grid_factory: GridFactory,
        opponent_policy: MaskedRandomOpponent | None = None,
        pad_to: int = 12,
        truncation: int = 400,
        reward_fn: FrequentAssetRewardFn | None = None,
        obs_scale: float = 500.0,
    ):
        super().__init__()
        self.learning_id = "Learner"
        self.opponent_id = "Opponent"
        self.obs_scale = obs_scale
        self.base_env = GymnasiumGenerals(
            agents=[self.learning_id, self.opponent_id],
            grid_factory=grid_factory,
            pad_observations_to=pad_to,
            truncation=truncation,
            reward_fn=reward_fn or FrequentAssetRewardFn(),
            render_mode=None,
        )
        self.action_space = self.base_env.action_space
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(15, pad_to, pad_to), dtype=np.float32)
        self._opponent_policy = opponent_policy or MaskedRandomOpponent()
        self._last_opponent_mask: np.ndarray | None = None

    def _convert_action(self, action: np.ndarray) -> Action:
        # Get actual grid dimensions from the base environment
        grid_height, grid_width = self.base_env.game.grid_dims

        # Convert to int64 array
        arr = np.asarray(action, dtype=np.int64)

        # Clamp each component individually:
        # to_pass: clip between [0, 1]
        to_pass = np.clip(arr[0], 0, 1)
        # row is between [0, grid_height - 1]
        row = np.clip(arr[1], 0, grid_height - 1)
        # col is between [0, grid_width - 1]
        col = np.clip(arr[2], 0, grid_width - 1)
        # direction: clamp to valid DIRECTIONS indices [0, len(DIRECTIONS) - 1]
        direction = np.clip(arr[3], 0, len(DIRECTIONS) - 1)
        # to_split: between [0, 1]
        to_split = np.clip(arr[4], 0, 1)

        return Action(int(to_pass), int(row), int(col), int(direction), int(to_split))

    def _normalize_obs(self, obs_batch: np.ndarray) -> np.ndarray:
        obs = obs_batch[0].astype(np.float32)
        return np.clip(obs / self.obs_scale, 0.0, 1.0)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        obs_batch, infos = self.base_env.reset(seed=seed, options=options)
        self._last_opponent_mask = infos[self.opponent_id]["masks"]
        obs = self._normalize_obs(obs_batch)
        agent_info = {"action_mask": infos[self.learning_id]["masks"], "stats": infos[self.learning_id]}
        return obs, agent_info

    def step(self, action: np.ndarray):
        assert self._last_opponent_mask is not None, "Call reset() before step()."
        learner_action = self._convert_action(action)
        opponent_action = self._opponent_policy(self._last_opponent_mask)
        obs_batch, _, terminated, truncated, infos = self.base_env.step([learner_action, opponent_action])

        reward = float(infos[self.learning_id]["reward"])
        self._last_opponent_mask = infos[self.opponent_id]["masks"]
        obs = self._normalize_obs(obs_batch)
        agent_info = {"action_mask": infos[self.learning_id]["masks"], "stats": infos[self.learning_id]}

        return obs, reward, bool(terminated), bool(truncated), agent_info


def make_vec_env(num_envs: int, seed: int | None):
    def make_single_env(rank: int):
        def _init():
            grid_factory = GridFactory(
                min_grid_dims=(12, 12),
                max_grid_dims=(12, 12),
                mountain_density=0.15,
                city_density=0.05,
            )
            env = GeneralsSelfPlayEnv(grid_factory=grid_factory)
            env = Monitor(env)
            env.reset(seed=None if seed is None else seed + rank)
            return env

        return _init

    return DummyVecEnv([make_single_env(i) for i in range(num_envs)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model-path", type=str, default="ppo_generals")
    args = parser.parse_args()

    vec_env = make_vec_env(args.num_envs, args.seed)
    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=256,
        gamma=0.995,
        ent_coef=0.01,
        verbose=1,
        tensorboard_log="runs/ppo_generals",
        seed=args.seed,
    )
    model.learn(total_timesteps=args.timesteps)
    model.save(args.model_path)
    vec_env.close()


if __name__ == "__main__":
    main()
