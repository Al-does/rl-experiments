"""Tiny alternating-action task with four decisions per episode."""

from dataclasses import asdict
from typing import NamedTuple

import jax
import jax.numpy as jnp

from harness.context import RunContext
from harness.jax_runner import run_jax
from learners.jax import MLPActorCritic, PPOConfig, make_ppo


class Transition(NamedTuple):
    obs: jax.Array
    state: jax.Array
    reward: jax.Array
    terminated: jax.Array
    truncated: jax.Array


class TinyEnv:
    episode_length = 4
    num_actions = 2

    def reset(self, key):
        return jnp.zeros(4, dtype=jnp.float32), jnp.int32(0)

    def step(self, key, state, action):
        count = state + 1
        return Transition(
            obs=jnp.full(4, count / self.episode_length, dtype=jnp.float32),
            state=count,
            reward=(action == count % 2).astype(jnp.float32),
            terminated=count == self.episode_length,
            truncated=jnp.bool_(False),
        )


def run(context: RunContext):
    env = TinyEnv()
    model = MLPActorCritic(obs_dim=4, num_actions=env.num_actions, hidden_sizes=(16,))
    config = PPOConfig(
        num_envs=8, num_steps=env.episode_length, collection="episodes",
        num_epochs=1, num_minibatches=2,
    )
    ppo = make_ppo(env, model, config)
    return run_jax(
        context,
        init=ppo.init,
        update=ppo.update,
        env_steps_per_update=ppo.env_steps_per_update,
        target_env_steps=config.batch_size * (1 if context.smoke else 10),
        model_snapshot=lambda state: state.params,
        metadata={"model": asdict(model), "ppo": asdict(config)},
    )
