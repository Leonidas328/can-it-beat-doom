"""NEAT neuroevolution backend (MarI/O-style evolving topologies)."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import gymnasium as gym
import neat

from core.adapter import GameAdapter
from core.config import GameConfig


def _infer_io_sizes(cfg: GameConfig, adapter: GameAdapter) -> tuple[int, int]:
    env = adapter.make_env(cfg.env_kwargs, render_mode=None)
    obs, _ = env.reset()
    num_inputs = len(adapter.preprocess_obs_for_neat(obs))
    if isinstance(env.action_space, gym.spaces.Discrete):
        num_outputs = int(env.action_space.n)
    elif isinstance(env.action_space, gym.spaces.Box):
        num_outputs = int(env.action_space.shape[0])
    elif isinstance(env.action_space, gym.spaces.MultiBinary):
        num_outputs = int(env.action_space.n)
    else:
        env.close()
        raise NotImplementedError(f"Unsupported action space for NEAT: {env.action_space}")
    env.close()
    return num_inputs, num_outputs


def _write_neat_config(
    target_path: Path, num_inputs: int, num_outputs: int, neat_cfg: dict[str, Any]
) -> Path:
    pop_size = int(neat_cfg.get("pop_size", 50))
    fitness_threshold = float(neat_cfg.get("fitness_threshold", 500.0))
    activation = str(neat_cfg.get("activation", "tanh"))
    num_hidden = int(neat_cfg.get("num_hidden", 0))

    content = f"""[NEAT]
fitness_criterion     = max
fitness_threshold     = {fitness_threshold}
pop_size              = {pop_size}
reset_on_extinction   = False
no_fitness_termination = False

[DefaultGenome]
activation_default      = {activation}
activation_mutate_rate  = 0.0
activation_options      = {activation}

aggregation_default     = sum
aggregation_mutate_rate = 0.0
aggregation_options     = sum

bias_init_mean          = 0.0
bias_init_stdev         = 1.0
bias_max_value          = 30.0
bias_min_value          = -30.0
bias_mutate_power       = 0.5
bias_mutate_rate        = 0.7
bias_replace_rate       = 0.1

compatibility_disjoint_coefficient = 1.0
compatibility_weight_coefficient   = 0.5

conn_add_prob           = 0.5
conn_delete_prob        = 0.5

enabled_default         = True
enabled_mutate_rate     = 0.01

feed_forward            = True
initial_connection      = full_direct

node_add_prob           = 0.2
node_delete_prob        = 0.2

num_hidden              = {num_hidden}
num_inputs              = {num_inputs}
num_outputs             = {num_outputs}

response_init_mean      = 1.0
response_init_stdev     = 0.0
response_max_value      = 30.0
response_min_value      = -30.0
response_mutate_power   = 0.0
response_mutate_rate    = 0.0
response_replace_rate   = 0.0

weight_init_mean        = 0.0
weight_init_stdev       = 1.0
weight_max_value        = 30
weight_min_value        = -30
weight_mutate_power     = 0.5
weight_mutate_rate      = 0.8
weight_replace_rate     = 0.1

[DefaultSpeciesSet]
compatibility_threshold = 3.0

[DefaultStagnation]
species_fitness_func = max
max_stagnation       = 15
species_elitism      = 2

[DefaultReproduction]
elitism            = 2
survival_threshold = 0.2
"""
    target_path.write_text(content, encoding="utf-8")
    return target_path


def _rollout_genome(
    genome: Any,
    neat_config: neat.Config,
    cfg: GameConfig,
    adapter: GameAdapter,
    max_steps: int,
    episodes: int = 1,
    render: bool = False,
    env: gym.Env | None = None,
) -> float:
    import time

    net = neat.nn.FeedForwardNetwork.create(genome, neat_config)
    owns_env = env is None
    if env is None:
        env = adapter.make_env(cfg.env_kwargs, render_mode="human" if render else None)
    # Match human playback pace when rendering (ViZDoom runs at 35 tics/sec).
    frame_skip = int(cfg.env_kwargs.get("frame_skip", 1))
    step_delay = (frame_skip / 35.0) if render else 0.0
    total = 0.0
    for _ in range(episodes):
        obs, _ = env.reset()
        ep_reward = 0.0
        for _ in range(max_steps):
            inputs = adapter.preprocess_obs_for_neat(obs)
            outputs = net.activate(inputs)
            action = adapter.action_from_neat(outputs, env.action_space)
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_reward += float(reward)
            if step_delay:
                time.sleep(step_delay)
            if terminated or truncated:
                break
        total += ep_reward
    if owns_env:
        env.close()
    return total / episodes


def train_neat(
    cfg: GameConfig,
    adapter: GameAdapter,
    generations: int | None = None,
    resume_checkpoint: str | None = None,
) -> Path:
    run_dir = cfg.run_dir / "neat"
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    num_inputs, num_outputs = _infer_io_sizes(cfg, adapter)
    config_file = _write_neat_config(run_dir / "neat_config.ini", num_inputs, num_outputs, cfg.neat)
    neat_config = neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        str(config_file),
    )

    n_gen = int(generations or cfg.neat.get("generations", 30))
    max_steps = int(cfg.neat.get("max_steps", 500))
    eval_episodes = int(cfg.neat.get("eval_episodes", 2))
    ckpt_interval = int(cfg.neat.get("checkpoint_interval", 5))

    if resume_checkpoint:
        print(f"[neat] Resuming from {resume_checkpoint}")
        pop = neat.Checkpointer.restore_checkpoint(resume_checkpoint, new_config=neat_config)
    else:
        pop = neat.Population(neat_config)

    pop.add_reporter(neat.StdOutReporter(True))
    pop.add_reporter(neat.StatisticsReporter())
    pop.add_reporter(
        neat.Checkpointer(
            generation_interval=ckpt_interval,
            time_interval_seconds=None,
            filename_prefix=str(ckpt_dir / "neat-checkpoint-"),
        )
    )

    shared_env = adapter.make_env(cfg.env_kwargs, render_mode=None)

    def eval_genomes(genomes, config):
        for _, genome in genomes:
            genome.fitness = _rollout_genome(
                genome,
                config,
                cfg,
                adapter,
                max_steps=max_steps,
                episodes=eval_episodes,
                env=shared_env,
            )

    try:
        winner = pop.run(eval_genomes, n_gen)
    finally:
        shared_env.close()
    winner_path = run_dir / "best_genome.pkl"
    with winner_path.open("wb") as f:
        pickle.dump(winner, f)
    print(f"[neat] Best genome fitness={winner.fitness:.2f} saved to {winner_path}")
    return winner_path


def eval_neat(
    cfg: GameConfig,
    adapter: GameAdapter,
    genome_path: str | None = None,
    episodes: int = 5,
    render: bool = False,
) -> float:
    run_dir = cfg.run_dir / "neat"
    path = Path(genome_path) if genome_path else (run_dir / "best_genome.pkl")
    config_file = run_dir / "neat_config.ini"
    if not path.is_file() or not config_file.is_file():
        raise FileNotFoundError(f"Missing NEAT winner/config for '{cfg.name}' in {run_dir}")

    neat_config = neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        str(config_file),
    )
    with path.open("rb") as f:
        winner = pickle.load(f)

    max_steps = int(cfg.neat.get("max_steps", 500))
    mean_reward = _rollout_genome(
        winner, neat_config, cfg, adapter, max_steps=max_steps, episodes=episodes, render=render
    )
    print(f"[neat] {cfg.name} ({path.name}): mean_reward={mean_reward:.2f} over {episodes} episodes")
    return mean_reward
