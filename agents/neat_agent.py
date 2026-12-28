"""NEAT neuroevolution backend (MarI/O-style evolving topologies)."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import gymnasium as gym
import neat

from core.adapter import GameAdapter
from core.config import GameConfig


def _call_preprocess(adapter: GameAdapter, obs: Any, env: gym.Env) -> list[float]:
    try:
        return adapter.preprocess_obs_for_neat(obs, env=env)
    except TypeError:
        return adapter.preprocess_obs_for_neat(obs)


def _neat_env_kwargs(cfg: GameConfig) -> dict[str, Any]:
    kw = dict(cfg.env_kwargs)
    if cfg.name == "doom":
        kw.setdefault("enable_semantic", True)
    return kw


def _infer_io_sizes(cfg: GameConfig, adapter: GameAdapter) -> tuple[int, int]:
    env = adapter.make_env(_neat_env_kwargs(cfg), render_mode=None)
    obs, _ = env.reset()
    num_inputs = len(_call_preprocess(adapter, obs, env))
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
    weight_init_stdev = float(neat_cfg.get("weight_init_stdev", 0.25))
    bias_init_stdev = float(neat_cfg.get("bias_init_stdev", 0.5))
    initial_connection = str(neat_cfg.get("initial_connection", "partial_direct 0.35"))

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
bias_init_stdev         = {bias_init_stdev}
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
initial_connection      = {initial_connection}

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
weight_init_stdev       = {weight_init_stdev}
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


def _extract_rgb_frame(env: gym.Env) -> Any:
    """Best-effort grab of the crisp RGB frame from a wrapped Gymnasium env."""
    try:
        frame = env.render()
        if frame is not None:
            return frame
    except Exception:
        pass
    base = env.unwrapped
    state = getattr(base, "state", None)
    if state is not None and getattr(state, "screen_buffer", None) is not None:
        import numpy as np

        buf = state.screen_buffer
        if buf.ndim == 3 and buf.shape[0] in (1, 3):
            buf = np.transpose(buf, (1, 2, 0))
        if buf.ndim == 2:
            buf = np.stack([buf] * 3, axis=-1)
        elif buf.ndim == 3 and buf.shape[2] == 1:
            buf = np.repeat(buf, 3, axis=2)
        return buf
    return None


def _rollout_genome(
    genome: Any,
    neat_config: neat.Config,
    cfg: GameConfig,
    adapter: GameAdapter,
    max_steps: int,
    episodes: int = 1,
    render: bool = False,
    env: gym.Env | None = None,
    visualizer: Any | None = None,
    stats: dict[str, Any] | None = None,
    watch_fps: int = 30,
) -> float:
    import time

    net = neat.nn.FeedForwardNetwork.create(genome, neat_config)
    owns_env = env is None
    if env is None:
        env = adapter.make_env(cfg.env_kwargs, render_mode="human" if render else None)
    # Match human playback pace when rendering (ViZDoom runs at 35 tics/sec).
    frame_skip = int(cfg.env_kwargs.get("frame_skip", 1))
    step_delay = (frame_skip / 35.0) if (render and visualizer is None) else 0.0
    total = 0.0
    for ep in range(episodes):
        obs, _ = env.reset()
        ep_reward = 0.0
        for step_idx in range(max_steps):
            inputs = _call_preprocess(adapter, obs, env)
            outputs = net.activate(inputs)
            action = adapter.action_from_neat(outputs, env.action_space)
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_reward += float(reward)
            if visualizer is not None:
                cur_stats = dict(stats or {})
                cur_stats["ep_reward"] = ep_reward
                cur_stats["step"] = step_idx + 1
                rgb = _extract_rgb_frame(env)
                if isinstance(action, (list, tuple)) or hasattr(action, "__len__"):
                    active_vis: Any = [i for i, v in enumerate(action) if int(v) != 0]
                elif isinstance(action, (int,)):
                    active_vis = action
                else:
                    active_vis = None
                keep_going = visualizer.render_frame(
                    frame_rgb=rgb,
                    genome=genome,
                    neat_config=neat_config,
                    inputs=inputs,
                    outputs=outputs,
                    active_action=active_vis,
                    stats=cur_stats,
                    target_fps=watch_fps,
                )
                if not keep_going:
                    if owns_env:
                        env.close()
                    return total / max(1, ep)
            elif step_delay:
                time.sleep(step_delay)
            if terminated or truncated:
                if stats is not None:
                    stats["retries"] = int(stats.get("retries", 0)) + 1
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
    watch: bool = False,
    watch_fps: int = 30,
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

    shared_env = adapter.make_env(
        _neat_env_kwargs(cfg), render_mode="rgb_array" if watch else None
    )
    visualizer = None
    if watch:
        from core.visualizer import NeatLiveVisualizer

        labels = list(cfg.neat.get("action_labels") or [])
        if not labels:
            try:
                btns = getattr(shared_env.unwrapped, "game", None)
                if btns is not None:
                    raw_btns = [str(b).split(".")[-1][:6] for b in btns.get_available_buttons()]
                    labels = (["NOOP"] + raw_btns)[:num_outputs]
            except Exception:
                labels = []
        visualizer = NeatLiveVisualizer(
            title=f"{cfg.name.upper()} — NEAT Live Stream",
            action_labels=labels,
        )

    state: dict[str, Any] = {
        "gen": 0,
        "best_ever": float("-inf"),
        "gen_best": 0.0,
        "gen_avg": 0.0,
        "retries": 0,
        "species": 1,
        "scenario": str(
            cfg.env_kwargs.get("scenario")
            or f"{cfg.env_kwargs.get('wad', '')}:{cfg.env_kwargs.get('map_name', cfg.name)}"
        ),
        "pop_size": neat_config.pop_size,
    }
    best_genome_seen = None

    class _EarlyStop(Exception):
        pass

    progress_log = run_dir / "progress.log"
    progress_log.write_text(
        f"started scenario={state['scenario']} pop={state['pop_size']} gens={n_gen} watch={watch}\n",
        encoding="utf-8",
    )

    def eval_genomes(genomes, config):
        nonlocal best_genome_seen
        fits: list[float] = []
        state["species"] = len(getattr(pop.species, "species", {})) or 1
        for idx, (_, genome) in enumerate(genomes, start=1):
            state["genome_idx"] = idx
            fitness = _rollout_genome(
                genome,
                config,
                cfg,
                adapter,
                max_steps=max_steps,
                episodes=eval_episodes,
                env=shared_env,
                visualizer=visualizer,
                stats=state,
                watch_fps=watch_fps,
            )
            genome.fitness = fitness
            fits.append(fitness)
            if fitness > state["best_ever"]:
                state["best_ever"] = fitness
                best_genome_seen = genome
            with progress_log.open("a", encoding="utf-8") as lf:
                lf.write(
                    f"gen={state['gen']} genome={idx}/{state['pop_size']} "
                    f"fit={fitness:+.2f} best={state['best_ever']:+.2f} retries={state['retries']}\n"
                )
            if visualizer is not None and visualizer.closed:
                raise _EarlyStop()
        if fits:
            state["gen_best"] = max(fits)
            state["gen_avg"] = sum(fits) / len(fits)
            with progress_log.open("a", encoding="utf-8") as lf:
                lf.write(
                    f"--- GEN {state['gen']} DONE: best={state['gen_best']:+.2f} "
                    f"avg={state['gen_avg']:+.2f} species={state['species']} ---\n"
                )
            if visualizer is not None:
                visualizer.record_generation(state["gen_best"], state["gen_avg"])
        state["gen"] += 1

    try:
        winner = pop.run(eval_genomes, n_gen)
    except _EarlyStop:
        print("[neat] Stopped cleanly by viewer window.")
        winner = best_genome_seen
    finally:
        shared_env.close()
        if visualizer is not None:
            visualizer.close()

    winner_path = run_dir / "best_genome.pkl"
    if winner is not None:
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
