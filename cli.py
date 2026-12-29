"""CLI entry point for game-ai-lab.

Examples:
    python cli.py list
    python cli.py new-game my_game
    python cli.py train --game doom --backend ppo --timesteps 50000
    python cli.py train --game doom --backend neat --generations 20
    python cli.py eval  --game doom --backend ppo --episodes 5
"""

from __future__ import annotations

import argparse
import shutil

from core.config import GAMES_DIR, list_games, load_game_config
from core.levels import load_levels
from core.runner import run_eval, run_train, run_train_forever


def cmd_list(_: argparse.Namespace) -> None:
    games = list_games()
    if not games:
        print("No games found.")
        return
    print("Registered games:")
    for g in games:
        print(f"  - {g}")


def cmd_new_game(args: argparse.Namespace) -> None:
    src = GAMES_DIR / "_template"
    dst = GAMES_DIR / args.name
    if dst.exists():
        raise SystemExit(f"Game '{args.name}' already exists at {dst}")
    shutil.copytree(src, dst)
    cfg_file = dst / "config.yaml"
    cfg_file.write_text(
        cfg_file.read_text(encoding="utf-8").replace("__GAME_NAME__", args.name),
        encoding="utf-8",
    )
    adapter_file = dst / "adapter.py"
    adapter_file.write_text(
        adapter_file.read_text(encoding="utf-8").replace("__GAME_NAME__", args.name),
        encoding="utf-8",
    )
    print(f"Created new game plugin at {dst}")
    print(f"Next: edit {adapter_file} and {cfg_file}, then run:")
    print(f"  python cli.py train --game {args.name}")


def cmd_train(args: argparse.Namespace) -> None:
    run_train(
        game=args.game,
        backend_override=args.backend,
        timesteps=args.timesteps,
        generations=args.generations,
        resume=args.resume,
        resume_checkpoint=args.resume_checkpoint,
        watch=args.watch,
        watch_fps=args.watch_fps,
        lr_override=args.lr,
    )


def cmd_eval(args: argparse.Namespace) -> None:
    run_eval(
        game=args.game,
        backend_override=args.backend,
        model_path=args.model,
        episodes=args.episodes,
        render=args.render,
        watch=args.watch,
        watch_fps=args.watch_fps,
        level=args.level,
    )


def cmd_train_forever(args: argparse.Namespace) -> None:
    run_train_forever(
        game=args.game,
        backend_override=args.backend,
        chunk_steps=args.chunk_steps,
        eval_episodes=args.eval_episodes,
        min_lr=args.min_lr,
        lr_decay=args.lr_decay,
        max_hours=args.max_hours,
    )


def cmd_levels(args: argparse.Namespace) -> None:
    cfg = load_game_config(args.game)
    algo = (args.backend or cfg.backend).lower()
    lvls = load_levels(cfg.run_dir / algo)
    if not lvls:
        print(f"No promoted levels yet for {cfg.name}/{algo}.")
        return
    print(f"Player Levels for {cfg.name}/{algo} (hot-swap with keys 1-9 or [ ] in --watch):")
    for entry in lvls:
        print(
            f"  {entry['label']:<14}  steps={entry['steps_label']:>6}  "
            f"rew={entry['mean_reward']:6.1f}  kills={entry.get('avg_kills', 0):4.1f}  "
            f"cells={entry.get('avg_cells', 0):4.1f}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generic Game-AI Lab (PPO / DQN / NEAT)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List registered game adapters")
    p_list.set_defaults(func=cmd_list)

    p_new = sub.add_parser("new-game", help="Scaffold a new game adapter from _template")
    p_new.add_argument("name", help="Folder name under games/")
    p_new.set_defaults(func=cmd_new_game)

    p_train = sub.add_parser("train", help="Train an agent for a game")
    p_train.add_argument("--game", required=True, help="Game name under games/")
    p_train.add_argument("--backend", choices=["ppo", "dqn", "recurrent_ppo", "neat"], help="Override config backend")
    p_train.add_argument("--timesteps", type=int, help="Total timesteps (PPO/DQN)")
    p_train.add_argument("--generations", type=int, help="Number of generations (NEAT)")
    p_train.add_argument("--resume", action="store_true", help="Resume latest SB3 checkpoint")
    p_train.add_argument("--lr", type=float, help="Override learning rate for SB3 training")
    p_train.add_argument("--resume-checkpoint", help="Path to NEAT checkpoint file")
    p_train.add_argument(
        "--watch",
        action="store_true",
        help="Show continuous MarI/O-style live stream during NEAT training",
    )
    p_train.add_argument(
        "--watch-fps",
        type=int,
        default=30,
        help="Target FPS for --watch live stream (0 = uncapped)",
    )
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("eval", help="Evaluate a trained agent")
    p_eval.add_argument("--game", required=True, help="Game name under games/")
    p_eval.add_argument("--backend", choices=["ppo", "dqn", "recurrent_ppo", "neat"], help="Override config backend")
    p_eval.add_argument("--model", help="Explicit model/genome path")
    p_eval.add_argument("--episodes", type=int, default=5)
    p_eval.add_argument("--render", action="store_true")
    p_eval.add_argument("--watch", action="store_true", help="Show sleek live dashboard with CNN activations & action probs")
    p_eval.add_argument("--watch-fps", type=int, default=0, help="Target FPS (0 = true 1.0x real-time pace)")
    p_eval.add_argument("--level", type=int, help="Start at Player Level N (hot-swap live with 1-9 or [ ])")
    p_eval.set_defaults(func=cmd_eval)

    p_tf = sub.add_parser("train-forever", help="Continuous overnight training with auto Player Level promotion")
    p_tf.add_argument("--game", required=True)
    p_tf.add_argument("--backend", choices=["ppo", "dqn", "recurrent_ppo"])
    p_tf.add_argument("--chunk-steps", type=int, default=250_000)
    p_tf.add_argument("--eval-episodes", type=int, default=6)
    p_tf.add_argument("--min-lr", type=float, default=2e-5)
    p_tf.add_argument("--lr-decay", type=float, default=0.85)
    p_tf.add_argument("--max-hours", type=float, default=0.0, help="0 = run indefinitely until Ctrl+C")
    p_tf.set_defaults(func=cmd_train_forever)

    p_lvls = sub.add_parser("levels", help="List promoted Player Levels for a game")
    p_lvls.add_argument("--game", required=True)
    p_lvls.add_argument("--backend", choices=["ppo", "dqn", "recurrent_ppo"])
    p_lvls.set_defaults(func=cmd_levels)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
