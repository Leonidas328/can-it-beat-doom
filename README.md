# game-ai-lab

Generic, plugin-based RL & NEAT framework where each game is an isolated adapter + YAML config.

Currently configured with **Doom** via ViZDoom (`games/doom`).

## Quickstart
```powershell
uv venv --python 3.11
uv pip install gymnasium numpy pyyaml stable-baselines3 neat-python tensorboard vizdoom

.venv\Scripts\python.exe cli.py list
.venv\Scripts\python.exe cli.py train --game doom --backend ppo --timesteps 50000
.venv\Scripts\python.exe cli.py eval  --game doom --backend ppo --episodes 5 --render
.venv\Scripts\python.exe cli.py train --game doom --backend neat --generations 20
.venv\Scripts\python.exe cli.py eval  --game doom --backend neat --episodes 5 --render
```

## Add Another Game
```powershell
.venv\Scripts\python.exe cli.py new-game my_game
```
Edit `games/my_game/adapter.py` (return a `gymnasium.Env` or subclass `core.screen_env.ScreenGameEnv`) and `games/my_game/config.yaml`, then run `train` / `eval`.
