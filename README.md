# game-ai-lab

Generic, plugin-based RL & NEAT framework where each game is an isolated adapter + YAML config.

## Quickstart
```powershell
uv venv --python 3.11
uv pip install -r pyproject.toml
# Optional for PC/browser screen-capture games:
uv pip install mss opencv-python pydirectinput pygetwindow

.venv\Scripts\python.exe cli.py list
.venv\Scripts\python.exe cli.py train --game cartpole --backend ppo --timesteps 10000
.venv\Scripts\python.exe cli.py eval  --game cartpole --backend ppo --episodes 5
.venv\Scripts\python.exe cli.py train --game cartpole --backend neat --generations 10
.venv\Scripts\python.exe cli.py eval  --game cartpole --backend neat --episodes 5
```

## Add a New Game
```powershell
.venv\Scripts\python.exe cli.py new-game my_game
```
Edit `games/my_game/adapter.py` (return a `gymnasium.Env` or subclass `core.screen_env.ScreenGameEnv`) and `games/my_game/config.yaml`, then run `train` / `eval`.
