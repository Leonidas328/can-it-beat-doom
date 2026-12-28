"""Core abstractions for the game-ai-lab framework."""

from .adapter import GameAdapter
from .config import GameConfig, load_game_config

__all__ = ["GameAdapter", "GameConfig", "load_game_config"]
