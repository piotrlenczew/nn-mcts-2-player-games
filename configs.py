from dataclasses import dataclass
from src.core.models import NetConfig
from src.core.training.trainer import TrainerConfig


@dataclass(frozen=True)
class GameConfig:
    trainer: TrainerConfig
    net: NetConfig


GAME_CONFIGS = {
    "checkers": GameConfig(
        trainer=TrainerConfig(
            episodes=100,
            mcts_time=0.8,
            batch_size=32,
            iterations=50,
            epochs=5,
            num_batches=10,
            max_moves=150,
            explore_rate=1.41,
            learning_rate=0.0001,
            weight_decay=1e-4,
            buffer_size=50000,
            temperature=0.7,
        ),
        net=NetConfig(num_res_blocks=4, num_hidden=64),
    ),
    "chess": GameConfig(
        trainer=TrainerConfig(
            episodes=40,
            mcts_time=0.8,
            batch_size=32,
            iterations=50,
            epochs=5,
            num_batches=10,
            max_moves=300,
            explore_rate=1.41,
            learning_rate=0.0001,
            weight_decay=1e-4,
            buffer_size=50000,
            temperature=0.7,
        ),
        net=NetConfig(num_res_blocks=8, num_hidden=128),
    ),
}
