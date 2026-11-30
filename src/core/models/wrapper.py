import os
import torch
import torch.nn.functional as F
from dataclasses import asdict
from ..interfaces import GameState, StateEncoder
from .architecture import GameNet, NetConfig

NET_CONFIG_KEY = "net_config"
STATE_DICT_KEY = "state_dict"
TRAINING_RUNS_KEY = "training_runs"


class ModelWrapper:
    def __init__(
        self, model: torch.nn.Module, encoder: StateEncoder, device: str = 'cpu',
        training_runs: list[dict] | None = None
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.encoder = encoder
        self.training_runs = training_runs or []

    @staticmethod
    def load(path: str, encoder: StateEncoder, device: str = "cpu") -> "ModelWrapper | None":
        if not os.path.exists(path):
            return None
        print(f"Loading existing model from {path} on {device}...")
        state_dict, net_config, training_runs = _unpack_checkpoint(
            torch.load(path, map_location=device, weights_only=True)
        )
        net = _build_net(encoder, net_config, device)
        try:
            net.load_state_dict(state_dict)
        except RuntimeError as exc:
            raise RuntimeError(f"{path} does not fit {type(encoder).__name__}; different game?") from exc
        return ModelWrapper(net, encoder, device, training_runs)

    @staticmethod
    def load_or_new(
        path: str, encoder: StateEncoder, net_config: NetConfig | None = None, device: str = "cpu"
    ) -> "ModelWrapper":
        model = ModelWrapper.load(path, encoder, device)
        if model is None:
            return ModelWrapper(_build_net(encoder, net_config or NetConfig(), device), encoder, device)
        loaded_config = model.model.net_config
        if net_config is not None and loaded_config != net_config:
            raise ValueError(
                f"Network config mismatch. {path} was trained as {loaded_config}, config says {net_config}."
            )
        return model

    def save(self, path: str, run_info: dict | None = None) -> None:
        project_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        model_path = os.path.join(project_path, path)
        net = self.model.module if hasattr(self.model, "module") else self.model
        if run_info is not None:
            self.training_runs = _merge_run_info(self.training_runs, run_info)
        torch.save(_pack_checkpoint(net.state_dict(), net.net_config, self.training_runs), model_path)

    def predict(self, game_state: GameState):
        state_tensor = self.encoder.encode(game_state)
        state_tensor = state_tensor.to(self.device)

        with torch.no_grad():
            policy_logits, value_tensor = self.model(state_tensor)
        policy_probs = F.softmax(policy_logits[0], dim=0).cpu().numpy()

        value = value_tensor.item()
        return policy_probs, value


def _build_net(encoder: StateEncoder, net_config: NetConfig, device: str = "cpu") -> GameNet:
    return GameNet(
        board_rows=encoder.board_rows,
        board_cols=encoder.board_cols,
        action_size=encoder.action_size,
        in_channels=encoder.input_channels,
        net_config=net_config,
    ).to(device)


def _pack_checkpoint(state_dict: dict, net_config: NetConfig, training_runs: list[dict]) -> dict:
    checkpoint = {NET_CONFIG_KEY: asdict(net_config), STATE_DICT_KEY: state_dict}
    if training_runs:
        checkpoint[TRAINING_RUNS_KEY] = training_runs
    return checkpoint


def _unpack_checkpoint(checkpoint: dict) -> tuple[dict, NetConfig, list[dict]]:
    return (
        checkpoint[STATE_DICT_KEY],
        NetConfig(**checkpoint[NET_CONFIG_KEY]),
        checkpoint.get(TRAINING_RUNS_KEY, []),
    )


def _merge_run_info(history: list[dict], run_info: dict) -> list[dict]:
    """Update the entry of the run currently writing, or start a new one for a new run."""
    if history and history[-1].get("started") == run_info.get("started"):
        history[-1] = run_info
        return history
    return history + [run_info]
