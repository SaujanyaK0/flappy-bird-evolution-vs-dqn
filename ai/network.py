from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


class FlappyNet(nn.Module):
    def __init__(self, input_dim: int = 5, hidden_dim: int = 64, output_dim: int = 2):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def act(self, state, device=None) -> int:
        if device is None:
            device = next(self.parameters()).device

        self.eval()
        with torch.no_grad():
            x = torch.as_tensor(state, dtype=torch.float32, device=device)
            if x.ndim == 1:
                x = x.unsqueeze(0)
            q_values = self(x)
            return int(torch.argmax(q_values, dim=-1).item())

    def get_weights(self) -> np.ndarray:
        with torch.no_grad():
            params = [p.detach().cpu().numpy().ravel() for p in self.parameters()]
            return np.concatenate(params).astype(np.float32)

    def set_weights(self, weights: np.ndarray) -> None:
        vec = np.asarray(weights, dtype=np.float32).ravel()
        expected = sum(p.numel() for p in self.parameters())
        if vec.size != expected:
            raise ValueError(f"Expected {expected} weights, got {vec.size}")

        offset = 0
        with torch.no_grad():
            for p in self.parameters():
                count = p.numel()
                chunk = vec[offset : offset + count].reshape(p.shape)
                p.copy_(torch.from_numpy(chunk).to(device=p.device, dtype=p.dtype))
                offset += count

    def _resolve_model_path(self, path: str | Path) -> Path:
        p = Path(path)
        if p.is_absolute() or p.parts[:1] == ("models",):
            return p
        return MODELS_DIR / p

    def save_checkpoint(self, path: str | Path = "best_flappy.pth", extra: dict | None = None) -> Path:
        filepath = self._resolve_model_path(path)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "output_dim": self.output_dim,
            "state_dict": self.state_dict(),
        }
        if extra is not None:
            payload["extra"] = extra
        torch.save(payload, filepath)
        return filepath

    @classmethod
    def load_checkpoint(cls, path: str | Path = "best_flappy.pth", device=None) -> "FlappyNet":
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        p = Path(path)
        if not p.is_absolute() and not p.exists():
            candidate = MODELS_DIR / p.name if p.parts[:1] == ("models",) else MODELS_DIR / p
            if candidate.exists():
                p = candidate

        checkpoint = torch.load(p, map_location=device)
        net = cls(
            input_dim=checkpoint.get("input_dim", 5),
            hidden_dim=checkpoint.get("hidden_dim", 64),
            output_dim=checkpoint.get("output_dim", 2),
        )
        net.load_state_dict(checkpoint["state_dict"])
        net.to(device)
        net.eval()
        return net