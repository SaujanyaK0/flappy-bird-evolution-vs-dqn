from pathlib import Path
import numpy as np 
import torch
import torch.nn as nn


class FlappyMLP(nn.module):
    def __init__(self, input_dim: int = 5, hidden_dim: int = 32):
        super().__init__()
        self.net == nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2,1)
        )

    def forward(self, x:torch.Tensor)-> torch.Tensor:
        return self.net(x)


def save_checkpoint(model: nn.Module, path: str = "checkpoints/flappy_nn.pt")-> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents = True, exist_ok=True)
    torch.save(model.state_dict(), out_path)
    return out_path


def load_checkpoint(path: str = "checkpoints/flappy_nn.pt", device: str = "cpu") -> FlappyMLP:
    model = FlappyMLP().to(device)
    state_dict = torch.load(path, map_location=device)
    model.eval()
    return model


def predict_flap(model: nn.Module, state: np.ndarray, threshold: float = 0.5) -> int:
    device = next(model.parameters()).device
    with torch.no_grad():
        x = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        prob = torch.sigmoid(model(x)).item()
    return 1 if prob >= threshold else 0                       

