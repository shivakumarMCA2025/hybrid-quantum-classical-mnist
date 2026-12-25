from dataclasses import dataclass
from pathlib import Path

@dataclass
class Config:
    data_dir: str = "data"
    output_dir: str = "outputs"
    checkpoint_dir: str = "checkpoints"
    batch_size: int = 16
    epochs: int = 5
    learning_rate: float = 1e-3
    train_limit: int = 500
    test_limit: int = 200
    seed: int = 42
    num_workers: int = 0
    quantum_reps: int = 1

    @property
    def outputs(self):
        p = Path(self.output_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def checkpoints(self):
        p = Path(self.checkpoint_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p
