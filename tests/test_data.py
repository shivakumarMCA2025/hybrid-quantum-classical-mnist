import torch
from src.data import RemappedSubset

class TinyDataset:
    targets = torch.tensor([0, 1, 2, 1])
    def __len__(self): return 4
    def __getitem__(self, i): return torch.zeros(1, 28, 28), int(self.targets[i])

def test_remapped_subset():
    ds = RemappedSubset(TinyDataset(), [0, 1, 3], (0, 1))
    assert len(ds) == 3
    assert [ds[i][1] for i in range(3)] == [0, 1, 1]
