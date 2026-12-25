import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

def get_mnist_loaders(classes=(0, 1), train_limit=500, test_limit=200,
                      batch_size=16, data_dir="data", num_workers=0, seed=42):
    """Download MNIST if needed, filter classes, and remap labels to 0..C-1."""
    transform = transforms.Compose([transforms.ToTensor()])
    train_ds = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(data_dir, train=False, download=True, transform=transform)

    def filtered_indices(ds, limit):
        wanted = torch.tensor(classes)
        mask = torch.isin(ds.targets, wanted)
        indices = torch.where(mask)[0]
        # Select evenly across the filtered index list for reproducibility.
        if limit and len(indices) > limit:
            generator = torch.Generator().manual_seed(seed)
            indices = indices[torch.randperm(len(indices), generator=generator)[:limit]]
        return indices.tolist()

    train_subset = RemappedSubset(train_ds, filtered_indices(train_ds, train_limit), classes)
    test_subset = RemappedSubset(test_ds, filtered_indices(test_ds, test_limit), classes)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, generator=generator)
    test_loader = DataLoader(test_subset, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers)
    return train_loader, test_loader

class RemappedSubset(torch.utils.data.Dataset):
    def __init__(self, dataset, indices, classes):
        self.dataset = dataset
        self.indices = indices
        self.mapping = {int(label): i for i, label in enumerate(classes)}
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, index):
        image, label = self.dataset[self.indices[index]]
        return image, self.mapping[int(label)]
