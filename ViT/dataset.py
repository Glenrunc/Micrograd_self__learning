import kagglehub
import torch
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import datasets
from torchvision.transforms import v2


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

train_transform = v2.Compose([
    v2.RandomResizedCrop(224),
    v2.RandomHorizontalFlip(),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

val_transform = v2.Compose([
    v2.Resize(256),
    v2.CenterCrop(224),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


class TransformSubset(Dataset):
    """Applique un transform sur un Subset (qui n'en a pas)."""
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        x, y = self.subset[idx]
        return self.transform(x), y


def download_imagenet() -> str:
    return kagglehub.dataset_download("sautkin/imagenet1k0")


def build_dataloaders(
    root: str,
    batch_size: int,
    num_workers: int = 4,
    splits: tuple[float, float, float] = (0.7, 0.15, 0.15),
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Charge toutes les images depuis root/, split aléatoire en train/val/test.
    Returns (train_loader, val_loader, test_loader).
    """
    full_ds = datasets.ImageFolder(root, transform=None)

    n = len(full_ds)
    n_train = int(splits[0] * n)
    n_val   = int(splits[1] * n)
    n_test  = n - n_train - n_val

    train_sub, val_sub, test_sub = random_split(
        full_ds, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(42),
    )

    train_ds = TransformSubset(train_sub, train_transform)
    val_ds   = TransformSubset(val_sub,   val_transform)
    test_ds  = TransformSubset(test_sub,  val_transform)

    loader_kwargs = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True)
    train_loader = DataLoader(train_ds, shuffle=True,  **loader_kwargs,drop_last=True)
    val_loader   = DataLoader(val_ds,   shuffle=False, **loader_kwargs)
    test_loader  = DataLoader(test_ds,  shuffle=False, **loader_kwargs)
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    path = download_imagenet()
    train_loader, val_loader, test_loader = build_dataloaders(path, batch_size=64)
    print(f"train: {len(train_loader)} batches, val: {len(val_loader)}, test: {len(test_loader)}")
