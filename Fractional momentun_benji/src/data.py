import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import random_split


def get_data_loaders(dataset_name='MNIST', data_dir='./data', val_ratio=0.1):
    if dataset_name.upper() == 'MNIST':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        full_trainset = torchvision.datasets.MNIST(
            root=data_dir, train=True, download=True, transform=transform
        )
        testset = torchvision.datasets.MNIST(
            root=data_dir, train=False, download=True, transform=transform
        )
    elif dataset_name.upper() == 'CIFAR10':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        full_trainset = torchvision.datasets.CIFAR10(
            root=data_dir, train=True, download=True, transform=transform
        )
        testset = torchvision.datasets.CIFAR10(
            root=data_dir, train=False, download=True, transform=transform
        )
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    val_size = int(len(full_trainset) * val_ratio)
    train_size = len(full_trainset) - val_size

    generator = torch.Generator().manual_seed(42)
    trainset, valset = random_split(
        full_trainset, [train_size, val_size], generator=generator
    )

    return trainset, valset, testset
