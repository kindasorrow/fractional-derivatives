import torchvision
import torchvision.transforms as transforms
from torch.utils.data import random_split

def get_data_loaders(dataset_name='MNIST', data_dir='./data', val_ratio=0.1):
    if dataset_name == 'MNIST':
        transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
        full_trainset = torchvision.datasets.MNIST(root=data_dir, train=True, download=True, transform=transform)
        testset = torchvision.datasets.MNIST(root=data_dir, train=False, download=True, transform=transform)
    elif dataset_name == 'CIFAR10':
        transform = transforms.Compose([
            transforms.ToTensor(), 
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        full_trainset = torchvision.datasets.CIFAR10(root=data_dir, train=True, download=True, transform=transform)
        testset = torchvision.datasets.CIFAR10(root=data_dir, train=False, download=True, transform=transform)
    else:
        raise ValueError("Unsupported dataset")

    # Выделяем валидационную выборку из тренировочной (например, 10%)
    val_size = int(len(full_trainset) * val_ratio)
    train_size = len(full_trainset) - val_size
    trainset, valset = random_split(full_trainset, [train_size, val_size])

    return trainset, valset, testset