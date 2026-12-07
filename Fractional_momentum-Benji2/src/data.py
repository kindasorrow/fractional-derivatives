import torchvision
import torchvision.transforms as transforms

def get_data_loaders(dataset_name='MNIST', data_dir='./data'):
    """
    Возвращает trainset и testset (без DataLoader, 
    так как DataLoader создается внутри train.py для контроля seed).
    """
    if dataset_name == 'MNIST':
        transform = transforms.Compose([
            transforms.ToTensor(), 
            transforms.Normalize((0.5,), (0.5,))
        ])
        trainset = torchvision.datasets.MNIST(root=data_dir, train=True, download=True, transform=transform)
        testset = torchvision.datasets.MNIST(root=data_dir, train=False, download=True, transform=transform)
        
    elif dataset_name == 'CIFAR10':
        transform = transforms.Compose([
            transforms.ToTensor(), 
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        trainset = torchvision.datasets.CIFAR10(root=data_dir, train=True, download=True, transform=transform)
        testset = torchvision.datasets.CIFAR10(root=data_dir, train=False, download=True, transform=transform)
        
    else:
        raise ValueError(f"Датасет {dataset_name} не поддерживается.")

    return trainset, testset