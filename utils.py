import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os

def get_dataloaders(data_dir, batch_size=32):

    train_tfms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

    """train_tfms = transforms.Compose([
    transforms.Resize(256),
    # Be careful with CenterCrop here as discussed, maybe use a smaller crop or skip if unsure
    transforms.CenterCrop(224), 
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),           # Increased slightly
    transforms.ColorJitter(brightness=0.2, contrast=0.2), # Crucial for X-rays
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])"""

    val_tfms= transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


    train_ds = datasets.ImageFolder(os.path.join(data_dir, "train"), train_tfms)
    val_ds   = datasets.ImageFolder(os.path.join(data_dir, "val"), val_tfms)
    test_ds  = datasets.ImageFolder(os.path.join(data_dir, "test"), val_tfms)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, train_ds
