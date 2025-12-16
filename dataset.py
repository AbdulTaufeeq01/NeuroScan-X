from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np

def get_dataloaders(data_dir, batch_size=8):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    train_ds = datasets.ImageFolder(f"{data_dir}/train", transform)
    val_ds   = datasets.ImageFolder(f"{data_dir}/val", transform)

    labels = [label for _, label in train_ds]
    class_counts = np.bincount(labels)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    classes = train_ds.classes   # ['no_tumor', 'tumor']

    return train_loader, val_loader, class_counts, classes
