import torch
import torch.nn as nn
from model import NeuroScan
from dataset import get_dataloaders

device = "cuda" if torch.cuda.is_available() else "cpu"

train_loader, _, class_counts, classes = get_dataloaders("data")

print("Classes:", classes)
print("Class counts:", class_counts)

# Class imbalance handling
class_weights = class_counts.sum() / class_counts
class_weights = class_weights / class_weights.sum()
class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)

criterion = nn.CrossEntropyLoss(weight=class_weights)

model = NeuroScan().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

EPOCHS = 20   # ✅ FINAL ANSWER

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {total_loss:.4f}")

torch.save(model.state_dict(), "neuroscan_model.pth")
print("Model saved.")
