import torch.nn as nn
from torchvision import models

class NeuroScan(nn.Module):
    """
    CNN model for binary tumor screening.
    Uses ResNet-18 backbone with transfer learning.
    """

    def __init__(self):
        super().__init__()

        # Load pretrained ResNet-18
        self.model = models.resnet18(pretrained=True)

        # Replace final fully connected layer
        self.model.fc = nn.Linear(512, 2)


    def forward(self, x):
        return self.model(x)
