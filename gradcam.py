import torch
import torch.nn.functional as F

def generate_gradcam(feature_maps, gradients, eps=1e-8):
    """
    Improved Grad-CAM implementation with:
    - Numerical stability
    - Per-sample normalization
    - Reduced noise
    """

    # Detach to avoid graph pollution
    feature_maps = feature_maps.detach()
    gradients = gradients.detach()

    # Global Average Pooling on gradients
    weights = gradients.mean(dim=(2, 3), keepdim=True)

    # Weighted combination
    cam = (weights * feature_maps).sum(dim=1)

    # Apply ReLU (only positive influence)
    cam = F.relu(cam)

    # Normalize EACH sample independently
    B, H, W = cam.shape
    cam = cam.view(B, -1)
    cam_min = cam.min(dim=1, keepdim=True)[0]
    cam_max = cam.max(dim=1, keepdim=True)[0]

    cam = (cam - cam_min) / (cam_max - cam_min + eps)
    cam = cam.view(B, H, W)

    return cam
