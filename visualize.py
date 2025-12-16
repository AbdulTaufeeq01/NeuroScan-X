import argparse
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image

from model import NeuroScan
from gradcam import generate_gradcam

# ---------------- ARGUMENT PARSER ----------------
parser = argparse.ArgumentParser(description="Grad-CAM visualization for single MRI image")
parser.add_argument(
    "--image",
    type=str,
    required=True,
    help="Path to MRI image (e.g. data/val/tumor/img123.jpg)"
)
args = parser.parse_args()

IMAGE_PATH = args.image
MODEL_PATH = "neuroscan_model.pth"

CLASSES = ["No Tumor", "Tumor"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- LOAD MODEL ----------------
model = NeuroScan().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# ---------------- HOOKS ----------------
feature_maps = []
gradients = []

def forward_hook(module, input, output):
    feature_maps.append(output)

def backward_hook(module, grad_in, grad_out):
    gradients.append(grad_out[0])

target_layer = model.model.layer4[-1].conv2
target_layer.register_forward_hook(forward_hook)
target_layer.register_backward_hook(backward_hook)

# ---------------- IMAGE PREPROCESS ----------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

img_pil = Image.open(IMAGE_PATH).convert("RGB")
input_tensor = transform(img_pil).unsqueeze(0).to(DEVICE)

# ---------------- FORWARD ----------------
output = model(input_tensor)
pred_class = output.argmax(dim=1).item()
confidence = torch.softmax(output, dim=1)[0][pred_class].item()

# ---------------- BACKWARD ----------------
model.zero_grad()
output[0, pred_class].backward()

# ---------------- GRAD-CAM ----------------
cam = generate_gradcam(feature_maps[0], gradients[0])[0]
cam = cam.cpu().numpy()

# Smooth + resize
cam = cv2.GaussianBlur(cam, (11, 11), 0)
cam = cv2.resize(cam, (224, 224))
cam = np.clip(cam, 0, 1)

# ---------------- OVERLAY CORRECTLY ----------------
orig_img = np.array(img_pil.resize((224, 224)))

# Convert MRI to grayscale for clinical clarity
gray_img = cv2.cvtColor(orig_img, cv2.COLOR_RGB2GRAY)
gray_img = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2RGB)

# Create heatmap
heatmap = cv2.applyColorMap(
    np.uint8(255 * cam),
    cv2.COLORMAP_JET
)

# Blend heatmap with MRI (KEY FIX)
overlay = cv2.addWeighted(gray_img, 0.65, heatmap, 0.35, 0)

# Optional: suppress background noise
overlay[cam < 0.2] = gray_img[cam < 0.2]

# ---------------- DISPLAY ----------------
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.title("Original MRI")
plt.imshow(orig_img)
plt.axis("off")

plt.subplot(1, 3, 2)
plt.title("Grad-CAM Heatmap")
plt.imshow(cam, cmap="jet")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.title(f"Prediction: {CLASSES[pred_class]}\nConfidence: {confidence:.2%}")
plt.imshow(overlay)
plt.axis("off")

plt.tight_layout()
plt.show()
