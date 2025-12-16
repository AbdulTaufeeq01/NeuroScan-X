# NeuroScan-X: Brain MRI Tumor Classification

NeuroScan-X is a deep learning project designed to classify brain MRI images and detect the presence of tumors. Using a ResNet-18 based Convolutional Neural Network with transfer learning, the model achieves high accuracy in identifying different types of brain tumors and normal cases.

## 🎯 Project Overview

NeuroScan-X leverages the power of deep learning and explainability techniques to:
- **Classify brain MRI images** into 4 categories: Glioma, Meningioma, Pituitary, and No Tumor
- **Provide interpretable predictions** using Grad-CAM visualization
- **Handle class imbalance** with weighted cross-entropy loss
- **Evaluate model performance** comprehensively with metrics and visualizations

## 📊 Dataset Structure

The project uses brain MRI data organized as follows:

```
data/
├── train/
│   ├── tumor/
│   └── no_tumor/
└── val/
    ├── tumor/
    └── no_tumor/
```

## 🛠️ Requirements

- Python 3.8+
- PyTorch
- torchvision
- OpenCV (cv2)
- NumPy
- Matplotlib
- scikit-learn
- pandas
- seaborn

Install all dependencies:

```bash
pip install -r requirements.txt
```

## 📁 Project Files

| File | Purpose |
|------|---------|
| `model.py` | ResNet-18 based CNN architecture for tumor classification |
| `train.py` | Training script with class weighting and optimization |
| `evaluate.py` | Model evaluation and performance metrics |
| `visualize.py` | Grad-CAM visualization for explainability |
| `gradcam.py` | Grad-CAM implementation |
| `dataset.py` | Data loading and preprocessing utilities |
| `split_dataset.py` | Dataset preparation and splitting |
| `neuroscan_model.pth` | Pre-trained model weights |

## 🚀 Usage

### 1. Training the Model

```bash
python train.py
```

This script:
- Loads training data from the `data/` directory
- Handles class imbalance with weighted loss
- Trains for 20 epochs using Adam optimizer
- Saves the model as `neuroscan_model.pth`

### 2. Evaluating the Model

```bash
python evaluate.py
```

Generates comprehensive evaluation metrics and visualizations:
- Accuracy, Precision, Recall, F1-Score
- Confusion Matrix
- ROC Curves
- Performance plots

### 3. Visualizing Predictions with Grad-CAM

```bash
python visualize.py --image <path_to_image>
```

Example:
```bash
python visualize.py --image data/val/tumor/sample.jpg
```

This displays:
- Original MRI image
- Grad-CAM heatmap (highlights regions influencing the prediction)
- Final prediction with confidence score

## 🧠 Model Architecture

**NeuroScan** uses **ResNet-18** with transfer learning:

```
ResNet-18 (pretrained on ImageNet)
    ↓
Feature extraction (layer1-layer4)
    ↓
Average pooling
    ↓
Fully Connected Layer (512 → 2 classes: Tumor/No Tumor)
    ↓
Softmax output
```

### Key Features:
- **Transfer Learning**: Leverages ImageNet pre-trained weights
- **Efficient Architecture**: ResNet-18 balances accuracy and computational cost
- **Interpretability**: Grad-CAM for visual explanations of predictions

## 📈 Grad-CAM Visualization

Grad-CAM (Gradient-weighted Class Activation Mapping) provides visual explanations by:
1. Computing gradients of the target class with respect to feature maps
2. Generating a heatmap showing which regions influenced the prediction
3. Overlaying the heatmap on the original image for interpretation

This helps validate the model's reasoning and build trust in predictions.

## 🔧 Configuration

Key hyperparameters in training:

```python
EPOCHS = 20
Learning Rate = 1e-4
Optimizer = Adam
Batch Size = 32
Image Size = 224x224
Loss Function = Weighted CrossEntropyLoss
```

Adjust these in `train.py` as needed for your dataset.

## 📊 Data Preprocessing

Images are preprocessed using:
- **Resize**: 224×224 pixels
- **Normalization**: ImageNet statistics (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
- **Conversion to RGB**: Ensures consistent 3-channel input

## 🎓 Class Weights

To handle class imbalance:
```python
class_weights = total_samples / (num_classes × samples_per_class)
```

This ensures the model learns from all classes equally, regardless of dataset distribution.

## 💡 Tips for Best Results

1. **Data Quality**: Ensure MRI images are properly preprocessed and normalized
2. **Model Validation**: Use separate validation and test sets
3. **Hyperparameter Tuning**: Adjust learning rate and epochs based on your dataset
4. **GPU Usage**: The model automatically uses CUDA if available for faster training
5. **Grad-CAM Inspection**: Always visualize predictions to ensure the model learns meaningful features

## 🐛 Troubleshooting

**Issue**: CUDA out of memory
- Solution: Reduce batch size or use CPU

**Issue**: Poor model accuracy
- Solution: Check data quality, verify class balance, adjust learning rate

**Issue**: Grad-CAM visualization error
- Solution: Ensure image path is correct and model weights are loaded

## 📝 Future Enhancements

- [ ] Multi-class tumor classification (glioma, meningioma, pituitary)
- [ ] Ensemble methods for improved accuracy
- [ ] Real-time prediction API
- [ ] Web interface for easy inference
- [ ] Additional explainability methods (LIME, Attention maps)


## 👨‍💻 Author

NeuroScan-X - Brain MRI Tumor Classification System

---

**Questions or Issues?** Feel free to debug using Grad-CAM visualizations to understand model behavior better!
