# Waste Classification Using Deep Learning

A deep learning project that classifies waste images into 9 different categories using transfer learning. This project compares multiple pre-trained CNN architectures to identify the best model for automated waste sorting.

## Overview

Proper waste sorting is crucial for recycling and environmental sustainability. This project tackles the challenge of automatically classifying waste items from images using computer vision and deep learning techniques. I experimented with several state-of-the-art architectures including ResNet50, ResNet101, EfficientNetB0, and VGG16 to find the most effective solution.

## Dataset

The project uses the RealWaste dataset containing images of waste items organized into 9 categories:

1. **Cardboard** (461 images)
2. **Food Organics** (411 images)
3. **Glass** (420 images)
4. **Metal** (790 images)
5. **Miscellaneous Trash** (495 images)
6. **Paper** (500 images)
7. **Plastic** (921 images)
8. **Textile Trash** (318 images)
9. **Vegetation** (436 images)

**Total:** ~4,752 images

The dataset is split into:
- **Training set:** 80% of images
- **Test set:** 20% of images
- **Validation set:** 20% of training set (for hyperparameter tuning)

## Methodology

### Transfer Learning Approach

Instead of training from scratch, I leveraged pre-trained models that were already trained on ImageNet. This approach significantly reduces training time and improves performance, especially with limited data.

### Models Tested

I compared four different architectures:

- **ResNet50**: 50-layer residual network
- **ResNet101**: Deeper 101-layer residual network
- **EfficientNetB0**: Efficient architecture balancing accuracy and computational cost
- **VGG16**: Classic 16-layer convolutional network

### Model Architecture

Each model follows a similar structure:

1. **Base Model**: Pre-trained CNN (frozen weights) for feature extraction
2. **Global Average Pooling**: Reduces spatial dimensions
3. **Batch Normalization**: Stabilizes training
4. **Dropout (0.2)**: Prevents overfitting
5. **Dense Layer (256 units)**: With L2 regularization
6. **Final Classification Layer**: 9 units with softmax activation

### Data Augmentation

To improve model generalization and handle limited data, I applied several augmentation techniques:

- Random horizontal and vertical flips
- Random rotation (±20 degrees)
- Random zoom (±10%)
- Random brightness adjustment
- Random contrast adjustment
- Random saturation adjustment

### Training Details

- **Image Size**: 224×224 pixels
- **Batch Size**: 20
- **Optimizer**: Adam
- **Loss Function**: Categorical cross-entropy
- **Metrics**: Accuracy, F1-Score, AUC
- **Early Stopping**: Monitors validation loss with patience of 10 epochs
- **Minimum Epochs**: 50 (to ensure sufficient training)

## Results

After training and evaluating all models, **EfficientNetB0** emerged as the best performer:

### Best Model: EfficientNetB0

- **Test Accuracy**: 74.42%
- **Test Error**: 25.58%
- **Test AUC**: 0.4804

#### Per-Class Performance (Test Set):

| Category | Precision | Recall | F1-Score | Support |
|----------|-----------|--------|----------|---------|
| Cardboard | 0.624 | 0.951 | 0.753 | 61 |
| Food Organics | 0.711 | 0.843 | 0.771 | 70 |
| Glass | 0.512 | 0.896 | 0.652 | 48 |
| Metal | 0.753 | 0.838 | 0.793 | 142 |
| Miscellaneous Trash | 0.394 | 0.661 | 0.494 | 59 |
| Paper | 0.910 | 0.765 | 0.831 | 119 |
| Plastic | 0.908 | 0.620 | 0.737 | 271 |
| Textile Trash | 0.828 | 0.609 | 0.702 | 87 |
| Vegetation | 0.909 | 0.825 | 0.865 | 97 |

**Macro Average**: Precision: 0.728, Recall: 0.779, F1-Score: 0.733

### Key Findings

1. **EfficientNetB0** showed the best balance between accuracy and efficiency
2. The model performs well on distinct categories like Paper, Vegetation, and Metal
3. Some confusion occurs between similar-looking categories (e.g., Miscellaneous Trash)
4. Data augmentation helped improve generalization across all models

## Project Structure

```
final-project-Akhil-JosephUSC/
├── notebook/
│   └── Akhil_Joseph.ipynb    # Main Jupyter notebook with all code
├── data/
│   └── RealWaste/            # Dataset (not included in repo)
│       ├── 1-Cardboard/
│       ├── 2-Food Organics/
│       ├── 3-Glass/
│       ├── 4-Metal/
│       ├── 5-Miscellaneous Trash/
│       ├── 6-Paper/
│       ├── 7-Plastic/
│       ├── 8-Textile Trash/
│       └── 9-Vegetation/
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.7+
- TensorFlow 2.x
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Jupyter Notebook

### Installation

1. Clone this repository:
```bash
git clone https://github.com/Akhil-Joseph11/Waste-Classification-Using-Deep-Learning.git
cd Waste-Classification-Using-Deep-Learning
```

2. Install required packages:
```bash
pip install tensorflow numpy pandas scikit-learn matplotlib jupyter
```

3. Download the RealWaste dataset and place it in the `data/` directory

4. Open the Jupyter notebook:
```bash
jupyter notebook notebook/Akhil_Joseph.ipynb
```

### Running the Code

1. Update the `dataPath` variable in the notebook to point to your dataset location
2. Run all cells sequentially
3. The notebook will:
   - Load and preprocess images
   - Train all four models
   - Generate classification reports and metrics
   - Display training curves
   - Identify the best performing model

## Technical Highlights

- **Transfer Learning**: Leveraged pre-trained ImageNet weights for faster convergence
- **Comprehensive Evaluation**: Used multiple metrics (Accuracy, F1-Score, AUC) for thorough assessment
- **Proper Data Splitting**: Maintained class distribution across train/validation/test sets
- **Regularization**: Applied dropout and L2 regularization to prevent overfitting
- **Model Comparison**: Systematic evaluation of multiple architectures
- **Visualization**: Training curves for monitoring model performance

## Challenges & Solutions

1. **Class Imbalance**: Some categories had more samples than others. Addressed through stratified splitting and weighted metrics.

2. **Similar Categories**: Items like "Miscellaneous Trash" were harder to classify. This is expected given the ambiguous nature of the category.

3. **Training Time**: Training multiple deep models is computationally expensive. Used early stopping and frozen base layers to optimize training time.

## Future Improvements

- Fine-tune the best model (EfficientNetB0) by unfreezing some base layers
- Collect more data, especially for underrepresented categories
- Experiment with ensemble methods combining multiple models
- Add data augmentation techniques specific to waste images
- Deploy the model as a web application or mobile app
- Implement real-time classification using a camera feed

## Author

**Akhil Joseph**
- GitHub: [@Akhil-Joseph11](https://github.com/Akhil-Joseph11)
- USC ID: 4126531710

## License

This project is for educational purposes. Please ensure you have proper permissions to use the RealWaste dataset.

## Acknowledgments

- RealWaste dataset creators
- TensorFlow/Keras team for excellent deep learning frameworks
- USC for the learning opportunity

---

*This project was developed as part of a final course project. Feel free to fork, star, or contribute!*
