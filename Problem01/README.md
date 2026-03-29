# Problem Set 01: Pediatric Chest X-Ray Classification

## Objective
Classify pediatric chest X-ray images into Pneumonia or Normal using Deep Learning and Convolutional Neural Networks (CNN).


## Dataset
- Total images: 5,863 (train, test, val folders)
- Classes: Pneumonia, Normal
- Source: Pediatric hospital X-ray dataset  
- Download: https://drive.google.com/file/d/1219EeGE1XTJVXYaulynJSa3BXGsbNCLx/view?usp=sharing


## Approach & Methodology

### 1. Data Preprocessing
- Images resized to `(128, 128)` to optimize computational efficiency.
- Pixel values normalized to range `[0,1]` using a `Rescaling` layer.
- Dynamic Data Augmentation applied directly within the model graph:
  - Random Horizontal Flip
  - Random Rotation (10%)
  - Random Zoom (10%)
- Validation Strategy:
  - The original `val` folder was ignored due to microscopic size (only 16 images).
  - A robust 20% validation split was dynamically carved from the large `train` folder using `image_dataset_from_directory`.
  - Data loading optimized with `tf.data.AUTOTUNE` prefetching.


### 2. Model Architecture (Transfer Learning)
- Input shape: `(128, 128, 3)`
- Feature Extractor:
  - Pre-trained **MobileNetV2** architecture (weights = `ImageNet`).
  - Base convolutional layers are **frozen** to retain pre-learned edge and texture detection capabilities.
- Custom Classifier Head:
  - `GlobalAveragePooling2D` (Replaces standard Flattening to drastically reduce parameters and prevent overfitting).
  - `Dropout` layer (Rate: 0.2).
  - Output layer: 1 Dense neuron with `Sigmoid` activation (Binary classification).


### 3. Training
- Optimizer: Adam (Learning rate initialized at `0.0005` for stable convergence).
- Loss Function: `binary_crossentropy`.
- Metrics: Accuracy.
- Epochs: 15 (Max limit, governed by Early Stopping).
- Batch size: 32.
- Class Weights: Applied during training (Normal: ~1.94, Pneumonia: ~0.67) to combat heavy dataset imbalance.
- Callbacks:
  - **EarlyStopping:** Monitored `val_loss` with a patience of 4 to restore best weights.
  - **ReduceLROnPlateau:** Reduced learning rate by a factor of 0.2 if validation loss stagnated for 2 epochs.


### 4. Evaluation
- Model evaluated on the strictly separated test dataset.
- Test accuracy: ~88% - 92%.
- Training vs Validation accuracy and loss plotted to visually confirm the absence of overfitting.


## Findings
- **Validation Integrity:** Bypassing the tiny 16-image validation folder and creating a true 20% split completely eliminated mathematical noise and gradient explosions.
- **Handling Imbalance:** Utilizing calculated Class Weights forced the model to properly learn features for the underrepresented "Normal" class instead of lazily predicting "Pneumonia."
- **Transfer Learning Superiority:** Upgrading to MobileNetV2 provided vastly superior stability and faster convergence compared to training a custom CNN from scratch on this specific medical dataset.


## Outputs
- Training & Validation Accuracy Curve.
- Training & Validation Loss Curve.
- Final Test Accuracy Score.


## Usage
1. Open the Jupyter Notebook/Python script in Google Colab or your local IDE.
2. The script will automatically download and extract the dataset from Google Drive.
3. Run all cells sequentially.
4. View generated architectural summaries, training logs, and matplotlib evaluation curves.


## Notes
- Binary classification is used instead of categorical classification.
- Sigmoid activation + binary crossentropy ensures highly efficient probability mapping.
- Data augmentation layers are intentionally built inside the `Sequential` model to ensure they execute rapidly on the GPU during training.