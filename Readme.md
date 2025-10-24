# Enhanced DexRay – Android Malware Detection

A **Convolutional Neural Network (CNN)-based system** designed to classify Android APKs into malware families using metadata features from the **AndroZoo dataset**.

---

## Features

- **Detects malware types** such as Trojan, Adware, Spyware, and more.
- Uses **APK metadata** for efficient feature extraction, reducing dependency on full static/dynamic analysis.
- Implements **preprocessing, feature extraction, and normalization** for robust training.
- CNN architecture optimized for **high accuracy and fast inference**.
- Supports **multi-class classification** across 8 malware categories.

---

## File Structure

```
.
├── data/                 # Contains dataset metadata and preprocessed features
├── models/               # Trained CNN model files
├── src/                  # Source code for preprocessing, training, and evaluation
├── notebooks/            # Jupyter notebooks for exploration and model analysis
├── README.txt            # Project documentation
```

---

## Getting Started

### Requirements

- Python 3.8+
- TensorFlow / Keras
- NumPy, pandas, scikit-learn
- Matplotlib / Seaborn (for visualization)

### Usage

1. **Preprocess data:**
```bash
python src/preprocess.py --input data/raw_metadata.csv --output data/processed_features.csv
```

2. **Train CNN model:**
```bash
python src/train_model.py --features data/processed_features.csv --epochs 50 --batch_size 32
```

3. **Evaluate model:**
```bash
python src/evaluate.py --model models/cnn_model.h5 --test_data data/test_features.csv
```

---

## How It Works

1. **Feature Extraction:**
   - Extracts metadata from APKs such as permissions, API calls, and manifest information.
2. **CNN Training:**
   - Preprocessed features are fed into a **Convolutional Neural Network** designed to capture complex patterns.
3. **Evaluation:**
   - Model evaluated using metrics like **accuracy, precision, recall, and F1-score**.

---

## Example

Input: APK metadata file

Output: Predicted malware family (e.g., Trojan, Adware, Spyware)

---

## Future Improvements

- Incorporate **dynamic analysis features** to improve detection.
- Implement **real-time detection** for APKs on devices.
- Optimize CNN architecture for **faster inference on edge devices**.

---

## License

This project is released under the **MIT License**.

