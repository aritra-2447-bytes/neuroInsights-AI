# EEG Seizure Detection Pipeline 🧠⚡

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![ONNX](https://img.shields.io/badge/inference-ONNX-brightgreen.svg)](https://onnxruntime.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A robust, high-performance machine learning pipeline for automated EEG seizure detection. This system utilizes a **LightGBM** model, exported to **ONNX** for high-speed inference, capable of processing both raw clinical data (EDF) and pre-processed CSVs with dynamic channel mapping.

---

## 🚀 Key Features

* **Dynamic Channel Mapping**: Automatically handles EEG files with varying channel counts (upto 23) or configurations, padding missing channels with zero-values to ensure structural integrity.
* **Production-Ready Inference**: Uses `ONNX Runtime` for C++ optimized performance, allowing for sub-millisecond inference in hosted backend environments.
* **Comprehensive Feature Engineering**: Extracts 32 complex features per channel, including:
    * **Frequency Domain**: Welch PSD, Band Powers (Delta, Theta, Alpha, Beta, Gamma), Spectral Entropy.
    * **Time Domain**: Hjorth Parameters (Activity, Mobility, Complexity), Sample Entropy, Line Length, Kurtosis.
    * **Wavelet Analysis**: Multi-level decomposition using `db4` wavelets for non-stationary signal analysis.
* **Automated Pre-processing**: Built-in support for Notch filtering, Bandpass filtering, and ICA-based artifact removal using `MNE-Python`.

---

## 📂 Repository Structure

```text
eeg-seizure-detector/
├── data/                    # Storage for input EEG files
├── models/                  # Production .onnx model files
├── src/                     # Core logic
│   ├── config.py            # Parameters & channel maps
│   ├── feature_extractor.py # Signal processing & math
│   ├── model_inference.py   # ONNX inference engine wrapper
│   └── main.py              # Execution pipeline
├── requirements.txt         # Dependencies
└── README.md
 ```
---
## 🛠 Installation

* Clone the repository:
```bash
git clone [https://github.com/yourusername/eeg-seizure-detector.git](https://github.com/yourusername/eeg-seizure-detector.git)
cd eeg-seizure-detector
```
* Install dependencies:
```bash
pip install -r requirements.txt
```
___

## ⚡ Quick Start
1. Extract Features
Use the EEGFeatureExtractor to transform raw EEG recordings into the flattened 736-feature format required by the model.

```python
from src.feature_extractor import EEGFeatureExtractor

extractor = EEGFeatureExtractor()
X_numpy = extractor.process_file_to_numpy("data/patient_record.edf")
```

2. Run Inference
Pass the generated NumPy array to the SeizureDetector to obtain instant probability scores.

```python
from src.model_inference import SeizureDetector

detector = SeizureDetector("models/seizure_detector_v4.onnx")
results = detector.predict_batch(X_numpy)

print(f"Seizures detected: {results['seizure_epochs']}")
```

___
## 📝 License
Distributed under the MIT License. See LICENSE for more information.
___

## 👥 Team
___
* ### [Aritra Paul](https://github.com/aritra-2447-bytes)  
* ### [Swarnava Bag](https://github.com/NovaCodesbyBag)
