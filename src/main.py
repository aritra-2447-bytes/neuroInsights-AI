# src/main.py

from src.feature_extractor import EEGFeatureExtractor
from src.model_inference import SeizureDetector


def run_pipeline(file_path: str, model_path: str):
    # 1. Initialize our classes
    extractor = EEGFeatureExtractor()
    detector = SeizureDetector(model_path=model_path)

    # 2. Extract Data directly to NumPy
    X_numpy = extractor.process_file_to_numpy(file_path)
    print(f"Extraction complete. Shape: {X_numpy.shape}")

    # 3. Run Inference
    results = detector.predict_batch(X_numpy, threshold=0.5)

    # 4. Output the backend payload
    print("\n--- INFERENCE RESULTS ---")
    print(f"Total Epochs Processed : {results['total_epochs']}")
    print(f"Seizures Detected      : {results['seizure_epochs']}")

    if results['seizure_epoch_ids']:
        print(f"ALERT: Seizures found at epochs: {results['seizure_epoch_ids']}")


if __name__ == "__main__":
    test_eeg_file = "data/sample_recording.edf"
    test_csv_file = "data/sample_recording.edf"
    onnx_model_file = "models/seizure_detector_v4.onnx"

    run_pipeline(test_eeg_file, onnx_model_file)