# src/model_inference.py

import onnxruntime as rt
import numpy as np

class SeizureDetector:
    def __init__(self, model_path: str):
        """Initializes the ONNX runtime session securely."""
        print(f"Booting ONNX Inference Engine from: {model_path}")
        self.session = rt.InferenceSession(model_path)
        self.input_name = self.session.get_inputs()[0].name
        self.label_name = self.session.get_outputs()[0].name

    def predict_batch(self, X_features: np.ndarray, threshold: float = 0.5) -> dict:
        """Runs fast batch inference on an entire extracted numpy array."""

        # Execute the C++ ONNX engine
        probabilities = self.session.run([self.label_name], {self.input_name: X_features})[0]

        results = []
        seizure_epochs = []

        for epoch_idx, prob_array in enumerate(probabilities):
            # Extract probability for the positive class (1)
            prob = float(prob_array[1] if len(prob_array) > 1 else prob_array[0])
            is_seizure = prob >= threshold

            results.append({
                "epoch_id": epoch_idx,
                "is_seizure": is_seizure,
                "probability": round(prob, 4)
            })

            if is_seizure:
                seizure_epochs.append(epoch_idx)

        return {
            "total_epochs": len(results),
            "seizure_epochs": len(seizure_epochs),
            "seizure_epoch_ids": seizure_epochs,
            "epoch_details": results
        }