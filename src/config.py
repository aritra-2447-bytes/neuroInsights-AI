# src/config.py

# Expected features per channel for ONNX tensor reshaping
FEATURES_PER_CHANNEL = 32
EXPECTED_CHANNELS = 23

# Master Map for dynamic padding and alignment
MASTER_CHANNEL_MAP = {
    'Fp1': 0, 'Fp2': 1, 'F3': 2, 'F4': 3, 'C3': 4,
    'C4': 5,  'P3': 6,  'P4': 7,  'O1': 8, 'O2': 9,
    'F7': 10, 'F8': 11, 'T3': 12, 'T4': 13, 'T5': 14,
    'T6': 15, 'Fz': 16, 'Cz': 17, 'Pz': 18, 'Oz': 19,
    'T1': 20, 'T2': 21, 'EKG': 22
}

# Signal Processing Defaults
DEFAULT_SFREQ = 250.0
EPOCH_DURATION = 60.0
NOTCH_FREQ = 50.0
HIGH_PASS = 0.5
LOW_PASS = 45.0