# src/feature_extractor.py

import numpy as np
import pandas as pd
import mne
import pywt
import antropy as ant
from scipy.signal import welch
from scipy.stats import skew, kurtosis

from src.config import (
    MASTER_CHANNEL_MAP, EXPECTED_CHANNELS, EPOCH_DURATION,
    NOTCH_FREQ, HIGH_PASS, LOW_PASS, DEFAULT_SFREQ
)


class EEGFeatureExtractor:
    def __init__(self, epoch_duration=EPOCH_DURATION, sfreq=DEFAULT_SFREQ):
        self.epoch_duration = epoch_duration
        self.sfreq = sfreq

        # Define standard frequency bands
        self.bands = {
            'delta': (0.5, 4.0), 'theta': (4.0, 8.0),
            'alpha': (8.0, 13.0), 'beta': (13.0, 30.0),
            'gamma': (30.0, 45.0)
        }

    def _load_and_filter_raw(self, file_path):
        """Internal method to handle MNE loading, filtering, and ICA."""
        raw = mne.io.read_raw(file_path, preload=True, verbose=False)
        self.sfreq = raw.info['sfreq']

        raw.notch_filter(freqs=NOTCH_FREQ, fir_design='firwin', verbose=False)
        raw.filter(l_freq=HIGH_PASS, h_freq=LOW_PASS, fir_design='firwin', verbose=False)

        # Simplified ICA for artifact removal
        ica = mne.preprocessing.ICA(n_components=15, random_state=42, max_iter=800, verbose=False)
        ica.fit(raw, verbose=False)
        raw_cleaned = raw.copy()
        ica.apply(raw_cleaned, verbose=False)

        epochs = mne.make_fixed_length_epochs(raw_cleaned, duration=self.epoch_duration, preload=True, verbose=False)
        return epochs.get_data(), raw.ch_names

    def _pad_missing_channel(self, prefix):
        """Internal method to generate zero-padding for missing channels."""
        return {
            f'{prefix}_mean': 0, f'{prefix}_std': 0, f'{prefix}_variance': 0, f'{prefix}_rms': 0,
            f'{prefix}_skewness': 0, f'{prefix}_kurtosis': 0, f'{prefix}_line_length': 0,
            f'{prefix}_peak_to_peak': 0, f'{prefix}_zero_crossings': 0, f'{prefix}_delta_power': 0,
            f'{prefix}_theta_power': 0, f'{prefix}_alpha_power': 0, f'{prefix}_beta_power': 0,
            f'{prefix}_gamma_power': 0, f'{prefix}_total_power': 0, f'{prefix}_rel_delta': 0,
            f'{prefix}_rel_theta': 0, f'{prefix}_rel_alpha': 0, f'{prefix}_rel_beta': 0,
            f'{prefix}_rel_gamma': 0, f'{prefix}_hjorth_activity': 0, f'{prefix}_hjorth_mobility': 0,
            f'{prefix}_hjorth_complexity': 0, f'{prefix}_spectral_entropy': 0, f'{prefix}_sample_entropy': 0,
            f'{prefix}_is_flat': 1, f'{prefix}_wavelet_energy_0': 0, f'{prefix}_wavelet_energy_1': 0,
            f'{prefix}_wavelet_energy_2': 0, f'{prefix}_wavelet_energy_3': 0, f'{prefix}_wavelet_energy_4': 0,
            f'{prefix}_wavelet_entropy': 0
        }

    def process_file_to_numpy(self, file_path) -> np.ndarray:
        """Main public method to convert an EEG file (EDF or CSV) into an ONNX-ready NumPy array."""
        print(f"Extracting features from: {file_path}")

        # ---------------------------------------------------------
        # ROUTE A: CLEANED CSV UPLOAD
        # ---------------------------------------------------------
        if file_path.lower().endswith('.csv'):
            print("Detected cleaned CSV. Bypassing MNE filters and ICA...")
            df_raw = pd.read_csv(file_path)

            # Extract channels from the CSV headers
            channels = df_raw.columns.tolist()

            # Convert to numpy and transpose to match MNE's (n_channels, n_samples) shape
            continuous_data = df_raw.values.T
            n_channels, total_samples = continuous_data.shape

            # Calculate how many samples fit into one 60-second epoch
            samples_per_epoch = int(self.epoch_duration * self.sfreq)
            n_epochs = total_samples // samples_per_epoch

            if n_epochs == 0:
                raise ValueError(f"CSV data is too short! Need at least {samples_per_epoch} samples for one epoch.")

            # Segment the continuous data into 3D chunks: (n_epochs, n_channels, samples_per_epoch)
            truncated_data = continuous_data[:, :n_epochs * samples_per_epoch]
            epochs_data = np.zeros((n_epochs, n_channels, samples_per_epoch))

            for ep in range(n_epochs):
                start_idx = ep * samples_per_epoch
                end_idx = start_idx + samples_per_epoch
                epochs_data[ep, :, :] = truncated_data[:, start_idx:end_idx]

            print(f"Segmented CSV into {n_epochs} epochs across {n_channels} channels.")

        # ---------------------------------------------------------
        # ROUTE B: RAW EDF/EEG UPLOAD
        # ---------------------------------------------------------
        else:
            print("Detected raw EEG file. Routing through MNE processing...")
            epochs_data, channels = self._load_and_filter_raw(file_path)

        # ---------------------------------------------------------
        # SHARED MATHEMATICAL EXTRACTION
        # ---------------------------------------------------------
        feature_rows = []

        for epoch_idx in range(len(epochs_data)):
            row_data = {}
            for expected_name, ch_idx in MASTER_CHANNEL_MAP.items():
                prefix = f"ch{ch_idx}"

                if expected_name in channels:
                    real_file_idx = channels.index(expected_name)
                    signal = epochs_data[epoch_idx, real_file_idx, :]

                    # 1. FREQUENCY DOMAIN (Welch)
                    nperseg = min(int(2 * self.sfreq), len(signal))
                    freqs, psd = welch(signal, fs=self.sfreq, nperseg=nperseg)
                    df = freqs[1] - freqs[0]

                    band_powers = {}
                    total_power = 0.0
                    for b_name, (low_f, high_f) in self.bands.items():
                        idx_band = np.where((freqs >= low_f) & (freqs <= high_f))[0]
                        pwr = np.sum(psd[idx_band]) * df if len(idx_band) > 0 else 0.0
                        band_powers[b_name] = pwr
                        total_power += pwr

                    psd_norm = psd[psd > 0] / np.sum(psd) if np.sum(psd) > 0 else []
                    spectral_entropy = -np.sum(psd_norm * np.log2(psd_norm)) if len(psd_norm) > 0 else 0

                    # 2. TIME DOMAIN
                    std_val = np.std(signal)
                    dx = np.diff(signal)

                    # 3. WAVELETS
                    coeffs = pywt.wavedec(signal, 'db4', level=4)
                    w_energies = [np.sum(np.square(c)) for c in coeffs]
                    w_total_energy = np.sum(w_energies) if np.sum(w_energies) > 0 else 1
                    w_probs = np.array(w_energies) / w_total_energy
                    w_probs = w_probs[w_probs > 0]
                    wavelet_entropy = -np.sum(w_probs * np.log2(w_probs))

                    ch_features = {
                        f'{prefix}_mean': np.mean(signal),
                        f'{prefix}_std': std_val,
                        f'{prefix}_variance': np.var(signal),
                        f'{prefix}_rms': np.sqrt(np.mean(signal ** 2)),
                        f'{prefix}_skewness': skew(signal),
                        f'{prefix}_kurtosis': kurtosis(signal),
                        f'{prefix}_line_length': np.sum(np.abs(dx)),
                        f'{prefix}_peak_to_peak': np.ptp(signal),
                        f'{prefix}_zero_crossings': np.sum(np.diff(np.sign(signal)) != 0),

                        f'{prefix}_delta_power': band_powers['delta'],
                        f'{prefix}_theta_power': band_powers['theta'],
                        f'{prefix}_alpha_power': band_powers['alpha'],
                        f'{prefix}_beta_power': band_powers['beta'],
                        f'{prefix}_gamma_power': band_powers['gamma'],
                        f'{prefix}_total_power': total_power,

                        f'{prefix}_rel_delta': band_powers['delta'] / total_power if total_power else 0,
                        f'{prefix}_rel_theta': band_powers['theta'] / total_power if total_power else 0,
                        f'{prefix}_rel_alpha': band_powers['alpha'] / total_power if total_power else 0,
                        f'{prefix}_rel_beta': band_powers['beta'] / total_power if total_power else 0,
                        f'{prefix}_rel_gamma': band_powers['gamma'] / total_power if total_power else 0,

                        f'{prefix}_hjorth_activity': np.var(signal),
                        f'{prefix}_hjorth_mobility': np.std(dx) / std_val if std_val > 0 else 0,
                        f'{prefix}_hjorth_complexity': (np.std(np.diff(dx)) / np.std(dx)) / (
                                    np.std(dx) / std_val) if np.std(dx) > 0 and std_val > 0 else 0,

                        f'{prefix}_spectral_entropy': spectral_entropy,
                        f'{prefix}_sample_entropy': ant.sample_entropy(signal),
                        f'{prefix}_is_flat': int(np.ptp(signal) < 1e-5),

                        f'{prefix}_wavelet_energy_0': w_energies[0],
                        f'{prefix}_wavelet_energy_1': w_energies[1],
                        f'{prefix}_wavelet_energy_2': w_energies[2],
                        f'{prefix}_wavelet_energy_3': w_energies[3],
                        f'{prefix}_wavelet_energy_4': w_energies[4],
                        f'{prefix}_wavelet_entropy': wavelet_entropy
                    }
                else:
                    ch_features = self._pad_missing_channel(prefix)

                row_data.update(ch_features)
            feature_rows.append(row_data)

        # Convert directly to ONNX-ready float32 array
        df_features = pd.DataFrame(feature_rows)
        X_numpy = df_features.values.astype(np.float32)

        return X_numpy