# PPG Wearable Biosignal Analysis Pipeline

End-to-end wearable biosignal analysis pipeline covering PPG signal processing, HRV feature extraction, Kalman filtering, and deep learning classification. Benchmarked on the PPG-DaLiA dataset (15 subjects, real-world daily activities).

## Pipeline Overview

| Notebook / Script | Description | Key Result |
|---|---|---|
| `01_data_exploration.ipynb` | PPG/ACC/ECG loading, raw signal visualisation, baseline HR estimation | Baseline MAE: 21.84 bpm |
| `02_hrv_features.ipynb` | HRV feature extraction (time + frequency domain), per-activity analysis | RMSSD, SDNN, LF/HF ratio |
| `03_dl_hr_estimation.py` | CNN + LSTM for HR regression, LOSO evaluation across 15 subjects | CNN: 19.54 ± 7.28 bpm |
| `04_activity_classification.py` | CNN + LSTM + Transformer for 8-class activity classification, LOSO | CNN: 75.1% ± 10.7% |

## Dataset

PPG-DaLiA — 15 subjects wearing an Empatica E4 wrist device + RespiBAN chest device during real daily activities. Signals recorded simultaneously:

**Wrist (Empatica E4):** BVP/PPG at 64Hz, accelerometer at 32Hz, EDA at 4Hz, skin temperature at 4Hz

**Chest (RespiBAN):** ECG at 700Hz (ground truth for heart rate)

**8 activities:** baseline, stairs, soccer/table football, cycling, driving, lunch, walking, working

Download: https://archive.ics.uci.edu/dataset/495/ppg+dalia

## Methods

### Notebook 01 — PPG Signal Processing & HR Estimation

**Preprocessing pipeline:**
- Bandpass filter 0.5–4 Hz (covers HR range 30–240 bpm)
- Notch filter 50 Hz (power line noise removal)

**Baseline HR estimation:**
- Peak detection on filtered PPG (scipy `find_peaks`, min distance 0.4s)
- RR interval → instantaneous HR → interpolated to 1Hz
- Validated against ECG-derived ground truth (R-peak based)
- Baseline MAE: 21.84 bpm

**Motion artifact removal via spectral subtraction:**
- Sliding window FFT (8s window, 2s step)
- Accelerometer used as motion reference
- Dominant frequency tracking in HR band (0.67–3.0 Hz)
- MAE after artifact removal: 21.59 bpm

**Kalman filter for smooth HR tracking:**
- State: [HR, ΔHR] — models HR and its rate of change
- Process noise Q calibrated to physiological HR variability
- Measurement noise R calibrated to FFT estimate noise (~21 bpm)
- KV cache concept for real-time deployment
- MAE after Kalman filtering: 18.48 bpm

### Notebook 02 — HRV Feature Extraction

**Time domain features** (computed from ECG R-peak intervals):
- SDNN: overall HRV (standard deviation of RR intervals)
- RMSSD: short-term parasympathetic activity
- pNN50: percentage of successive RR differences >50ms
- Mean HR per activity window

**Frequency domain features** (Welch PSD of resampled RR intervals):
- LF power (0.04–0.15 Hz): sympathetic + parasympathetic
- HF power (0.15–0.40 Hz): parasympathetic, respiratory sinus arrhythmia
- LF/HF ratio: sympathovagal balance

**Key finding:** RMSSD drops dramatically during high-intensity activities (stairs: 10ms, cycling: 9ms) vs rest (baseline: 117ms) — consistent with sympathetic nervous system activation. Driving and lunch show high RMSSD (~75-82ms) indicating parasympathetic dominance. These patterns directly underlie commercial stress/recovery scoring (Garmin, WHOOP).

### Script 03 — Deep Learning HR Estimation

**Task:** regression — predict mean HR (bpm) from 8-second PPG+ACC windows

**Input:** (batch, 4, 512) — PPG + 3-axis ACC, 8 seconds at 64Hz

**Models:**
- 1D CNN: 4 conv blocks with BatchNorm + ReLU + MaxPool, global average pooling, MLP regression head
- Bidirectional LSTM: 2 layers, hidden size 128, last timestep → MLP regression head

**Loss:** MSELoss (regression), Adam optimiser, cosine LR scheduler

**Evaluation:** Leave-One-Subject-Out (LOSO) — train on 14 subjects, test on 1, repeat 15 times. Subject-independent evaluation reflecting real deployment conditions.

| Model | MAE (bpm) | ± Std |
|---|---|---|
| Baseline (bandpass + peak detection) | 21.84 | — |
| Kalman + FFT (classical) | 18.48 | — |
| CNN (LOSO, 15 subjects) | **19.54** | 7.28 |
| LSTM (LOSO, 15 subjects) | 20.76 | 7.51 |
| State of art (deep learning) | ~6.28 | — |

High inter-subject variance reflects the core challenge of PPG HR estimation — individual differences in skin tone, wrist anatomy, and fitness level significantly affect cross-subject generalisation, motivating personalised calibration in commercial wearables.

### Script 04 — Activity Classification

**Task:** 8-class activity recognition from PPG + ACC windows

**Input:** same as Script 03 — (batch, 4, 512)

**Label assignment:** majority activity in each 8-second window (windows with <80% dominant activity discarded to ensure clean labels)

**Models:**
- 1D CNN: same architecture as Script 03, classification head (8 classes)
- Bidirectional LSTM: same architecture, classification head
- Transformer Encoder: d_model=32, 4 heads, 2 layers, sinusoidal PE, mean pooling, classification head (d_model reduced due to 512-timepoint sequence length)

**Loss:** CrossEntropyLoss, same training setup as Script 03

| Model | Accuracy | ± Std |
|---|---|---|
| Chance level | 12.5% | — |
| Transformer | 61.6% | 12.4% |
| LSTM | 68.3% | 10.9% |
| **CNN** | **75.1%** | 10.7% |

CNN outperforms Transformer here — opposite to the HAR project result. With 512-timepoint sequences, the attention matrix is 512×512 requiring small d_model=32 which underfits. CNN's local kernels are more parameter-efficient for longer sequences. Consistent with literature showing CNN-based models outperform Transformers on medium-length biosignal windows.

## Requirements

```bash
conda create -n eeg python=3.11
pip install numpy scipy matplotlib seaborn pandas scikit-learn torch torchvision mne
```

## Related Projects

- [eeg-bci-analysis](https://github.com/ys5320/eeg-bci-analysis) — EEG motor imagery BCI pipeline: MNE preprocessing, ICA, CSP+LDA, EEGNet
- [har-wearable-analysis](https://github.com/ys5320/har-wearable-analysis) — HAR from raw IMU: LSTM (89.3%) vs Transformer (91.0%) on UCI-HAR

## References

- Reiss et al. (2019). Deep PPG: Large-Scale Heart Rate Estimation with Convolutional Neural Networks. *Sensors*.
- Task Force of ESC and NASPE (1996). Heart rate variability: standards of measurement. *European Heart Journal*.
- Kalman, R.E. (1960). A new approach to linear filtering and prediction problems. *ASME Journal of Basic Engineering*.