import pickle
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt
import os

# ---- paths ----
DATA_DIR = '/rds/general/user/ys5320/home/ppg_project/data/PPG_FieldStudy'
FIG_DIR  = '/rds/general/user/ys5320/home/ppg_project/figures'
os.makedirs(FIG_DIR, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ---- constants ----
FS_PPG  = 64    # BVP/PPG sampling rate
FS_ACC  = 32    # accelerometer sampling rate
FS_LABEL = 1   # ground truth HR at 1Hz

# window parameters — same as Kalman notebook
# 8 second windows, 2 second step
WINDOW_SEC  = 8
STEP_SEC    = 2
WINDOW_SAMP = WINDOW_SEC * FS_PPG    # 512 samples
STEP_SAMP   = STEP_SEC  * FS_PPG     # 128 samples
ACC_WINDOW  = WINDOW_SEC * FS_ACC    # 256 samples (ACC at 32Hz)

# ---- data loading ----
def load_subject(subject_id):
    """
    Load one subject's PPG, ACC, and ground truth HR.
    Returns windowed segments ready for model input.
    
    Each window: 8 seconds of PPG (512 samples) + ACC (256 samples, 3 axes)
    Label: mean ground truth HR during that window (scalar)
    """
    path = f'{DATA_DIR}/{subject_id}/{subject_id}.pkl'
    with open(path, 'rb') as f:
        data = pickle.load(f, encoding='latin1')

    ppg = data['signal']['wrist']['BVP'].flatten()   # (N,)
    acc = data['signal']['wrist']['ACC']              # (N, 3)
    hr_gt = data['label'].flatten()                  # ground truth HR at 1Hz

    # upsample ACC from 32Hz to 64Hz to match PPG
    # so we can stack PPG + ACC into one (4, window) array
    from scipy.interpolate import interp1d
    t_acc = np.arange(len(acc)) / FS_ACC
    t_ppg = np.arange(len(ppg)) / FS_PPG
    acc_up = np.zeros((len(ppg), 3))
    for i in range(3):
        f = interp1d(t_acc, acc[:, i], kind='linear',
                     bounds_error=False, fill_value='extrapolate')
        acc_up[:, i] = f(t_ppg)

    # stack PPG + 3 ACC axes → (4, N) input
    # channel 0: PPG
    # channels 1-3: ACC x, y, z
    signal = np.vstack([ppg, acc_up.T]).astype(np.float32)  # (4, N)

    # slide window over signal and extract label for each window
    # label = mean ground truth HR during this window
    # ground truth is at 1Hz so window of 8s covers 8 HR values
    X_windows = []
    y_labels  = []

    n_samples = signal.shape[1]
    label_len = len(hr_gt)

    for start in range(0, n_samples - WINDOW_SAMP, STEP_SAMP):
        end = start + WINDOW_SAMP

        # extract window
        window = signal[:, start:end]  # (4, 512)

        # corresponding label time range
        t_start = start / FS_PPG  # seconds
        t_end   = end   / FS_PPG

        # get ground truth HR values within this window
        # hr_gt is at 1Hz so index directly by seconds
        idx_start = int(t_start)
        idx_end   = min(int(t_end), label_len)

        if idx_end <= idx_start:
            continue
        if idx_end > label_len:
            continue

        hr_window = hr_gt[idx_start:idx_end]
        if len(hr_window) == 0:
            continue

        label = hr_window.mean()  # mean HR during this window

        # skip windows with physiologically impossible HR
        if label < 30 or label > 200:
            continue

        X_windows.append(window)
        y_labels.append(label)

    X = np.array(X_windows, dtype=np.float32)  # (n_windows, 4, 512)
    y = np.array(y_labels,  dtype=np.float32)  # (n_windows,)

    return X, y

# load all 15 subjects
print('Loading all subjects...')
subjects = [f'S{i}' for i in range(1, 16)]
X_all, y_all, groups = [], [], []

for i, sid in enumerate(subjects):
    try:
        X_s, y_s = load_subject(sid)
        X_all.append(X_s)
        y_all.append(y_s)
        groups.extend([i] * len(y_s))
        print(f'  {sid}: {len(y_s)} windows, HR range {y_s.min():.0f}-{y_s.max():.0f} bpm')
    except Exception as e:
        print(f'  {sid}: failed — {e}')

X_all    = np.concatenate(X_all, axis=0)   # (total_windows, 4, 512)
y_all    = np.concatenate(y_all, axis=0)   # (total_windows,)
groups   = np.array(groups)

print(f'\nTotal windows: {len(X_all)}')
print(f'HR range: {y_all.min():.0f} - {y_all.max():.0f} bpm')

# ---- normalise per channel ----
# compute mean and std per channel from all data
# in real deployment you'd compute from training set only
# here we normalise globally for simplicity
for c in range(4):
    mean_c = X_all[:, c, :].mean()
    std_c  = X_all[:, c, :].std()
    X_all[:, c, :] = (X_all[:, c, :] - mean_c) / (std_c + 1e-8)

# ---- CNN model ----
class PPGNet_CNN(nn.Module):
    """
    1D CNN for HR estimation from PPG + ACC windows.
    Input: (batch, 4, 512) — 4 channels (PPG + 3 ACC), 512 timepoints
    Output: (batch, 1) — predicted HR in bpm

    Architecture:
    - 3 conv blocks: each does temporal convolution → BatchNorm → ReLU → MaxPool
    - each block halves the time dimension via MaxPool
    - final global average pooling collapses time dimension
    - two linear layers → scalar HR prediction
    
    This is a regression task (predict HR value) not classification,
    so output is one continuous value, not class scores.
    """
    def __init__(self, n_channels=4, n_timepoints=512):
        super().__init__()

        self.conv_blocks = nn.Sequential(
            # Block 1: (4, 512) → (32, 256)
            nn.Conv1d(n_channels, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            # Block 2: (32, 256) → (64, 128)
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            # Block 3: (64, 128) → (128, 64)
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),

            # Block 4: (128, 64) → (128, 1)
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),  # global average pooling → (128, 1)
        )

        self.regressor = nn.Sequential(
            nn.Flatten(),             # (128,)
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1)          # scalar HR output
        )

    def forward(self, x):
        x = self.conv_blocks(x)
        return self.regressor(x).squeeze(1)  # (batch,)

# ---- LSTM model ----
class PPGNet_LSTM(nn.Module):
    """
    Bidirectional LSTM for HR estimation from PPG + ACC windows.
    Input: (batch, 4, 512) — permuted to (batch, 512, 4) for LSTM
    Output: (batch, 1) — predicted HR in bpm
    
    LSTM processes the 512 timepoints sequentially, with 4 features
    (PPG + 3 ACC) at each timestep. Final hidden state → HR prediction.
    """
    def __init__(self, n_channels=4, hidden_size=64,
                 num_layers=2, dropout=0.3):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=n_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True
        )
        self.dropout = nn.Dropout(dropout)
        self.regressor = nn.Sequential(
            nn.Linear(hidden_size * 2, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        # x: (batch, 4, 512) → (batch, 512, 4)
        x = x.permute(0, 2, 1)
        output, _ = self.lstm(x)
        x = output[:, -1, :]      # last timestep hidden state
        x = self.dropout(x)
        return self.regressor(x).squeeze(1)  # (batch,)

# ---- training function ----
def train_model(model, X_train, y_train,
                n_epochs=50, batch_size=64, lr=1e-3):
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_epochs)

    # MSE loss for regression — penalises large errors more than MAE
    criterion = nn.MSELoss()

    X_t = torch.tensor(X_train).to(device)
    y_t = torch.tensor(y_train).to(device)
    loader = DataLoader(TensorDataset(X_t, y_t),
                        batch_size=batch_size, shuffle=True)

    for epoch in range(n_epochs):
        model.train()
        epoch_loss = 0
        for xb, yb in loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()
        if (epoch+1) % 10 == 0:
            rmse = np.sqrt(epoch_loss / len(loader))
            print(f'    Epoch {epoch+1}/{n_epochs}, RMSE: {rmse:.2f} bpm')

    return model

# ---- leave-one-subject-out cross validation ----
# LOSO: train on 14 subjects, test on 1 subject
# repeat for all 15 subjects
# this is the standard evaluation protocol for PPG datasets
# much harder than random split because test subject is completely unseen
print('\nLeave-One-Subject-Out cross validation...')

logo = LeaveOneGroupOut()
results = {'CNN': [], 'LSTM': []}

for fold, (train_idx, test_idx) in enumerate(logo.split(X_all, y_all, groups)):
    test_subject = subjects[groups[test_idx[0]]]
    print(f'\nFold {fold+1}/15 — test subject: {test_subject}')

    X_train, X_test = X_all[train_idx], X_all[test_idx]
    y_train, y_test = y_all[train_idx], y_all[test_idx]

    for model_name, ModelClass in [('CNN', PPGNet_CNN),
                                    ('LSTM', PPGNet_LSTM)]:
        print(f'  Training {model_name}...')
        model = ModelClass()
        model = train_model(model, X_train, y_train,
                            n_epochs=50, batch_size=64)

        model.eval()
        with torch.no_grad():
            X_test_t = torch.tensor(X_test).to(device)
            preds = model(X_test_t).cpu().numpy()

        mae = mean_absolute_error(y_test, preds)
        results[model_name].append(mae)
        print(f'  {model_name} MAE: {mae:.2f} bpm')

# ---- final results ----
print('\n' + '='*50)
print('FINAL RESULTS (Leave-One-Subject-Out)')
print('='*50)
for model_name, maes in results.items():
    print(f'{model_name}:  {np.mean(maes):.2f} ± {np.std(maes):.2f} bpm')
print(f'Kalman+FFT classical: 18.48 bpm (single subject)')
print(f'State of art (CNN):   ~6.28 bpm')

# ---- plot per-subject MAE ----
fig, ax = plt.subplots(figsize=(12, 5))
x = np.arange(15)
width = 0.35
ax.bar(x - width/2, results['CNN'],  width, label='CNN',  color='steelblue')
ax.bar(x + width/2, results['LSTM'], width, label='LSTM', color='tomato')
ax.axhline(y=np.mean(results['CNN']),  color='steelblue',
           linestyle='--', alpha=0.7, label=f'CNN mean: {np.mean(results["CNN"]):.1f} bpm')
ax.axhline(y=np.mean(results['LSTM']), color='tomato',
           linestyle='--', alpha=0.7, label=f'LSTM mean: {np.mean(results["LSTM"]):.1f} bpm')
ax.set_xticks(x)
ax.set_xticklabels(subjects, rotation=45)
ax.set_ylabel('MAE (bpm)')
ax.set_title('Per-subject MAE — Leave-One-Subject-Out CV')
ax.legend()
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/dl_per_subject_mae.png', dpi=150)
print('Figure saved.')