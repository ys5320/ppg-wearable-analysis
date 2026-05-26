import pickle
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
import math
import os

# ---- paths ----
DATA_DIR = '/rds/general/user/ys5320/home/ppg_project/data/PPG_FieldStudy'
FIG_DIR  = '/rds/general/user/ys5320/home/ppg_project/figures'
os.makedirs(FIG_DIR, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ---- constants ----
FS_PPG      = 64
FS_ACC      = 32
FS_ACTIVITY = 4
WINDOW_SEC  = 8
STEP_SEC    = 2
WINDOW_SAMP = WINDOW_SEC * FS_PPG   # 512 samples

# activity mapping — skip 0 (transition/unlabelled)
ACTIVITY_MAP = {
    1: 0,  # baseline
    2: 1,  # stairs
    3: 2,  # soccer/table football
    4: 3,  # cycling
    5: 4,  # driving
    6: 5,  # lunch
    7: 6,  # walking
    8: 7,  # working
}
ACTIVITY_NAMES = [
    'baseline', 'stairs', 'soccer',
    'cycling', 'driving', 'lunch',
    'walking', 'working'
]
N_CLASSES = len(ACTIVITY_NAMES)

# ---- data loading ----
def load_subject(subject_id):
    """
    Load PPG + ACC windows with activity labels.
    Label = majority activity in each 8-second window.
    Windows with <80% dominant activity are discarded.
    """
    path = f'{DATA_DIR}/{subject_id}/{subject_id}.pkl'
    with open(path, 'rb') as f:
        data = pickle.load(f, encoding='latin1')

    ppg      = data['signal']['wrist']['BVP'].flatten()
    acc      = data['signal']['wrist']['ACC']
    activity = data['activity'].flatten()  # 4Hz

    # upsample ACC 32Hz → 64Hz
    t_acc = np.arange(len(acc)) / FS_ACC
    t_ppg = np.arange(len(ppg)) / FS_PPG
    acc_up = np.zeros((len(ppg), 3))
    for i in range(3):
        f = interp1d(t_acc, acc[:, i], kind='linear',
                     bounds_error=False, fill_value='extrapolate')
        acc_up[:, i] = f(t_ppg)

    # upsample activity labels 4Hz → 64Hz
    t_act = np.arange(len(activity)) / FS_ACTIVITY
    f_act = interp1d(t_act, activity, kind='nearest',
                     bounds_error=False, fill_value=0)
    activity_64hz = f_act(t_ppg).astype(int)

    # stack PPG + 3 ACC → (4, N)
    signal = np.vstack([ppg, acc_up.T]).astype(np.float32)

    X_windows, y_labels = [], []
    n_samples = signal.shape[1]

    for start in range(0, n_samples - WINDOW_SAMP, int(STEP_SEC * FS_PPG)):
        end = start + WINDOW_SAMP
        window = signal[:, start:end]  # (4, 512)

        act_window = activity_64hz[start:end]
        counts = np.bincount(act_window, minlength=9)
        dominant_act = np.argmax(counts)
        dominant_frac = counts[dominant_act] / len(act_window)

        if dominant_act == 0:
            continue
        if dominant_frac < 0.80:
            continue
        if dominant_act not in ACTIVITY_MAP:
            continue

        X_windows.append(window)
        y_labels.append(ACTIVITY_MAP[dominant_act])

    return np.array(X_windows, dtype=np.float32), \
           np.array(y_labels,  dtype=np.int64)

# ---- load all subjects ----
print('Loading all subjects...')
subjects = [f'S{i}' for i in range(1, 16)]
X_all, y_all, groups = [], [], []

for i, sid in enumerate(subjects):
    try:
        X_s, y_s = load_subject(sid)
        X_all.append(X_s)
        y_all.append(y_s)
        groups.extend([i] * len(y_s))
        counts = np.bincount(y_s, minlength=N_CLASSES)
        print(f'  {sid}: {len(y_s)} windows — ' +
              ', '.join([f'{ACTIVITY_NAMES[j]}:{counts[j]}'
                         for j in range(N_CLASSES) if counts[j] > 0]))
    except Exception as e:
        print(f'  {sid}: failed — {e}')

X_all  = np.concatenate(X_all,  axis=0)
y_all  = np.concatenate(y_all,  axis=0)
groups = np.array(groups)

print(f'\nTotal windows: {len(X_all)}')
counts_total = np.bincount(y_all, minlength=N_CLASSES)
for i, name in enumerate(ACTIVITY_NAMES):
    print(f'  {name}: {counts_total[i]}')
print(f'Chance level: {1/N_CLASSES:.3f}')

# ---- normalise per channel ----
for c in range(4):
    mean_c = X_all[:, c, :].mean()
    std_c  = X_all[:, c, :].std()
    X_all[:, c, :] = (X_all[:, c, :] - mean_c) / (std_c + 1e-8)

# ---- CNN model ----
class ActivityCNN(nn.Module):
    """
    1D CNN for activity classification.
    Conv1d mixes all 4 channels (PPG + ACC x/y/z) jointly
    at each temporal position — unlike EEGNet which separates
    temporal and spatial filtering deliberately.
    Output: 8 class scores → CrossEntropyLoss
    """
    def __init__(self, n_channels=4, n_classes=N_CLASSES):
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
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, n_classes)
        )

    def forward(self, x):
        return self.classifier(self.conv_blocks(x))


# ---- LSTM model ----
class ActivityLSTM(nn.Module):
    """
    Bidirectional LSTM for activity classification.
    Processes 512 timepoints sequentially, with 4 features
    (PPG + 3 ACC) at each timestep.
    """
    def __init__(self, n_channels=4, hidden_size=64,
                 num_layers=2, dropout=0.3, n_classes=N_CLASSES):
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
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 32),
            nn.ReLU(),
            nn.Linear(32, n_classes)
        )

    def forward(self, x):
        x = x.permute(0, 2, 1)     # (batch, 512, 4)
        output, _ = self.lstm(x)
        x = output[:, -1, :]       # last timestep
        x = self.dropout(x)
        return self.classifier(x)


# ---- Transformer model ----
class ActivityTransformer(nn.Module):
    """
    Transformer encoder for activity classification.
    d_model=32 (smaller than HAR d_model=64) because sequence
    length is 512 vs 128 — attention matrix is 512x512=262k
    elements, so we reduce d_model to keep memory manageable.
    Mean pooling across all 512 timepoints → classifier.
    """
    def __init__(self, n_channels=4, d_model=32, n_heads=4,
                 n_layers=2, d_ff=64, dropout=0.1,
                 n_classes=N_CLASSES, n_timepoints=512):
        super().__init__()

        # project 4 channels → d_model
        self.input_proj = nn.Linear(n_channels, d_model)

        # sinusoidal positional encoding
        pe = torch.zeros(n_timepoints, d_model)
        position = torch.arange(0, n_timepoints).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() *
            (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, 512, d_model)
        self.dropout_pe = nn.Dropout(dropout)

        # transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers)

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, n_classes)

    def forward(self, x):
        x = x.permute(0, 2, 1)                  # (batch, 512, 4)
        x = self.input_proj(x)                   # (batch, 512, 32)
        x = self.dropout_pe(x + self.pe)         # add positional encoding
        x = self.transformer(x)                  # (batch, 512, 32)
        x = x.mean(dim=1)                        # mean pool → (batch, 32)
        x = self.norm(x)
        x = self.dropout(x)
        return self.classifier(x)                # (batch, 8)


# ---- training function ----
def train_model(model, X_train, y_train,
                n_epochs=50, batch_size=64, lr=1e-3):
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_epochs)
    criterion = nn.CrossEntropyLoss()

    X_t = torch.tensor(X_train).to(device)
    y_t = torch.tensor(y_train).to(device)
    loader = DataLoader(TensorDataset(X_t, y_t),
                        batch_size=batch_size, shuffle=True)

    for epoch in range(n_epochs):
        model.train()
        epoch_loss = 0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()
        if (epoch+1) % 10 == 0:
            print(f'    Epoch {epoch+1}/{n_epochs}, '
                  f'loss: {epoch_loss/len(loader):.4f}')
    return model


# ---- LOSO cross validation ----
print('\nLeave-One-Subject-Out cross validation...')
logo = LeaveOneGroupOut()
results   = {'CNN': [], 'LSTM': [], 'Transformer': []}
all_preds = {'CNN':         np.zeros_like(y_all),
             'LSTM':        np.zeros_like(y_all),
             'Transformer': np.zeros_like(y_all)}

for fold, (train_idx, test_idx) in enumerate(
        logo.split(X_all, y_all, groups)):
    test_subject = subjects[groups[test_idx[0]]]
    print(f'\nFold {fold+1}/15 — test: {test_subject}')

    X_train, X_test = X_all[train_idx], X_all[test_idx]
    y_train, y_test = y_all[train_idx], y_all[test_idx]

    for model_name, ModelClass in [('CNN',         ActivityCNN),
                                    ('LSTM',        ActivityLSTM),
                                    ('Transformer', ActivityTransformer)]:
        print(f'  Training {model_name}...')
        model = ModelClass()
        model = train_model(model, X_train, y_train, n_epochs=50)

        model.eval()
        with torch.no_grad():
            X_test_t = torch.tensor(X_test).to(device)
            preds = model(X_test_t).argmax(dim=1).cpu().numpy()

        all_preds[model_name][test_idx] = preds
        acc = accuracy_score(y_test, preds)
        results[model_name].append(acc)
        print(f'  {model_name} accuracy: {acc:.3f}')

# ---- final results ----
print('\n' + '='*50)
print('FINAL RESULTS (Leave-One-Subject-Out)')
print('='*50)
for model_name, accs in results.items():
    print(f'{model_name}:  {np.mean(accs):.3f} ± {np.std(accs):.3f}')
print(f'Chance level: {1/N_CLASSES:.3f}')

# ---- confusion matrix for best model ----
best_model = max(results, key=lambda k: np.mean(results[k]))
cm = confusion_matrix(y_all, all_preds[best_model])
fig, ax = plt.subplots(figsize=(10, 10))
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                               display_labels=ACTIVITY_NAMES)
disp.plot(ax=ax, cmap='Blues', colorbar=False)
plt.title(f'{best_model} Confusion Matrix — LOSO\n'
          f'Accuracy: {np.mean(results[best_model]):.3f}')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/activity_confusion.png', dpi=150)

# ---- per-subject accuracy bar chart ----
fig, ax = plt.subplots(figsize=(14, 5))
x = np.arange(15)
width = 0.25
colors = {'CNN': 'steelblue', 'LSTM': 'tomato', 'Transformer': 'seagreen'}
for i, (model_name, accs) in enumerate(results.items()):
    offset = (i - 1) * width
    ax.bar(x + offset, accs, width,
           label=f'{model_name} ({np.mean(accs):.3f})',
           color=colors[model_name])
    ax.axhline(y=np.mean(accs), color=colors[model_name],
               linestyle='--', alpha=0.5)
ax.axhline(y=1/N_CLASSES, color='gray', linestyle=':',
           label=f'Chance: {1/N_CLASSES:.3f}')
ax.set_xticks(x)
ax.set_xticklabels(subjects, rotation=45)
ax.set_ylabel('Accuracy')
ax.set_title('Per-subject activity classification — LOSO '
             '(CNN vs LSTM vs Transformer)')
ax.legend()
ax.set_ylim(0, 1)
plt.tight_layout()
plt.savefig(f'{FIG_DIR}/activity_per_subject.png', dpi=150)
print('Figures saved.')