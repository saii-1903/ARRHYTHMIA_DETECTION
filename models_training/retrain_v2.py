#!/usr/bin/env python3
"""
retrain_v2.py — Enhanced Training with Signal + Extracted Features
===================================================================

SAFE ROLLOUT: This script sits alongside the original retrain.py.
              The original retrain.py is UNCHANGED and still works.

DIFFERENCES FROM retrain.py:
  1. Uses CNNTransformerWithFeatures (models_v2.py) instead of CNNTransformerClassifier
  2. Extracts feature vectors from each signal window during dataset loading
  3. Passes (signal, features) to the model during training
  4. Can optionally bootstrap from a v1 checkpoint (transfer signal pathway weights)
  5. Saves checkpoints with "_v2" suffix — never overwrites v1 checkpoints

USAGE:
  python retrain_v2.py --task rhythm  --mode initial
  python retrain_v2.py --task rhythm  --mode finetune
  python retrain_v2.py --task ectopy  --mode initial
  python retrain_v2.py --task ectopy  --mode finetune

  # Optional: bootstrap from v1 checkpoint
  python retrain_v2.py --task rhythm --mode initial --bootstrap-v1
"""

import os
import sys
import json
import psycopg2
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))
sys.path.append(str(BASE_DIR / "models_training"))

from data_loader import (
    normalize_label,
    RHYTHM_CLASS_NAMES, get_rhythm_label_idx,
    ECTOPY_CLASS_NAMES, get_ectopy_label_idx,
)
from models_v2 import CNNTransformerWithFeatures, load_v2_from_v1_checkpoint
from signal_processing.cleaning import clean_signal
from signal_processing.feature_extraction import (
    extract_feature_vector, NUM_FEATURES, FEATURE_NAMES,
)

# ---------------------------------------------------------------------------
# Paths & DB
# ---------------------------------------------------------------------------
OUTPUT      = Path(__file__).resolve().parent / "outputs"
CHECKPOINTS = OUTPUT / "checkpoints"
LOGS        = OUTPUT / "logs"
for d in (OUTPUT, CHECKPOINTS, LOGS):
    d.mkdir(parents=True, exist_ok=True)

DB_PARAMS = {
    "host":     "127.0.0.1",
    "dbname":   "ecg_analysis",
    "user":     "ecg_user",
    "password": "sais",
    "port":     "5432",
}

CARDIOLOGIST_OVERSAMPLE = 5

# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------
class TeeLogger:
    def __init__(self, path):
        self.terminal = sys.stdout
        self.log      = open(path, "w", encoding="utf-8")
    def write(self, msg):
        self.terminal.write(msg)
        self.log.write(msg)
        self.log.flush()
    def flush(self):
        self.terminal.flush()
        self.log.flush()
    def close(self):
        self.log.close()

# ---------------------------------------------------------------------------
# Focal Loss (same as retrain.py)
# ---------------------------------------------------------------------------
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce   = F.cross_entropy(inputs, targets, reduction="none", weight=self.alpha)
        pt   = torch.exp(-ce)
        loss = ((1 - pt) ** self.gamma) * ce
        return loss.mean()

# ---------------------------------------------------------------------------
# Dataset — same event-based loading as retrain.py, plus feature extraction
# ---------------------------------------------------------------------------
class ECGEventDatasetV2(torch.utils.data.Dataset):
    """
    Same as ECGEventDataset from retrain.py, but each sample also includes
    a feature vector extracted from the signal window.

    Tuple: (signal_np, feature_np, label_idx, annotation_source, seg_id, filename)
    """

    TARGET_FS      = 125
    WINDOW_SAMPLES = 1250
    SLIDE_STEP     = 1250

    def __init__(self, task="rhythm", source_filter="all", augment=False):
        self.augment = augment
        self.task    = task
        self.samples = []  # (signal, features, label, source, seg_id, filename)

        print(f"\n[DatasetV2] task={task}  filter={source_filter}")
        print( "[DatasetV2] Fetching segments from DB...")

        with psycopg2.connect(**DB_PARAMS) as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT segment_id, signal_data, events_json, arrhythmia_label,
                           segment_fs, filename, is_corrected, features_json
                    FROM   ecg_features_annotatable
                    WHERE  signal_data IS NOT NULL
                """)
                rows = cur.fetchall()

        print(f"[DatasetV2] Fetched {len(rows)} segments")

        skipped_null, skipped_short, skipped_label, total_windows = 0, 0, 0, 0

        for seg_id, signal_raw, events_json_raw, arrhythmia_label, fs, filename, is_corrected, features_json_raw in rows:

            # Parse signal
            try:
                if isinstance(signal_raw, str):
                    signal = np.array(json.loads(signal_raw), dtype=np.float32)
                else:
                    signal = np.array(signal_raw, dtype=np.float32)
            except Exception:
                skipped_null += 1
                continue

            if len(signal) < self.WINDOW_SAMPLES:
                skipped_short += 1
                continue

            fs = int(fs) if fs else self.TARGET_FS

            # Resample if needed
            if fs != self.TARGET_FS and fs > 0:
                from scipy.signal import resample as sci_resample
                target_len = int(len(signal) * self.TARGET_FS / fs)
                signal = sci_resample(signal, target_len).astype(np.float32)
                fs = self.TARGET_FS

            signal = clean_signal(signal, self.TARGET_FS).astype(np.float32)

            # Pre-load r_peaks from features_json if available
            r_peaks_hint = None
            if features_json_raw:
                try:
                    fj = features_json_raw if isinstance(features_json_raw, dict) else json.loads(features_json_raw)
                    rp = fj.get("r_peaks", [])
                    if rp:
                        r_peaks_hint = np.array(rp, dtype=int)
                except Exception:
                    pass

            # Parse events
            try:
                if isinstance(events_json_raw, str):
                    ev_data = json.loads(events_json_raw)
                else:
                    ev_data = events_json_raw or []
            except Exception:
                continue

            if isinstance(ev_data, list):
                events = ev_data
            elif isinstance(ev_data, dict):
                events = ev_data.get("events", [])
            else:
                events = []

            # Corrected rhythm segments (same logic as retrain.py)
            if self.task == "rhythm" and is_corrected and arrhythmia_label:
                has_existing = any(
                    ev.get("event_category") == "RHYTHM" and ev.get("annotation_source") == "cardiologist"
                    for ev in events
                )
                if not has_existing:
                    label_idx = get_rhythm_label_idx(arrhythmia_label)
                    if label_idx is not None:
                        windows = self._slide_windows(signal, 0.0, 10.0, fs)
                        for win in windows:
                            if win is not None:
                                feat = extract_feature_vector(win, fs=self.TARGET_FS, r_peaks=None)
                                self.samples.append((
                                    win, feat, label_idx, "cardiologist",
                                    seg_id, filename or ""
                                ))
                                total_windows += 1

            for event in events:
                ann_source  = event.get("annotation_source", "unknown")
                event_type  = event.get("event_type", "")
                start_s     = float(event.get("start_time", 0.0))
                end_s       = float(event.get("end_time",  10.0))

                if not event_type:
                    continue

                if source_filter == "cardiologist" and ann_source != "cardiologist":
                    continue

                # Resolve label
                if self.task == "rhythm":
                    if event.get("event_category") == "ECTOPY": continue
                    label_idx = get_rhythm_label_idx(event_type)
                else:
                    if event.get("event_category") == "RHYTHM": continue
                    label_idx = get_ectopy_label_idx(event_type)

                if label_idx is None:
                    skipped_label += 1
                    continue

                # Window extraction (same as retrain.py)
                event_duration_s = end_s - start_s
                narrow_threshold = (self.WINDOW_SAMPLES / fs) * 1.5

                if event_duration_s <= narrow_threshold:
                    windows = [self._center_window(signal, (start_s + end_s) / 2.0, fs)]
                else:
                    windows = self._slide_windows(signal, start_s, end_s, fs)

                for win in windows:
                    if win is not None:
                        feat = extract_feature_vector(win, fs=self.TARGET_FS, r_peaks=None)
                        self.samples.append((
                            win, feat, label_idx, ann_source,
                            seg_id, filename or ""
                        ))
                        total_windows += 1

        print(f"[DatasetV2] {total_windows} windows extracted")
        print(f"            skipped: null={skipped_null} short={skipped_short} no_label={skipped_label}")

        sources = Counter(s[3] for s in self.samples)
        print(f"            sources: {dict(sources)}")

        label_counts = Counter(s[2] for s in self.samples)
        cls_names = ECTOPY_CLASS_NAMES if self.task == "ectopy" else RHYTHM_CLASS_NAMES
        print(f"            class distribution:")
        for idx, name in enumerate(cls_names):
            print(f"              {idx}: {name} = {label_counts.get(idx, 0)}")

    # -- Window helpers (identical to retrain.py) --------------------------------

    def _center_window(self, signal, center_s, fs):
        center_i = int(center_s * fs)
        half     = self.WINDOW_SAMPLES // 2
        s_i      = center_i - half
        e_i      = center_i + half
        if s_i < 0:
            win = signal[0:max(0, e_i)]
            return np.pad(win, (abs(s_i), 0)).astype(np.float32)
        elif e_i > len(signal):
            win = signal[s_i:len(signal)]
            return np.pad(win, (0, e_i - len(signal))).astype(np.float32)
        return signal[s_i:e_i].astype(np.float32)

    def _slide_windows(self, signal, start_s, end_s, fs):
        start_i = int(start_s * fs)
        end_i   = min(len(signal), int(end_s * fs))
        wins    = []
        pos     = start_i
        while pos + self.WINDOW_SAMPLES <= end_i:
            wins.append(self._pad_or_crop(signal[pos:pos + self.WINDOW_SAMPLES]))
            pos += self.SLIDE_STEP
        wins.append(self._center_window(signal, (start_s + end_s) / 2.0, fs))
        return wins

    def _pad_or_crop(self, signal):
        if len(signal) > self.WINDOW_SAMPLES:
            return signal[:self.WINDOW_SAMPLES]
        elif len(signal) < self.WINDOW_SAMPLES:
            return np.pad(signal, (0, self.WINDOW_SAMPLES - len(signal)), mode='constant')
        return signal

    def _augment_signal(self, sig):
        if not self.augment:
            return sig
        sig = sig.copy()
        n = len(sig)
        t = np.arange(n, dtype=np.float32) / self.TARGET_FS
        sig_std = max(float(np.std(sig)), 1e-6)

        if np.random.rand() < 0.5:
            sig = sig * np.random.uniform(0.85, 1.15)
        if np.random.rand() < 0.5:
            sig = sig + np.random.normal(0, 0.02 * sig_std, sig.shape).astype(np.float32)
        if np.random.rand() < 0.5:
            freq = np.random.uniform(0.1, 0.5)
            amp = np.random.uniform(0.05, 0.20) * sig_std
            sig = sig + (amp * np.sin(2 * np.pi * freq * t + np.random.uniform(0, 2 * np.pi))).astype(np.float32)
        if np.random.rand() < 0.3:
            freq = np.random.choice([50.0, 60.0])
            if freq < 0.5 * self.TARGET_FS:
                amp = np.random.uniform(0.01, 0.05) * sig_std
                sig = sig + (amp * np.sin(2 * np.pi * freq * t + np.random.uniform(0, 2 * np.pi))).astype(np.float32)

        return sig.astype(np.float32)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sig, feat, label_idx, source, seg_id, filename = self.samples[idx]
        if self.augment:
            sig = self._augment_signal(sig.copy())
            # Re-extract features from augmented signal for consistency
            feat = extract_feature_vector(sig, fs=self.TARGET_FS, r_peaks=None)
        return {
            "signal":   sig,
            "features": feat,
            "label":    label_idx,
            "source":   source,
            "seg_id":   seg_id,
            "filename": filename,
        }


# ---------------------------------------------------------------------------
# Collate — produces (signal_tensor, feature_tensor, label_tensor)
# ---------------------------------------------------------------------------
def collate_fn_v2(batch):
    xs = torch.stack([
        torch.from_numpy(b["signal"]).float().unsqueeze(0) for b in batch
    ])
    fs = torch.stack([
        torch.from_numpy(b["features"]).float() for b in batch
    ])
    ys = torch.tensor([b["label"] for b in batch], dtype=torch.long)
    return xs, fs, ys


# ---------------------------------------------------------------------------
# Train / eval — now pass features to model
# ---------------------------------------------------------------------------
def train_epoch(model, opt, criterion, loader, device):
    model.train()
    total_loss = 0.0
    y_true, y_pred = [], []

    for x, f, y in tqdm(loader, desc="  train", ncols=80, leave=False):
        x, f, y = x.to(device), f.to(device), y.to(device)
        opt.zero_grad()
        logits = model(x, f)  # ← pass features
        loss   = criterion(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total_loss += loss.item() * x.size(0)
        with torch.no_grad():
            y_true += y.cpu().tolist()
            y_pred += logits.argmax(1).cpu().tolist()

    acc = float(np.mean(np.array(y_true) == np.array(y_pred)))
    return {"loss": total_loss / max(len(y_true), 1), "acc": acc}


def eval_epoch(model, criterion, loader, device, num_classes, class_names=None):
    from sklearn.metrics import confusion_matrix, classification_report
    model.eval()
    total_loss = 0.0
    y_true, y_pred = [], []

    with torch.no_grad():
        for x, f, y in tqdm(loader, desc="  val  ", ncols=80, leave=False):
            x, f, y = x.to(device), f.to(device), y.to(device)
            logits = model(x, f)  # ← pass features
            loss = criterion(logits, y)
            total_loss += loss.item() * x.size(0)
            y_true += y.cpu().tolist()
            y_pred += logits.argmax(1).cpu().tolist()

    y_arr  = np.array(y_true)
    yp_arr = np.array(y_pred)
    per_cls = {
        i: float((yp_arr[y_arr == i] == i).mean()) if (y_arr == i).sum() > 0 else 0.0
        for i in range(num_classes)
    }

    labels = list(range(num_classes))
    cm = confusion_matrix(y_arr, yp_arr, labels=labels)
    names = class_names or [str(i) for i in labels]

    present = sorted(set(y_arr.tolist()) | set(yp_arr.tolist()))
    if len(present) > 0:
        print("\n  Confusion Matrix (rows=true, cols=pred):")
        hdr = "  {:>20s}".format("") + "".join(f" {names[c][:8]:>8s}" for c in present)
        print(hdr)
        for r in present:
            row_str = "  {:>20s}".format(names[r][:20])
            for c in present:
                row_str += f" {cm[r, c]:>8d}"
            print(row_str)

    try:
        report_str = classification_report(
            y_arr, yp_arr, labels=labels, target_names=names, zero_division=0
        )
        print(f"\n{report_str}")
    except Exception:
        pass

    return {
        "loss":            total_loss / max(len(y_true), 1),
        "acc":             float((y_arr == yp_arr).mean()),
        "balanced_acc":    float(np.mean(list(per_cls.values()))),
        "per_class":       per_cls,
        "confusion_matrix": cm,
        "y_true":          y_arr,
        "y_pred":          yp_arr,
    }


# ---------------------------------------------------------------------------
# Helpers (same as retrain.py)
# ---------------------------------------------------------------------------
def _recording_id(filename: str) -> str:
    stem = Path(filename).stem.lower()
    if "mitdb" in stem:
        parts = stem.split("_")
        if len(parts) >= 2: return f"mitdb_{parts[1]}"
    if "ptb" in stem:
        parts = stem.split("_")
        if len(parts) >= 2: return f"ptbxl_{parts[1]}"
    parts = stem.split("_seg_")
    return parts[0] if len(parts) > 1 else stem


def filename_split(samples, val_ratio=0.15):
    groups = defaultdict(list)
    for i, s in enumerate(samples):
        rid = _recording_id(s[5])  # s[5] = filename (shifted by +1 due to features)
        groups[rid].append(i)
    rids = list(groups.keys())
    np.random.shuffle(rids)
    cut = max(1, int(len(rids) * (1 - val_ratio)))
    train_idx = [i for rid in rids[:cut] for i in groups[rid]]
    val_idx   = [i for rid in rids[cut:] for i in groups[rid]]
    print(f"[Split] {cut} train recordings -> {len(train_idx)} windows  |  "
          f"{len(rids)-cut} val recordings -> {len(val_idx)} windows")
    return train_idx, val_idx


def build_sampler(samples, train_idx, num_classes, oversample_factor=2):
    labels = [samples[i][2] for i in train_idx]  # s[2] = label (shifted)
    counts = Counter(labels)
    ca     = np.array([counts.get(i, 0) for i in range(num_classes)], dtype=np.float32)
    ca[ca == 0] = 1.0
    class_w = 1.0 / ca
    weights = []
    for i in train_idx:
        lbl    = samples[i][2]
        source = samples[i][3]
        cw     = float(class_w[lbl])
        sw     = float(CARDIOLOGIST_OVERSAMPLE) if source == "cardiologist" else 1.0
        weights.append(cw * sw)
    n = len(train_idx) * oversample_factor
    return WeightedRandomSampler(weights, num_samples=n, replacement=True)


def _build_criterion(labels, num_classes, device):
    counts = Counter(labels)
    ca     = np.array([counts.get(i, 0) for i in range(num_classes)], dtype=np.float32)
    ca[ca == 0] = 1.0
    alpha  = torch.tensor(
        np.clip(np.sqrt(ca.sum() / (num_classes * ca)), 0.5, 5.0),
        dtype=torch.float32,
    ).to(device)
    return FocalLoss(alpha=alpha, gamma=2.0)


# ---------------------------------------------------------------------------
# INITIAL TRAINING (v2)
# ---------------------------------------------------------------------------
def run_initial(task, num_epochs, batch_size, lr, bootstrap_v1=False):
    print(f"\n{'='*65}")
    print(f"  V2 INITIAL TRAINING  |  task={task.upper()}  epochs={num_epochs}")
    print(f"  Features: {NUM_FEATURES} ({', '.join(FEATURE_NAMES[:5])}...)")
    print(f"{'='*65}")

    class_names = RHYTHM_CLASS_NAMES if task == "rhythm" else ECTOPY_CLASS_NAMES
    num_classes = len(class_names)
    device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path   = CHECKPOINTS / f"best_model_{task}_v2.pth"  # ← _v2 suffix!

    ds = ECGEventDatasetV2(task=task, source_filter="all", augment=True)
    if len(ds) < 20:
        print(f"[ABORT] Only {len(ds)} windows - not enough to train.")
        return

    train_idx, val_idx = filename_split(ds.samples)
    if len(val_idx) == 0:
        val_idx   = train_idx[int(0.9 * len(train_idx)):]
        train_idx = train_idx[:int(0.9 * len(train_idx))]

    train_labels = [ds.samples[i][2] for i in train_idx]
    counts       = Counter(train_labels)

    print(f"\nClass distribution (train windows):")
    for i, name in enumerate(class_names):
        print(f"  {i:02d}  {name:<40}  {counts.get(i, 0):>6}")

    eff_batch = min(batch_size, max(2, len(train_idx) // 4))

    sampler   = build_sampler(ds.samples, train_idx, num_classes, oversample_factor=2)
    train_ds  = torch.utils.data.Subset(ds, train_idx)
    val_ds    = torch.utils.data.Subset(ds, val_idx)
    train_ldr = DataLoader(train_ds, batch_size=eff_batch, sampler=sampler,   collate_fn=collate_fn_v2)
    val_ldr   = DataLoader(val_ds,   batch_size=eff_batch, shuffle=False,      collate_fn=collate_fn_v2)

    # Create model — optionally bootstrap signal pathway from v1
    if bootstrap_v1:
        v1_ckpt = CHECKPOINTS / f"best_model_{task}.pth"
        if v1_ckpt.exists():
            print(f"\n[Bootstrap] Loading signal pathway from v1: {v1_ckpt}")
            model, _ = load_v2_from_v1_checkpoint(v1_ckpt, num_classes, NUM_FEATURES, device)
        else:
            print(f"[Bootstrap] v1 checkpoint not found at {v1_ckpt}, starting fresh")
            model = CNNTransformerWithFeatures(num_classes=num_classes, num_features=NUM_FEATURES).to(device)
    else:
        model = CNNTransformerWithFeatures(num_classes=num_classes, num_features=NUM_FEATURES).to(device)

    criterion = _build_criterion(train_labels, num_classes, device)
    opt       = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=4)

    best_bal_acc = 0.0
    print(f"\nDevice={device}  Batch={eff_batch}  "
          f"Train_windows={len(train_idx)}  Val_windows={len(val_idx)}\n")

    for ep in range(1, num_epochs + 1):
        tr = train_epoch(model, opt, criterion, train_ldr, device)
        va = eval_epoch(model, criterion, val_ldr, device, num_classes, class_names)
        scheduler.step(va["loss"])

        print(f"Ep {ep:02d}/{num_epochs}  "
              f"train loss={tr['loss']:.4f} acc={tr['acc']:.3f}  "
              f"val loss={va['loss']:.4f} bal_acc={va['balanced_acc']:.3f}")

        if va["balanced_acc"] > best_bal_acc:
            best_bal_acc = va["balanced_acc"]
            torch.save({
                "epoch":        ep,
                "model_state":  model.state_dict(),
                "balanced_acc": best_bal_acc,
                "class_names":  class_names,
                "num_features": NUM_FEATURES,
                "feature_names": FEATURE_NAMES,
                "mode":         "initial",
                "version":      "v2",
            }, ckpt_path)
            print(f"  → Saved  bal_acc={best_bal_acc:.4f}")

    print(f"\n[DONE] Best balanced acc: {best_bal_acc:.4f}  |  Checkpoint: {ckpt_path}")


# ---------------------------------------------------------------------------
# FINE-TUNE (v2)
# ---------------------------------------------------------------------------
def run_finetune(task, num_epochs, batch_size, lr):
    print(f"\n{'='*65}")
    print(f"  V2 FINE-TUNE  |  task={task.upper()}  epochs={num_epochs}")
    print(f"{'='*65}")

    class_names = RHYTHM_CLASS_NAMES if task == "rhythm" else ECTOPY_CLASS_NAMES
    num_classes = len(class_names)
    device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path   = CHECKPOINTS / f"best_model_{task}_v2.pth"

    if not ckpt_path.exists():
        print(f"[ERROR] No v2 checkpoint at {ckpt_path}")
        print("        Run --mode initial first.")
        sys.exit(1)

    ds = ECGEventDatasetV2(task=task, source_filter="cardiologist", augment=True)
    if len(ds) < 5:
        print(f"[ABORT] Only {len(ds)} cardiologist events.")
        return

    train_idx, val_idx = filename_split(ds.samples)
    if len(val_idx) == 0:
        val_idx   = train_idx[-max(1, len(train_idx) // 10):]
        train_idx = train_idx[:-len(val_idx)]

    train_labels = [ds.samples[i][2] for i in train_idx]
    counts       = Counter(train_labels)

    print(f"\nCardiologist event distribution ({task}):")
    for i, name in enumerate(class_names):
        if counts.get(i, 0) > 0:
            print(f"  {i:02d}  {name:<40}  {counts[i]:>6}")

    eff_batch = min(batch_size, max(2, len(train_idx)))

    sampler   = build_sampler(ds.samples, train_idx, num_classes, oversample_factor=10)
    train_ds  = torch.utils.data.Subset(ds, train_idx)
    val_ds    = torch.utils.data.Subset(ds, val_idx)
    train_ldr = DataLoader(train_ds, batch_size=eff_batch, sampler=sampler,  collate_fn=collate_fn_v2)
    val_ldr   = DataLoader(val_ds,   batch_size=max(1, eff_batch), shuffle=False, collate_fn=collate_fn_v2)

    # Load v2 checkpoint
    model = CNNTransformerWithFeatures(num_classes=num_classes, num_features=NUM_FEATURES).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state"])
    prev_acc = state.get("balanced_acc", 0.0)
    print(f"\nLoaded v2 checkpoint - prev bal_acc={prev_acc:.4f}  device={device}")

    criterion    = _build_criterion(train_labels, num_classes, device)
    total_params = sum(p.numel() for p in model.parameters())
    P1_EPOCHS    = max(1, num_epochs // 2)
    P2_EPOCHS    = num_epochs - P1_EPOCHS
    best_bal_acc = prev_acc

    # Phase 1: freeze signal pathway, train feature_net + classifier
    print(f"\n-- Phase 1: Feature net + Classifier ({P1_EPOCHS} epochs) --------")
    for name, param in model.named_parameters():
        param.requires_grad = ("classifier" in name or "feature_net" in name)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Trainable: {trainable:,} / {total_params:,} params")

    opt_p1 = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr * 2, weight_decay=5e-4,
    )
    for ep in range(1, P1_EPOCHS + 1):
        tr = train_epoch(model, opt_p1, criterion, train_ldr, device)
        va = eval_epoch(model, criterion, val_ldr, device, num_classes, class_names)
        print(f"  P1 ep {ep:02d}  loss={tr['loss']:.4f} acc={tr['acc']:.3f}  "
              f"val bal_acc={va['balanced_acc']:.3f}")
        if va["balanced_acc"] > best_bal_acc:
            best_bal_acc = va["balanced_acc"]
            torch.save({"epoch": ep, "model_state": model.state_dict(),
                        "balanced_acc": best_bal_acc, "class_names": class_names,
                        "num_features": NUM_FEATURES, "feature_names": FEATURE_NAMES,
                        "mode": "finetune", "version": "v2"}, ckpt_path)
            print(f"  → Saved (improvement) bal_acc={best_bal_acc:.4f}")

    # Phase 2: unfreeze all
    print(f"\n-- Phase 2: Full model fine-tune ({P2_EPOCHS} epochs) --------")
    for p in model.parameters():
        p.requires_grad = True
    print(f"   Trainable: {total_params:,} / {total_params:,} params")

    opt_p2    = torch.optim.AdamW(model.parameters(), lr=lr * 0.1, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p2, T_max=max(1, P2_EPOCHS))

    for ep in range(1, P2_EPOCHS + 1):
        tr = train_epoch(model, opt_p2, criterion, train_ldr, device)
        va = eval_epoch(model, criterion, val_ldr, device, num_classes, class_names)
        scheduler.step()
        print(f"  P2 ep {ep:02d}  loss={tr['loss']:.4f} acc={tr['acc']:.3f}  "
              f"val bal_acc={va['balanced_acc']:.3f}")
        if va["balanced_acc"] > best_bal_acc:
            best_bal_acc = va["balanced_acc"]
            torch.save({"epoch": ep, "model_state": model.state_dict(),
                        "balanced_acc": best_bal_acc, "class_names": class_names,
                        "num_features": NUM_FEATURES, "feature_names": FEATURE_NAMES,
                        "mode": "finetune", "version": "v2"}, ckpt_path)
            print(f"  → Saved (improvement) bal_acc={best_bal_acc:.4f}")

    if best_bal_acc <= prev_acc:
        print(f"\n--  Fine-tune did NOT improve.  prev={prev_acc:.4f}  best={best_bal_acc:.4f}")
    else:
        print(f"\n[DONE] Improved: {prev_acc:.4f} → {best_bal_acc:.4f}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="ECG V2 Training (Signal + Features)")
    parser.add_argument("--task",   choices=["rhythm", "ectopy"], default="rhythm")
    parser.add_argument("--mode",   choices=["initial", "finetune"], default="finetune")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch",  type=int, default=32)
    parser.add_argument("--lr",     type=float, default=5e-4)
    parser.add_argument("--bootstrap-v1", action="store_true",
                        help="Bootstrap signal pathway weights from v1 checkpoint (initial mode only)")
    args = parser.parse_args()

    if args.epochs is None:
        args.epochs = 30 if args.mode == "initial" else 10

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOGS / f"retrain_v2_{args.task}_{args.mode}_{ts}.log"
    logger = TeeLogger(log_path)
    sys.stdout = logger

    print(f"[retrain_v2] {datetime.now().isoformat()}")
    print(f"[retrain_v2] task={args.task}  mode={args.mode}  epochs={args.epochs}  "
          f"batch={args.batch}  lr={args.lr}  bootstrap_v1={args.bootstrap_v1}")
    print(f"[retrain_v2] Log: {log_path}")
    print(f"[retrain_v2] Features: {NUM_FEATURES} dimensions")

    if args.mode == "initial":
        run_initial(args.task, args.epochs, args.batch, args.lr, args.bootstrap_v1)
    else:
        run_finetune(args.task, args.epochs, args.batch, args.lr)

    sys.stdout = logger.terminal
    logger.close()
