"""
ecg_processor.py — Wrap the full ECG arrhythmia detection pipeline.

Input:  raw ecg_data (list[float], 7500 samples, 125 Hz, mV values)
Output: structured analysis dict matching MongoDB schema
"""
from __future__ import annotations

import sys
import warnings
import time
from pathlib import Path
from collections import Counter

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "models_training"))

from config import SAMPLING_RATE, WINDOW_SAMPLES
from signal_processing.cleaning import clean_signal


def _segment(signal: np.ndarray) -> list[np.ndarray]:
    """Split 1-D signal into 10-second windows (1250 samples each)."""
    windows, offset = [], 0
    min_samp = 500
    while offset + min_samp <= len(signal):
        chunk = signal[offset: offset + WINDOW_SAMPLES]
        if len(chunk) < WINDOW_SAMPLES:
            chunk = np.pad(chunk, (0, WINDOW_SAMPLES - len(chunk)))
        windows.append(chunk)
        offset += WINDOW_SAMPLES
    return windows


def _detect_r_peaks(window: np.ndarray) -> list[int]:
    from scipy.signal import find_peaks
    try:
        peaks, _ = find_peaks(
            window,
            distance=int(SAMPLING_RATE * 0.4),
            height=np.percentile(window, 75),
        )
        return peaks.tolist()
    except Exception:
        return []


def _extract_morphology(window: np.ndarray, r_peaks: list[int]) -> dict:
    try:
        from signal_processing.morphology import extract_morphology
        return extract_morphology(window, np.array(r_peaks, dtype=int), SAMPLING_RATE)
    except Exception as exc:
        return {"error": str(exc)}


def _run_inference(window: np.ndarray):
    """Returns (rhythm_label, rhythm_conf, ectopy_label, ectopy_conf)."""
    try:
        import torch
        import torch.nn.functional as F
        from xai.xai import _load_model, _init_device
        from models_training.data_loader import RHYTHM_CLASS_NAMES, ECTOPY_CLASS_NAMES

        device = _init_device()
        x = torch.tensor(window, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

        with torch.no_grad():
            m_r = _load_model("rhythm")
            probs_r = F.softmax(m_r(x), dim=-1).squeeze()
            idx_r = int(probs_r.argmax())
            rhythm_label = RHYTHM_CLASS_NAMES[idx_r]
            rhythm_conf  = float(probs_r[idx_r])

            m_e = _load_model("ectopy")
            probs_e = F.softmax(m_e(x), dim=-1).squeeze()
            idx_e = int(probs_e.argmax())
            if idx_e != 0 and float(probs_e[idx_e]) < 0.6:
                idx_e = 0
            ectopy_label = ECTOPY_CLASS_NAMES[idx_e]
            ectopy_conf  = float(probs_e[idx_e])

        return rhythm_label, rhythm_conf, ectopy_label, ectopy_conf
    except Exception as exc:
        warnings.warn(f"Inference failed: {exc}")
        return None, None, None, None


def _run_rules(r_peaks, rhythm_label, ectopy_label, morph_data) -> dict:
    """
    Adapter: builds the features dict expected by derive_rule_events()
    and returns a simplified result for the Kafka pipeline.
    """
    try:
        from decision_engine.rules import derive_rule_events

        summary = morph_data.get("summary", {})
        per_beat = morph_data.get("per_beat", [])

        # Build features dict matching derive_rule_events(features: Dict) signature
        rr_intervals = [b.get("rr_interval_ms") for b in per_beat
                        if b.get("rr_interval_ms") is not None]
        qrs_durations = [b.get("qrs_duration_ms") for b in per_beat
                         if b.get("qrs_duration_ms") is not None]
        per_beat_pr = [b.get("pr_interval_ms") for b in per_beat
                       if b.get("pr_interval_ms") is not None]

        features = {
            "mean_hr":              summary.get("heart_rate_bpm", 0),
            "pr_interval":          summary.get("pr_interval_ms", 0),
            "rr_intervals_ms":      rr_intervals,
            "qrs_durations_ms":     qrs_durations,
            "p_wave_present_ratio": summary.get("p_wave_present_ratio", 1.0),
            "per_beat_pr_ms":       per_beat_pr,
        }

        rule_events = derive_rule_events(features)

        # Extract useful info from Event objects
        events = [e.event_type for e in rule_events] if rule_events else []
        primary = events[0] if events else rhythm_label
        background = primary if primary in {"AF", "Atrial Fibrillation"} else rhythm_label

        return {
            "primary_conclusion": primary,
            "background_rhythm":  background,
            "events":             events,
            "sinus_gate_fired":   False,
            "ectopy_override":    ectopy_label if ectopy_label not in ("None", None) else None,
        }
    except Exception as exc:
        warnings.warn(f"Rules engine failed: {exc}")
        return {
            "primary_conclusion": rhythm_label,
            "background_rhythm":  rhythm_label,
            "events":             [],
            "sinus_gate_fired":   False,
            "ectopy_override":    None,
        }


def process(
    ecg_data: list[float],
    admission_id: str,
    device_id: str,
    timestamp: int,
    patient_id: str = "unknown",
    facility_id: str = "unknown",
) -> dict:
    """
    Process 1-minute ECG data through the full arrhythmia detection pipeline.

    Steps:
    1. Convert to numpy, clean signal
    2. Segment into 6 x 10-second windows
    3. Per window: R-peaks → morphology → inference → rules
    4. Aggregate: dominant rhythm, HR, events
    5. Return structured result matching MongoDB schema
    """
    t_start = time.time()
    signal = np.ascontiguousarray(ecg_data, dtype=np.float32)

    # Clean: baseline wander removal + powerline noise removal
    signal = np.ascontiguousarray(clean_signal(signal, SAMPLING_RATE), dtype=np.float32)

    windows = _segment(signal)
    segments_out = []
    all_rhythms, all_hrs, all_events = [], [], []

    for idx, window in enumerate(windows):
        window = np.ascontiguousarray(window, dtype=np.float32)
        r_peaks = _detect_r_peaks(window)
        morph = _extract_morphology(window, r_peaks)

        rhythm_label, rhythm_conf, ectopy_label, ectopy_conf = _run_inference(window)
        if rhythm_label is None:
            rhythm_label, rhythm_conf = "Unknown", 0.0
            ectopy_label, ectopy_conf = "None", 0.0

        rules = _run_rules(r_peaks, rhythm_label, ectopy_label, morph)

        summary = morph.get("summary", {})
        hr = summary.get("heart_rate_bpm")
        if hr:
            all_hrs.append(hr)

        primary = rules.get("primary_conclusion", rhythm_label)
        all_rhythms.append(primary)
        events = rules.get("events", [])
        all_events.extend(events)

        segments_out.append({
            "segment_index":        idx,
            "start_time_s":         round(idx * 10.0, 1),
            "end_time_s":           round((idx + 1) * 10.0, 1),
            "rhythm_label":         rhythm_label,
            "rhythm_confidence":    round(rhythm_conf, 4),
            "ectopy_label":         ectopy_label,
            "ectopy_confidence":    round(ectopy_conf, 4),
            "events":               events,
            "primary_conclusion":   primary,
            "morphology": {
                "hr_bpm":               hr,
                "pr_interval_ms":       summary.get("pr_interval_ms"),
                "qrs_duration_ms":      summary.get("qrs_duration_ms"),
                "qtc_ms":               summary.get("qtc_bazett_ms"),
                "p_wave_present_ratio": summary.get("p_wave_present_ratio"),
            },
            "sinus_gate_fired":     rules.get("sinus_gate_fired", False),
            "ectopy_override":      rules.get("ectopy_override"),
        })

    # Aggregate
    dominant_rhythm = Counter(all_rhythms).most_common(1)[0][0] if all_rhythms else "Unknown"
    avg_hr = round(float(np.mean(all_hrs))) if all_hrs else None
    unique_events = sorted(set(all_events))
    arrhythmia_detected = any(
        e not in {"Sinus Rhythm", "Sinus Bradycardia", "Sinus Tachycardia", "None", "Unknown"}
        for e in unique_events
    )

    elapsed = round(time.time() - t_start, 2)

    return {
        "admissionId":   admission_id,
        "deviceId":      device_id,
        "patientId":     patient_id,
        "facilityId":    facility_id,
        "timestamp":     timestamp,
        "ecgData":       ecg_data,          # full raw array (mV)
        "analysis": {
            "background_rhythm":  dominant_rhythm,
            "heart_rate_bpm":     avg_hr,
            "segments":           segments_out,
            "summary": {
                "total_segments":      len(segments_out),
                "dominant_rhythm":     dominant_rhythm,
                "arrhythmia_detected": arrhythmia_detected,
                "events_found":        unique_events,
                "signal_quality":      "acceptable",
            },
        },
        "processingStatus": None,
        "processedAt":      None,
        "processedBy":      None,
        "_processing_time_s": elapsed,
    }
