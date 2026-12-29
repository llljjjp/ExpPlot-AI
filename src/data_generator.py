"""Physics-grounded synthetic data generator and feature extractor for CurveNet1D."""

from typing import Dict, Optional, Tuple
import numpy as np
from scipy.ndimage import median_filter

from src.curve_types import NUM_CLASSES, SEQ_LEN


def resample_and_extract_features(
    x: np.ndarray,
    y: np.ndarray,
    seq_len: int = SEQ_LEN,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """Resample an arbitrary (x, y) series onto a uniform grid and compute 4 robust channels.

    Channels:
      0: Robustly scaled y via median / IQR with smooth asinh compression for extreme spikes
      1: First-order finite difference dy
      2: Second-order finite difference d2y
      3: Local rolling-median residual (y_robust - median_filter(y_robust, size=7))
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    order = np.argsort(x)
    x_sorted = x[order]
    y_sorted = y[order]

    # Deduplicate identical x coordinates by averaging y
    uniq_x, inv = np.unique(x_sorted, return_inverse=True)
    if len(uniq_x) < len(x_sorted):
        sum_y = np.zeros_like(uniq_x, dtype=np.float64)
        cnt_y = np.zeros_like(uniq_x, dtype=np.float64)
        np.add.at(sum_y, inv, y_sorted)
        np.add.at(cnt_y, inv, 1.0)
        x_sorted = uniq_x
        y_sorted = sum_y / np.maximum(cnt_y, 1.0)

    x_min, x_max = float(x_sorted[0]), float(x_sorted[-1])
    if x_max - x_min < 1e-12:
        x_grid = np.linspace(0.0, 1.0, seq_len)
        y_grid = np.full(seq_len, float(np.median(y_sorted)), dtype=np.float64)
    else:
        x_grid = np.linspace(x_min, x_max, seq_len)
        y_grid = np.interp(x_grid, x_sorted, y_sorted)

    # Robust normalization: immune to extreme outlier spikes squashing the underlying trend
    med = float(np.median(y_grid))
    q25, q75 = np.percentile(y_grid, [25, 75])
    iqr = float(q75 - q25)
    std_fallback = float(np.std(y_grid))
    scale = iqr if iqr > 1e-6 else (std_fallback if std_fallback > 1e-6 else 1.0)

    y_raw_scaled = (y_grid - med) / scale
    # Smoothly compress extreme spikes (>3 IQR) while preserving linear fidelity near [-2, 2]
    y_norm = np.arcsinh(y_raw_scaled / 2.0) * 2.0

    # Local derivatives and median-filter residual
    dy = np.gradient(y_norm) * 4.0
    d2y = np.gradient(dy) * 2.0
    y_med7 = median_filter(y_raw_scaled, size=7, mode="nearest")
    local_dev = np.arcsinh((y_raw_scaled - y_med7) / 1.5) * 1.5

    features = np.stack([y_norm, dy, d2y, local_dev], axis=0).astype(np.float32)
    stats = {"x_min": x_min, "x_max": x_max, "y_median": med, "y_scale": scale}
    return features, x_grid, y_grid, stats


def _generate_clean_curve(
    cls_idx: int,
    t: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Generate clean physical curve on normalized coordinate t in [0, 1]."""
    params: Dict[str, float] = {}
    if cls_idx == 0:  # linear
        sign = rng.choice([-1.0, 1.0])
        slope = sign * rng.uniform(0.6, 5.0)
        intercept = rng.uniform(-2.0, 2.0)
        y = slope * t + intercept
        params = {"a": slope, "b": intercept}

    elif cls_idx == 1:  # exponential_decay (both decay and charging curve, incl. slower decay windows)
        sign = rng.choice([-1.0, 1.0])
        amp = sign * rng.uniform(1.0, 5.0)
        tau = rng.uniform(0.08, 0.95)
        offset = rng.uniform(-2.0, 2.0)
        y = amp * np.exp(-t / tau) + offset
        params = {"A": amp, "tau": tau, "c": offset}

    elif cls_idx == 2:  # damped_oscillation (incl. strongly damped 1-cycle overshoot)
        amp = rng.uniform(1.0, 4.5)
        alpha = rng.uniform(1.2, 5.5)
        freq = rng.uniform(0.95, 7.5)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        offset = rng.uniform(-1.5, 1.5)
        y = amp * np.exp(-alpha * t) * np.cos(2.0 * np.pi * freq * t + phase) + offset
        params = {"A": amp, "alpha": alpha, "f": freq, "phi": phase, "c": offset}

    elif cls_idx == 3:  # periodic_sinusoid
        amp = rng.uniform(0.8, 4.0)
        freq = rng.uniform(1.3, 10.5)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        offset = rng.uniform(-1.5, 1.5)
        # Occasional slight 2nd harmonic distortion (realistic lab oscillator)
        harm = rng.uniform(0.0, 0.14) * amp if rng.random() < 0.35 else 0.0
        y = amp * np.sin(2.0 * np.pi * freq * t + phase) + harm * np.sin(4.0 * np.pi * freq * t) + offset
        params = {"A": amp, "f": freq, "phi": phase, "c": offset}

    elif cls_idx == 4:  # resonance_peak (Lorentzian or Gaussian, upward or notch)
        sign = 1.0 if rng.random() < 0.85 else -1.0
        amp = sign * rng.uniform(1.2, 5.0)
        x0 = rng.uniform(0.20, 0.80)
        gamma = rng.uniform(0.045, 0.17)
        offset = rng.uniform(-1.0, 1.5)
        if rng.random() < 0.65:
            # Lorentzian resonance
            y = amp / (1.0 + ((t - x0) / gamma) ** 2) + offset
        else:
            # Gaussian peak
            y = amp * np.exp(-0.5 * ((t - x0) / gamma) ** 2) + offset
        params = {"A": amp, "x0": x0, "gamma": gamma, "c": offset}

    elif cls_idx == 5:  # sigmoid_saturation (incl. gentler transition slopes)
        sign = rng.choice([-1.0, 1.0])
        L = sign * rng.uniform(1.5, 5.0)
        k = rng.uniform(4.2, 26.0)
        x0 = rng.uniform(0.22, 0.78)
        offset = rng.uniform(-1.5, 1.5)
        y = L / (1.0 + np.exp(-k * (t - x0))) + offset
        params = {"L": L, "k": k, "x0": x0, "c": offset}

    else:
        raise ValueError(f"Unsupported class index: {cls_idx}")

    return y, params


def inject_realistic_corruption(
    y_clean: np.ndarray,
    rng: np.random.Generator,
    anomaly_prob: float = 0.75,
    noise_level_range: Tuple[float, float] = (0.008, 0.115),
) -> Tuple[np.ndarray, np.ndarray]:
    """Add measurement noise, mild drift, and labeled point-wise anomalies (spikes/dropouts/bursts)."""
    n = len(y_clean)
    y_range = float(np.ptp(y_clean))
    if y_range < 1e-6:
        y_range = 1.0

    # 1. White Gaussian measurement noise
    noise_std = rng.uniform(*noise_level_range) * y_range
    noise = rng.normal(0.0, noise_std, size=n)

    # 2. Optional subtle colored/drift noise (low-frequency thermal drift)
    if rng.random() < 0.35:
        drift_amp = rng.uniform(0.01, 0.04) * y_range
        t = np.linspace(0.0, 1.0, n)
        noise += drift_amp * np.sin(np.pi * t + rng.uniform(0, 2 * np.pi))

    y_noisy = y_clean + noise
    anomaly_mask = np.zeros(n, dtype=np.float32)

    # 3. Inject anomalies: isolated spikes, sensor dropouts, or 2-3 point glitch bursts
    if rng.random() < anomaly_prob:
        n_events = int(rng.integers(1, 7))
        for _ in range(n_events):
            etype = rng.choice(["spike", "dropout", "burst"], p=[0.60, 0.20, 0.20])
            idx = int(rng.integers(2, n - 2))
            if etype == "spike":
                direction = rng.choice([-1.0, 1.0])
                mag = rng.uniform(0.35, 1.8) * y_range + 3.5 * noise_std
                y_noisy[idx] += direction * mag
                anomaly_mask[idx] = 1.0
            elif etype == "dropout":
                # Sensor drops to 0 or floor value
                drop_len = int(rng.integers(1, 3))
                drop_val = rng.uniform(-0.5, 0.2) * y_range + np.min(y_clean) - 0.4 * y_range
                end = min(n - 1, idx + drop_len)
                y_noisy[idx:end] = drop_val + rng.normal(0, 0.01 * y_range, size=end - idx)
                anomaly_mask[idx:end] = 1.0
            else:  # burst glitch (2-3 adjacent points)
                burst_len = int(rng.integers(2, 4))
                end = min(n - 1, idx + burst_len)
                direction = rng.choice([-1.0, 1.0])
                mags = rng.uniform(0.32, 1.2, size=end - idx) * y_range + 3.0 * noise_std
                y_noisy[idx:end] += direction * mags
                anomaly_mask[idx:end] = 1.0

    return y_noisy, anomaly_mask


def build_synthetic_dataset(
    n_per_class: int,
    seed: int = 42,
    seq_len: int = SEQ_LEN,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate balanced dataset of (X_robust_4ch, X_minmax_1ch, y_class, y_anomaly_mask)."""
    rng = np.random.default_rng(seed)
    total = n_per_class * NUM_CLASSES
    X = np.zeros((total, 4, seq_len), dtype=np.float32)
    X_minmax = np.zeros((total, 1, seq_len), dtype=np.float32)
    y_cls = np.zeros(total, dtype=np.int64)
    y_anom = np.zeros((total, seq_len), dtype=np.float32)

    ptr = 0
    for cls_idx in range(NUM_CLASSES):
        for _ in range(n_per_class):
            # Vary raw sample count (64..220) to match diverse real lab CSV lengths
            raw_len = int(rng.integers(70, 220))
            t_base = np.linspace(0.0, 1.0, raw_len)
            jitter = rng.uniform(-0.002, 0.002, size=raw_len)
            t = np.clip(t_base + jitter, 0.0, 1.0)
            t[0], t[-1] = 0.0, 1.0
            t = np.sort(t)

            y_clean, _ = _generate_clean_curve(cls_idx, t, rng)
            # Resample clean signal to uniform grid first, then inject realistic corruption on grid-aligned or raw points
            x_scale = float(10.0 ** rng.uniform(-1.0, 3.0))
            x_offset = float(rng.uniform(-50.0, 50.0))
            x_phys = t * x_scale + x_offset

            x_grid_tmp = np.linspace(x_phys[0], x_phys[-1], seq_len)
            y_clean_grid = np.interp(x_grid_tmp, x_phys, y_clean)
            y_corrupt, mask_grid = inject_realistic_corruption(y_clean_grid, rng)

            feats, _, y_grid, _ = resample_and_extract_features(x_grid_tmp, y_corrupt, seq_len=seq_len)

            # Naive MinMax 1-channel feature for ablation comparison
            ymin, ymax = float(y_grid.min()), float(y_grid.max())
            denom = ymax - ymin if (ymax - ymin) > 1e-6 else 1.0
            mm = ((y_grid - ymin) / denom - 0.5) * 2.0

            X[ptr] = feats
            X_minmax[ptr, 0] = mm.astype(np.float32)
            y_cls[ptr] = cls_idx
            y_anom[ptr] = mask_grid
            ptr += 1

    perm = rng.permutation(total)
    return X[perm], X_minmax[perm], y_cls[perm], y_anom[perm]


def map_grid_probs_to_raw(
    x_raw: np.ndarray,
    x_grid: np.ndarray,
    grid_probs: np.ndarray,
) -> np.ndarray:
    """Project 128-point grid anomaly probabilities back to original raw x coordinates."""
    x_raw = np.asarray(x_raw, dtype=np.float64)
    return np.interp(x_raw, x_grid, grid_probs)
