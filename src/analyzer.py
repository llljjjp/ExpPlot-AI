"""End-to-end experimental data analyzer: CurveNet1D inference, anomaly localization, and physical fitting."""

import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import median_filter
from scipy.optimize import curve_fit

from src.curve_types import CURVE_BY_IDX, CURVE_BY_KEY, NUM_CLASSES, SEQ_LEN
from src.data_generator import map_grid_probs_to_raw, resample_and_extract_features
from src.model import CurveNet1D

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CKPT = ROOT / "checkpoints" / "curvenet1d_best.pt"

_MODEL_CACHE: Dict[str, Any] = {}


def load_curvenet(ckpt_path: Path = DEFAULT_CKPT, device: Optional[str] = None) -> Tuple[CurveNet1D, Dict[str, Any]]:
    key = f"{ckpt_path.resolve()}::{device}"
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    dev = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=True)
    model = CurveNet1D(
        in_channels=int(ckpt.get("in_channels", 4)),
        num_classes=int(ckpt.get("num_classes", NUM_CLASSES)),
        base_ch=int(ckpt.get("base_ch", 48)),
    ).to(dev)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    meta = {
        "device": dev,
        "seq_len": int(ckpt.get("seq_len", SEQ_LEN)),
        "anom_threshold": float(ckpt.get("anom_threshold", 0.55)),
    }
    _MODEL_CACHE[key] = (model, meta)
    return model, meta


def read_tabular_bytes(content: bytes, filename: str) -> pd.DataFrame:
    """Parse CSV, TSV, TXT, or Excel bytes with robust Chinese encoding detection."""
    suffix = Path(filename).suffix.lower()
    if suffix in (".xlsx", ".xls"):
        df = pd.read_excel(io.BytesIO(content))
    else:
        text = None
        for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk", "latin1"):
            try:
                text = content.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            raise ValueError("无法解析文件编码，请使用 UTF-8 或 GBK 格式的 CSV/TXT/Excel 文件。")

        # Auto-detect separator (comma, tab, semicolon, whitespace)
        sample_lines = [ln for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")][:5]
        header_line = sample_lines[0] if sample_lines else ""
        if "\t" in header_line:
            sep = "\t"
        elif "," in header_line:
            sep = ","
        elif ";" in header_line:
            sep = ";"
        else:
            sep = r"\s+"
        df = pd.read_csv(io.StringIO(text), sep=sep, comment="#", engine="python")

    if df.empty or df.shape[1] < 2:
        raise ValueError("数据表至少需要包含 2 列数值数据（自变量 X 与因变量 Y）。")
    return df


def read_tabular_file(path: Path) -> pd.DataFrame:
    return read_tabular_bytes(path.read_bytes(), path.name)


def select_xy_columns(
    df: pd.DataFrame,
    x_col: Optional[str] = None,
    y_col: Optional[str] = None,
) -> Tuple[str, str, np.ndarray, np.ndarray]:
    numeric_cols = []
    for col in df.columns:
        s = pd.to_numeric(df[col], errors="coerce")
        if s.notna().sum() >= max(10, int(0.5 * len(df))):
            numeric_cols.append(col)

    if len(numeric_cols) < 2:
        raise ValueError("未检测到足够的数值列（至少需要 2 列有效数值且不少于 10 个点）。")

    xc = x_col if (x_col in numeric_cols) else numeric_cols[0]
    yc = y_col if (y_col in numeric_cols and y_col != xc) else (numeric_cols[1] if numeric_cols[0] == xc else numeric_cols[0])

    x_s = pd.to_numeric(df[xc], errors="coerce")
    y_s = pd.to_numeric(df[yc], errors="coerce")
    valid = x_s.notna() & y_s.notna()
    x_vals = x_s[valid].to_numpy(dtype=np.float64)
    y_vals = y_s[valid].to_numpy(dtype=np.float64)

    order = np.argsort(x_vals)
    return str(xc), str(yc), x_vals[order], y_vals[order]


# -------------------- Physical Parametric Models --------------------

def _r2_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    resid = y_true - y_pred
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return float(r2), rmse


def _estimate_dominant_freq(x: np.ndarray, y: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Compute FFT on evenly resampled signal to initialize sinusoid / damped oscillation frequency."""
    n_fft = max(256, int(2 ** np.ceil(np.log2(max(len(x) * 2, 256)))))
    x_uni = np.linspace(x[0], x[-1], n_fft)
    y_uni = np.interp(x_uni, x, y)
    y_detrend = y_uni - np.mean(y_uni)
    window = np.hanning(n_fft)
    spec = np.abs(np.fft.rfft(y_detrend * window)) * (2.0 / np.sum(window))
    dx = (x[-1] - x[0]) / max(n_fft - 1, 1)
    freqs = np.fft.rfftfreq(n_fft, d=max(dx, 1e-12))

    # Skip DC bin (index 0)
    if len(freqs) > 2:
        peak_idx = int(np.argmax(spec[1:]) + 1)
        f_dom = float(freqs[peak_idx])
    else:
        f_dom = 1.0 / max(x[-1] - x[0], 1e-6)
    return f_dom, freqs, spec


def fit_physical_curve(
    curve_key: str,
    x: np.ndarray,
    y: np.ndarray,
) -> Dict[str, Any]:
    """Fit the parametric physical equation for `curve_key` on normalized u in [0, 1], then map parameters back to physical x."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x0_min, x_span = float(x[0]), float(x[-1] - x[0])
    if x_span < 1e-12:
        x_span = 1.0
    u = (x - x0_min) / x_span
    y_min, y_max = float(np.min(y)), float(np.max(y))
    y_span = max(y_max - y_min, 1e-6)
    y_mean = float(np.mean(y))

    u_dense = np.linspace(0.0, 1.0, 400)
    x_dense = x0_min + u_dense * x_span

    extras: Dict[str, Any] = {}
    formula_str = ""
    phys_params: Dict[str, float] = {}

    try:
        if curve_key == "linear":
            coeffs = np.polyfit(x, y, 1)
            a, b = float(coeffs[0]), float(coeffs[1])
            y_hat = a * x + b
            y_dense = a * x_dense + b
            sign_b = "+" if b >= 0 else "-"
            formula_str = f"y = {a:.4g}·x {sign_b} {abs(b):.4g}"
            phys_params = {"斜率 a": a, "截距 b": b}

        elif curve_key == "exponential_decay":
            def f_exp(uu, A, tau_u, c):
                return A * np.exp(-uu / tau_u) + c

            c_init = float(np.median(y[-max(5, len(y) // 8):]))
            A_init = float(np.median(y[:max(5, len(y) // 10)]) - c_init)
            if abs(A_init) < 1e-4:
                A_init = y_span
            p0 = [A_init, 0.25, c_init]
            bounds = ([-10 * y_span, 0.015, y_min - 3 * y_span], [10 * y_span, 4.0, y_max + 3 * y_span])
            popt, _ = curve_fit(f_exp, u, y, p0=p0, bounds=bounds, maxfev=12000)
            A, tau_u, c = [float(v) for v in popt]
            y_hat = f_exp(u, A, tau_u, c)
            y_dense = f_exp(u_dense, A, tau_u, c)
            tau_phys = tau_u * x_span
            sign_c = "+" if c >= 0 else "-"
            formula_str = f"y = {A:.4g}·exp(-(x-{x0_min:.3g})/{tau_phys:.4g}) {sign_c} {abs(c):.4g}"
            phys_params = {"幅值 A": A, "时间常数 τ": tau_phys, "稳态值 c": c}
            extras = {"tau_x": x0_min + tau_phys, "asymptote": c}

        elif curve_key == "damped_oscillation":
            def f_damp(uu, A, alpha_u, f_u, phi, c):
                return A * np.exp(-alpha_u * uu) * np.cos(2.0 * np.pi * f_u * uu + phi) + c

            f_dom, freqs, spec = _estimate_dominant_freq(x, y)
            f_u_init = float(np.clip(f_dom * x_span, 0.8, 14.0))
            c_init = float(np.median(y[-max(5, len(y) // 6):]))
            A_init = float(max(np.max(np.abs(y - c_init)), 0.1 * y_span))

            best_popt = None
            best_loss = float("inf")
            for alpha_try in (1.5, 3.0, 5.0):
                for f_mul in (1.0, 0.9, 1.1):
                    p0 = [A_init, alpha_try, np.clip(f_u_init * f_mul, 0.5, 16.0), 0.0, c_init]
                    bounds = (
                        [0.05 * y_span, 0.1, 0.4, -2 * np.pi, y_min - y_span],
                        [5.0 * y_span, 15.0, 18.0, 2 * np.pi, y_max + y_span],
                    )
                    try:
                        popt, _ = curve_fit(f_damp, u, y, p0=p0, bounds=bounds, maxfev=12000)
                        pred = f_damp(u, *popt)
                        loss = float(np.mean((y - pred) ** 2))
                        if loss < best_loss:
                            best_loss = loss
                            best_popt = popt
                    except Exception:
                        continue

            if best_popt is None:
                raise RuntimeError("damped oscillation fit did not converge")

            A, alpha_u, f_u, phi, c = [float(v) for v in best_popt]
            y_hat = f_damp(u, A, alpha_u, f_u, phi, c)
            y_dense = f_damp(u_dense, A, alpha_u, f_u, phi, c)
            alpha_phys = alpha_u / x_span
            f_phys = f_u / x_span
            env_upper = c + A * np.exp(-alpha_u * u_dense)
            env_lower = c - A * np.exp(-alpha_u * u_dense)
            formula_str = f"y = {A:.3g}·exp(-{alpha_phys:.3g}·Δx)·cos(2π·{f_phys:.3g}·Δx+{phi:.2f})+{c:.3g}"
            phys_params = {"初始幅值 A": A, "衰减系数 α": alpha_phys, "振荡频率 f": f_phys, "稳态偏移 c": c}
            extras = {
                "env_upper": env_upper.tolist(),
                "env_lower": env_lower.tolist(),
                "fft_freqs": freqs.tolist(),
                "fft_spec": spec.tolist(),
            }

        elif curve_key == "periodic_sinusoid":
            def f_sin(uu, A, f_u, phi, c):
                return A * np.sin(2.0 * np.pi * f_u * uu + phi) + c

            f_dom, freqs, spec = _estimate_dominant_freq(x, y)
            f_u_init = float(np.clip(f_dom * x_span, 0.5, 16.0))
            A_init = float(0.5 * y_span)
            best_popt = None
            best_loss = float("inf")
            for f_mul in (1.0, 0.95, 1.05, 0.5, 2.0):
                for phi_try in (0.0, np.pi / 2, np.pi):
                    p0 = [A_init, np.clip(f_u_init * f_mul, 0.3, 20.0), phi_try, y_mean]
                    bounds = (
                        [0.05 * y_span, 0.2, -2 * np.pi, y_min - y_span],
                        [3.0 * y_span, 25.0, 2 * np.pi, y_max + y_span],
                    )
                    try:
                        popt, _ = curve_fit(f_sin, u, y, p0=p0, bounds=bounds, maxfev=10000)
                        pred = f_sin(u, *popt)
                        loss = float(np.mean((y - pred) ** 2))
                        if loss < best_loss:
                            best_loss = loss
                            best_popt = popt
                    except Exception:
                        continue

            if best_popt is None:
                raise RuntimeError("sinusoid fit did not converge")

            A, f_u, phi, c = [float(v) for v in best_popt]
            y_hat = f_sin(u, A, f_u, phi, c)
            y_dense = f_sin(u_dense, A, f_u, phi, c)
            f_phys = f_u / x_span
            formula_str = f"y = {A:.4g}·sin(2π·{f_phys:.4g}·Δx + {phi:.2f}) + {c:.3g}"
            phys_params = {"幅值 A": A, "主频 f": f_phys, "峰峰值 Vpp": 2.0 * abs(A), "直流偏移 c": c}
            extras = {
                "fft_freqs": freqs.tolist(),
                "fft_spec": spec.tolist(),
                "peak_freq": f_phys,
            }

        elif curve_key == "resonance_peak":
            def f_lorentz(uu, A, u0, gamma, c):
                return A / (1.0 + ((uu - u0) / gamma) ** 2) + c

            def f_gauss(uu, A, u0, sigma, c):
                return A * np.exp(-0.5 * ((uu - u0) / sigma) ** 2) + c

            # Determine whether upward peak or downward notch
            c_edge = float(0.5 * (np.median(y[:max(4, len(y) // 10)]) + np.median(y[-max(4, len(y) // 10):])))
            dev = y - c_edge
            peak_idx = int(np.argmax(np.abs(dev)))
            A_init = float(dev[peak_idx])
            u0_init = float(np.clip(u[peak_idx], 0.08, 0.92))
            bounds = (
                [-4.0 * y_span, 0.02, 0.015, y_min - 2 * y_span],
                [4.0 * y_span, 0.98, 0.55, y_max + 2 * y_span],
            )
            p0 = [A_init if abs(A_init) > 1e-4 else y_span, u0_init, 0.09, c_edge]

            cand = []
            for name, fn in (("Lorentzian", f_lorentz), ("Gaussian", f_gauss)):
                try:
                    popt, _ = curve_fit(fn, u, y, p0=p0, bounds=bounds, maxfev=12000)
                    pred = fn(u, *popt)
                    loss = float(np.mean((y - pred) ** 2))
                    cand.append((loss, name, fn, popt))
                except Exception:
                    continue
            if not cand:
                raise RuntimeError("resonance fit did not converge")
            cand.sort(key=lambda item: item[0])
            _, best_name, best_fn, popt = cand[0]
            A, u0, w_u, c = [float(v) for v in popt]
            y_hat = best_fn(u, A, u0, w_u, c)
            y_dense = best_fn(u_dense, A, u0, w_u, c)

            x0_phys = x0_min + u0 * x_span
            fwhm_phys = (2.0 * w_u if best_name == "Lorentzian" else 2.35482 * w_u) * x_span
            q_factor = abs(x0_phys) / max(fwhm_phys, 1e-9)
            if best_name == "Lorentzian":
                formula_str = f"y = {A:.3g}/[1+((x-{x0_phys:.4g})/{w_u*x_span:.3g})²] + {c:.3g}"
            else:
                formula_str = f"y = {A:.3g}·exp(-0.5·((x-{x0_phys:.4g})/{w_u*x_span:.3g})²) + {c:.3g}"
            phys_params = {
                "峰值幅值 A": A,
                "谐振中心 x0": x0_phys,
                "半高宽 FWHM": fwhm_phys,
                "品质因数 Q": q_factor,
                "基线 c": c,
            }
            extras = {
                "peak_model": best_name,
                "x0_phys": x0_phys,
                "y_peak": A + c,
                "half_height": 0.5 * A + c,
                "fwhm_left": x0_phys - 0.5 * fwhm_phys,
                "fwhm_right": x0_phys + 0.5 * fwhm_phys,
            }

        elif curve_key == "sigmoid_saturation":
            def f_sig(uu, L, k_u, u0, c):
                return L / (1.0 + np.exp(-np.clip(k_u * (uu - u0), -40.0, 40.0))) + c

            y_start = float(np.median(y[:max(4, len(y) // 10)]))
            y_end = float(np.median(y[-max(4, len(y) // 10):]))
            L_init = y_end - y_start
            if abs(L_init) < 1e-4:
                L_init = y_span
            p0 = [L_init, 12.0, 0.5, y_start]
            bounds = (
                [-4.0 * y_span, 1.0, 0.05, y_min - 2 * y_span],
                [4.0 * y_span, 60.0, 0.95, y_max + 2 * y_span],
            )
            popt, _ = curve_fit(f_sig, u, y, p0=p0, bounds=bounds, maxfev=12000)
            L, k_u, u0, c = [float(v) for v in popt]
            y_hat = f_sig(u, L, k_u, u0, c)
            y_dense = f_sig(u_dense, L, k_u, u0, c)
            x0_phys = x0_min + u0 * x_span
            k_phys = k_u / x_span
            formula_str = f"y = {L:.4g}/[1+exp(-{k_phys:.3g}·(x-{x0_phys:.4g}))] + {c:.3g}"
            phys_params = {
                "饱和跨度 L": L,
                "拐点中心 x0": x0_phys,
                "过渡斜率 k": k_phys,
                "下渐近线 c": c,
                "上渐近线 c+L": c + L,
            }
            extras = {
                "x0_phys": x0_phys,
                "y_mid": c + 0.5 * L,
                "low_asymp": c,
                "high_asymp": c + L,
            }
        else:
            raise ValueError(f"Unknown curve_key: {curve_key}")

        r2, rmse = _r2_rmse(y, y_hat)
        return {
            "success": True,
            "curve_key": curve_key,
            "formula": formula_str,
            "params": phys_params,
            "r2": r2,
            "rmse": rmse,
            "y_hat": y_hat,
            "x_dense": x_dense,
            "y_dense": y_dense,
            "extras": extras,
        }

    except Exception as exc:
        # Graceful fallback to cubic polynomial if nonlinear fit fails
        deg = min(3, max(1, len(x) - 1))
        coeffs = np.polyfit(x, y, deg)
        y_hat = np.polyval(coeffs, x)
        y_dense = np.polyval(coeffs, x_dense)
        r2, rmse = _r2_rmse(y, y_hat)
        return {
            "success": False,
            "error": str(exc),
            "curve_key": curve_key,
            "formula": f"多项式回退拟合 (deg={deg})",
            "params": {"回退说明": float(deg)},
            "r2": r2,
            "rmse": rmse,
            "y_hat": y_hat,
            "x_dense": x_dense,
            "y_dense": y_dense,
            "extras": {},
        }


def _refine_raw_anomaly_mask(
    x_raw: np.ndarray,
    y_raw: np.ndarray,
    x_grid: np.ndarray,
    grid_probs: np.ndarray,
    threshold: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map grid probabilities back to raw samples with local spike sharpening for arbitrary sample lengths."""
    raw_probs = map_grid_probs_to_raw(x_raw, x_grid, grid_probs)
    n = len(y_raw)
    if n < 9:
        return (raw_probs >= threshold), raw_probs

    # When raw length differs from 128, linear interpolation can blur a single spike onto immediate neighbors.
    # Combine CurveNet1D probability with a gentle local median residual guard to keep precision sharp.
    win = 7 if n >= 35 else 5
    y_med = median_filter(y_raw, size=win, mode="nearest")
    local_res = np.abs(y_raw - y_med)
    mad = float(np.median(local_res))
    scale = max(1.4826 * mad, 0.015 * float(np.ptp(y_raw)), 1e-9)
    z_local = local_res / scale

    # A point is flagged anomalous if:
    #   - CurveNet1D strongly predicts anomaly (>= threshold) AND local deviation is nontrivial (z >= 2.2), OR
    #   - CurveNet1D predicts moderate anomaly (>= 0.65 * threshold) AND extreme local glitch (z >= 5.0)
    mask = ((raw_probs >= threshold) & (z_local >= 2.2)) | ((raw_probs >= 0.65 * threshold) & (z_local >= 5.0))

    # Safety cap: never delete > 20% of an entire dataset automatically
    if mask.sum() > int(0.20 * n):
        top_k = max(1, int(0.20 * n))
        score = raw_probs * np.log1p(z_local)
        keep_idx = np.argsort(score)[-top_k:]
        new_mask = np.zeros(n, dtype=bool)
        new_mask[keep_idx] = True
        mask = new_mask

    return mask, raw_probs


def analyze_experiment_data(
    x: np.ndarray,
    y: np.ndarray,
    x_label: str = "X",
    y_label: str = "Y",
    title: str = "实验数据分析",
    override_curve_key: Optional[str] = None,
    clean_anomalies: bool = True,
    ckpt_path: Path = DEFAULT_CKPT,
) -> Dict[str, Any]:
    """Full ExpPlot-AI pipeline: CurveNet1D classification + anomaly detection + before/after fitting + diagnostics."""
    model, meta = load_curvenet(ckpt_path)
    device = meta["device"]
    seq_len = meta["seq_len"]
    anom_th = meta["anom_threshold"]

    feats, x_grid, y_grid, norm_stats = resample_and_extract_features(x, y, seq_len=seq_len)
    inp = torch.from_numpy(feats).unsqueeze(0).to(device)
    with torch.no_grad():
        cls_logits, anom_logits = model(inp)
        cls_probs = torch.softmax(cls_logits, dim=1).squeeze(0).cpu().numpy()
        grid_anom_probs = torch.sigmoid(anom_logits).squeeze(0).cpu().numpy()

    top_order = np.argsort(cls_probs)[::-1]
    pred_idx = int(top_order[0])
    second_idx = int(top_order[1])
    pred_spec = CURVE_BY_IDX[pred_idx]
    second_spec = CURVE_BY_IDX[second_idx]
    confidence = float(cls_probs[pred_idx])

    active_key = override_curve_key if (override_curve_key in CURVE_BY_KEY) else pred_spec.key

    anom_mask, raw_anom_probs = _refine_raw_anomaly_mask(x, y, x_grid, grid_anom_probs, threshold=anom_th)
    anom_indices = np.where(anom_mask)[0].tolist()
    n_total = len(x)
    n_anom = len(anom_indices)

    clean_mask = (~anom_mask) if (clean_anomalies and n_anom > 0 and (n_total - n_anom) >= 8) else np.ones(n_total, dtype=bool)

    # Top-2 Physics-Consistency Verification: when neural confidence < 0.90 and user did not override,
    # compare cleaned-data BIC of Top-1 vs Top-2 physical models to resolve subtle boundary ambiguities
    # (e.g., slow exponential decay vs linear, or gentle sigmoid vs linear).
    physics_reranked = False
    if override_curve_key is None and confidence < 0.90 and float(cls_probs[second_idx]) >= 0.05:
        x_eval, y_eval = x[clean_mask], y[clean_mask]
        k_dof = {
            "linear": 2, "exponential_decay": 3, "damped_oscillation": 5,
            "periodic_sinusoid": 4, "resonance_peak": 4, "sigmoid_saturation": 4,
        }
        f1 = fit_physical_curve(pred_spec.key, x_eval, y_eval)
        f2 = fit_physical_curve(second_spec.key, x_eval, y_eval)
        n_ev = max(len(x_eval), 1)
        bic1 = n_ev * np.log(max(f1["rmse"] ** 2, 1e-12)) + k_dof[pred_spec.key] * np.log(n_ev)
        bic2 = n_ev * np.log(max(f2["rmse"] ** 2, 1e-12)) + k_dof[second_spec.key] * np.log(n_ev)
        if f2["success"] and (bic2 + 6.0 < bic1):
            active_key = second_spec.key
            pred_spec = second_spec
            confidence = float(cls_probs[second_idx])
            physics_reranked = True

    active_spec = CURVE_BY_KEY[active_key]

    # Fit on raw data
    fit_raw = fit_physical_curve(active_key, x, y)

    # Fit on cleaned data (if anomalies exist and cleaning enabled)
    if clean_anomalies and n_anom > 0 and (n_total - n_anom) >= 8:
        fit_clean = fit_physical_curve(active_key, x[clean_mask], y[clean_mask])
        used_fit = fit_clean
        resid_clean = y[clean_mask] - fit_clean["y_hat"]
    else:
        fit_clean = fit_raw
        used_fit = fit_raw
        resid_clean = y - fit_raw["y_hat"]

    # Residual diagnostics (on clean points)
    resid_mean = float(np.mean(resid_clean))
    resid_std = float(np.std(resid_clean))
    # Durbin-Watson statistic for residual autocorrelation (~2.0 means white noise, <1.2 means systematic drift/mismatch)
    if len(resid_clean) > 3 and np.sum(resid_clean ** 2) > 1e-12:
        dw = float(np.sum(np.diff(resid_clean) ** 2) / np.sum(resid_clean ** 2))
    else:
        dw = 2.0

    y_clean_ptp = float(np.ptp(y[clean_mask])) if clean_mask.any() else float(np.ptp(y))
    snr_db = float(20.0 * np.log10(max(y_clean_ptp / (2.0 * np.sqrt(2.0)), 1e-9) / max(resid_std, 1e-9)))
    r2_gain = float(fit_clean["r2"] - fit_raw["r2"])

    needs_review_reasons: List[str] = []
    if confidence < 0.78:
        needs_review_reasons.append(f"模型分类置信度偏低（{confidence*100:.1f}%），建议人工核对是否属于「{second_spec.name_zh}」或复合波形")
    if used_fit["r2"] < 0.85:
        needs_review_reasons.append(f"拟合决定系数 R²={used_fit['r2']:.4f} 低于 0.85，可能存在强噪声、高次谐波或未建模物理项")
    if dw < 1.15:
        needs_review_reasons.append(f"残差 Durbin-Watson 统计量 DW={dw:.2f} 偏低，提示残差存在系统性趋势或基线漂移")

    return {
        "title": title,
        "x_label": x_label,
        "y_label": y_label,
        "n_points": n_total,
        "x_range": [float(x[0]), float(x[-1])],
        "y_range": [float(np.min(y)), float(np.max(y))],
        "prediction": {
            "curve_key": pred_spec.key,
            "curve_name_zh": pred_spec.name_zh,
            "curve_name_en": pred_spec.name_en,
            "confidence": confidence,
            "second_key": second_spec.key,
            "second_name_zh": second_spec.name_zh,
            "second_prob": float(cls_probs[second_idx]),
            "physics_reranked": bool(physics_reranked),
            "all_probs": {CURVE_BY_IDX[i].key: float(cls_probs[i]) for i in range(NUM_CLASSES)},
            "all_probs_zh": {CURVE_BY_IDX[i].name_zh: float(cls_probs[i]) for i in range(NUM_CLASSES)},
        },
        "active_curve": {
            "curve_key": active_spec.key,
            "curve_name_zh": active_spec.name_zh,
            "formula_plain": active_spec.formula_plain,
            "typical_labs": active_spec.typical_labs,
            "chart_strategy": active_spec.chart_strategy,
            "is_overridden": override_curve_key is not None and override_curve_key != pred_spec.key,
        },
        "anomalies": {
            "count": n_anom,
            "ratio": float(n_anom / max(n_total, 1)),
            "indices": anom_indices,
            "points": [
                {
                    "index": int(i),
                    "x": float(x[i]),
                    "y": float(y[i]),
                    "prob": float(raw_anom_probs[i]),
                }
                for i in anom_indices[:25]
            ],
            "mask": anom_mask,
            "raw_probs": raw_anom_probs,
            "clean_applied": bool(clean_anomalies and n_anom > 0),
        },
        "fit_raw": fit_raw,
        "fit_clean": fit_clean,
        "fit_active": used_fit,
        "diagnostics": {
            "r2_raw": float(fit_raw["r2"]),
            "rmse_raw": float(fit_raw["rmse"]),
            "r2_clean": float(fit_clean["r2"]),
            "rmse_clean": float(fit_clean["rmse"]),
            "r2_gain": r2_gain,
            "resid_mean": resid_mean,
            "resid_std": resid_std,
            "durbin_watson": dw,
            "snr_db": snr_db,
            "needs_review": len(needs_review_reasons) > 0,
            "review_reasons": needs_review_reasons,
        },
        "arrays": {
            "x": x,
            "y": y,
            "clean_mask": clean_mask,
            "resid_clean": resid_clean,
        },
    }
