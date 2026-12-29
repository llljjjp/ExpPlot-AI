"""Publication-grade automatic scientific plotting engine for ExpPlot-AI."""

import io
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _configure_style() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def render_analysis_figure(
    result: Dict[str, Any],
    save_path: Optional[Path] = None,
    dpi: int = 200,
) -> bytes:
    """Render a 2-panel scientific chart tailored to the recognized curve family and return PNG bytes."""
    _configure_style()

    x = result["arrays"]["x"]
    y = result["arrays"]["y"]
    clean_mask = result["arrays"]["clean_mask"]
    anom_mask = result["anomalies"]["mask"]
    fit_raw = result["fit_raw"]
    fit_active = result["fit_active"]
    diag = result["diagnostics"]
    curve_key = result["active_curve"]["curve_key"]
    curve_name = result["active_curve"]["curve_name_zh"]
    pred_conf = result["prediction"]["confidence"]

    fig = plt.figure(figsize=(9.4, 6.8), dpi=dpi)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 1, height_ratios=[2.35, 1.0], hspace=0.40, bottom=0.11, top=0.90)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # ---------- Top Panel: Main Data + Physical Fit + Special Annotations ----------
    ax1.scatter(
        x[clean_mask], y[clean_mask],
        s=24, color="#0F4C81", alpha=0.80, edgecolors="white", linewidths=0.45,
        label=f"有效实验数据 (n={int(clean_mask.sum())})", zorder=3,
    )

    if anom_mask.any():
        ax1.scatter(
            x[anom_mask], y[anom_mask],
            s=62, color="#DC2626", marker="X", edgecolors="#7F1D1D", linewidths=0.6,
            label=f"模型检出异常点 (n={int(anom_mask.sum())})", zorder=5,
        )
        # If cleaned, show raw fit as subtle gray dashed line for visual contrast
        if result["anomalies"]["clean_applied"]:
            ax1.plot(
                fit_raw["x_dense"], fit_raw["y_dense"],
                color="#94A3B8", ls="--", lw=1.4, alpha=0.85,
                label=f"清洗前拟合 (R²={diag['r2_raw']:.4f})", zorder=2,
            )

    # Active fitted curve & ±1.96σ residual band
    x_d = fit_active["x_dense"]
    y_d = fit_active["y_dense"]
    ax1.plot(
        x_d, y_d,
        color="#2563EB", lw=2.3,
        label=f"{curve_name}拟合 (R²={fit_active['r2']:.4f})", zorder=4,
    )
    band = 1.96 * diag["resid_std"]
    if band > 0:
        ax1.fill_between(
            x_d, y_d - band, y_d + band,
            color="#3B82F6", alpha=0.12, label="95% 拟合预测带", zorder=1,
        )

    # Curve-family specific physical annotations
    extras = fit_active.get("extras", {})
    if curve_key == "damped_oscillation" and "env_upper" in extras:
        ax1.plot(x_d, extras["env_upper"], color="#F59E0B", ls=":", lw=1.5, label="指数衰减包络线", zorder=3)
        ax1.plot(x_d, extras["env_lower"], color="#F59E0B", ls=":", lw=1.5, zorder=3)
    elif curve_key == "exponential_decay" and "asymptote" in extras:
        ax1.axhline(extras["asymptote"], color="#059669", ls=":", lw=1.3, alpha=0.85, label=f"稳态渐近线 ({extras['asymptote']:.3g})")
        tau_x = extras["tau_x"]
        if x[0] <= tau_x <= x[-1]:
            ax1.axvline(tau_x, color="#D97706", ls="-.", lw=1.3, alpha=0.85, label=f"特征时间 $x_0+\\tau$ ({tau_x:.3g})")
    elif curve_key == "resonance_peak" and "x0_phys" in extras:
        x0_p = extras["x0_phys"]
        ax1.axvline(x0_p, color="#059669", ls="-.", lw=1.4, alpha=0.85, label=f"谐振中心 $x_0$={x0_p:.4g}")
        fl, fr, hh = extras["fwhm_left"], extras["fwhm_right"], extras["half_height"]
        if x[0] <= fl and fr <= x[-1]:
            ax1.annotate(
                "", xy=(fr, hh), xytext=(fl, hh),
                arrowprops=dict(arrowstyle="<->", color="#D97706", lw=1.8),
            )
            ax1.text(
                x0_p, hh - 0.06 * float(np.ptp(y[clean_mask])), f"FWHM={fr-fl:.3g}",
                color="#B45309", fontsize=8.4, fontweight="bold", va="top", ha="center",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#FCD34D", alpha=0.92, lw=0.7),
            )
    elif curve_key == "sigmoid_saturation" and "x0_phys" in extras:
        ax1.axhline(extras["low_asymp"], color="#64748B", ls=":", lw=1.1, alpha=0.75)
        ax1.axhline(extras["high_asymp"], color="#64748B", ls=":", lw=1.1, alpha=0.75)
        ax1.scatter([extras["x0_phys"]], [extras["y_mid"]], color="#D97706", s=55, zorder=6, label=f"拐点 $x_0$={extras['x0_phys']:.4g}")

    # Title & subtitle badge
    title_str = result["title"]
    badge = f"CurveNet1D 识别：{curve_name}（置信度 {pred_conf*100:.1f}%）"
    if result["active_curve"]["is_overridden"]:
        badge += " [已人工切换]"
    ax1.set_title(f"{title_str}\n{badge}", fontsize=11.8, fontweight="bold", pad=8, color="#0F172A")
    ax1.set_xlabel(result["x_label"], fontsize=10)
    ax1.set_ylabel(result["y_label"], fontsize=10)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="best", fontsize=8.3, frameon=True, facecolor="white", framealpha=0.90)

    # Clean parameter callout banner anchored at figure bottom (zero overlap with ax2)
    param_items = [f"{k}={v:.4g}" for k, v in list(fit_active["params"].items())[:4]]
    info_line = f"拟合模型：{fit_active['formula']}   |   " + "，".join(param_items)
    fig.text(
        0.5, 0.018, info_line,
        ha="center", va="bottom",
        fontsize=8.3, color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#F1F5F9", edgecolor="#CBD5E1", lw=0.9),
    )

    # ---------- Bottom Panel: FFT Spectrum (for periodic) or Residuals (for others) ----------
    if curve_key == "periodic_sinusoid" and "fft_freqs" in extras:
        freqs = np.asarray(extras["fft_freqs"])
        spec = np.asarray(extras["fft_spec"])
        # Limit frequency axis to informative range (up to 4x dominant freq or Nyquist)
        f_peak = float(extras.get("peak_freq", 1.0))
        f_lim = min(float(freqs[-1]), max(f_peak * 4.5, float(freqs[-1]) * 0.35))
        f_mask = freqs <= f_lim
        ax2.fill_between(freqs[f_mask], 0, spec[f_mask], color="#0EA5E9", alpha=0.22)
        ax2.plot(freqs[f_mask], spec[f_mask], color="#0284C7", lw=1.6)
        ax2.axvline(f_peak, color="#DC2626", ls="--", lw=1.2, label=f"基波主频 $f_0$ = {f_peak:.4g}")
        ax2.set_title("FFT 频谱分析（自动识别周期信号并附加频域视图）", fontsize=10.2, fontweight="bold", color="#0F172A")
        ax2.set_xlabel(f"频率 (1 / {result['x_label']})", fontsize=9.5)
        ax2.set_ylabel("单边幅值谱", fontsize=9.5)
        ax2.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white")
    else:
        x_clean = x[clean_mask]
        resid_clean = result["arrays"]["resid_clean"]
        ax2.axhline(0.0, color="#334155", lw=1.1, ls="-")
        sigma2 = 2.0 * diag["resid_std"]
        ax2.axhline(sigma2, color="#94A3B8", lw=1.0, ls="--", label=f"±2σ 边界 (σ={diag['resid_std']:.3g})")
        ax2.axhline(-sigma2, color="#94A3B8", lw=1.0, ls="--")
        ax2.vlines(x_clean, 0.0, resid_clean, color="#64748B", alpha=0.45, lw=0.9)
        ax2.scatter(x_clean, resid_clean, s=16, color="#0F766E", alpha=0.85, zorder=3)
        ax2.set_title(
            f"拟合残差分布 (RMSE={fit_active['rmse']:.4g}, DW={diag['durbin_watson']:.2f}, SNR≈{diag['snr_db']:.1f} dB)",
            fontsize=10.0, fontweight="bold", color="#0F172A",
        )
        ax2.set_xlabel(result["x_label"], fontsize=9.5)
        ax2.set_ylabel("残差 (y - ŷ)", fontsize=9.5)
        ax2.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white")

    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_bytes(buf.getvalue())
    plt.close(fig)
    return buf.getvalue()
