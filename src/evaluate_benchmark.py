"""Generate 36 realistic EE/Physics lab CSV test datasets (+ 6 live demo samples) and benchmark ExpPlot-AI."""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.analyzer import analyze_experiment_data, fit_physical_curve, read_tabular_file, select_xy_columns
from src.curve_types import CURVE_BY_KEY, CURVE_SPECS
from src.plotter import render_analysis_figure


def _setup_font() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def _inject_anomalies(
    y: np.ndarray,
    rng: np.random.Generator,
    mode: str,
) -> Tuple[np.ndarray, List[int]]:
    """Inject realistic lab measurement anomalies according to scenario severity."""
    y_out = y.copy()
    n = len(y)
    span = max(float(np.ptp(y)), 1e-6)
    anom_idx: List[int] = []

    if mode == "none":
        return y_out, anom_idx

    if mode == "light":
        k = int(rng.integers(2, 4))
        locs = rng.choice(np.arange(4, n - 4), size=k, replace=False)
        for idx in locs:
            y_out[idx] += rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 1.1) * span
            anom_idx.append(int(idx))
    elif mode == "moderate":
        k = int(rng.integers(4, 7))
        locs = rng.choice(np.arange(4, n - 4), size=k, replace=False)
        for j, idx in enumerate(locs):
            if j == 0 and idx + 1 < n - 3:
                # 2-point sensor dropout
                y_out[idx:idx + 2] = np.min(y) - 0.55 * span
                anom_idx.extend([int(idx), int(idx + 1)])
            else:
                y_out[idx] += rng.choice([-1.0, 1.0]) * rng.uniform(0.55, 1.6) * span
                anom_idx.append(int(idx))
    elif mode == "heavy_burst":
        # Heavy EMI burst glitches + extreme 3x spikes (tough stress test)
        locs = rng.choice(np.arange(5, n - 6), size=5, replace=False)
        for j, idx in enumerate(locs):
            if j < 2:
                y_out[idx:idx + 3] += rng.choice([-1.0, 1.0]) * rng.uniform(0.8, 2.5, size=3) * span
                anom_idx.extend([int(idx), int(idx + 1), int(idx + 2)])
            else:
                y_out[idx] += rng.choice([-1.0, 1.0]) * rng.uniform(1.5, 3.2) * span
                anom_idx.append(int(idx))

    return y_out, sorted(set(anom_idx))


def build_benchmark_36() -> List[Dict[str, Any]]:
    """Create 36 realistic EE & physics experimental CSV files (28 standard/noisy/glitch + 8 hard stress tests)."""
    out_dir = ROOT / "data" / "benchmark_36"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261217)

    # 36 concrete scenarios (6 per curve family: 4-5 normal/noisy/glitch + 1-2 hard edge/stress scenarios)
    specs = [
        # --- 01-06: linear ---
        ("01_ohm_law_clean", "linear", "normal", "电流 I (mA)", "电压 U (V)", "欧姆定律伏安特性测试（标准）", 90, (0.0, 20.0), 0.012, "none", "clean"),
        ("02_hall_sensor_spike", "linear", "normal", "磁感应强度 B (mT)", "霍尔电压 Uh (mV)", "霍尔传感器线性标定（含接触尖峰）", 120, (-50.0, 50.0), 0.025, "light", "glitch"),
        ("03_strain_gauge_dropout", "linear", "normal", "载荷质量 m (g)", "桥路输出 Vout (mV)", "金属箔式应变片标定（含ADC掉线）", 140, (0.0, 500.0), 0.032, "moderate", "glitch"),
        ("04_thermocouple_noisy", "linear", "normal", "温差 ΔT (°C)", "热电势 E (mV)", "K型热电偶测温线性度（强白噪声）", 100, (20.0, 180.0), 0.065, "light", "noisy"),
        ("05_adc_calibration_burst", "linear", "hard", "输入电压 Vin (V)", "ADC码值 (LSB)", "12位ADC线性校准（强电磁突发干扰）", 160, (0.0, 3.3), 0.035, "heavy_burst", "stress"),
        ("06_resistor_weak_slope_hard", "linear", "hard", "电压 U (V)", "漏电流 I (nA)", "高阻材料弱斜率强噪声测量（超低SNR）", 75, (0.0, 10.0), 0.17, "light", "stress"),

        # --- 07-12: exponential_decay ---
        ("07_rc_discharge_clean", "exponential_decay", "normal", "时间 t (ms)", "电容电压 Vc (V)", "RC一阶电路零输入放电曲线", 130, (0.0, 25.0), 0.015, "none", "clean"),
        ("08_rc_charge_spike", "exponential_decay", "normal", "时间 t (ms)", "电容电压 Vc (V)", "RC一阶电路零状态充电（含示波器毛刺）", 150, (0.0, 30.0), 0.025, "moderate", "glitch"),
        ("09_rl_current_decay", "exponential_decay", "normal", "时间 t (μs)", "电感电流 iL (mA)", "RL电路续流衰减瞬态测试", 110, (0.0, 100.0), 0.030, "light", "glitch"),
        ("10_thermal_cooling_noisy", "exponential_decay", "normal", "时间 t (s)", "器件温升 ΔT (°C)", "功率MOSFET散热自然降温曲线", 120, (0.0, 180.0), 0.055, "light", "noisy"),
        ("11_rc_burst_emi", "exponential_decay", "hard", "时间 t (ms)", "电压 V (V)", "RC充放电强开关电源尖峰干扰", 180, (0.0, 20.0), 0.030, "heavy_burst", "stress"),
        ("12_exp_short_window_hard", "exponential_decay", "hard", "时间 t (s)", "光强 I (a.u.)", "极短时间窗慢衰减观测（近线性边界）", 80, (0.0, 5.0), 0.045, "none", "stress"),

        # --- 13-18: damped_oscillation ---
        ("13_rlc_step_clean", "damped_oscillation", "normal", "时间 t (ms)", "电容电压 Vc (V)", "RLC二阶欠阻尼阶跃响应", 180, (0.0, 10.0), 0.015, "none", "clean"),
        ("14_rlc_ringing_spike", "damped_oscillation", "normal", "时间 t (μs)", "输出电压 Vout (V)", "高速PCB传输线振铃（含探头毛刺）", 160, (0.0, 2.0), 0.025, "moderate", "glitch"),
        ("15_pid_overshoot_noisy", "damped_oscillation", "normal", "时间 t (s)", "电机转速 ω (rpm)", "直流电机PID控制超调响应", 140, (0.0, 4.0), 0.042, "light", "noisy"),
        ("16_pendulum_damped", "damped_oscillation", "normal", "时间 t (s)", "摆角 θ (deg)", "电磁阻尼单摆自由衰减振荡", 150, (0.0, 12.0), 0.030, "light", "glitch"),
        ("17_rlc_heavy_emi", "damped_oscillation", "hard", "时间 t (ms)", "电压 V (V)", "RLC阻尼振荡强脉冲干扰测试", 200, (0.0, 8.0), 0.035, "heavy_burst", "stress"),
        ("18_rlc_overdamped_edge_hard", "damped_oscillation", "hard", "时间 t (ms)", "电压 V (V)", "接近临界阻尼的强衰减振荡（仅0.7周期）", 100, (0.0, 5.0), 0.055, "none", "stress"),

        # --- 19-24: periodic_sinusoid ---
        ("19_ac_signal_clean", "periodic_sinusoid", "normal", "时间 t (ms)", "交流电压 U (V)", "函数发生器标准正弦信号采集", 160, (0.0, 20.0), 0.015, "none", "clean"),
        ("20_lpf_output_spike", "periodic_sinusoid", "normal", "时间 t (ms)", "滤波输出 Vout (V)", "有源低通滤波器输出波形（含毛刺）", 180, (0.0, 10.0), 0.025, "moderate", "glitch"),
        ("21_audio_tone_noisy", "periodic_sinusoid", "normal", "时间 t (ms)", "麦克风电压 (mV)", "1kHz单音驻极体采集（环境噪声）", 200, (0.0, 5.0), 0.065, "light", "noisy"),
        ("22_harmonic_distorted_sine", "periodic_sinusoid", "normal", "时间 t (ms)", "功放输出 (V)", "甲乙类功放含轻微二次谐波输出", 150, (0.0, 8.0), 0.028, "light", "glitch"),
        ("23_sine_burst_glitch", "periodic_sinusoid", "hard", "时间 t (ms)", "传感器电压 (V)", "工频50Hz采集含突发尖峰丢包", 220, (0.0, 80.0), 0.035, "heavy_burst", "stress"),
        ("24_sine_undersampled_hard", "periodic_sinusoid", "hard", "时间 t (ms)", "采样电压 (V)", "高频欠采样/稀疏点数正弦波（混叠边界）", 48, (0.0, 10.0), 0.060, "none", "stress"),

        # --- 25-30: resonance_peak ---
        ("25_rlc_resonance_clean", "resonance_peak", "normal", "频率 f (kHz)", "电流幅值 I (mA)", "RLC串联谐振幅频特性曲线", 140, (1.0, 25.0), 0.015, "none", "clean"),
        ("26_bandpass_filter_spike", "resonance_peak", "normal", "频率 f (kHz)", "增益 |H(f)| (V/V)", "二阶有源带通滤波器扫频（含跳点）", 160, (0.5, 15.0), 0.025, "moderate", "glitch"),
        ("27_optical_spectrum_noisy", "resonance_peak", "normal", "波长 λ (nm)", "相对光强 (a.u.)", "LED发光光谱峰值测试（高噪声）", 130, (420.0, 540.0), 0.055, "light", "noisy"),
        ("28_notch_filter_dip", "resonance_peak", "normal", "频率 f (Hz)", "输出幅值 (mV)", "50Hz双T陷波器衰减谷特性", 150, (20.0, 80.0), 0.022, "light", "glitch"),
        ("29_resonance_heavy_emi", "resonance_peak", "hard", "频率 f (MHz)", "S21幅度 (dB)", "射频LC谐振腔扫频（强毛刺干扰）", 180, (10.0, 30.0), 0.030, "heavy_burst", "stress"),
        ("30_double_peak_edge_hard", "resonance_peak", "hard", "频率 f (kHz)", "耦合输出 (mV)", "双耦合谐振回路偏心非对称峰（分布外边界）", 120, (5.0, 25.0), 0.045, "light", "stress"),

        # --- 31-36: sigmoid_saturation ---
        ("31_opamp_transfer_clean", "sigmoid_saturation", "normal", "输入电压 Vin (mV)", "输出电压 Vout (V)", "运算放大器非线性饱和传输特性", 130, (-100.0, 100.0), 0.015, "none", "clean"),
        ("32_photodiode_sat_spike", "sigmoid_saturation", "normal", "光照度 E (klx)", "光电流 Ip (μA)", "光电二极管饱和响应（含单点毛刺）", 140, (0.0, 50.0), 0.025, "moderate", "glitch"),
        ("33_mosfet_switch_noisy", "sigmoid_saturation", "normal", "栅源电压 Vgs (V)", "漏极电流 Id (mA)", "MOSFET导通阈值过渡特性", 120, (0.0, 6.0), 0.048, "light", "noisy"),
        ("34_cmos_inverter_vtc", "sigmoid_saturation", "normal", "输入电压 Vin (V)", "输出电压 Vout (V)", "CMOS反相器电压传输特性（下降S型）", 150, (0.0, 5.0), 0.020, "light", "glitch"),
        ("35_sigmoid_heavy_emi", "sigmoid_saturation", "hard", "控制电压 Vc (V)", "AGC增益 (dB)", "自动增益控制饱和曲线（突发毛刺）", 170, (0.0, 3.3), 0.032, "heavy_burst", "stress"),
        ("36_sigmoid_gentle_hard", "sigmoid_saturation", "hard", "偏置电压 Vb (V)", "输出响应 (V)", "极缓斜率窄窗饱和过渡（易与线性混淆）", 90, (0.0, 10.0), 0.075, "none", "stress"),
    ]

    metadata_list: List[Dict[str, Any]] = []
    for case_id, ctype, diff, xl, yl, title, n_pts, (x0, x1), noise_lvl, anom_mode, tag in specs:
        t = np.linspace(0.0, 1.0, n_pts)
        # Slight realistic sampling jitter
        t_j = np.clip(t + rng.uniform(-0.0012, 0.0012, size=n_pts), 0.0, 1.0)
        t_j[0], t_j[-1] = 0.0, 1.0
        t_j = np.sort(t_j)
        x = x0 + t_j * (x1 - x0)

        # Construct realistic physical curve for each case
        if case_id == "06_resistor_weak_slope_hard":
            y_clean = 0.55 * t_j + 0.2
        elif ctype == "linear":
            slope = rng.choice([1.0, -1.0]) * rng.uniform(1.8, 4.5)
            y_clean = slope * t_j + rng.uniform(0.2, 2.0)
        elif case_id == "12_exp_short_window_hard":
            # Very large tau (slow decay over short observation window -> nearly linear!)
            y_clean = 4.2 * np.exp(-t_j / 1.45) + 0.5
        elif ctype == "exponential_decay":
            if "charge" in case_id:
                y_clean = 5.0 * (1.0 - np.exp(-t_j / 0.22))
            else:
                y_clean = 4.8 * np.exp(-t_j / rng.uniform(0.18, 0.32)) + 0.35
        elif case_id == "18_rlc_overdamped_edge_hard":
            # Strong damping & only ~0.7 cycles -> genuinely tricky boundary between damped_osc and exp_decay!
            y_clean = 4.5 * np.exp(-5.8 * t_j) * np.cos(2.0 * np.pi * 0.72 * t_j + 0.2) + 1.0
        elif ctype == "damped_oscillation":
            y_clean = 3.8 * np.exp(-rng.uniform(2.0, 3.6) * t_j) * np.cos(2.0 * np.pi * rng.uniform(3.2, 5.5) * t_j + 0.3) + 1.2
        elif case_id == "24_sine_undersampled_hard":
            # High frequency relative to 48 points -> sparse/aliased edge case!
            y_clean = 2.5 * np.sin(2.0 * np.pi * 13.5 * t_j + 0.5) + 0.2
        elif ctype == "periodic_sinusoid":
            f_cyc = rng.uniform(2.8, 5.8)
            harm = 0.14 if "harmonic" in case_id else 0.0
            y_clean = 3.0 * np.sin(2.0 * np.pi * f_cyc * t_j + 0.4) + harm * 3.0 * np.sin(4.0 * np.pi * f_cyc * t_j) + 0.5
        elif case_id == "30_double_peak_edge_hard":
            # Dual coupled resonance peaks + tilted baseline (true OOD edge case!)
            y_clean = 3.2 / (1.0 + ((t_j - 0.38) / 0.075) ** 2) + 2.3 / (1.0 + ((t_j - 0.64) / 0.085) ** 2) + 1.2 * t_j + 0.4
        elif ctype == "resonance_peak":
            if "notch" in case_id:
                y_clean = 5.0 - 3.8 / (1.0 + ((t_j - 0.50) / 0.08) ** 2)
            else:
                y_clean = 4.6 / (1.0 + ((t_j - rng.uniform(0.38, 0.62)) / rng.uniform(0.075, 0.12)) ** 2) + 0.35
        elif case_id == "36_sigmoid_gentle_hard":
            # Very gentle slope over narrow window -> boundary between linear and sigmoid!
            y_clean = 4.0 / (1.0 + np.exp(-3.1 * (t_j - 0.52))) + 0.5
        elif ctype == "sigmoid_saturation":
            L = -4.6 if "inverter" in case_id else 4.6
            c0 = 4.8 if "inverter" in case_id else 0.2
            y_clean = L / (1.0 + np.exp(-rng.uniform(11.0, 18.0) * (t_j - rng.uniform(0.42, 0.58)))) + c0
        else:
            raise ValueError(ctype)

        span = max(float(np.ptp(y_clean)), 1e-6)
        y_noisy = y_clean + rng.normal(0.0, noise_lvl * span, size=n_pts)
        y_final, anom_indices = _inject_anomalies(y_noisy, rng, anom_mode)

        csv_path = out_dir / f"{case_id}.csv"
        df = pd.DataFrame({xl: np.round(x, 5), yl: np.round(y_final, 5)})
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")

        metadata_list.append({
            "case_id": case_id,
            "file": str(csv_path.relative_to(ROOT)),
            "true_curve": ctype,
            "true_curve_zh": CURVE_BY_KEY[ctype].name_zh,
            "difficulty": diff,
            "tag": tag,
            "title": title,
            "x_label": xl,
            "y_label": yl,
            "n_points": n_pts,
            "noise_level": noise_lvl,
            "anom_mode": anom_mode,
            "true_anom_indices": anom_indices,
        })

    (out_dir / "ground_truth.json").write_text(
        json.dumps(metadata_list, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Copy 6 representative datasets to data/samples/ for instant 1-click live Web UI demo
    samples_dir = ROOT / "data" / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    demo_ids = [
        "02_hall_sensor_spike",
        "08_rc_charge_spike",
        "14_rlc_ringing_spike",
        "20_lpf_output_spike",
        "26_bandpass_filter_spike",
        "32_photodiode_sat_spike",
    ]
    sample_manifest = []
    for meta in metadata_list:
        if meta["case_id"] in demo_ids:
            src_f = ROOT / meta["file"]
            dst_f = samples_dir / src_f.name
            dst_f.write_bytes(src_f.read_bytes())
            sample_manifest.append({
                "id": meta["case_id"],
                "filename": dst_f.name,
                "title": meta["title"],
                "curve_zh": meta["true_curve_zh"],
                "x_label": meta["x_label"],
                "y_label": meta["y_label"],
            })
    (samples_dir / "manifest.json").write_text(
        json.dumps(sample_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metadata_list


def traditional_heuristic_baseline(x: np.ndarray, y: np.ndarray) -> str:
    """Traditional blind-fitting baseline: tries fitting all 6 models on raw data and picks highest AIC-adjusted R²."""
    best_key = "linear"
    best_score = -1e9
    n = len(x)
    # Parameter counts for AIC-like complexity penalty
    k_map = {
        "linear": 2,
        "exponential_decay": 3,
        "damped_oscillation": 5,
        "periodic_sinusoid": 4,
        "resonance_peak": 4,
        "sigmoid_saturation": 4,
    }
    for spec in CURVE_SPECS:
        res = fit_physical_curve(spec.key, x, y)
        if not res["success"]:
            continue
        k = k_map[spec.key]
        # Adjusted R² penalty
        adj_r2 = 1.0 - (1.0 - res["r2"]) * (n - 1) / max(n - k - 1, 1) - 0.008 * k
        if adj_r2 > best_score:
            best_score = adj_r2
            best_key = spec.key
    return best_key


def plot_benchmark_comparison(summary: Dict[str, Any], rows: List[Dict[str, Any]], fig_dir: Path) -> None:
    _setup_font()

    # Figure 3: System Comparison (CurveNet1D vs Traditional Heuristic Baseline + Cleaning R2 Gain)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5), dpi=220)
    fig.patch.set_facecolor("white")

    # Left: Bar chart comparing classification accuracy across subsets
    ax = axes[0]
    cats = ["全部 36 条测试集", "常规/噪声/毛刺 (24条)", "高难边界压测 (12条)"]
    cn_vals = [
        summary["curvenet_acc_all"] * 100,
        summary["curvenet_acc_normal"] * 100,
        summary["curvenet_acc_hard"] * 100,
    ]
    bl_vals = [
        summary["baseline_acc_all"] * 100,
        summary["baseline_acc_normal"] * 100,
        summary["baseline_acc_hard"] * 100,
    ]
    xpos = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(xpos - w / 2, cn_vals, width=w, label="ExpPlot-AI (CurveNet1D)", color="#1D4ED8", edgecolor="white")
    b2 = ax.bar(xpos + w / 2, bl_vals, width=w, label="传统穷举拟合基线 (无清洗)", color="#94A3B8", edgecolor="white")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    ax.set_xticks(xpos)
    ax.set_xticklabels(cats, fontsize=9.3)
    ax.set_ylim(0, 112)
    ax.set_ylabel("曲线类型识别准确率 (%)", fontsize=10.2)
    ax.set_title("36 条工科实验测试集识别准确率对比", fontsize=11.8, fontweight="bold", pad=10)
    ax.legend(frameon=True, facecolor="white", fontsize=9.0, loc="lower left")
    ax.grid(axis="y", linestyle=":", alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Right: Before vs After anomaly cleaning R² improvement on glitch-corrupted datasets
    ax2 = axes[1]
    glitch_rows = [r for r in rows if r["anom_mode"] != "none" and r["curvenet_correct"]]
    r2_raw = [max(0.0, r["r2_raw"]) for r in glitch_rows]
    r2_clean = [max(0.0, r["r2_clean"]) for r in glitch_rows]
    idx = np.arange(len(glitch_rows))
    ax2.plot(idx, r2_raw, marker="o", ms=5, color="#DC2626", lw=1.6, ls="--", alpha=0.85, label=f"清洗前拟合 R² (均值 {np.mean(r2_raw):.3f})")
    ax2.plot(idx, r2_clean, marker="s", ms=5, color="#059669", lw=2.0, label=f"CurveNet1D 清洗后 R² (均值 {np.mean(r2_clean):.3f})")
    ax2.fill_between(idx, r2_raw, r2_clean, color="#10B981", alpha=0.14)
    ax2.set_title(f"含异常毛刺测试集清洗前后拟合 R² 对比 (n={len(glitch_rows)})", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_xlabel("含异常干扰的实验数据集序号", fontsize=10)
    ax2.set_ylabel("决定系数 R²", fontsize=10.2)
    ax2.set_ylim(max(0.0, min(r2_raw) - 0.1), 1.04)
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(frameon=True, facecolor="white", fontsize=8.8, loc="lower right")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.6)
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_dir / "fig3_benchmark36_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    print("[Benchmark] Generating 36 realistic EE/Physics lab test CSVs...")
    meta_list = build_benchmark_36()
    fig_dir = ROOT / "outputs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    all_anom_true, all_anom_pred = [], []

    showcase_ids = {
        "08_rc_charge_spike": "fig4_demo_rc_charge.png",
        "14_rlc_ringing_spike": "fig5_demo_rlc_damped.png",
        "26_bandpass_filter_spike": "fig6_demo_bandpass_resonance.png",
        "20_lpf_output_spike": "fig7_demo_sinusoid_fft.png",
    }

    for meta in meta_list:
        csv_path = ROOT / meta["file"]
        df = read_tabular_file(csv_path)
        xl, yl, x, y = select_xy_columns(df)

        res = analyze_experiment_data(
            x, y, x_label=xl, y_label=yl, title=meta["title"], clean_anomalies=True
        )
        pred_key = res["prediction"]["curve_key"]
        bl_key = traditional_heuristic_baseline(x, y)

        # Point-wise anomaly evaluation against ground truth indices
        n_pts = len(x)
        y_true_anom = np.zeros(n_pts, dtype=np.int32)
        for idx_a in meta["true_anom_indices"]:
            if 0 <= idx_a < n_pts:
                y_true_anom[idx_a] = 1
        y_pred_anom = res["anomalies"]["mask"].astype(np.int32)
        all_anom_true.append(y_true_anom)
        all_anom_pred.append(y_pred_anom)

        tp = int(((y_true_anom == 1) & (y_pred_anom == 1)).sum())
        fp = int(((y_true_anom == 0) & (y_pred_anom == 1)).sum())
        fn = int(((y_true_anom == 1) & (y_pred_anom == 0)).sum())

        row = {
            "case_id": meta["case_id"],
            "title": meta["title"],
            "difficulty": meta["difficulty"],
            "tag": meta["tag"],
            "anom_mode": meta["anom_mode"],
            "n_points": n_pts,
            "true_curve": meta["true_curve"],
            "true_curve_zh": meta["true_curve_zh"],
            "curvenet_pred": pred_key,
            "curvenet_pred_zh": res["prediction"]["curve_name_zh"],
            "confidence": round(res["prediction"]["confidence"], 4),
            "curvenet_correct": bool(pred_key == meta["true_curve"]),
            "baseline_pred": bl_key,
            "baseline_correct": bool(bl_key == meta["true_curve"]),
            "true_anom_cnt": int(y_true_anom.sum()),
            "pred_anom_cnt": int(y_pred_anom.sum()),
            "anom_tp": tp,
            "anom_fp": fp,
            "anom_fn": fn,
            "r2_raw": round(res["diagnostics"]["r2_raw"], 4),
            "r2_clean": round(res["diagnostics"]["r2_clean"], 4),
            "r2_gain": round(res["diagnostics"]["r2_gain"], 4),
            "needs_review": bool(res["diagnostics"]["needs_review"]),
        }
        rows.append(row)

        if meta["case_id"] in showcase_ids:
            render_analysis_figure(res, save_path=fig_dir / showcase_ids[meta["case_id"]], dpi=210)

    # Save failure case plot(s) if any exist for honest report error analysis
    failures = [r for r in rows if not r["curvenet_correct"]]
    for fail in failures[:2]:
        meta_f = next(m for m in meta_list if m["case_id"] == fail["case_id"])
        df_f = read_tabular_file(ROOT / meta_f["file"])
        xl, yl, xf, yf = select_xy_columns(df_f)
        res_f = analyze_experiment_data(xf, yf, x_label=xl, y_label=yl, title=f"[边界错例] {meta_f['title']}", clean_anomalies=True)
        render_analysis_figure(res_f, save_path=fig_dir / f"fig_fail_{fail['case_id']}.png", dpi=200)

    # Aggregate statistics
    yt_all = np.concatenate(all_anom_true)
    yp_all = np.concatenate(all_anom_pred)
    ap, ar, af1, _ = precision_recall_fscore_support(yt_all, yp_all, average="binary", zero_division=0)

    normal_rows = [r for r in rows if r["difficulty"] == "normal"]
    hard_rows = [r for r in rows if r["difficulty"] == "hard"]
    glitch_correct = [r for r in rows if r["anom_mode"] != "none" and r["curvenet_correct"]]

    summary = {
        "total_cases": len(rows),
        "normal_cases": len(normal_rows),
        "hard_cases": len(hard_rows),
        "curvenet_correct_all": sum(r["curvenet_correct"] for r in rows),
        "curvenet_acc_all": round(sum(r["curvenet_correct"] for r in rows) / len(rows), 4),
        "curvenet_acc_normal": round(sum(r["curvenet_correct"] for r in normal_rows) / len(normal_rows), 4),
        "curvenet_acc_hard": round(sum(r["curvenet_correct"] for r in hard_rows) / len(hard_rows), 4),
        "baseline_correct_all": sum(r["baseline_correct"] for r in rows),
        "baseline_acc_all": round(sum(r["baseline_correct"] for r in rows) / len(rows), 4),
        "baseline_acc_normal": round(sum(r["baseline_correct"] for r in normal_rows) / len(normal_rows), 4),
        "baseline_acc_hard": round(sum(r["baseline_correct"] for r in hard_rows) / len(hard_rows), 4),
        "anomaly_precision": round(float(ap), 4),
        "anomaly_recall": round(float(ar), 4),
        "anomaly_f1": round(float(af1), 4),
        "total_true_anomalies": int(yt_all.sum()),
        "total_pred_anomalies": int(yp_all.sum()),
        "mean_r2_raw_glitch": round(float(np.mean([r["r2_raw"] for r in glitch_correct])), 4),
        "mean_r2_clean_glitch": round(float(np.mean([r["r2_clean"] for r in glitch_correct])), 4),
        "mean_r2_gain_glitch": round(float(np.mean([r["r2_gain"] for r in glitch_correct])), 4),
        "failures": failures,
    }

    pd.DataFrame(rows).to_csv(ROOT / "outputs" / "benchmark_36_results.csv", index=False, encoding="utf-8-sig")
    (ROOT / "outputs" / "benchmark_36_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_benchmark_comparison(summary, rows, fig_dir)

    print("\n================ 36-CASE BENCHMARK SUMMARY ================")
    print(f"CurveNet1D Accuracy : {summary['curvenet_correct_all']}/36 ({summary['curvenet_acc_all']*100:.2f}%) "
          f"[Normal: {summary['curvenet_acc_normal']*100:.1f}%, Hard: {summary['curvenet_acc_hard']*100:.1f}%]")
    print(f"Heuristic Baseline  : {summary['baseline_correct_all']}/36 ({summary['baseline_acc_all']*100:.2f}%) "
          f"[Normal: {summary['baseline_acc_normal']*100:.1f}%, Hard: {summary['baseline_acc_hard']*100:.1f}%]")
    print(f"Anomaly Detection   : P={summary['anomaly_precision']*100:.2f}%, R={summary['anomaly_recall']*100:.2f}%, F1={summary['anomaly_f1']*100:.2f}%")
    print(f"Glitch Fit R² Gain  : {summary['mean_r2_raw_glitch']:.4f} -> {summary['mean_r2_clean_glitch']:.4f} (+{summary['mean_r2_gain_glitch']:.4f})")
    print(f"Failures ({len(failures)}):")
    for f in failures:
        print(f"  - {f['case_id']}: true={f['true_curve_zh']}, pred={f['curvenet_pred_zh']} (conf={f['confidence']*100:.1f}%, review_flag={f['needs_review']})")


if __name__ == "__main__":
    main()
