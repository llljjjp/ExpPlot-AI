"""Generate 240 realistic EE/Physics lab CSV test datasets (+ 6 live demo samples) and benchmark ExpPlot-AI."""

import json
import sys
import time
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
            y_out[idx] += rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 1.15) * span
            anom_idx.append(int(idx))
    elif mode == "moderate":
        k = int(rng.integers(4, 7))
        locs = rng.choice(np.arange(4, n - 4), size=k, replace=False)
        for j, idx in enumerate(locs):
            if j == 0 and idx + 1 < n - 3:
                y_out[idx:idx + 2] = np.min(y) - 0.55 * span
                anom_idx.extend([int(idx), int(idx + 1)])
            else:
                y_out[idx] += rng.choice([-1.0, 1.0]) * rng.uniform(0.55, 1.6) * span
                anom_idx.append(int(idx))
    elif mode == "heavy_burst":
        locs = rng.choice(np.arange(5, n - 6), size=5, replace=False)
        for j, idx in enumerate(locs):
            if j < 2:
                y_out[idx:idx + 3] += rng.choice([-1.0, 1.0]) * rng.uniform(0.8, 2.5, size=3) * span
                anom_idx.extend([int(idx), int(idx + 1), int(idx + 2)])
            else:
                y_out[idx] += rng.choice([-1.0, 1.0]) * rng.uniform(1.5, 3.2) * span
                anom_idx.append(int(idx))

    return y_out, sorted(set(anom_idx))


# Rich catalog of real EE & physics lab templates per curve family
LAB_TEMPLATES: Dict[str, List[Tuple[str, str, str, Tuple[float, float]]]] = {
    "linear": [
        ("电流 I (mA)", "电压 U (V)", "欧姆定律伏安特性测试", (0.0, 20.0)),
        ("磁感应强度 B (mT)", "霍尔电压 Uh (mV)", "霍尔传感器线性标定", (-50.0, 50.0)),
        ("载荷质量 m (g)", "桥路输出 Vout (mV)", "金属箔式应变片标定", (0.0, 500.0)),
        ("温差 ΔT (°C)", "热电势 E (mV)", "K型热电偶测温线性度", (20.0, 180.0)),
        ("输入电压 Vin (V)", "ADC码值 (LSB)", "12位ADC线性校准", (0.0, 3.3)),
        ("位移 x (mm)", "差分电压 Vd (V)", "LVDT位移传感器线性度", (-10.0, 10.0)),
    ],
    "exponential_decay": [
        ("时间 t (ms)", "电容电压 Vc (V)", "RC一阶电路零输入放电", (0.0, 25.0)),
        ("时间 t (ms)", "电容电压 Vc (V)", "RC一阶电路零状态充电", (0.0, 30.0)),
        ("时间 t (μs)", "电感电流 iL (mA)", "RL电路续流衰减瞬态", (0.0, 100.0)),
        ("时间 t (s)", "器件温升 ΔT (°C)", "功率MOSFET自然降温", (0.0, 180.0)),
        ("时间 t (ns)", "荧光强度 I (a.u.)", "光电荧光寿命衰减测量", (0.0, 50.0)),
        ("时间 t (ms)", "电源纹波包络 (mV)", "开关电源关断储能泄放", (0.0, 40.0)),
    ],
    "damped_oscillation": [
        ("时间 t (ms)", "电容电压 Vc (V)", "RLC二阶欠阻尼阶跃响应", (0.0, 10.0)),
        ("时间 t (μs)", "输出电压 Vout (V)", "高速PCB传输线振铃测试", (0.0, 2.0)),
        ("时间 t (s)", "电机转速 ω (rpm)", "直流电机PID控制超调响应", (0.0, 4.0)),
        ("时间 t (s)", "摆角 θ (deg)", "电磁阻尼单摆自由振荡", (0.0, 12.0)),
        ("时间 t (ms)", "加速度 a (m/s²)", "MEMS加速度计冲击阻尼响应", (0.0, 15.0)),
        ("时间 t (μs)", "栅极电压 Vgs (V)", "MOSFET开关寄生电感振铃", (0.0, 1.5)),
    ],
    "periodic_sinusoid": [
        ("时间 t (ms)", "交流电压 U (V)", "函数发生器标准正弦采集", (0.0, 20.0)),
        ("时间 t (ms)", "滤波输出 Vout (V)", "有源低通滤波器输出波形", (0.0, 10.0)),
        ("时间 t (ms)", "麦克风电压 (mV)", "1kHz单音驻极体声学采集", (0.0, 5.0)),
        ("时间 t (ms)", "功放输出 (V)", "甲乙类功放单频正弦输出", (0.0, 8.0)),
        ("时间 t (ms)", "传感器电压 (V)", "工频50Hz交流信号采集", (0.0, 80.0)),
        ("时间 t (μs)", "载波信号 Vc (V)", "高频LC正弦振荡器输出", (0.0, 25.0)),
    ],
    "resonance_peak": [
        ("频率 f (kHz)", "电流幅值 I (mA)", "RLC串联谐振幅频特性", (1.0, 25.0)),
        ("频率 f (kHz)", "增益 |H(f)| (V/V)", "二阶有源带通滤波器扫频", (0.5, 15.0)),
        ("波长 λ (nm)", "相对光强 (a.u.)", "LED发光光谱峰值测试", (420.0, 540.0)),
        ("频率 f (Hz)", "输出幅值 (mV)", "50Hz双T陷波器衰减谷特性", (20.0, 80.0)),
        ("频率 f (MHz)", "S21幅度 (dB)", "射频LC谐振腔扫频测试", (10.0, 30.0)),
        ("频率 f (kHz)", "压电电流 (mA)", "超声波换能器阻抗谐振峰", (32.0, 48.0)),
    ],
    "sigmoid_saturation": [
        ("输入电压 Vin (mV)", "输出电压 Vout (V)", "运算放大器饱和传输特性", (-100.0, 100.0)),
        ("光照度 E (klx)", "光电流 Ip (μA)", "光电二极管饱和响应曲线", (0.0, 50.0)),
        ("栅源电压 Vgs (V)", "漏极电流 Id (mA)", "MOSFET导通阈值过渡特性", (0.0, 6.0)),
        ("输入电压 Vin (V)", "输出电压 Vout (V)", "CMOS反相器电压传输特性", (0.0, 5.0)),
        ("控制电压 Vc (V)", "AGC增益 (dB)", "自动增益控制饱和特性", (0.0, 3.3)),
        ("磁场强度 H (Oe)", "磁阻输出 (mV)", "巨磁阻传感器饱和响应", (-40.0, 40.0)),
    ],
}


def _synth_case_curve(
    ctype: str,
    t_j: np.ndarray,
    sub_kind: str,
    rng: np.random.Generator,
    is_charging: bool = False,
    is_notch: bool = False,
    is_inverter: bool = False,
) -> np.ndarray:
    if ctype == "linear":
        if sub_kind == "weak_snr":
            return 0.65 * t_j + 0.25
        slope = rng.choice([-1.0, 1.0]) * rng.uniform(1.5, 4.8)
        return slope * t_j + rng.uniform(-1.0, 2.5)

    if ctype == "exponential_decay":
        if sub_kind == "boundary_slow":
            return 4.2 * np.exp(-t_j / rng.uniform(1.05, 1.45)) + 0.4
        tau = rng.uniform(0.14, 0.42)
        if is_charging or rng.random() < 0.35:
            return rng.uniform(3.5, 6.0) * (1.0 - np.exp(-t_j / tau)) + rng.uniform(0.0, 0.4)
        return rng.uniform(3.5, 6.0) * np.exp(-t_j / tau) + rng.uniform(0.1, 0.8)

    if ctype == "damped_oscillation":
        if sub_kind == "boundary_overdamp":
            return 4.5 * np.exp(-rng.uniform(4.8, 6.0) * t_j) * np.cos(2.0 * np.pi * rng.uniform(0.75, 1.05) * t_j + 0.2) + 1.0
        amp = rng.uniform(2.5, 4.8)
        alpha = rng.uniform(1.6, 4.2)
        freq = rng.uniform(2.4, 6.4)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        return amp * np.exp(-alpha * t_j) * np.cos(2.0 * np.pi * freq * t_j + phase) + rng.uniform(-0.8, 1.5)

    if ctype == "periodic_sinusoid":
        if sub_kind == "boundary_sparse":
            return 2.6 * np.sin(2.0 * np.pi * rng.uniform(9.5, 12.5) * t_j + 0.4) + 0.2
        f_cyc = rng.uniform(2.0, 7.5)
        amp = rng.uniform(2.0, 4.2)
        harm = rng.uniform(0.0, 0.12) * amp if rng.random() < 0.30 else 0.0
        phase = rng.uniform(0.0, 2.0 * np.pi)
        return amp * np.sin(2.0 * np.pi * f_cyc * t_j + phase) + harm * np.sin(4.0 * np.pi * f_cyc * t_j) + rng.uniform(-0.8, 0.8)

    if ctype == "resonance_peak":
        if sub_kind == "boundary_double_peak":
            # Genuine OOD dual coupled resonance peak + tilted baseline
            return (
                3.2 / (1.0 + ((t_j - 0.37) / 0.075) ** 2)
                + 2.3 / (1.0 + ((t_j - 0.65) / 0.085) ** 2)
                + 1.1 * t_j
                + 0.4
            )
        x0 = rng.uniform(0.28, 0.72)
        gamma = rng.uniform(0.06, 0.14)
        amp = rng.uniform(3.2, 5.2)
        if is_notch:
            return 5.2 - amp / (1.0 + ((t_j - x0) / gamma) ** 2)
        if rng.random() < 0.68:
            return amp / (1.0 + ((t_j - x0) / gamma) ** 2) + rng.uniform(0.1, 0.6)
        return amp * np.exp(-0.5 * ((t_j - x0) / gamma) ** 2) + rng.uniform(0.1, 0.6)

    if ctype == "sigmoid_saturation":
        if sub_kind == "boundary_gentle":
            return 4.0 / (1.0 + np.exp(-rng.uniform(3.0, 4.2) * (t_j - 0.50))) + 0.5
        L = rng.uniform(3.5, 5.2)
        k = rng.uniform(9.0, 22.0)
        x0 = rng.uniform(0.30, 0.70)
        if is_inverter or rng.random() < 0.35:
            return -L / (1.0 + np.exp(-k * (t_j - x0))) + (L + 0.3)
        return L / (1.0 + np.exp(-k * (t_j - x0))) + rng.uniform(0.1, 0.5)

    raise ValueError(ctype)


def build_benchmark_240() -> List[Dict[str, Any]]:
    """Create 240 realistic EE/Physics lab CSV files (6 classes x 40 scenarios: 180 normal + 60 hard stress)."""
    out_dir = ROOT / "data" / "benchmark_240"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.csv"):
        old.unlink()

    rng = np.random.default_rng(20261231)
    metadata_list: List[Dict[str, Any]] = []
    case_idx = 0

    # Per-class 40-case blueprint:
    # 30 normal cases: 6 clean + 8 light_spike + 8 moderate_glitch + 8 noisy_glitch
    # 10 hard cases:   4 heavy_burst + 3 high_noise_glitch + 3 boundary/OOD
    per_class_plan = (
        [("normal", "clean", "none", (0.010, 0.022), "std")] * 6
        + [("normal", "glitch", "light", (0.018, 0.035), "std")] * 8
        + [("normal", "glitch", "moderate", (0.020, 0.040), "std")] * 8
        + [("normal", "noisy", "light", (0.045, 0.075), "std")] * 8
        + [("hard", "stress_burst", "heavy_burst", (0.025, 0.045), "std")] * 4
        + [("hard", "stress_noise", "light", (0.11, 0.165), "weak_snr")] * 3
        + [("hard", "stress_boundary", "none", (0.035, 0.065), "boundary")] * 3
    )
    assert len(per_class_plan) == 40

    boundary_map = {
        "linear": "weak_snr",
        "exponential_decay": "boundary_slow",
        "damped_oscillation": "boundary_overdamp",
        "periodic_sinusoid": "boundary_sparse",
        "resonance_peak": "boundary_double_peak",
        "sigmoid_saturation": "boundary_gentle",
    }
    tag_zh = {
        "clean": "标准测量",
        "glitch": "含探头毛刺",
        "noisy": "强噪声环境",
        "stress_burst": "强EMI突发干扰",
        "stress_noise": "超低SNR强噪声",
        "stress_boundary": "边界/分布外压测",
    }

    for spec in CURVE_SPECS:
        ctype = spec.key
        templates = LAB_TEMPLATES[ctype]
        for local_i, (diff, tag, anom_mode, noise_rng, sub_kind_raw) in enumerate(per_class_plan):
            case_idx += 1
            xl, yl, base_title, (x0, x1) = templates[local_i % len(templates)]
            sub_kind = boundary_map[ctype] if sub_kind_raw == "boundary" else sub_kind_raw

            # Sample length: sparse for undersampled sine boundary, realistic 75..220 otherwise
            if sub_kind == "boundary_sparse":
                n_pts = int(rng.integers(48, 66))
            else:
                n_pts = int(rng.integers(75, 220))

            t = np.linspace(0.0, 1.0, n_pts)
            t_j = np.clip(t + rng.uniform(-0.0012, 0.0012, size=n_pts), 0.0, 1.0)
            t_j[0], t_j[-1] = 0.0, 1.0
            t_j = np.sort(t_j)
            x = x0 + t_j * (x1 - x0)

            y_clean = _synth_case_curve(
                ctype,
                t_j,
                sub_kind,
                rng,
                is_charging=("充电" in base_title),
                is_notch=("陷波" in base_title),
                is_inverter=("反相器" in base_title),
            )
            span = max(float(np.ptp(y_clean)), 1e-6)
            noise_lvl = float(rng.uniform(*noise_rng))
            y_noisy = y_clean + rng.normal(0.0, noise_lvl * span, size=n_pts)
            y_final, anom_indices = _inject_anomalies(y_noisy, rng, anom_mode)

            case_id = f"{case_idx:03d}_{ctype}_{tag}_{local_i+1:02d}"
            title = f"{base_title}（{tag_zh[tag]} #{local_i+1}）"
            csv_path = out_dir / f"{case_id}.csv"
            df = pd.DataFrame({xl: np.round(x, 5), yl: np.round(y_final, 5)})
            df.to_csv(csv_path, index=False, encoding="utf-8-sig")

            metadata_list.append({
                "case_id": case_id,
                "file": str(csv_path.relative_to(ROOT)),
                "true_curve": ctype,
                "true_curve_zh": spec.name_zh,
                "difficulty": diff,
                "tag": tag,
                "sub_kind": sub_kind,
                "title": title,
                "x_label": xl,
                "y_label": yl,
                "n_points": n_pts,
                "noise_level": round(noise_lvl, 4),
                "anom_mode": anom_mode,
                "true_anom_indices": anom_indices,
            })

    (out_dir / "ground_truth.json").write_text(
        json.dumps(metadata_list, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metadata_list


def traditional_heuristic_baseline(x: np.ndarray, y: np.ndarray) -> str:
    """Traditional blind-fitting baseline: tries all 6 physical equations on raw data, picks highest adjusted R²."""
    best_key = "linear"
    best_score = -1e9
    n = len(x)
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
        adj_r2 = 1.0 - (1.0 - res["r2"]) * (n - 1) / max(n - k - 1, 1) - 0.008 * k
        if adj_r2 > best_score:
            best_score = adj_r2
            best_key = spec.key
    return best_key


def plot_benchmark_240(summary: Dict[str, Any], rows: List[Dict[str, Any]], fig_dir: Path) -> None:
    _setup_font()
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6), dpi=220)
    fig.patch.set_facecolor("white")

    # Left: Bar chart comparing classification accuracy across 240 / 180-normal / 60-hard
    ax = axes[0]
    cats = ["全部 240 组基准", "常规/噪声/毛刺 (180组)", "高难边界压测 (60组)"]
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
    b1 = ax.bar(xpos - w / 2, cn_vals, width=w, label="ExpPlot-AI (CurveNet1D + BIC)", color="#1D4ED8", edgecolor="white")
    b2 = ax.bar(xpos + w / 2, bl_vals, width=w, label="传统穷举拟合基线 (无清洗)", color="#94A3B8", edgecolor="white")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.3, f"{h:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    ax.set_xticks(xpos)
    ax.set_xticklabels(cats, fontsize=9.2)
    ax.set_ylim(0, 113)
    ax.set_ylabel("曲线类型识别准确率 (%)", fontsize=10.2)
    ax.set_title("240 组工科实验测试集识别准确率对比", fontsize=11.8, fontweight="bold", pad=10)
    ax.legend(frameon=True, facecolor="white", fontsize=8.8, loc="lower left")
    ax.grid(axis="y", linestyle=":", alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Right: Sorted before vs after anomaly cleaning R² curve across all glitch-corrupted datasets
    ax2 = axes[1]
    glitch_rows = [r for r in rows if r["anom_mode"] != "none" and r["curvenet_correct"]]
    glitch_rows.sort(key=lambda r: r["r2_raw"])
    r2_raw = [max(0.0, r["r2_raw"]) for r in glitch_rows]
    r2_clean = [max(0.0, r["r2_clean"]) for r in glitch_rows]
    idx = np.arange(1, len(glitch_rows) + 1)

    ax2.plot(idx, r2_raw, color="#DC2626", lw=1.7, ls="--", alpha=0.88, label=f"清洗前拟合 R² (均值 {np.mean(r2_raw):.3f})")
    ax2.plot(idx, r2_clean, color="#059669", lw=2.0, label=f"CurveNet1D 清洗后 R² (均值 {np.mean(r2_clean):.3f})")
    ax2.fill_between(idx, r2_raw, r2_clean, color="#10B981", alpha=0.18)
    ax2.set_title(f"含异常毛刺实验清洗前后 R² 对比 (n={len(glitch_rows)}，按清洗前升序)", fontsize=11.0, fontweight="bold", pad=10)
    ax2.set_xlabel("含毛刺干扰测试集排序序号", fontsize=10)
    ax2.set_ylabel("拟合决定系数 R²", fontsize=10.2)
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(frameon=True, facecolor="white", fontsize=8.8, loc="lower right")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.6)
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_dir / "fig3_benchmark240_comparison.png", dpi=220, bbox_inches="tight")
    # Also refresh legacy filename so any script referencing fig3 stays synced
    plt.savefig(fig_dir / "fig3_benchmark36_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    print("[Benchmark] Generating 240 realistic EE/Physics lab test CSVs (6 classes x 40)...")
    meta_list = build_benchmark_240()
    fig_dir = ROOT / "outputs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    all_anom_true, all_anom_pred = [], []

    for i, meta in enumerate(meta_list, start=1):
        csv_path = ROOT / meta["file"]
        df = read_tabular_file(csv_path)
        xl, yl, x, y = select_xy_columns(df)

        res = analyze_experiment_data(
            x, y, x_label=xl, y_label=yl, title=meta["title"], clean_anomalies=True
        )
        pred_key = res["prediction"]["curve_key"]
        bl_key = traditional_heuristic_baseline(x, y)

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

        rows.append({
            "case_id": meta["case_id"],
            "title": meta["title"],
            "difficulty": meta["difficulty"],
            "tag": meta["tag"],
            "sub_kind": meta["sub_kind"],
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
        })
        if i % 60 == 0:
            print(f"  Evaluated {i}/240 cases ({time.time()-t0:.1f}s)...")

    yt_all = np.concatenate(all_anom_true)
    yp_all = np.concatenate(all_anom_pred)
    ap, ar, af1, _ = precision_recall_fscore_support(yt_all, yp_all, average="binary", zero_division=0)

    normal_rows = [r for r in rows if r["difficulty"] == "normal"]
    hard_rows = [r for r in rows if r["difficulty"] == "hard"]
    glitch_correct = [r for r in rows if r["anom_mode"] != "none" and r["curvenet_correct"]]
    failures = [r for r in rows if not r["curvenet_correct"]]
    failures_flagged = sum(1 for r in failures if r["needs_review"])

    per_class = {}
    for spec in CURVE_SPECS:
        cr = [r for r in rows if r["true_curve"] == spec.key]
        per_class[spec.name_zh] = {
            "total": len(cr),
            "curvenet_correct": sum(r["curvenet_correct"] for r in cr),
            "curvenet_acc": round(sum(r["curvenet_correct"] for r in cr) / len(cr), 4),
            "baseline_acc": round(sum(r["baseline_correct"] for r in cr) / len(cr), 4),
        }

    summary = {
        "total_cases": len(rows),
        "normal_cases": len(normal_rows),
        "hard_cases": len(hard_rows),
        "elapsed_seconds": round(time.time() - t0, 2),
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
        "glitch_eval_cases": len(glitch_correct),
        "mean_r2_raw_glitch": round(float(np.mean([max(0.0, r["r2_raw"]) for r in glitch_correct])), 4),
        "mean_r2_clean_glitch": round(float(np.mean([max(0.0, r["r2_clean"]) for r in glitch_correct])), 4),
        "mean_r2_gain_glitch": round(
            float(np.mean([max(0.0, r["r2_clean"]) - max(0.0, r["r2_raw"]) for r in glitch_correct])), 4
        ),
        "per_class": per_class,
        "failure_count": len(failures),
        "failures_flagged_count": failures_flagged,
        "failures_flagged_ratio": round(failures_flagged / max(len(failures), 1), 4),
        "failures": failures,
    }

    pd.DataFrame(rows).to_csv(ROOT / "outputs" / "benchmark_240_results.csv", index=False, encoding="utf-8-sig")
    (ROOT / "outputs" / "benchmark_240_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_benchmark_240(summary, rows, fig_dir)

    print("\n================ 240-CASE BENCHMARK SUMMARY ================")
    print(f"Elapsed Time        : {summary['elapsed_seconds']:.1f} s")
    print(f"CurveNet1D Accuracy : {summary['curvenet_correct_all']}/240 ({summary['curvenet_acc_all']*100:.2f}%) "
          f"[Normal-180: {summary['curvenet_acc_normal']*100:.2f}%, Hard-60: {summary['curvenet_acc_hard']*100:.2f}%]")
    print(f"Heuristic Baseline  : {summary['baseline_correct_all']}/240 ({summary['baseline_acc_all']*100:.2f}%) "
          f"[Normal-180: {summary['baseline_acc_normal']*100:.2f}%, Hard-60: {summary['baseline_acc_hard']*100:.2f}%]")
    print(f"Anomaly Detection   : P={summary['anomaly_precision']*100:.2f}%, R={summary['anomaly_recall']*100:.2f}%, F1={summary['anomaly_f1']*100:.2f}% (True={summary['total_true_anomalies']})")
    print(f"Glitch Fit R² Gain  : {summary['mean_r2_raw_glitch']:.4f} -> {summary['mean_r2_clean_glitch']:.4f} (+{summary['mean_r2_gain_glitch']:.4f}, n={summary['glitch_eval_cases']})")
    print(f"Failures            : {len(failures)} total, {failures_flagged}/{len(failures)} ({summary['failures_flagged_ratio']*100:.1f}%) flagged for review")
    for k, v in per_class.items():
        print(f"  - {k}: CurveNet={v['curvenet_acc']*100:.1f}% vs Baseline={v['baseline_acc']*100:.1f}%")


if __name__ == "__main__":
    main()
