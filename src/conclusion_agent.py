"""Dual-mode AI conclusion draft generator (offline structured engine + optional OpenAI-compatible LLM)."""

import json
import os
import urllib.request
from typing import Any, Dict, Optional


def generate_offline_conclusion(result: Dict[str, Any]) -> str:
    """Generate a quantitative, publication-ready Chinese experimental conclusion draft completely offline."""
    pred = result["prediction"]
    active = result["active_curve"]
    anom = result["anomalies"]
    fit = result["fit_active"]
    diag = result["diagnostics"]

    x_lo, x_hi = result["x_range"]
    y_lo, y_hi = result["y_range"]

    # Parameter bullet list
    param_lines = "\n".join(f"- **{k}**：`{v:.4g}`" for k, v in fit["params"].items())

    # Anomaly section
    if anom["count"] > 0:
        if anom["clean_applied"]:
            anom_text = (
                f"自训练多任务模型 `CurveNet1D` 在 {result['n_points']} 个采样点中检出 **{anom['count']} 个疑似异常/毛刺点**"
                f"（占比 {anom['ratio']*100:.2f}%）。剔除异常点后重新进行参数化物理拟合，决定系数 $R^2$ 由 "
                f"**{diag['r2_raw']:.4f}** 提升至 **{diag['r2_clean']:.4f}**"
                f"（ΔR² = {diag['r2_gain']:+.4f}），均方根误差 RMSE 由 `{diag['rmse_raw']:.4g}` 降至 `{diag['rmse_clean']:.4g}`，"
                f"显著改善了参数估计的稳健性。"
            )
        else:
            anom_text = (
                f"`CurveNet1D` 检出 **{anom['count']} 个疑似异常点**（占比 {anom['ratio']*100:.2f}%），"
                f"当前未启用自动清洗模式，拟合结果保留全部原始采样点（R² = {diag['r2_raw']:.4f}）。建议开启异常点清洗对比验证。"
            )
    else:
        anom_text = (
            f"`CurveNet1D` 对全部 {result['n_points']} 个采样点完成了逐点异常扫描，"
            f"未发现显著尖峰毛刺或传感器掉线点，整体采样数据质量良好。"
        )

    # Fit quality qualitative assessment
    r2_val = fit["r2"]
    if r2_val >= 0.98:
        fit_eval = "极高（实验数据与理论物理模型高度吻合）"
    elif r2_val >= 0.92:
        fit_eval = "良好（主趋势符合理论规律，存在一定随机测量噪声）"
    elif r2_val >= 0.80:
        fit_eval = "中等（受测量噪声或高阶非理想效应影响，建议复核边界区间）"
    else:
        fit_eval = "偏低（建议检查是否存在未建模物理机制、严重混叠或异常干扰）"

    # Durbin-Watson interpretation
    dw = diag["durbin_watson"]
    if 1.5 <= dw <= 2.5:
        dw_eval = f"Durbin-Watson = {dw:.2f}（接近 2.0，残差近似独立白噪声，无明显系统偏差）"
    elif dw < 1.5:
        dw_eval = f"Durbin-Watson = {dw:.2f}（偏低，残差存在正自相关，可能存在温漂、基线漂移或高次谐波未建模）"
    else:
        dw_eval = f"Durbin-Watson = {dw:.2f}（偏高，残差呈负自相关波动，需排查高频量化或采样抖动）"

    # Manual review checklist
    if diag["needs_review"]:
        review_md = "\n".join(f"- ⚠️ {r}" for r in diag["review_reasons"])
    else:
        review_md = "- ✅ 分类置信度、拟合优度与残差独立性均通过自动质检，可直接作为实验报告草稿并补充实验仪器型号与环境条件。"

    override_note = ""
    if active["is_overridden"]:
        override_note = f"（注：模型原始推荐为「{pred['curve_name_zh']}」，当前已按人工指定切换为「{active['curve_name_zh']}」）"

    md = f"""### 实验数据分析与结论草稿：{result['title']}

#### 1. 实验数据概览与模型识别
- **数据规模**：共读取 `{result['n_points']}` 组有效采样点，自变量 **{result['x_label']}** 范围为 `[{x_lo:.4g}, {x_hi:.4g}]`，因变量 **{result['y_label']}** 范围为 `[{y_lo:.4g}, {y_hi:.4g}]`。
- **规律自动识别**：经本地自训练深度学习模型 `CurveNet1D` 推断，该组实验曲线属于 **「{active['curve_name_zh']}」**（预测置信度 **{pred['confidence']*100:.1f}%**，次候选类别为「{pred['second_name_zh']}」{pred['second_prob']*100:.1f}%）{override_note}。
- **典型对应实验**：{active['typical_labs']}。

#### 2. 定量拟合结果与关键物理量
采用推荐物理方程 `{fit['formula']}` 进行非线性最小二乘参数估计，拟合优度评价为：**{fit_eval}**。
- **拟合精度**：决定系数 `R² = {fit['r2']:.4f}`，均方根误差 `RMSE = {fit['rmse']:.4g}`，估计信噪比 `SNR ≈ {diag['snr_db']:.1f} dB`。
{param_lines}

#### 3. 异常点检测与数据质量诊断
- **异常检测**：{anom_text}
- **残差检验**：有效点残差均值 `{diag['resid_mean']:.3g}`、标准差 `σ = {diag['resid_std']:.4g}`；{dw_eval}。

#### 4. 人工复核提示与实验改进建议
{review_md}
- 📌 **图表与报告说明**：系统已依据「{active['chart_strategy']}」自动生成双联科研图表。在正式写入实验报告前，请核对横纵坐标物理量单位、仪器精度等级，并结合电路/物理理论值计算相对误差。
"""
    return md.strip()


def generate_conclusion_draft(
    result: Dict[str, Any],
    use_llm: bool = False,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model_name: Optional[str] = None,
) -> Dict[str, str]:
    """Generate conclusion draft via offline engine, optionally refined by an OpenAI-compatible LLM."""
    offline_md = generate_offline_conclusion(result)
    if not use_llm:
        return {"mode": "offline_structured", "markdown": offline_md}

    key = api_key or os.environ.get("OPENAI_API_KEY", "").strip()
    url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
    mdl = model_name or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    if not key:
        return {
            "mode": "offline_fallback",
            "markdown": offline_md + "\n\n> 提示：未配置 `OPENAI_API_KEY`，已自动回退至本地离线结构化结论引擎。",
        }

    # Build grounded metrics JSON so the LLM cannot hallucinate numbers
    grounded_facts = {
        "title": result["title"],
        "x_label": result["x_label"],
        "y_label": result["y_label"],
        "n_points": result["n_points"],
        "curve_type": result["active_curve"]["curve_name_zh"],
        "confidence_pct": round(result["prediction"]["confidence"] * 100, 1),
        "formula": result["fit_active"]["formula"],
        "params": {k: round(float(v), 5) for k, v in result["fit_active"]["params"].items()},
        "r2_raw": round(result["diagnostics"]["r2_raw"], 4),
        "r2_clean": round(result["diagnostics"]["r2_clean"], 4),
        "rmse_clean": round(result["diagnostics"]["rmse_clean"], 5),
        "anomalies_count": result["anomalies"]["count"],
        "durbin_watson": round(result["diagnostics"]["durbin_watson"], 2),
        "snr_db": round(result["diagnostics"]["snr_db"], 1),
        "review_reasons": result["diagnostics"]["review_reasons"],
    }

    payload = {
        "model": mdl,
        "temperature": 0.3,
        "messages": [
            {
                "role": "system",
                "content": (
                    "你是一位严谨的电子信息工程实验助教。请根据给定的真实统计与拟合 JSON 数据，"
                    "撰写一段简洁、规范、可直接放入本科实验报告的中文分析与结论草稿（Markdown格式）。"
                    "严禁编造 JSON 中不存在的数值。"
                ),
            },
            {
                "role": "user",
                "content": f"以下是 ExpPlot-AI 系统的真实分析结果：\n```json\n{json.dumps(grounded_facts, ensure_ascii=False, indent=2)}\n```",
            },
        ],
    }

    try:
        req = urllib.request.Request(
            f"{url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"].strip()
        return {"mode": f"llm:{mdl}", "markdown": content}
    except Exception as exc:
        return {
            "mode": "offline_fallback",
            "markdown": offline_md + f"\n\n> 提示：外部 LLM 调用失败（{exc}），已自动回退至本地离线结构化引擎。",
        }
