"""Interactive FastAPI Web Demo for ExpPlot-AI (100% offline-ready for live classroom defense)."""

import base64
import json
import sys
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.analyzer import analyze_experiment_data, read_tabular_bytes, read_tabular_file, select_xy_columns
from src.conclusion_agent import generate_conclusion_draft
from src.curve_types import CURVE_SPECS
from src.plotter import render_analysis_figure

app = FastAPI(title="ExpPlot-AI 实验数据智能分析与自动出图助手", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(ROOT / "static")), name="static")

SAMPLES_DIR = ROOT / "data" / "samples"


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = ROOT / "static" / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/meta")
def get_meta() -> JSONResponse:
    manifest_path = SAMPLES_DIR / "manifest.json"
    samples = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else []
    curve_options = [{"key": s.key, "name_zh": s.name_zh, "formula": s.formula_plain} for s in CURVE_SPECS]
    train_metrics_path = ROOT / "outputs" / "training_metrics.json"
    bench240_path = ROOT / "outputs" / "benchmark_240_summary.json"
    bench36_path = ROOT / "outputs" / "benchmark_36_summary.json"
    bench_summary_path = bench240_path if bench240_path.exists() else bench36_path
    model_info = {}
    if train_metrics_path.exists():
        tm = json.loads(train_metrics_path.read_text(encoding="utf-8"))
        model_info["parameters"] = tm.get("parameters")
        model_info["cpu_latency_ms"] = tm.get("cpu_latency_ms")
        model_info["test_cls_acc"] = tm.get("test_metrics", {}).get("cls_acc")
        model_info["test_anom_f1"] = tm.get("test_metrics", {}).get("anom_f1_opt")
    if bench_summary_path.exists():
        bs = json.loads(bench_summary_path.read_text(encoding="utf-8"))
        model_info["bench_total"] = bs.get("total_cases", 36)
        model_info["bench_acc"] = bs.get("curvenet_acc_all")
        model_info["bench_anom_f1"] = bs.get("anomaly_f1")
        model_info["bench36_acc"] = bs.get("curvenet_acc_all")
        model_info["bench36_anom_f1"] = bs.get("anomaly_f1")
    return JSONResponse({"samples": samples, "curve_options": curve_options, "model_info": model_info})


def _serialize_response(result: dict, png_bytes: bytes, conclusion: dict, columns: list) -> dict:
    return {
        "title": result["title"],
        "x_label": result["x_label"],
        "y_label": result["y_label"],
        "columns": columns,
        "n_points": result["n_points"],
        "x_range": result["x_range"],
        "y_range": result["y_range"],
        "prediction": result["prediction"],
        "active_curve": result["active_curve"],
        "anomalies": {
            "count": result["anomalies"]["count"],
            "ratio": result["anomalies"]["ratio"],
            "clean_applied": result["anomalies"]["clean_applied"],
            "points": result["anomalies"]["points"],
        },
        "fit": {
            "formula": result["fit_active"]["formula"],
            "params": result["fit_active"]["params"],
            "r2": result["fit_active"]["r2"],
            "rmse": result["fit_active"]["rmse"],
        },
        "diagnostics": result["diagnostics"],
        "plot_png_base64": base64.b64encode(png_bytes).decode("ascii"),
        "conclusion_mode": conclusion["mode"],
        "conclusion_markdown": conclusion["markdown"],
    }


@app.post("/api/analyze/sample")
def analyze_sample(
    sample_id: str = Form(...),
    clean_anomalies: bool = Form(True),
    override_curve: Optional[str] = Form(None),
    use_llm: bool = Form(False),
) -> JSONResponse:
    manifest_path = SAMPLES_DIR / "manifest.json"
    if not manifest_path.exists():
        raise HTTPException(status_code=404, detail="示例数据清单未生成，请先运行 evaluate_benchmark.py")
    samples = json.loads(manifest_path.read_text(encoding="utf-8"))
    item = next((s for s in samples if s["id"] == sample_id), None)
    if item is None:
        raise HTTPException(status_code=404, detail=f"未找到示例：{sample_id}")

    df = read_tabular_file(SAMPLES_DIR / item["filename"])
    xl, yl, x, y = select_xy_columns(df)
    ov = override_curve if (override_curve and override_curve != "auto") else None
    result = analyze_experiment_data(
        x, y, x_label=xl, y_label=yl, title=item["title"],
        override_curve_key=ov, clean_anomalies=clean_anomalies,
    )
    png_bytes = render_analysis_figure(result, dpi=185)
    conclusion = generate_conclusion_draft(result, use_llm=use_llm)
    return JSONResponse(_serialize_response(result, png_bytes, conclusion, [str(c) for c in df.columns]))


@app.post("/api/analyze/upload")
async def analyze_upload(
    file: UploadFile = File(...),
    x_col: Optional[str] = Form(None),
    y_col: Optional[str] = Form(None),
    title: Optional[str] = Form(None),
    clean_anomalies: bool = Form(True),
    override_curve: Optional[str] = Form(None),
    use_llm: bool = Form(False),
) -> JSONResponse:
    raw = await file.read()
    try:
        df = read_tabular_bytes(raw, file.filename or "upload.csv")
        xl, yl, x, y = select_xy_columns(df, x_col=x_col or None, y_col=y_col or None)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    ov = override_curve if (override_curve and override_curve != "auto") else None
    exp_title = (title or "").strip() or Path(file.filename or "实验数据").stem
    result = analyze_experiment_data(
        x, y, x_label=xl, y_label=yl, title=exp_title,
        override_curve_key=ov, clean_anomalies=clean_anomalies,
    )
    png_bytes = render_analysis_figure(result, dpi=185)
    conclusion = generate_conclusion_draft(result, use_llm=use_llm)
    return JSONResponse(_serialize_response(result, png_bytes, conclusion, [str(c) for c in df.columns]))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.web_app:app", host="127.0.0.1", port=7860, reload=False)
