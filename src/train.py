"""Train CurveNet1D on GPU, run input-normalization ablation, and save metrics/figures."""

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.curve_types import CURVE_SPECS, NUM_CLASSES, SEQ_LEN
from src.data_generator import build_synthetic_dataset
from src.model import CurveNet1D, count_parameters


def setup_cn_font() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def dice_loss_with_logits(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=1)
    denom = probs.sum(dim=1) + targets.sum(dim=1) + eps
    return (1.0 - (2.0 * inter + eps) / denom).mean()


def compute_anomaly_metrics(logits: np.ndarray, targets: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
    preds = (probs >= threshold).astype(np.int32).ravel()
    trues = (targets >= 0.5).astype(np.int32).ravel()
    p, r, f1, _ = precision_recall_fscore_support(trues, preds, average="binary", zero_division=0)
    return {"precision": float(p), "recall": float(r), "f1": float(f1)}


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    pos_weight: torch.Tensor,
) -> Dict:
    model.eval()
    cls_ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    anom_bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    total_loss = 0.0
    n_samples = 0
    all_cls_preds, all_cls_trues = [], []
    all_anom_logits, all_anom_trues = [], []

    with torch.no_grad():
        for xb, ycb, yab in loader:
            xb = xb.to(device)
            ycb = ycb.to(device)
            yab = yab.to(device)
            c_logits, a_logits = model(xb)
            loss_c = cls_ce(c_logits, ycb)
            loss_a = anom_bce(a_logits, yab) + 0.6 * dice_loss_with_logits(a_logits, yab)
            loss = loss_c + 1.2 * loss_a

            bs = xb.size(0)
            total_loss += float(loss.item()) * bs
            n_samples += bs
            all_cls_preds.append(c_logits.argmax(dim=1).cpu().numpy())
            all_cls_trues.append(ycb.cpu().numpy())
            all_anom_logits.append(a_logits.cpu().numpy())
            all_anom_trues.append(yab.cpu().numpy())

    cls_preds = np.concatenate(all_cls_preds)
    cls_trues = np.concatenate(all_cls_trues)
    anom_logits = np.concatenate(all_anom_logits)
    anom_trues = np.concatenate(all_anom_trues)

    cls_acc = float((cls_preds == cls_trues).mean())
    cls_macro_f1 = float(f1_score(cls_trues, cls_preds, average="macro"))
    anom_m = compute_anomaly_metrics(anom_logits, anom_trues, threshold=0.5)
    cm = confusion_matrix(cls_trues, cls_preds, labels=list(range(NUM_CLASSES)))

    return {
        "loss": total_loss / max(n_samples, 1),
        "cls_acc": cls_acc,
        "cls_macro_f1": cls_macro_f1,
        "anom_precision": anom_m["precision"],
        "anom_recall": anom_m["recall"],
        "anom_f1": anom_m["f1"],
        "confusion_matrix": cm.tolist(),
        "cls_preds": cls_preds,
        "cls_trues": cls_trues,
        "anom_logits": anom_logits,
        "anom_trues": anom_trues,
    }


def train_single_run(
    X_train: np.ndarray,
    yc_train: np.ndarray,
    ya_train: np.ndarray,
    X_val: np.ndarray,
    yc_val: np.ndarray,
    ya_val: np.ndarray,
    device: torch.device,
    epochs: int = 45,
    batch_size: int = 128,
    lr: float = 2e-3,
    in_channels: int = 4,
    base_ch: int = 48,
    seed: int = 42,
) -> Tuple[CurveNet1D, Dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    train_ds = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(yc_train),
        torch.from_numpy(ya_train),
    )
    val_ds = TensorDataset(
        torch.from_numpy(X_val),
        torch.from_numpy(yc_val),
        torch.from_numpy(ya_val),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)

    # Balanced pos_weight to keep both anomaly Precision and Recall high
    pos_rate = float(ya_train.mean())
    pos_w_val = min(max((1.0 - pos_rate) / max(pos_rate, 1e-4) * 0.12, 2.0), 4.5)
    pos_weight = torch.tensor([pos_w_val], dtype=torch.float32, device=device)

    model = CurveNet1D(in_channels=in_channels, num_classes=NUM_CLASSES, base_ch=base_ch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    cls_ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    anom_bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_cls_acc": [],
        "val_anom_f1": [],
        "lr": [],
    }
    best_score = -1.0
    best_state = None
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        for xb, ycb, yab in train_loader:
            xb = xb.to(device)
            ycb = ycb.to(device)
            yab = yab.to(device)

            optimizer.zero_grad(set_to_none=True)
            c_logits, a_logits = model(xb)
            loss_c = cls_ce(c_logits, ycb)
            loss_a = anom_bce(a_logits, yab) + 0.6 * dice_loss_with_logits(a_logits, yab)
            loss = loss_c + 1.2 * loss_a
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            bs = xb.size(0)
            running_loss += float(loss.item()) * bs
            n_seen += bs

        scheduler.step()
        val_m = evaluate_model(model, val_loader, device, pos_weight)
        tr_loss = running_loss / max(n_seen, 1)

        history["train_loss"].append(round(tr_loss, 5))
        history["val_loss"].append(round(val_m["loss"], 5))
        history["val_cls_acc"].append(round(val_m["cls_acc"], 5))
        history["val_anom_f1"].append(round(val_m["anom_f1"], 5))
        history["lr"].append(round(float(scheduler.get_last_lr()[0]), 6))

        score = val_m["cls_acc"] + 0.6 * val_m["anom_f1"]
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            print(
                f"Epoch {epoch:02d}/{epochs} | train_loss={tr_loss:.4f} "
                f"| val_loss={val_m['loss']:.4f} | val_cls_acc={val_m['cls_acc']*100:.2f}% "
                f"| val_anom_F1={val_m['anom_f1']*100:.2f}%"
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    return model, {"history": history, "best_epoch": best_epoch, "pos_weight": pos_w_val}


def plot_training_curves(history: Dict, save_path: Path) -> None:
    setup_cn_font()
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=220)
    fig.patch.set_facecolor("white")

    # Left: Loss curves
    ax = axes[0]
    ax.plot(epochs, history["train_loss"], label="训练集联合损失 (Train Loss)", color="#1D4ED8", lw=2.2)
    ax.plot(epochs, history["val_loss"], label="验证集联合损失 (Val Loss)", color="#DC2626", lw=2.2, ls="--")
    ax.set_title("多任务联合训练损失收敛曲线", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("训练轮次 (Epoch)", fontsize=10.5)
    ax.set_ylabel("联合损失 (CrossEntropy + BCE + Dice)", fontsize=10.5)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Right: Accuracy & Anomaly F1
    ax2 = axes[1]
    acc_pct = np.array(history["val_cls_acc"]) * 100.0
    f1_pct = np.array(history["val_anom_f1"]) * 100.0
    ax2.plot(epochs, acc_pct, label="曲线分类验证准确率 (%)", color="#059669", lw=2.3)
    ax2.plot(epochs, f1_pct, label="逐点异常检测验证 F1 (%)", color="#D97706", lw=2.3)
    ax2.set_title("验证集核心指标变化曲线", fontsize=12.5, fontweight="bold", pad=10)
    ax2.set_xlabel("训练轮次 (Epoch)", fontsize=10.5)
    ax2.set_ylabel("指标百分比 (%)", fontsize=10.5)
    ax2.set_ylim(max(50, min(acc_pct.min(), f1_pct.min()) - 5), 101.5)
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=9.5, loc="lower right")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Annotate final peak values
    best_acc_idx = int(np.argmax(acc_pct))
    best_f1_idx = int(np.argmax(f1_pct))
    ax2.scatter([epochs[best_acc_idx]], [acc_pct[best_acc_idx]], color="#059669", s=42, zorder=5)
    ax2.annotate(
        f"分类峰值 {acc_pct[best_acc_idx]:.2f}%",
        xy=(epochs[best_acc_idx], acc_pct[best_acc_idx]),
        xytext=(min(epochs[-1] - 10, epochs[best_acc_idx] + 3), acc_pct[best_acc_idx] - 7.0),
        fontsize=8.8,
        color="#065F46",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1),
    )
    ax2.scatter([epochs[best_f1_idx]], [f1_pct[best_f1_idx]], color="#D97706", s=42, zorder=5)
    ax2.annotate(
        f"异常F1峰值 {f1_pct[best_f1_idx]:.2f}%",
        xy=(epochs[best_f1_idx], f1_pct[best_f1_idx]),
        xytext=(max(4, epochs[best_f1_idx] - 15), f1_pct[best_f1_idx] - 7.5),
        fontsize=8.8,
        color="#92400E",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.1),
    )

    plt.tight_layout(pad=1.6)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, save_path: Path) -> None:
    setup_cn_font()
    labels = [s.name_zh for s in CURVE_SPECS]
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)

    fig, ax = plt.subplots(figsize=(6.8, 5.6), dpi=220)
    fig.patch.set_facecolor("white")
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("类别召回率 (Recall)", fontsize=9.5)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=9.5)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_xlabel("模型预测类别 (Predicted)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("真实物理类别 (Ground Truth)", fontsize=10.5, fontweight="bold")
    ax.set_title("CurveNet1D 独立测试集混淆矩阵 (N = 600)", fontsize=12, fontweight="bold", pad=12)

    for i in range(len(labels)):
        for j in range(len(labels)):
            val = cm[i, j]
            pct = cm_norm[i, j] * 100.0
            txt_color = "white" if cm_norm[i, j] > 0.55 else "#1E293B"
            ax.text(
                j, i,
                f"{val}\n({pct:.1f}%)",
                ha="center", va="center",
                color=txt_color,
                fontsize=8.6,
                fontweight="bold" if i == j else "normal",
            )

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[Train] Device: {device} ({gpu_name})")

    print("[Train] Generating disjoint train (4800), val (600), and test (600) datasets...")
    X_train, Xmm_train, yc_train, ya_train = build_synthetic_dataset(n_per_class=800, seed=42, seq_len=SEQ_LEN)
    X_val, Xmm_val, yc_val, ya_val = build_synthetic_dataset(n_per_class=100, seed=1024, seq_len=SEQ_LEN)
    X_test, Xmm_test, yc_test, ya_test = build_synthetic_dataset(n_per_class=100, seed=2026, seq_len=SEQ_LEN)

    print(f"[Train] Positive anomaly point ratio: train={ya_train.mean()*100:.2f}%, test={ya_test.mean()*100:.2f}%")

    # 1. Full CurveNet1D (4-channel robust IQR + derivatives + local median residual)
    print("\n=== Training Full CurveNet1D (4-Channel Robust Features) ===")
    model, run_info = train_single_run(
        X_train, yc_train, ya_train,
        X_val, yc_val, ya_val,
        device=device, epochs=45, batch_size=128, lr=2e-3, in_channels=4, base_ch=48, seed=42,
    )
    train_seconds = time.time() - t0

    # Evaluate on held-out test set
    test_ds = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(yc_test), torch.from_numpy(ya_test))
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)
    pos_weight = torch.tensor([run_info["pos_weight"]], dtype=torch.float32, device=device)
    test_m = evaluate_model(model, test_loader, device, pos_weight)

    # Find optimal anomaly probability threshold on validation set
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(yc_val), torch.from_numpy(ya_val))
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)
    val_final = evaluate_model(model, val_loader, device, pos_weight)
    best_th, best_val_f1 = 0.5, -1.0
    for th in np.linspace(0.35, 0.85, 21):
        m = compute_anomaly_metrics(val_final["anom_logits"], val_final["anom_trues"], threshold=float(th))
        if m["f1"] > best_val_f1:
            best_val_f1 = m["f1"]
            best_th = float(th)

    test_anom_opt = compute_anomaly_metrics(test_m["anom_logits"], test_m["anom_trues"], threshold=best_th)

    # Measure CPU & GPU single-sample inference latency
    dummy = torch.randn(1, 4, SEQ_LEN)
    model_cpu = model.to("cpu").eval()
    with torch.no_grad():
        for _ in range(10):
            _ = model_cpu(dummy)
        t_inf = time.perf_counter()
        for _ in range(100):
            _ = model_cpu(dummy)
        cpu_ms = (time.perf_counter() - t_inf) / 100.0 * 1000.0
    model.to(device)

    # 2. Ablation Study: Naive MinMax 1-channel input (no robust IQR, no derivatives, no local median residual)
    print("\n=== Ablation: Naive MinMax 1-Channel Input (Baseline Feature) ===")
    ablation_model, abl_info = train_single_run(
        Xmm_train, yc_train, ya_train,
        Xmm_val, yc_val, ya_val,
        device=device, epochs=35, batch_size=128, lr=2e-3, in_channels=1, base_ch=48, seed=42,
    )
    abl_test_ds = TensorDataset(torch.from_numpy(Xmm_test), torch.from_numpy(yc_test), torch.from_numpy(ya_test))
    abl_test_loader = DataLoader(abl_test_ds, batch_size=256, shuffle=False)
    abl_pw = torch.tensor([abl_info["pos_weight"]], dtype=torch.float32, device=device)
    abl_test_m = evaluate_model(ablation_model, abl_test_loader, device, abl_pw)

    # Per-class classification report
    class_names = [s.name_zh for s in CURVE_SPECS]
    cls_report = classification_report(
        test_m["cls_trues"],
        test_m["cls_preds"],
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    # Save checkpoint
    ckpt_dir = ROOT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "curvenet1d_best.pt"
    torch.save(
        {
            "model_state_dict": model.cpu().state_dict(),
            "in_channels": 4,
            "num_classes": NUM_CLASSES,
            "base_ch": 48,
            "seq_len": SEQ_LEN,
            "anom_threshold": best_th,
            "class_keys": [s.key for s in CURVE_SPECS],
        },
        ckpt_path,
    )
    ckpt_size_mb = ckpt_path.stat().st_size / (1024.0 * 1024.0)

    # Save figures
    fig_dir = ROOT / "outputs" / "figures"
    plot_training_curves(run_info["history"], fig_dir / "fig1_training_curves.png")
    plot_confusion_matrix(np.array(test_m["confusion_matrix"]), fig_dir / "fig2_confusion_matrix.png")

    # Save comprehensive training metrics JSON
    metrics = {
        "device": gpu_name,
        "parameters": count_parameters(model),
        "checkpoint_size_mb": round(ckpt_size_mb, 3),
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "test_samples": int(len(X_test)),
        "train_seconds": round(train_seconds, 2),
        "cpu_latency_ms": round(cpu_ms, 2),
        "best_epoch": int(run_info["best_epoch"]),
        "optimal_anom_threshold": round(best_th, 3),
        "test_metrics": {
            "cls_acc": round(test_m["cls_acc"], 4),
            "cls_macro_f1": round(test_m["cls_macro_f1"], 4),
            "anom_precision_th05": round(test_m["anom_precision"], 4),
            "anom_recall_th05": round(test_m["anom_recall"], 4),
            "anom_f1_th05": round(test_m["anom_f1"], 4),
            "anom_precision_opt": round(test_anom_opt["precision"], 4),
            "anom_recall_opt": round(test_anom_opt["recall"], 4),
            "anom_f1_opt": round(test_anom_opt["f1"], 4),
        },
        "ablation_single_channel": {
            "cls_acc": round(abl_test_m["cls_acc"], 4),
            "cls_macro_f1": round(abl_test_m["cls_macro_f1"], 4),
            "anom_precision": round(abl_test_m["anom_precision"], 4),
            "anom_recall": round(abl_test_m["anom_recall"], 4),
            "anom_f1": round(abl_test_m["anom_f1"], 4),
        },
        "confusion_matrix": test_m["confusion_matrix"],
        "per_class_report": cls_report,
        "history": run_info["history"],
    }
    out_json = ROOT / "outputs" / "training_metrics.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ TRAINING COMPLETE ================")
    print(f"Parameters       : {metrics['parameters']:,} ({ckpt_size_mb:.2f} MB)")
    print(f"Training Time    : {train_seconds:.2f} s on {gpu_name}")
    print(f"CPU Inference    : {cpu_ms:.2f} ms / curve")
    print(f"Test Cls Acc     : {test_m['cls_acc']*100:.2f}% (Macro F1: {test_m['cls_macro_f1']*100:.2f}%)")
    print(
        f"Test Anom (opt th={best_th:.2f}): P={test_anom_opt['precision']*100:.2f}%, "
        f"R={test_anom_opt['recall']*100:.2f}%, F1={test_anom_opt['f1']*100:.2f}%"
    )
    print(
        f"Ablation (1-ch)  : Cls Acc={abl_test_m['cls_acc']*100:.2f}%, "
        f"Anom F1={abl_test_m['anom_f1']*100:.2f}%"
    )


if __name__ == "__main__":
    main()
