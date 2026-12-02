"""Generate publication-quality evaluation, calibration, training curve, and ablation figures."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_civiclens")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.prepare import TAXONOMY_CATEGORIES
from src.utils import ensure_dir, load_config


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main() -> None:
    cfg = load_config()
    metrics_dir = PROJECT_ROOT / cfg["paths"]["metrics_dir"]
    ablation_dir = PROJECT_ROOT / cfg["paths"]["ablation_dir"]
    figures_dir = ensure_dir(PROJECT_ROOT / cfg["paths"]["figures_dir"])
    sns.set_theme(style="whitegrid")

    classical = load_json(metrics_dir / "classical_baselines.json")
    neural = load_json(metrics_dir / "neural_models.json")
    full_eval = load_json(metrics_dir / "full_evaluation.json")
    dup_eval = load_json(metrics_dir / "duplicate_eval.json")
    ablation = load_json(ablation_dir / "ablation_results.json")

    # 1. Confusion Matrix (Best Classical)
    if classical and classical.get("models"):
        best_c = max(classical["models"], key=lambda m: m["val_macro_f1"])
        cm = np.array(best_c["test_confusion_matrix"])
        plt.figure(figsize=(9, 7))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=TAXONOMY_CATEGORIES, yticklabels=TAXONOMY_CATEGORIES)
        plt.title(f"Test Confusion Matrix — {best_c['model']} ({best_c['features']})")
        plt.xticks(rotation=35, ha="right", fontsize=8)
        plt.yticks(fontsize=8)
        plt.tight_layout()
        plt.savefig(figures_dir / "fig_confusion_matrix.png", dpi=150)
        plt.close()

        # 2. Per-class F1
        pcf = best_c.get("per_class_f1", {})
        if pcf:
            plt.figure(figsize=(9, 4.5))
            cats = list(pcf.keys())
            vals = [pcf[c] for c in cats]
            sns.barplot(x=vals, y=cats, color="#2563eb")
            plt.xlim(0, 1.05)
            plt.title("Per-Class Test F1-Score (Best Classical Model)")
            plt.xlabel("F1-Score")
            plt.tight_layout()
            plt.savefig(figures_dir / "fig_per_class_f1.png", dpi=150)
            plt.close()

        # 3. Calibration Reliability Diagram
        cal = classical.get("calibration", {})
        uncal_bins = [b for b in cal.get("uncalibrated", {}).get("bins", []) if b["count"] > 0]
        cal_bins = [b for b in cal.get("calibrated", {}).get("bins", []) if b["count"] > 0]
        if uncal_bins and cal_bins:
            plt.figure(figsize=(6, 5))
            plt.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
            plt.plot([b["confidence"] for b in uncal_bins], [b["accuracy"] for b in uncal_bins], "o-", label=f"Uncalibrated (ECE={cal['uncalibrated']['ece']})")
            plt.plot([b["confidence"] for b in cal_bins], [b["accuracy"] for b in cal_bins], "s-", label=f"Temp Scaled (ECE={cal['calibrated']['ece']})")
            plt.xlabel("Mean Predicted Confidence")
            plt.ylabel("Empirical Accuracy")
            plt.title("Calibration Reliability Diagram")
            plt.legend()
            plt.tight_layout()
            plt.savefig(figures_dir / "fig_calibration_reliability.png", dpi=150)
            plt.close()

    # 4. Neural Training & Validation Curves
    if neural and neural.get("models"):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for m in neural["models"]:
            hist = m.get("history", {})
            if hist.get("val_loss"):
                epochs = range(1, len(hist["val_loss"]) + 1)
                axes[0].plot(epochs, hist["val_loss"], marker="o", label=m["model"])
                axes[1].plot(epochs, hist["val_acc"], marker="s", label=m["model"])
        axes[0].set_title("Validation Loss Curves (From-Scratch Neural)")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].legend(fontsize=8)
        axes[1].set_title("Validation Accuracy Curves")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(figures_dir / "fig_training_curves.png", dpi=150)
        plt.close()

    # 5. Risk-Coverage & Language-wise Performance
    if full_eval:
        rc = full_eval.get("risk_coverage_curve", [])
        if rc:
            plt.figure(figsize=(6.5, 4.5))
            plt.plot([r["coverage"] for r in rc], [r["selective_accuracy"] for r in rc], "o-", color="#059669")
            plt.xlabel("Coverage (Fraction Auto-Routed)")
            plt.ylabel("Selective Accuracy")
            plt.title("Accuracy vs. Coverage (Selective Human Review)")
            plt.tight_layout()
            plt.savefig(figures_dir / "fig_risk_coverage.png", dpi=150)
            plt.close()

        lp = full_eval.get("multilingual_benchmark_by_language", {})
        if lp:
            langs = list(lp.keys())
            accs = [lp[l]["accuracy"] for l in langs]
            f1s = [lp[l]["macro_f1"] for l in langs]
            x = np.arange(len(langs))
            plt.figure(figsize=(6.5, 4.5))
            plt.bar(x - 0.18, accs, 0.35, label="Accuracy", color="#2563eb")
            plt.bar(x + 0.18, f1s, 0.35, label="Macro F1", color="#7c3aed")
            plt.xticks(x, [l.upper() for l in langs])
            plt.ylim(0, 1.1)
            plt.title("Language-Wise Benchmark Performance (EN / HI / Hinglish)")
            plt.legend()
            plt.tight_layout()
            plt.savefig(figures_dir / "fig_language_performance.png", dpi=150)
            plt.close()

    # 6. Ablation Charts (Duplicate Detection & Multilingual Processing)
    if ablation or dup_eval:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        if dup_eval and dup_eval.get("predicted_location_end_to_end"):
            rows = dup_eval["predicted_location_end_to_end"]
            axes[0].barh([r["variant"] for r in rows], [r["f1"] for r in rows], color="#0d9488")
            axes[0].set_xlim(0, 1.05)
            axes[0].set_title("Duplicate Detection Ablation (End-to-End NER Loc)")
            axes[0].set_xlabel("F1-Score")
        if ablation and ablation.get("multilingual_processing"):
            rows = ablation["multilingual_processing"]
            axes[1].barh([r["variant"] for r in rows], [r["hindi_hinglish_acc"] for r in rows], color="#f59e0b")
            axes[1].set_xlim(0, 1.05)
            axes[1].set_title("Multilingual Processing Ablation (Hindi/Hinglish Acc)")
            axes[1].set_xlabel("Accuracy")
        plt.tight_layout()
        plt.savefig(figures_dir / "fig_ablation_studies.png", dpi=150)
        plt.close()

    print("Saved evaluation figures to", figures_dir)


if __name__ == "__main__":
    main()
