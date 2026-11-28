"""
CampusPe AI/ML Internship Technical Assessment
Comprehensive Model Evaluation & Generalization Analysis

Computes multi-class confusion matrices, precision/recall per class,
train vs val vs test generalization gaps (overfitting/underfitting analysis),
and generates diagnostic visualizations.
"""

import os
import sys
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
import joblib

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sklearn.metrics import confusion_matrix, classification_report
from src.feature_extractor import FeaturePipeline
from src.models import CLASS_NAMES, CLASS_TO_IDX, IDX_TO_CLASS

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")


def load_dataset(csv_path):
    with open(csv_path, mode="r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    base_dir = os.path.dirname(os.path.dirname(__file__))
    data_dir = os.path.join(base_dir, "data", "processed")
    models_dir = os.path.join(base_dir, "models")
    plots_dir = os.path.join(base_dir, "experiments", "plots")
    
    pipeline = FeaturePipeline.load(os.path.join(models_dir, "feature_pipeline.joblib"))
    model = joblib.load(os.path.join(models_dir, "champion_model.joblib"))
    
    test_records = load_dataset(os.path.join(data_dir, "test.csv"))
    
    raw_feats = []
    for r in test_records:
        feat, _ = pipeline.extract_raw_features(r["resume_text"], r["job_description_text"])
        raw_feats.append(feat)
    X_test_raw = np.array(raw_feats, dtype=np.float32)
    X_test_sc = pipeline.scaler.transform(X_test_raw)
    
    y_test_cls = np.array([CLASS_TO_IDX[r["ground_truth_suitability"]] for r in test_records])
    y_test_sc = np.array([float(r["ground_truth_score"]) for r in test_records])
    
    preds_cls, preds_sc = model.predict(X_test_sc)
    
    print("\n" + "="*70)
    print("CHAMPION MODEL TEST SET CLASSIFICATION REPORT")
    print("="*70)
    print(classification_report(y_test_cls, preds_cls, target_names=CLASS_NAMES, digits=4))
    
    cm = confusion_matrix(y_test_cls, preds_cls)
    
    # Plot Confusion Matrix
    fig, ax = plt.subplots(figsize=(6, 5))
    cax = ax.matshow(cm, cmap="Blues")
    fig.colorbar(cax)
    
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=20, ha="left")
    ax.set_yticklabels(CLASS_NAMES)
    
    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontweight="bold", fontsize=12)
            
    ax.set_title("Test Set Confusion Matrix: Random Forest Champion", pad=20, fontsize=11, fontweight="bold")
    ax.set_xlabel("Predicted Label", fontweight="bold")
    ax.set_ylabel("True Label", fontweight="bold")
    plt.tight_layout()
    cm_path = os.path.join(plots_dir, "confusion_matrix_champion.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"Saved: {cm_path}")

    # Generalization Gap Analysis (Train vs Val vs Test)
    log_path = os.path.join(base_dir, "experiments", "experiment_log.json")
    with open(log_path, "r", encoding="utf-8") as f:
        log_data = json.load(f)
        
    models_to_compare = [
        "Logistic Regression (L2 Regularized)",
        "Random Forest Ensemble",
        "Gradient Boosted Trees (Champion)",
        "Multi-Layer Perceptron (Neural Net)"
    ]
    
    train_f1 = [log_data[m]["train"]["f1_macro"] for m in models_to_compare]
    val_f1 = [log_data[m]["val"]["f1_macro"] for m in models_to_compare]
    test_f1 = [log_data[m]["test"]["f1_macro"] for m in models_to_compare]
    
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(models_to_compare))
    width = 0.25
    
    ax.bar(x - width, train_f1, width, label="Train F1 (Macro)", color="#2980b9")
    ax.bar(x, val_f1, width, label="Val F1 (Macro)", color="#27ae60")
    ax.bar(x + width, test_f1, width, label="Test F1 (Macro)", color="#e67e22")
    
    ax.set_ylabel("F1 Score (Macro)")
    ax.set_title("Generalization Gap Analysis: Investigating Overfitting vs Underfitting", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([m.split("(")[0].strip() for m in models_to_compare], rotation=15, ha="right")
    ax.set_ylim(0.7, 1.05)
    ax.legend(loc="lower right")
    plt.tight_layout()
    gen_path = os.path.join(plots_dir, "generalization_gap.png")
    plt.savefig(gen_path, dpi=300)
    plt.close()
    print(f"Saved: {gen_path}")


if __name__ == "__main__":
    main()
