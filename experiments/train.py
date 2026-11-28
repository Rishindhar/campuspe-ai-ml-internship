"""
CampusPe AI/ML Internship Technical Assessment
Model Training, Optimization, and Comparative Benchmarking

Trains baseline and 4 machine learning models on train.csv, evaluates on val.csv & test.csv,
computes metrics beyond accuracy (F1, Precision, Recall, MAE, RMSE), logs experiment results,
and serializes the champion model and feature pipeline.
"""

import os
import sys
import csv
import json

# Ensure repository root is in Python sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
    confusion_matrix
)

from src.feature_extractor import FeaturePipeline, FEATURE_NAMES
from src.models import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    IDX_TO_CLASS,
    BaselineHeuristicMatcher,
    LogisticRegressionModel,
    RandomForestModel,
    GradientBoostingModel,
    MLPNeuralNetworkModel
)

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")


def load_dataset(csv_path):
    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)


def extract_matrix(records, pipeline, is_train=False):
    resume_texts = [r["resume_text"] for r in records]
    jd_texts = [r["job_description_text"] for r in records]
    
    # Extract raw features for all records
    raw_feats = []
    for r in records:
        feat, _ = pipeline.extract_raw_features(r["resume_text"], r["job_description_text"])
        raw_feats.append(feat)
    raw_mat = np.array(raw_feats, dtype=np.float32)
    
    if is_train:
        pipeline.fit(resume_texts, jd_texts, raw_mat)
        
    scaled_mat = pipeline.scaler.transform(raw_mat)
    
    y_class = np.array([CLASS_TO_IDX[r["ground_truth_suitability"]] for r in records], dtype=np.int32)
    y_score = np.array([float(r["ground_truth_score"]) for r in records], dtype=np.float32)
    
    return scaled_mat, raw_mat, y_class, y_score


def evaluate_model(model, X_scaled, X_raw, y_class, y_score):
    if isinstance(model, BaselineHeuristicMatcher):
        preds_class, preds_score = model.predict(X_raw)
    else:
        preds_class, preds_score = model.predict(X_scaled)
        
    acc = accuracy_score(y_class, preds_class)
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(y_class, preds_class, average="macro", zero_division=0)
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(y_class, preds_class, average="weighted", zero_division=0)
    mae = mean_absolute_error(y_score, preds_score)
    rmse = root_mean_squared_error(y_score, preds_score)
    r2 = r2_score(y_score, preds_score)
    
    cm = confusion_matrix(y_class, preds_class).tolist()
    
    return {
        "accuracy": float(acc),
        "precision_macro": float(p_macro),
        "recall_macro": float(r_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(p_wt),
        "recall_weighted": float(r_wt),
        "f1_weighted": float(f1_wt),
        "score_mae": float(mae),
        "score_rmse": float(rmse),
        "score_r2": float(r2),
        "confusion_matrix": cm,
        "preds_class": preds_class.tolist(),
        "preds_score": preds_score.tolist()
    }


def main():
    base_dir = os.path.dirname(os.path.dirname(__file__))
    data_dir = os.path.join(base_dir, "data", "processed")
    models_dir = os.path.join(base_dir, "models")
    plots_dir = os.path.join(base_dir, "experiments", "plots")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    
    train_records = load_dataset(os.path.join(data_dir, "train.csv"))
    val_records = load_dataset(os.path.join(data_dir, "val.csv"))
    test_records = load_dataset(os.path.join(data_dir, "test.csv"))
    
    print(f"Data Loaded: Train={len(train_records)}, Val={len(val_records)}, Test={len(test_records)}")
    
    pipeline = FeaturePipeline()
    X_train_sc, X_train_raw, y_train_cls, y_train_sc = extract_matrix(train_records, pipeline, is_train=True)
    X_val_sc, X_val_raw, y_val_cls, y_val_sc = extract_matrix(val_records, pipeline, is_train=False)
    X_test_sc, X_test_raw, y_test_cls, y_test_sc = extract_matrix(test_records, pipeline, is_train=False)
    
    # Save fitted pipeline
    pipeline_path = os.path.join(models_dir, "feature_pipeline.joblib")
    pipeline.save(pipeline_path)
    print(f"Fitted Feature Pipeline saved to {pipeline_path}")
    
    models = [
        BaselineHeuristicMatcher(),
        LogisticRegressionModel(C=1.5),
        RandomForestModel(n_estimators=120, max_depth=7),
        GradientBoostingModel(n_estimators=120, learning_rate=0.08, max_depth=4),
        MLPNeuralNetworkModel(hidden_layer_sizes=(64, 32), alpha=0.005)
    ]
    
    experiment_results = {}
    
    print("\n" + "="*80)
    print(f"{'MODEL NAME':<34} | {'VAL ACC':<8} | {'VAL F1':<8} | {'VAL MAE':<8} | {'TEST F1':<8} | {'TEST MAE':<8}")
    print("="*80)
    
    best_model = None
    best_f1 = -1.0
    
    for m in models:
        # Fit on training data
        if not isinstance(m, BaselineHeuristicMatcher):
            m.fit(X_train_sc, y_train_cls, y_train_sc)
        else:
            m.fit(X_train_raw, y_train_cls, y_train_sc)
            
        train_res = evaluate_model(m, X_train_sc, X_train_raw, y_train_cls, y_train_sc)
        val_res = evaluate_model(m, X_val_sc, X_val_raw, y_val_cls, y_val_sc)
        test_res = evaluate_model(m, X_test_sc, X_test_raw, y_test_cls, y_test_sc)
        
        experiment_results[m.name] = {
            "train": train_res,
            "val": val_res,
            "test": test_res
        }
        
        print(f"{m.name:<34} | {val_res['accuracy']:<8.4f} | {val_res['f1_macro']:<8.4f} | {val_res['score_mae']:<8.2f} | {test_res['f1_macro']:<8.4f} | {test_res['score_mae']:<8.2f}")
        
        if val_res["f1_macro"] > best_f1:
            best_f1 = val_res["f1_macro"]
            best_model = m
            
    print("="*80)
    print(f"Champion Model Selected: {best_model.name} (Val F1 Macro: {best_f1:.4f})")
    
    # Save best model
    champion_path = os.path.join(models_dir, "champion_model.joblib")
    joblib.dump(best_model, champion_path)
    print(f"Saved champion model to {champion_path}")
    
    # Save experiment logs
    log_path = os.path.join(base_dir, "experiments", "experiment_log.json")
    with open(log_path, "w", encoding="utf-8") as f:
        # Clean json serializable output
        clean_log = {}
        for name, data in experiment_results.items():
            clean_log[name] = {
                split: {k: v for k, v in metrics.items() if k not in ["preds_class", "preds_score"]}
                for split, metrics in data.items()
            }
        json.dump(clean_log, f, indent=2)
    print(f"Experiment logs written to {log_path}")

    # -------------------------------------------------------------
    # PLOT: Model Comparison Bar Chart
    # -------------------------------------------------------------
    names = list(experiment_results.keys())
    val_f1s = [experiment_results[n]["val"]["f1_macro"] for n in names]
    test_f1s = [experiment_results[n]["test"]["f1_macro"] for n in names]
    test_maes = [experiment_results[n]["test"]["score_mae"] for n in names]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    x = np.arange(len(names))
    width = 0.35
    
    ax1.bar(x - width/2, val_f1s, width, label="Val F1 (Macro)", color="#3498db")
    ax1.bar(x + width/2, test_f1s, width, label="Test F1 (Macro)", color="#2ecc71")
    ax1.set_ylabel("F1 Score (Macro)")
    ax1.set_title("Model Comparison: Classification F1-Score", fontsize=11, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([n.split("(")[0].strip() for n in names], rotation=25, ha="right")
    ax1.set_ylim(0, 1.05)
    ax1.legend()
    
    ax2.bar(x, test_maes, color="#e67e22", width=0.5, edgecolor="black")
    ax2.set_ylabel("Score MAE (Lower is Better)")
    ax2.set_title("Model Comparison: Score Error (MAE)", fontsize=11, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([n.split("(")[0].strip() for n in names], rotation=25, ha="right")
    for i, v in enumerate(test_maes):
        ax2.text(i, v + 0.3, f"{v:.1f}", ha="center", fontweight="bold")
        
    plt.tight_layout()
    comp_plot_path = os.path.join(plots_dir, "model_comparison.png")
    plt.savefig(comp_plot_path, dpi=300)
    plt.close()
    print(f"Saved: {comp_plot_path}")

    # -------------------------------------------------------------
    # PLOT: Feature Importances from Champion Model
    # -------------------------------------------------------------
    if hasattr(best_model, "clf") and hasattr(best_model.clf, "feature_importances_"):
        importances = best_model.clf.feature_importances_
        indices = np.argsort(importances)
        
        plt.figure(figsize=(10, 6))
        plt.title(f"Feature Importances: {best_model.name}", fontsize=12, fontweight="bold")
        plt.barh(range(len(indices)), importances[indices], color="#16a085", align="center")
        plt.yticks(range(len(indices)), [FEATURE_NAMES[i] for i in indices])
        plt.xlabel("Relative Gini / Split Importance")
        plt.tight_layout()
        fi_path = os.path.join(plots_dir, "feature_importances.png")
        plt.savefig(fi_path, dpi=300)
        plt.close()
        print(f"Saved: {fi_path}")

if __name__ == "__main__":
    main()
