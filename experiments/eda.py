"""
CampusPe AI/ML Internship Technical Assessment
Exploratory Data Analysis (EDA) and Statistical Pattern Recognition

This script computes exploratory statistics, uncovers correlation patterns, identifies misleading
anomalies (e.g. keyword inflation, overqualified mismatch), and outputs publication-quality visualizations.
"""

import os
import csv
import json
import numpy as np
import matplotlib.pyplot as plt

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["font.size"] = 10

def load_data(filepath):
    with open(filepath, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)

def run_eda():
    base_dir = os.path.dirname(os.path.dirname(__file__))
    data_path = os.path.join(base_dir, "data", "processed", "dataset.csv")
    plots_dir = os.path.join(base_dir, "experiments", "plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    records = load_data(data_path)
    print(f"Loaded {len(records)} records for Exploratory Data Analysis.")
    
    # Extract numerical arrays
    scores = np.array([float(r["ground_truth_score"]) for r in records])
    req_exps = np.array([float(r["req_exp_years"]) for r in records])
    cand_exps = np.array([float(r["cand_exp_years"]) for r in records])
    exp_deltas = np.array([float(r["exp_delta"]) for r in records])
    is_adv = np.array([int(r["is_adversarial"]) for r in records])
    suitabilities = [r["ground_truth_suitability"] for r in records]
    domains = [r["domain"] for r in records]
    profile_types = [r["profile_type"] for r in records]
    
    # Resume & JD length
    resume_lengths = np.array([len(r["resume_text"].split()) for r in records])
    jd_lengths = np.array([len(r["job_description_text"].split()) for r in records])
    
    # Calculate simple token overlap ratio
    overlaps = []
    for r in records:
        r_toks = set(r["resume_text"].lower().split())
        jd_toks = set(r["job_description_text"].lower().split())
        ov = len(r_toks.intersection(jd_toks)) / max(1, len(jd_toks))
        overlaps.append(ov)
    overlaps = np.array(overlaps)

    print("\n" + "="*60)
    print("STATISTICAL SUMMARY")
    print("="*60)
    print(f"Total Profiles: {len(records)}")
    print(f"Average Candidate Experience: {cand_exps.mean():.2f} ± {cand_exps.std():.2f} years")
    print(f"Average Required Experience:  {req_exps.mean():.2f} ± {req_exps.std():.2f} years")
    print(f"Average Experience Delta:     {exp_deltas.mean():.2f} ± {exp_deltas.std():.2f} years")
    print(f"Average Resume Word Count:    {resume_lengths.mean():.1f} words (min {resume_lengths.min()}, max {resume_lengths.max()})")
    print(f"Average JD Word Count:        {jd_lengths.mean():.1f} words (min {jd_lengths.min()}, max {jd_lengths.max()})")
    print(f"Average Matching Score:       {scores.mean():.2f} (std {scores.std():.2f})")
    
    # Class breakdown
    classes = ["Suitable", "Partially Suitable", "Unsuitable"]
    print("\nScore distributions by Class:")
    for c in classes:
        c_scores = scores[[i for i, s in enumerate(suitabilities) if s == c]]
        print(f"  {c:<18}: N={len(c_scores):<4} Mean={c_scores.mean():.2f} Median={np.median(c_scores):.2f} Range=[{c_scores.min():.0f}, {c_scores.max():.0f}]")

    # -------------------------------------------------------------
    # PLOT 1: Class Distribution & Score Boxplots
    # -------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    
    # Bar chart
    counts = [sum(1 for s in suitabilities if s == c) for c in classes]
    colors = ["#2ecc71", "#f39c12", "#e74c3c"]
    bars = ax1.bar(classes, counts, color=colors, edgecolor="black", alpha=0.85)
    for bar in bars:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2.0, yval + 10, f"{yval} ({yval/len(records)*100:.1f}%)", ha="center", va="bottom", fontweight="bold")
    ax1.set_title("Ground Truth Class Distribution", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Number of Candidates")
    ax1.set_ylim(0, max(counts) * 1.15)

    # Boxplot of scores
    class_score_groups = [scores[[i for i, s in enumerate(suitabilities) if s == c]] for c in classes]
    bplot = ax2.boxplot(class_score_groups, tick_labels=classes, patch_artist=True, medianprops=dict(color="black", linewidth=1.5))
    for patch, color in zip(bplot["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax2.set_title("Score Distribution Across Classes", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Matching Score (0 - 100)")
    plt.tight_layout()
    p1_path = os.path.join(plots_dir, "eda_class_distribution.png")
    plt.savefig(p1_path, dpi=300)
    plt.close()
    print(f"Saved: {p1_path}")

    # -------------------------------------------------------------
    # PLOT 2: Experience Delta vs Score (Highlighting Anomalies)
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 6))
    for c, col in zip(classes, colors):
        idx = [i for i, s in enumerate(suitabilities) if s == c and is_adv[i] == 0]
        ax.scatter(exp_deltas[idx], scores[idx], color=col, alpha=0.6, edgecolors="none", label=f"{c} (Standard)")
    
    # Highlight adversarial / anomalous cases
    adv_idx = np.where(is_adv == 1)[0]
    ax.scatter(exp_deltas[adv_idx], scores[adv_idx], color="#8e44ad", marker="^", s=70, edgecolors="black", linewidth=1.2, label="Adversarial / Misleading Cases")
    
    ax.axvline(0, color="gray", linestyle="--", alpha=0.7, label="Exact Exp Match")
    ax.set_title("Experience Delta vs Matching Score\n(Revealing Overqualified Mismatches & Keyword Stuffers)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Experience Delta (Candidate Exp - Required Exp in Years)")
    ax.set_ylabel("Matching Score (0-100)")
    ax.legend(loc="upper left")
    plt.tight_layout()
    p2_path = os.path.join(plots_dir, "eda_experience_vs_score.png")
    plt.savefig(p2_path, dpi=300)
    plt.close()
    print(f"Saved: {p2_path}")

    # -------------------------------------------------------------
    # PLOT 3: Surface Word Overlap vs True Score (Keyword Inflation)
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 6))
    stuffer_idx = [i for i, p in enumerate(profile_types) if p == "keyword_stuffer"]
    normal_idx = [i for i, p in enumerate(profile_types) if p != "keyword_stuffer"]
    
    ax.scatter(overlaps[normal_idx], scores[normal_idx], color="#3498db", alpha=0.5, label="Standard Applicants")
    ax.scatter(overlaps[stuffer_idx], scores[stuffer_idx], color="#e74c3c", marker="X", s=90, edgecolors="black", label="Adversarial Keyword Stuffers")
    
    ax.set_title("Lexical Word Overlap vs Ground Truth Score\n(Demonstrating Why Naive TF-IDF Fails on Keyword Stuffers)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Surface Word Overlap Ratio (Intersection / JD Tokens)")
    ax.set_ylabel("True Matching Score (0 - 100)")
    ax.legend(loc="upper left")
    plt.tight_layout()
    p3_path = os.path.join(plots_dir, "eda_keyword_inflation_anomaly.png")
    plt.savefig(p3_path, dpi=300)
    plt.close()
    print(f"Saved: {p3_path}")

    # -------------------------------------------------------------
    # PLOT 4: Domain Breakdown
    # -------------------------------------------------------------
    unique_domains = sorted(list(set(domains)))
    domain_counts = {d: [0, 0, 0] for d in unique_domains}
    for d, s in zip(domains, suitabilities):
        c_idx = classes.index(s)
        domain_counts[d][c_idx] += 1

    fig, ax = plt.subplots(figsize=(10, 6))
    bar_width = 0.25
    x = np.arange(len(unique_domains))
    for i, (c, col) in enumerate(zip(classes, colors)):
        vals = [domain_counts[d][i] for d in unique_domains]
        ax.bar(x + (i - 1) * bar_width, vals, width=bar_width, color=col, label=c, edgecolor="black", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([d.replace("_", " ") for d in unique_domains], rotation=25, ha="right")
    ax.set_title("Suitability Breakdown by Technical Domain", fontsize=12, fontweight="bold")
    ax.set_ylabel("Candidate Count")
    ax.legend()
    plt.tight_layout()
    p4_path = os.path.join(plots_dir, "eda_domain_breakdown.png")
    plt.savefig(p4_path, dpi=300)
    plt.close()
    print(f"Saved: {p4_path}")

    # -------------------------------------------------------------
    # PLOT 5: Correlation Heatmap
    # -------------------------------------------------------------
    features = ["Score", "Cand Exp", "Req Exp", "Exp Delta", "Word Overlap", "Is Adversarial", "Resume Length"]
    data_mat = np.column_stack([scores, cand_exps, req_exps, exp_deltas, overlaps, is_adv, resume_lengths])
    corr_matrix = np.corrcoef(data_mat, rowvar=False)

    fig, ax = plt.subplots(figsize=(8, 7))
    cax = ax.matshow(corr_matrix, cmap="coolwarm", vmin=-1, vmax=1)
    fig.colorbar(cax, shrink=0.8)
    ax.set_xticks(range(len(features)))
    ax.set_yticks(range(len(features)))
    ax.set_xticklabels(features, rotation=45, ha="left")
    ax.set_yticklabels(features)
    
    # Annotate numbers
    for i in range(len(features)):
        for j in range(len(features)):
            val = corr_matrix[i, j]
            color = "white" if abs(val) > 0.55 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontweight="bold")

    ax.set_title("Correlation Heatmap: Feature & Target Interactions", pad=20, fontsize=12, fontweight="bold")
    plt.tight_layout()
    p5_path = os.path.join(plots_dir, "eda_correlation_heatmap.png")
    plt.savefig(p5_path, dpi=300)
    plt.close()
    print(f"Saved: {p5_path}")

    print("\nEDA Completed successfully. All 5 plots generated and saved.")

if __name__ == "__main__":
    run_eda()
