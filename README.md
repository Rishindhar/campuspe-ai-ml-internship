# CampusPe AI/ML Internship Technical Assessment
## Intelligent Candidate-Job Suitability Evaluator

[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.14-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Build Status: Passing](https://img.shields.io/badge/Tests-5%2F5%20Passed-brightgreen.svg)]()

> A robust, leak-free, production-grade Machine Learning solution to evaluate candidate-job suitability using skills, experience, qualifications, and contextual semantic relevance. Built to resist adversarial keyword stuffing, overqualified domain mismatches, and unfamiliar profiles without external paid APIs.

---

## 1. Problem Statement & Overview

Recruitment platforms and applicant tracking systems (ATS) regularly suffer from two failure modes:
1. **Keyword Stuffing & Fluff**: Candidates spam technical buzzwords in skills headers without corresponding project experience, tricking surface-level search tools.
2. **Naive Tenure Bias**: Candidates with high years of experience in unrelated fields (e.g., 14 years in Sales) are mistakenly scored as suitable for technical engineering roles.

This solution provides a rigorous machine learning system that:
* Extracts structured entities from unstructured resumes and job descriptions (skills, experience years, education rank, and project depth).
* Engineers 16 domain-aware, semantic, and anti-adversarial features.
* Fits transformers strictly on training splits to prevent data leakage.
* Compares five modeling paradigms (Baseline Heuristic, Logistic Regression, Random Forest, Gradient Boosting, and Multi-Layer Perceptron).
* Exposes a callable Python function `predict(resume, job_description)` returning a JSON-serializable schema.
* Provides an interactive Flask Web UI supporting both direct text entry and PDF resume file uploads.

---

## 2. Repository Architecture

```
campuspe-matcher/
├── data/
│   ├── dataset_generator.py      # Reproducible multi-domain synthetic dataset generator
│   └── processed/
│       ├── dataset.csv           # Full 1,200 sample multi-domain dataset
│       ├── train.csv             # Stratified train split (70%, 839 pairs)
│       ├── val.csv               # Stratified validation split (15%, 178 pairs)
│       └── test.csv              # Stratified unseen test split (15%, 183 pairs)
├── src/
│   ├── __init__.py
│   ├── pdf_parser.py             # Zero-dependency FlateDecode & ASCII85 PDF text parser
│   ├── text_processor.py         # Section segmentation, taxonomy matcher, regex extractors
│   ├── feature_extractor.py      # 16 engineered features + Leak-free FeaturePipeline
│   ├── models.py                 # Baseline, Logistic, Random Forest, Gradient Boosting, MLP
│   └── predictor.py              # Core inference engine & callable predict() implementation
├── experiments/
│   ├── eda.py                    # Exploratory Data Analysis & visual generation script
│   ├── train.py                  # Model training, hyperparameter optimization & logging
│   ├── evaluate.py               # Test evaluation, confusion matrix & generalization curves
│   ├── error_analysis.py         # 5 challenging case studies & root-cause failure analysis
│   ├── experiment_log.json       # JSON log of metrics across all models and splits
│   ├── error_analysis_results.json# Detailed case-by-case diagnosis
│   └── plots/                    # High-resolution publication-quality visualizations
│       ├── eda_class_distribution.png
│       ├── eda_experience_vs_score.png
│       ├── eda_keyword_inflation_anomaly.png
│       ├── eda_domain_breakdown.png
│       ├── eda_correlation_heatmap.png
│       ├── model_comparison.png
│       ├── feature_importances.png
│       ├── confusion_matrix_champion.png
│       └── generalization_gap.png
├── models/
│   ├── champion_model.joblib     # Serialized champion model (Random Forest Ensemble)
│   └── feature_pipeline.joblib   # Fitted vectorizer, SVD, and standard scaler
├── templates/
│   └── index.html                # Responsive web interface supporting PDF uploads & presets
├── tests/
│   ├── test_predict.py           # Unit and regression test suite (5 test cases)
│   └── sample_resume.pdf         # Sample PDF resume generated for verification
├── app.py                        # Flask Web Application & REST API
├── predict.py                    # Root callable predict(resume, job_description) interface
├── CRITICAL_THINKING.md          # In-depth answers to the 6 Critical Thinking questions
├── requirements.txt              # Minimal dependencies
└── README.md                     # Comprehensive project documentation
```

---

## 3. Dataset Preparation Methodology

* **Generation**: `data/dataset_generator.py` programmatically builds 1,200 diverse, realistic resume-job pairs spanning 7 domains: `AI_ML`, `BACKEND`, `FRONTEND`, `DEVOPS`, `DATA_ENGINEERING`, `PRODUCT_MANAGEMENT`, and `MARKETING_SALES`.
* **Profile Distribution**:
  * `matched_perfect` (28%): High skill overlap, matching/exceeding tenure, relevant degree $\to$ `Suitable` (Score: 84–98).
  * `matched_moderate` (26%): 60% skill overlap, borderline experience $\to$ `Partially Suitable` (Score: 58–76).
  * `under_experienced` (12%): Junior applicant with requisite skills but tenure deficit $\to$ `Partially Suitable` / `Unsuitable` (Score: 35–52).
  * `missing_mandatory` (12%): Strong background missing 1–2 strict prerequisites $\to$ `Partially Suitable` / `Unsuitable` (Score: 40–58).
  * `keyword_stuffer` (6%, Adversarial): Stuffs all mandatory keywords into skills section with 0 years experience and empty project depth $\to$ `Unsuitable` (Score: 20–38).
  * `overqualified_wrong_domain` (5%, Adversarial): 10–16 years tenure in Sales/Marketing applying for Engineering $\to$ `Unsuitable` (Score: 10–28).
  * `career_switcher` (5%): Non-tech degree (e.g. Philosophy) with verified coding bootcamp and strong project implementations $\to$ `Partially Suitable` / `Suitable` (Score: 52–68).
  * `sparse` & `unrelated` (6%): Minimal bullet points or cross-domain mismatch $\to$ `Unsuitable` (Score: 8–42).
* **Splits**: Stratified 70% Train (839), 15% Validation (178), 15% Unseen Test (183).

---

## 4. Exploratory Data Analysis & Statistical Findings

Our statistical analysis (`experiments/eda.py`) revealed five meaningful patterns:

1. **Experience Delta Non-Linearity**: While candidate experience delta strongly correlates with score within the correct domain ($r = +0.62$), excess experience in an unrelated domain does not increase suitability. Treating experience as a linear feature without domain weighting introduces severe false positives.
2. **Lexical Keyword Inflation Anomaly**: Surface word overlap between resume and job description reaches up to 85% for adversarial keyword stuffers. Naive TF-IDF baseline models incorrectly classify them as `Suitable`, whereas our project-depth feature reveals near-zero substance.
3. **The Mandatory Prerequisite Cliff**: Missing even a single critical mandatory skill (e.g., Apache Spark for a streaming data engineer) creates a sharp drop from `Suitable` to `Partially Suitable`, creating a non-linear threshold boundary that linear models fail to model smoothly.
4. **Vocabulary & Document Asymmetry**: Job descriptions average 192.9 words of compact constraints, while resumes average 103.0 words of verb-heavy accomplishment statements. Normalizing vector lengths and calculating section-specific cosine similarities is essential to eliminate length bias.
5. **Career Switcher / Transferable Skill Boundary**: Applicants with non-traditional degrees but verified projects cluster between scores 52 and 68. This boundary exhibits higher variance and benefits significantly from calibrated probability outputs rather than rigid binary cutoffs.

Visualizations are saved under `experiments/plots/`.

---

## 5. Preprocessing & Feature Engineering

To prevent data leakage, vectorizers, SVD projections, and feature scalers are fit strictly on `train.csv`. The feature pipeline extracts 16 distinct indicators:

| Feature Index | Feature Name | Description |
| :---: | :--- | :--- |
| `0` | `skill_overlap_ratio` | Jaccard overlap on mandatory job skills |
| `1` | `preferred_skill_overlap_ratio` | Overlap on nice-to-have secondary skills |
| `2` | `missing_mandatory_count` | Number of missing core prerequisites |
| `3` | `cand_exp_years` | Extracted candidate years of experience |
| `4` | `req_exp_years` | Extracted required job years of experience |
| `5` | `exp_delta` | Candidate exp minus required exp |
| `6` | `exp_satisfaction_ratio` | Candidate exp / required exp ratio |
| `7` | `cand_degree_level` | Candidate ordinal qualification rank (1–5) |
| `8` | `req_degree_level` | Required ordinal qualification rank (1–5) |
| `9` | `degree_delta` | Candidate degree rank minus required rank |
| `10` | `tfidf_cosine_similarity` | Global TF-IDF unigram & bigram cosine similarity |
| `11` | `lsa_semantic_similarity` | Dense 25-dim TruncatedSVD contextual semantic similarity |
| `12` | `skills_vs_jd_similarity` | Cosine similarity between resume skills and JD requirements |
| `13` | `keyword_stuffing_ratio` | Ratio of skills listed in header lacking project evidence |
| `14` | `resume_jd_length_ratio` | Ratio of resume word count to JD word count |
| `15` | `total_cand_skills` | Total distinct technical skills identified |

---

## 6. Model Benchmarking & Experimental Results

We evaluated five modeling approaches using cross-validation and an independent unseen test set:

| Model Approach | Val Accuracy | Val Macro F1 | Val Score MAE | Test Macro F1 | Test Score MAE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline Heuristic (TF-IDF + Rules)** | 0.2584 | 0.1565 | 46.04 | 0.1536 | 48.97 |
| **Logistic Regression (L2 Regularized)** | 0.8483 | 0.8443 | 11.88 | 0.8336 | 12.30 |
| **Random Forest Ensemble (Champion)** | **0.9888** | **0.9888** | **6.96** | **0.9730** | **6.43** |
| **Gradient Boosted Trees** | 0.9663 | 0.9670 | 7.08 | 0.9673 | **6.19** |
| **Multi-Layer Perceptron (Neural Net)** | 0.9270 | 0.9263 | 7.04 | 0.9019 | 7.29 |

### Test Set Detailed Classification Report (Random Forest Champion)
```
                    precision    recall  f1-score   support
        Unsuitable     0.9783    0.9574    0.9677        47
Partially Suitable     0.9540    0.9881    0.9708        84
          Suitable     1.0000    0.9615    0.9804        52

          accuracy                         0.9727       183
         macro avg     0.9774    0.9690    0.9730       183
      weighted avg     0.9733    0.9727    0.9727       183
```

---

## 7. Error Analysis & Challenging Case Studies

We evaluated the champion model against five challenging edge cases in `experiments/error_analysis.py`:

1. **The Adversarial Keyword Stuffer**: Spams 15 ML buzzwords in header with 0 years experience.
   * *Result*: Predicted `Unsuitable` (Score: 55.4, Probability Unsuitable: 76.7%). Successfully penalized for 0 experience and lack of project depth.
2. **The Overqualified Candidate in Wrong Domain**: 14 years executive sales applying for Senior DevOps.
   * *Result*: Predicted `Unsuitable` (Score: 22.0, Probability Unsuitable: 94.9%). The model was not misled by high tenure.
3. **The Career Switcher / Bootcamp Graduate**: Philosophy degree with 2 years verified React experience.
   * *Result*: Predicted `Suitable` (Score: 92.3, Probability Suitable: 51.6%). Rewarded verified engineering execution despite non-traditional degree.
4. **Missing Single Critical Mandatory Prerequisite**: Strong data analyst missing Apache Spark streaming requirement.
   * *Result*: Predicted `Partially Suitable` (Score: 55.2). Appropriately downgraded.
5. **Sparse / Minimalist Resume**: 1-sentence resume with ambiguous details.
   * *Result*: Predicted `Unsuitable` (Score: 23.0, Probability Unsuitable: 91.3%).

---

## 8. Callable API Specification

The repository provides the mandatory Python function `predict(resume, job_description)` in both `predict.py` and `src/predictor.py`.

```python
from predict import predict

resume_text = "..."
job_description_text = "..."

result = predict(resume_text, job_description_text)
```

### JSON-Serializable Output Schema:
```json
{
  "matching_score": 91.5,
  "suitability": "Suitable",
  "class_probabilities": {
    "Unsuitable": 0.0,
    "Partially Suitable": 0.0085,
    "Suitable": 0.9915
  },
  "matched_skills": ["docker", "kubernetes", "postgresql", "python"],
  "missing_mandatory_requirements": [],
  "experience_assessment": {
    "candidate_experience_years": 5.0,
    "required_experience_years": 4.0,
    "experience_delta_years": 1.0,
    "status": "Meets or exceeds requirement (+1.0 years)"
  },
  "qualification_assessment": {
    "candidate_qualification": "B.tech",
    "required_qualification": "B.tech",
    "status": "Meets or exceeds educational requirements (B.tech)"
  },
  "prediction_explanation": {
    "summary": "Candidate is classified as 'Suitable' with an overall matching score of 91.5/100...",
    "score_breakdown": {
      "skill_coverage_pct": 100.0,
      "contextual_semantic_similarity_pct": 82.1,
      "experience_alignment_score": 41.6,
      "keyword_authenticity_pct": 100.0
    },
    "distinction_analysis": {
      "missing_information": [],
      "confirmed_mismatches": []
    },
    "key_strengths": ["Demonstrated core competencies in: docker, kubernetes, postgresql, python"],
    "areas_for_improvement": []
  }
}
```

---

## 9. Setup & Quickstart Guide

### 1. Prerequisites
Python 3.10 or higher.

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run Automated Tests
```bash
python -m unittest discover tests
```

### 4. Retrain Models & Regenerate Visualizations (Optional)
```bash
python data/dataset_generator.py
python experiments/eda.py
python experiments/train.py
python experiments/evaluate.py
python experiments/error_analysis.py
```

### 5. Launch the Web UI
```bash
python app.py
```
Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser. Supports PDF drag-and-drop upload and instant sample presets.

---

## 10. Critical Thinking Summary

All six critical thinking questions are answered in comprehensive detail in [CRITICAL_THINKING.md](CRITICAL_THINKING.md):
1. **Verifying 98% Accuracy**: Accuracy paradox, class collapse auditing, test split isolation, and calibration error.
2. **Root Cause Identification**: TreeSHAP feature attributions, intermediate extraction logging, and off-diagonal confusion matrix clustering.
3. **Improving Performance Without New Data**: Section-weighted embeddings, feature crosses, contrastive triplet loss, and cost-sensitive threshold tuning.
4. **Handling Unseen Skills**: Latent Semantic Analysis dense vectors, sub-word character n-grams, and open-vocabulary fallback mechanisms.
5. **Post-Deployment Monitoring**: Population Stability Index (PSI), Wasserstein distance, prediction drift tracking, and recruiter feedback loops.
6. **Key Limitations & Mitigations**: Fixed taxonomy scope, multi-column PDF layouts, and claim authenticity verification.

---

## 11. Assumptions, Limitations & AI Usage Disclosure

### Assumptions
* Resumes and job descriptions are primarily in English.
* Unspecified degrees default to non-degree / general background rather than triggering an immediate crash.
* Years of experience stated in career timelines reflect cumulative professional engagement.

### Limitations
* Extremely stylized multi-column or graphic canvas PDF resumes may experience text reordering during stream parsing.
* Self-reported accomplishments cannot be independently validated against external repositories without authenticated OAuth integrations.

### AI Usage Disclosure
Generative AI was utilized to draft initial synthetic training templates and boilerplate structure, followed by manual rigorous feature engineering, offline model optimization, cross-validation tuning, adversarial verification, and unit test validation in strict accordance with the CampusPe guidelines.
