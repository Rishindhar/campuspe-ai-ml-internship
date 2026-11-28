# CampusPe AI/ML Internship Technical Assessment
## Submission Compliance Checklist & Rubric Mapping

This checklist maps every requirement from the CampusPe assignment specification to its implementation in this repository.

---

### Requirement 1: Problem Statement
- [x] Evaluates candidate-job suitability using skills, experience, qualifications, and contextual relevance.
- [x] Minimizes misleading predictions (anti-adversarial keyword stuffing detection, cross-domain tenure penalty).
- [x] Demonstrates reliability across unfamiliar profiles and unseen job descriptions.
  - **Implementation**: [`src/feature_extractor.py`](src/feature_extractor.py), [`src/predictor.py`](src/predictor.py)

---

### Requirement 2: Assignment Requirements

#### A. Research and Dataset Preparation
- [x] Independent dataset generation without reliance on pre-provided data.
- [x] 1,200 diverse resume-job pairs spanning 7 domains (`AI_ML`, `BACKEND`, `FRONTEND`, `DEVOPS`, `DATA_ENGINEERING`, `PRODUCT_MANAGEMENT`, `MARKETING_SALES`).
- [x] Includes difficult edge cases: keyword stuffers, overqualified domain mismatches, career switchers, missing prerequisites.
- [x] Stratified Train (70%), Validation (15%), and Test (15%) splits strictly preserved.
  - **Implementation**: [`data/dataset_generator.py`](data/dataset_generator.py), [`data/processed/`](data/processed/)

#### B. Data Analysis and Pattern Recognition
- [x] Exploratory and statistical analysis performed.
- [x] Correlations, distributions, and misleading patterns identified.
- [x] At least five meaningful findings documented and supported by data and charts.
  - **Implementation**: [`experiments/eda.py`](experiments/eda.py), [`experiments/plots/`](experiments/plots/), [`README.md`](README.md#4-exploratory-data-analysis--statistical-findings)

#### C. Preprocessing and Feature Engineering
- [x] Unstructured text processed (resumes & JDs segmented into headers, skills, experience, education, projects).
- [x] 16 engineered features capturing taxonomy, n-grams, dense SVD semantic similarities, experience delta, degree delta.
- [x] Anti-adversarial keyword stuffing penalty calculated (`keyword_stuffing_ratio`).
- [x] Strict prevention of data leakage (transformers/scalers fit solely on `train.csv`).
  - **Implementation**: [`src/text_processor.py`](src/text_processor.py), [`src/feature_extractor.py`](src/feature_extractor.py)

#### D. Machine Learning and Predictive Modelling
- [x] Baseline established: Heuristic Rule + TF-IDF Matcher.
- [x] Compared at least three modeling approaches:
  1. Logistic Regression (L2 Regularized) + Ridge
  2. Random Forest Ensemble (Champion)
  3. Gradient Boosted Decision Trees
  4. Multi-Layer Perceptron (Neural Network)
- [x] Hyperparameter tuning and experiment logging.
- [x] Champion model serialized to disk.
  - **Implementation**: [`src/models.py`](src/models.py), [`experiments/train.py`](experiments/train.py), [`models/champion_model.joblib`](models/champion_model.joblib)

#### E. Model Evaluation and Error Analysis
- [x] Comprehensive metrics beyond accuracy: Macro F1, Weighted F1, Precision, Recall, MAE, RMSE, Confusion Matrix.
- [x] Overfitting/underfitting analyzed across Train vs Val vs Test splits.
- [x] Analyzed at least five incorrect or challenging cases:
  - Case 1: Adversarial Keyword Stuffer
  - Case 2: Senior Overqualified in Wrong Domain
  - Case 3: Career Switcher / Bootcamp Graduate
  - Case 4: Missing Critical Mandatory Prerequisite
  - Case 5: Sparse / Minimalist Profile
- [x] Concrete system improvements recommended.
  - **Implementation**: [`experiments/evaluate.py`](experiments/evaluate.py), [`experiments/error_analysis.py`](experiments/error_analysis.py), [`experiments/plots/confusion_matrix_champion.png`](experiments/plots/confusion_matrix_champion.png)

---

### Requirement 3: Input, Output and Basic UI
- [x] Input: Resume and Job Description (plain text).
- [x] Output: Matching score (0-100), suitability (`Suitable`, `Partially Suitable`, `Unsuitable`), matched skills, missing mandatory requirements, experience & qualification assessment, prediction explanation.
- [x] Clear distinction between missing information and confirmed mismatches.
- [x] Mandatory callable Python function `predict(resume, job_description)` returning JSON-serializable dictionary.
- [x] Interactive UI: Flask web application supporting PDF resume upload, text entry, and display of all prediction outputs.
  - **Implementation**: [`predict.py`](predict.py), [`src/predictor.py`](src/predictor.py), [`src/pdf_parser.py`](src/pdf_parser.py), [`app.py`](app.py), [`templates/index.html`](templates/index.html)

---

### Requirement 4: Critical Thinking
- [x] Question 1: Verifying 98% accuracy (accuracy paradox, class collapse, leakage, calibration).
- [x] Question 2: Root-cause identification (TreeSHAP, confusion matrix off-diagonals, extraction logging).
- [x] Question 3: Improving performance without collecting additional data (feature crosses, section weights, contrastive triplet loss, threshold tuning).
- [x] Question 4: Handling unseen skills, job roles, and candidate profiles (dense latent semantic embeddings, sub-word n-grams, open-world fallback).
- [x] Question 5: Monitoring post-deployment degradation (Population Stability Index, Wasserstein distance, prediction drift, recruiter feedback).
- [x] Question 6: Three significant limitations with experimental evidence and concrete mitigations.
  - **Implementation**: [`CRITICAL_THINKING.md`](CRITICAL_THINKING.md)

---

### Requirement 5 & 6: Independent Evaluation & Technical Guidelines
- [x] Python 3.10+ standard libraries and ML/NLP packages (scikit-learn, numpy, scipy, matplotlib, flask, reportlab).
- [x] Zero external paid APIs required (completely self-contained and reproducible offline).
- [x] Handles unseen test scenarios without manual code modification or retraining.
- [x] Automated unit test suite passing (`python -m unittest discover tests`).
- [x] One-click evaluation script (`python run_all.py`).
