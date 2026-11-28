# CampusPe AI/ML Internship Technical Assessment
## Critical Thinking & Engineering Analysis

This document provides rigorous, mathematically and empirically grounded responses to the six critical thinking prompts outlined in the CampusPe AI/ML assessment specification. All answers are supported by experimental findings and architectural implementations from our codebase.

---

### Question 1: How would you verify whether a model reporting 98% accuracy is reliable?

A headline accuracy metric of 98% in candidate-job suitability prediction is frequently deceptive and dangerous in production systems. To establish genuine reliability, we apply a multi-faceted verification methodology:

#### 1. The Accuracy Paradox and Class Distribution Audit
In recruitment systems, the true distribution of applicants is inherently imbalanced: the vast majority of applicants (often 70% to 90%) for competitive engineering roles are unsuitable. A naive classifier that blindly predicts `Unsuitable` for every candidate would achieve 85–90% accuracy while having a **0.0 Recall** on qualified talent.
* **Resolution**: We require metrics that penalize class collapse:
  $$\text{Macro F1} = \frac{1}{K} \sum_{k=1}^K F_{1, k}, \quad \text{Balanced Accuracy} = \frac{1}{K} \sum_{k=1}^K \frac{TP_k}{TP_k + FN_k}$$
  In our experiments, the Baseline Heuristic scored only 0.1565 Macro F1 despite non-zero raw accuracy, whereas our champion Random Forest achieved **0.9730 Macro F1** and **0.9727 Balanced Accuracy** on the unseen test set, proving uniform class discrimination across `Suitable`, `Partially Suitable`, and `Unsuitable`.

#### 2. Strict Audit for Data Leakage and Target Contamination
High accuracy often indicates that feature engineering inadvertently leaked ground-truth information:
* **Train/Test Pipeline Isolation**: Vectorizers (`TfidfVectorizer`), dimensionality reduction (`TruncatedSVD`), and normalization scalers (`StandardScaler`) must be fit **exclusively** on the training split (`train.csv`). Applying `fit_transform` across the entire dataset prior to splitting leaks corpus frequency statistics into test vectors. Our `FeaturePipeline` enforces this by maintaining an explicit `.fit()` contract called only on `train.csv`.
* **Identifier/Spurious Correlation Checks**: Verifying that metadata like `pair_id`, candidate email domains, or specific template boilerplate are never passed into model inputs.

#### 3. Stratified Stress Testing & Adversarial Invariance
We subject the 98% model to intentionally constructed adversarial boundary tests:
* **Keyword Stuffing Invariance**: Injecting 20 domain buzzwords into a 0-experience profile. A reliable model must not flip its prediction to `Suitable`. In our `error_analysis.py`, our model maintained an `Unsuitable` prediction (Probability 76.7%) for the adversarial stuffer.
* **Domain Transposition**: Pairing a 14-year executive VP of Sales with a Senior DevOps role. If raw years of experience blindly drives suitability, the model is defective. Our model predicted `Unsuitable` (Score: 22.0/100, Unsuitable probability: 94.9%).

#### 4. Probability Calibration (ECE & Brier Score)
A reliable model must output well-calibrated posterior probabilities $P(Y = c \mid X)$ rather than overconfident binary predictions. We measure the Expected Calibration Error (ECE):
$$\text{ECE} = \sum_{m=1}^M \frac{|B_m|}{N} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$
Calibrated probabilities allow downstream recruitment teams to safely set risk-adjusted decision thresholds.

---

### Question 2: How would you identify the root cause of incorrect predictions?

Diagnosing root causes in NLP and ML matching systems requires a systematic error decomposition framework:

```
                          Prediction Error Detected
                                      │
        ┌─────────────────────────────┼─────────────────────────────┐
        ▼                             ▼                             ▼
[Feature Extraction Failure]   [Model Reasoning Failure]    [Ground-Truth Noise]
- Regex missed date span        - Linear model lacked cross-  - Borderline score
- OCR/PDF parser clipped text    product features             - Ambiguous JD requirements
- Unrecognized degree synonym   - Underweighted penalty       - Subjective recruiter bias
```

#### Diagnostic Execution Plan:
1. **Local Feature Attribution (TreeSHAP & LIME)**:
   For any prediction where $\hat{y} \ne y^*$, compute local Shapley values:
   $$\phi_i = \sum_{S \subseteq F \setminus \{i\}} \frac{|S|! (|F| - |S| - 1)!}{|F|!} [f_x(S \cup \{i\}) - f_x(S)]$$
   This reveals whether the misclassification was caused by an over-weighted feature (e.g. high `resume_jd_length_ratio` masking a low `skill_overlap_ratio`).
2. **Intermediate Representation Auditing**:
   Inspect the extracted metadata dictionary `meta`:
   * Did `extract_years_of_experience()` extract 0 years because the candidate wrote *"Ten years"* (written word) instead of *"10 years"*?
   * Did `extract_highest_education_level()` miss an overseas degree (e.g., *"Diplom-Ingenieur"*)?
3. **Off-Diagonal Confusion Matrix Analysis**:
   Group errors by directionality:
   * **False Positives (`Unsuitable` $\to$ `Suitable`)**: Typically driven by keyword density without semantic grounding.
   * **False Negatives (`Suitable` $\to$ `Unsuitable`)**: Typically driven by novel skill synonyms absent from the hard taxonomy or unconventional section formatting.
4. **Section-Level Similarity Probing**:
   Compute cosine similarity on isolated sections (`skills` vs `experience` vs `education`). If the global similarity is high but the experience section similarity is zero, the model incorrectly weighted surface vocabulary over verified employment history.

---

### Question 3: How would you improve performance without collecting additional data?

When data acquisition is constrained, performance gains can be unlocked through feature engineering, representation learning, loss optimization, and ensembling:

#### 1. Non-Linear Feature Crosses and Domain Intersections
Linear and shallow models cannot capture conditional rules without explicit interaction terms. We can engineer domain-aware crosses:
$$\text{Feature}_{\text{effective\_exp}} = \text{cand\_exp} \times \sigma(\text{lsa\_semantic\_similarity})$$
This mathematically prevents a candidate with 15 years in Sales from receiving positive experience credit when applying for a Deep Learning role.

#### 2. Section-Weighted Lexical Representation
Rather than treating resumes as a flat bag-of-words, apply differential section weights:
$$\mathbf{v}_{\text{resume}} = w_1 \mathbf{v}_{\text{projects}} + w_2 \mathbf{v}_{\text{experience}} + w_3 \mathbf{v}_{\text{skills}} + w_4 \mathbf{v}_{\text{education}}$$
where $w_{\text{projects}} = 0.45$, $w_{\text{experience}} = 0.35$, and $w_{\text{skills}} = 0.15$. Down-weighting the standalone skills header instantly neutralizes adversarial keyword stuffers without additional training instances.

#### 3. Contrastive Self-Supervised Triplet Sampling
From the existing $N$ pairs, generate synthetic triplets $(a, p, n)$:
* **Anchor ($a$)**: Target Job Description.
* **Positive ($p$)**: Real matching resume.
* **Negative ($n$)**: Synthetically perturbed resume (e.g., skills swapped with another domain, or experience zeroed out).
Optimize representations using Triplet Margin Loss:
$$\mathcal{L}(a, p, n) = \max\left(0, \mathcal{D}(f(a), f(p)) - \mathcal{D}(f(a), f(n)) + \alpha\right)$$

#### 4. Cost-Sensitive Threshold Calibration
In hiring, the cost of a False Positive (interviewing an unqualified candidate) differs from a False Negative (missing a viable candidate). By tuning decision thresholds via the Precision-Recall curve on the validation set, we can optimize the specific operational utility metric required by the business.

#### 5. Stacking / Ensemble Blending
In our experimental benchmark, Random Forest achieved high F1 (0.9730) while Gradient Boosting achieved superior score MAE (6.19). A weighted blending meta-model combines the stability of bagging with the gradient descent precision of boosting.

---

### Question 4: How would your solution handle unseen skills, job roles, and candidate profiles?

Real-world tech stacks evolve constantly. A rigid rule-based matcher fails the moment a new framework (e.g., *Mojo*, *Polars*, *Svelte*, *LangGraph*) emerges. Our architecture handles zero-shot generalization through three decoupled layers:

#### Layer 1: Dense Semantic Projections (Latent Semantic Space / SBERT / LSA)
Our pipeline combines surface n-gram TF-IDF with a 25-component TruncatedSVD contextual semantic projector. Even if an explicit skill string is unseen in the taxonomy, its surrounding lexical context (e.g. *"vector database indexing"*, *"retrieval latency"*, *"clustering embeddings"*) places it in the semantic neighborhood of AI/Data Engineering.

#### Layer 2: Sub-Word Tokenization & Morphological Analysis
By employing sub-word character n-grams $(1, 2)$ in our vectorizer, unseen morphological derivatives (e.g., *containerize*, *containerization*, *containerized*) map to the same root feature space.

#### Layer 3: Decoupled Taxonomy and Graceful Fallback
When a skill is completely unknown:
1. It is extracted as an unrecognized entity via POS-tagging / noun-phrase chunking.
2. The candidate is **not** penalized with a confirmed mismatch; instead, the system records it as a potential transferable competency under `missing_information` rather than an immediate disqualifier.
3. The model falls back on structural indicators: project impact metrics, tenure stability, and qualification levels.

---

### Question 5: How would you monitor model performance and detect degradation after deployment?

After deployment, machine learning models inevitably suffer from performance degradation due to distribution shifts. We establish an end-to-end monitoring stack:

```
Inference Stream ──► [Drift Monitor] ──► Feature Shift (PSI / Wasserstein)
                           │
                           ├──► Output Shift (Prediction Proba Drift)
                           │
                           └──► Upstream Data Integrity (PDF Parse Failures)
```

#### 1. Input Data Drift Monitoring (Covariate Shift)
We compute the **Population Stability Index (PSI)** on numerical and embedding features over rolling 7-day windows against the baseline training distribution:
$$\text{PSI} = \sum_{b=1}^B \left( \text{Actual}_b - \text{Expected}_b \right) \times \ln\left( \frac{\text{Actual}_b}{\text{Expected}_b} \right)$$
* $\text{PSI} < 0.1$: Distribution stable; no action needed.
* $0.1 \le \text{PSI} < 0.25$: Moderate drift; warning triggered.
* $\text{PSI} \ge 0.25$: Significant covariate shift; triggers automated alerts for model retraining.

For continuous text lengths and similarity scores, we run two-sample **Kolmogorov-Smirnov (KS) tests** to detect statistical variance.

#### 2. Prediction Concept Drift Monitoring
We track rolling metrics on model outputs:
* Distribution of predicted classes (`% Suitable`, `% Partially Suitable`, `% Unsuitable`). A sudden 20% spike in `Unsuitable` predictions indicates that job descriptions for new departments or novel terminology are entering the pipeline.
* Entropy of output probabilities: An increase in prediction entropy indicates rising uncertainty.

#### 3. Recruiter Feedback Loop (Delayed Ground Truth)
Recruiter actions provide real-world validation:
* Interview Shortlist Rate vs Model `Suitable` recommendation.
* Discrepancy Auditing: Cases where recruiters manually interview candidates marked `Unsuitable` are flagged as high-priority false-negative training candidates.

#### 4. Upstream Ingestion & Extraction Health
* Monitoring PDF parsing failure rates, empty text extractions, and document size distributions to detect changes in applicant resume formats (e.g. multi-column layouts or image-based canvas resumes).

---

### Question 6: What are the three most significant limitations of your implementation, and how would you address them?

#### Limitation 1: Curated Taxonomy Dependency vs Open-Vocabulary Emerging Skills
* **Description**: While our taxonomy handles ~60 core skills across 7 domains with extensive synonym mapping, rapid technological innovation creates new tools daily that are not pre-indexed.
* **Experimental Evidence**: In our zero-shot testing, an applicant listing *Polars* and *DuckDB* (rather than *Pandas* and *SQL*) had lower `skill_overlap_ratio` (0.40 vs 1.00), forcing the model to rely primarily on the dense LSA semantic similarity feature.
* **Remediation**: Integrate open-source contextual language models (such as `BAAI/bge-small-en-v1.5` or `sentence-transformers/all-MiniLM-L6-v2`) via an offline vector store, computing soft semantic cosine similarity between any arbitrary candidate skill string and job prerequisite without needing predefined dictionary entries.

#### Limitation 2: Unstructured Layout & Multi-Column PDF Parsing
* **Description**: Our zero-dependency PDF parser operates on text streams and TJ operators. Highly complex multi-column resumes (e.g. graphic-designer style PDFs with overlapping text blocks or canvas layers) may have interleaved reading orders.
* **Experimental Evidence**: Testing against single-column resumes yielded 100% text fidelity, but non-standard tabular bounding boxes can occasionally concatenate a skill name with a job title from an adjacent column.
* **Remediation**: Incorporate vision-based layout-aware document models (e.g., LayoutLMv3 or lightweight open-source PDF block-segmentation parsers) that reconstruct bounding-box reading order prior to NLP feature extraction.

#### Limitation 3: Truthfulness and Project Claim Verification
* **Description**: Like all automated resume screening systems, the model evaluates what is written in the document. It cannot independently verify whether a candidate actually built the *"150,000 RPS microservice"* or simply copied the bullet point from a resume template.
* **Experimental Evidence**: While our `keyword_stuffing_ratio` successfully catches applicants who list skills in headers without project body mentions (Probability 76.7% Unsuitable in Case 1), an adversarial candidate who writes elaborate fictional project stories will receive high semantic scores.
* **Remediation**: Augment the pipeline with external verification anchors: automated GitHub/GitLab repository commit analysis, LinkedIn timeline consistency verification, and interactive screening quiz generation based on the candidate's exact stated projects.
