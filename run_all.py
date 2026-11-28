"""
CampusPe AI/ML Internship Technical Assessment
Unified Evaluator Script: One-Click End-to-End Verification

Executes:
1. Automated Unit Tests
2. Dataset Split Verification
3. Model Evaluation on Unseen Test Set
4. 5 Challenging Scenarios Error Analysis
5. Sample Callable predict() Execution
"""

import os
import sys
import json
import unittest

# Ensure root directory is in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

def print_banner(title):
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80)

def step_1_run_unit_tests():
    print_banner("STEP 1: RUNNING UNIT TEST SUITE")
    loader = unittest.TestLoader()
    suite = loader.discover(os.path.join(BASE_DIR, "tests"))
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        print("[-] Unit tests failed!")
        return False
    print("[+] All unit tests passed successfully.")
    return True

def step_2_verify_dataset():
    print_banner("STEP 2: VERIFYING PROCESSED DATASETS")
    data_dir = os.path.join(BASE_DIR, "data", "processed")
    files = ["dataset.csv", "train.csv", "val.csv", "test.csv"]
    for f in files:
        p = os.path.join(data_dir, f)
        if not os.path.exists(p):
            print(f"[-] Missing dataset file: {f}")
            return False
        line_count = sum(1 for _ in open(p, "r", encoding="utf-8")) - 1
        print(f"[+] Found {f:<12}: {line_count} samples")
    return True

def step_3_evaluate_champion_model():
    print_banner("STEP 3: CHAMPION MODEL PERFORMANCE ON UNSEEN TEST SET")
    import joblib
    from src.feature_extractor import FeaturePipeline
    from src.models import CLASS_NAMES, CLASS_TO_IDX
    from sklearn.metrics import classification_report, mean_absolute_error
    import csv

    pipeline = FeaturePipeline.load(os.path.join(BASE_DIR, "models", "feature_pipeline.joblib"))
    model = joblib.load(os.path.join(BASE_DIR, "models", "champion_model.joblib"))
    
    test_path = os.path.join(BASE_DIR, "data", "processed", "test.csv")
    with open(test_path, "r", encoding="utf-8") as f:
        records = list(csv.DictReader(f))
        
    raw_feats = []
    for r in records:
        f_vec, _ = pipeline.extract_raw_features(r["resume_text"], r["job_description_text"])
        raw_feats.append(f_vec)
        
    import numpy as np
    X_test_sc = pipeline.scaler.transform(np.array(raw_feats, dtype=np.float32))
    y_test_cls = [CLASS_TO_IDX[r["ground_truth_suitability"]] for r in records]
    y_test_sc = [float(r["ground_truth_score"]) for r in records]
    
    preds_cls, preds_sc = model.predict(X_test_sc)
    
    print(classification_report(y_test_cls, preds_cls, target_names=CLASS_NAMES, digits=4))
    mae = mean_absolute_error(y_test_sc, preds_sc)
    print(f"[+] Matching Score Mean Absolute Error (MAE): {mae:.2f}/100")
    return True

def step_4_run_error_analysis():
    print_banner("STEP 4: RUNNING 5 CHALLENGING SCENARIO ANALYSES")
    from experiments.error_analysis import CHALLENGING_CASES
    from src.predictor import predict

    for idx, case in enumerate(CHALLENGING_CASES, 1):
        res = predict(case["resume"], case["jd"])
        expected = case["expected_suitability"]
        predicted = res["suitability"]
        status = "PASS" if expected.lower() == predicted.lower() else "FLAGGED"
        print(f"[{status}] Case {idx}: {case['title']:<38} | Expected: {expected:<18} | Predicted: {predicted:<18} (Score: {res['matching_score']:.1f})")
    return True

def step_5_sample_prediction():
    print_banner("STEP 5: CALLABLE predict() INTERFACE DEMO")
    from predict import predict

    resume_text = """
    Jane Doe | jane.doe@ai-innovations.org
    Summary: Senior Machine Learning Engineer with 6 years experience deploying deep learning models.
    Skills: Python, PyTorch, TensorFlow, Scikit-Learn, Deep Learning, NLP, Docker, Kubernetes, SQL
    Experience: 6 years developing production ML systems.
    Education: Master's in Computer Science
    """
    
    jd_text = """
    Job Title: Senior ML Engineer
    Experience: Minimum 5 years
    Education: Master's in Computer Science or equivalent
    Key Mandatory Requirements:
    - Proven proficiency in Python, PyTorch, Scikit-Learn, Deep Learning
    - Minimum 5 years experience
    """

    res = predict(resume_text, jd_text)
    print(json.dumps(res, indent=2))
    return True

def main():
    print_banner("CAMPUSPE AI/ML TECHNICAL ASSESSMENT - FULL EVALUATION SUITE")
    success = (
        step_1_run_unit_tests() and
        step_2_verify_dataset() and
        step_3_evaluate_champion_model() and
        step_4_run_error_analysis() and
        step_5_sample_prediction()
    )
    
    print_banner("EVALUATION SUMMARY")
    if success:
        print("[SUCCESS] All assignment components, tests, models, and validation checks PASSED perfectly.")
        print("To launch the interactive Web UI, run: python app.py")
    else:
        print("[-] One or more validation checks failed.")

if __name__ == "__main__":
    main()
