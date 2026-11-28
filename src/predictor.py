"""
CampusPe AI/ML Internship Technical Assessment
Core Inference Engine and Evaluation Interface

Exposes the mandatory callable function:
`predict(resume: str, job_description: str) -> dict`

Returns a fully JSON-serializable dictionary containing matching score (0-100),
suitability classification, matched skills, missing mandatory requirements,
experience and qualification assessment, prediction explanation, and clear distinction
between missing information and confirmed mismatches.
"""

import os
import sys
from typing import Dict, Any, List
import numpy as np
import joblib

# Ensure repository root is in Python sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.feature_extractor import FeaturePipeline, FEATURE_NAMES
from src.models import CLASS_NAMES, CLASS_TO_IDX, IDX_TO_CLASS


class Predictor:
    _instance = None

    def __init__(self, models_dir: str = None):
        if models_dir is None:
            models_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
            
        pipeline_path = os.path.join(models_dir, "feature_pipeline.joblib")
        model_path = os.path.join(models_dir, "champion_model.joblib")
        
        if not os.path.exists(pipeline_path) or not os.path.exists(model_path):
            raise FileNotFoundError(f"Model artifacts missing in {models_dir}. Please run training first.")
            
        self.pipeline = FeaturePipeline.load(pipeline_path)
        self.model = joblib.load(model_path)

    @classmethod
    def get_instance(cls) -> "Predictor":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def predict(self, resume: str, job_description: str) -> Dict[str, Any]:
        """
        Evaluates candidate-job suitability from raw text inputs.
        """
        if not resume or not resume.strip():
            return {
                "matching_score": 0.0,
                "suitability": "Unsuitable",
                "class_probabilities": {"Suitable": 0.0, "Partially Suitable": 0.0, "Unsuitable": 1.0},
                "matched_skills": [],
                "missing_mandatory_requirements": ["Resume text was empty or unreadable."],
                "experience_assessment": {
                    "candidate_experience_years": 0.0,
                    "required_experience_years": 0.0,
                    "experience_delta_years": 0.0,
                    "status": "Missing Information (No resume content provided)"
                },
                "qualification_assessment": {
                    "candidate_qualification": "None",
                    "required_qualification": "Unspecified",
                    "status": "Missing Information"
                },
                "prediction_explanation": {
                    "summary": "No resume text was provided to evaluate.",
                    "score_breakdown": {},
                    "distinction_analysis": {
                        "missing_information": ["Entire resume content is missing."],
                        "confirmed_mismatches": []
                    },
                    "key_strengths": [],
                    "areas_for_improvement": ["Submit a valid resume text or PDF."]
                }
            }

        # Extract features and metadata
        raw_feat, meta = self.pipeline.extract_raw_features(resume, job_description)
        scaled_feat = self.pipeline.scaler.transform(raw_feat.reshape(1, -1))
        
        # Predict Class and Score
        pred_cls_idx, pred_score = self.model.predict(scaled_feat)
        suitability = CLASS_NAMES[pred_cls_idx[0]]
        matching_score = round(float(np.clip(pred_score[0], 0.0, 100.0)), 1)
        
        # Probabilities
        class_probs = {"Unsuitable": 0.0, "Partially Suitable": 0.0, "Suitable": 0.0}
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(scaled_feat)[0]
            for idx, name in enumerate(CLASS_NAMES):
                class_probs[name] = round(float(probs[idx]), 4)
                
        # Experience Assessment
        cand_exp = float(meta["cand_exp"])
        req_exp = float(meta["req_exp"])
        exp_delta = float(meta["exp_delta"])
        
        if req_exp > 0:
            if exp_delta >= 0:
                exp_status = f"Meets or exceeds requirement (+{exp_delta:.1f} years)"
            else:
                exp_status = f"Experience deficit ({abs(exp_delta):.1f} years below required {req_exp:.1f} years)"
        else:
            exp_status = f"Candidate has {cand_exp:.1f} years of stated experience (No strict minimum in JD)"

        # Qualification Assessment
        cand_deg = meta["cand_degree"]
        req_deg = meta["req_degree"]
        deg_delta = meta["degree_delta"]
        
        if deg_delta >= 0 and cand_deg != "Unspecified / High School":
            deg_status = f"Meets or exceeds educational requirements ({cand_deg})"
        elif cand_deg == "Unspecified / High School":
            deg_status = "Unspecified / Missing formal education details in resume"
        else:
            deg_status = f"Qualification below target requirement ({cand_deg} vs required {req_deg})"

        # Distinguish Missing Info vs Confirmed Mismatches
        missing_info = []
        confirmed_mismatches = []
        
        if cand_exp == 0.0:
            missing_info.append("Years of professional experience not explicitly stated in resume.")
        elif exp_delta < -1.0:
            confirmed_mismatches.append(f"Candidate experience ({cand_exp:.1f} yrs) falls short of required minimum ({req_exp:.1f} yrs).")
            
        if cand_deg == "Unspecified / High School":
            missing_info.append("Formal degree/education qualifications not listed or unverified.")
        elif deg_delta < -1:
            confirmed_mismatches.append(f"Education level ({cand_deg}) is lower than JD required level ({req_deg}).")
            
        if meta["missing_mandatory"]:
            confirmed_mismatches.append(f"Missing core mandatory skills required for the role: {', '.join(meta['missing_mandatory'][:4])}")
            
        if meta["keyword_stuffing_ratio"] > 0.4:
            confirmed_mismatches.append(f"High keyword stuffing anomaly detected ({meta['keyword_stuffing_ratio']*100:.0f}% of listed skills lack corresponding project evidence).")

        # Strengths & Areas for Improvement
        strengths = []
        improvements = []
        
        if meta["matched_mandatory"]:
            strengths.append(f"Demonstrated core competencies in: {', '.join(meta['matched_mandatory'])}")
        if exp_delta >= 0 and cand_exp > 0:
            strengths.append(f"Adequate domain tenure ({cand_exp:.1f} years)")
        if meta["lsa_sim"] > 0.5:
            strengths.append("Strong contextual relevance between resume projects and job responsibilities")
            
        if meta["missing_mandatory"]:
            improvements.append(f"Acquire production proficiency in missing mandatory skills: {', '.join(meta['missing_mandatory'])}")
        if exp_delta < 0:
            improvements.append(f"Gain additional hands-on project experience to bridge the {abs(exp_delta):.1f} year experience gap")
        if meta["keyword_stuffing_ratio"] > 0.2:
            improvements.append("Elaborate on listed technical skills with concrete impact metrics and implementation details in project descriptions")

        # Prediction Explanation
        explanation_summary = (
            f"Candidate is classified as '{suitability}' with an overall matching score of {matching_score}/100. "
            f"The candidate verified {len(meta['matched_mandatory'])} of {len(meta['matched_mandatory']) + len(meta['missing_mandatory'])} "
            f"mandatory skills with {cand_exp:.1f} years of relevant experience compared to {req_exp:.1f} years required."
        )

        return {
            "matching_score": matching_score,
            "suitability": suitability,
            "class_probabilities": class_probs,
            "matched_skills": meta["matched_mandatory"],
            "missing_mandatory_requirements": meta["missing_mandatory"],
            "experience_assessment": {
                "candidate_experience_years": cand_exp,
                "required_experience_years": req_exp,
                "experience_delta_years": exp_delta,
                "status": exp_status
            },
            "qualification_assessment": {
                "candidate_qualification": cand_deg,
                "required_qualification": req_deg,
                "status": deg_status
            },
            "prediction_explanation": {
                "summary": explanation_summary,
                "score_breakdown": {
                    "skill_coverage_pct": round(float(raw_feat[0]) * 100, 1),
                    "contextual_semantic_similarity_pct": round(float(raw_feat[11]) * 100, 1),
                    "experience_alignment_score": round(float(raw_feat[6]) * 33.3, 1),
                    "keyword_authenticity_pct": round(max(0.0, (1.0 - float(raw_feat[13]))) * 100, 1)
                },
                "distinction_analysis": {
                    "missing_information": missing_info,
                    "confirmed_mismatches": confirmed_mismatches
                },
                "key_strengths": strengths,
                "areas_for_improvement": improvements
            }
        }


def predict(resume: str, job_description: str) -> Dict[str, Any]:
    """
    Mandatory callable interface required by the CampusPe evaluation harness.
    
    Parameters:
    - resume (str): Plain text of the candidate's resume
    - job_description (str): Plain text of the target job description
    
    Returns:
    - Dict[str, Any]: Fully JSON-serializable dictionary with matching score (0-100),
      suitability, matched skills, missing mandatory requirements, experience/qualification
      assessments, and prediction explanation.
    """
    predictor = Predictor.get_instance()
    return predictor.predict(resume, job_description)
