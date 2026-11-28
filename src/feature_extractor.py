"""
CampusPe AI/ML Internship Technical Assessment
Feature Engineering Pipeline

Extracts multimodal features (lexical, taxonomic, semantic, structural, anti-adversarial)
from resume and job description pairs, strictly preventing data leakage.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
import joblib
from typing import Dict, List, Tuple, Any

from src.text_processor import (
    clean_text,
    extract_sections,
    extract_skills_from_text,
    extract_years_of_experience,
    extract_highest_education_level
)

FEATURE_NAMES = [
    "skill_overlap_ratio",             # Jaccard overlap on mandatory skills
    "preferred_skill_overlap_ratio",   # Jaccard overlap on secondary skills
    "missing_mandatory_count",         # Number of missing required skills
    "cand_exp_years",                  # Candidate total years of experience
    "req_exp_years",                   # Required years of experience
    "exp_delta",                       # Candidate exp - Required exp
    "exp_satisfaction_ratio",          # Cand exp / Required exp
    "cand_degree_level",               # Candidate degree rank (1-5)
    "req_degree_level",                # Required degree rank (1-5)
    "degree_delta",                    # Cand degree - Req degree
    "tfidf_cosine_similarity",         # Global TF-IDF cosine similarity
    "lsa_semantic_similarity",         # Latent Semantic Analysis dense cosine sim
    "skills_vs_jd_similarity",         # Resume skills vs JD requirements similarity
    "keyword_stuffing_ratio",          # Fluff detection: skills in header vs project body
    "resume_jd_length_ratio",          # Ratio of resume word count to JD word count
    "total_cand_skills"                # Total distinct skills found in candidate profile
]


class FeaturePipeline:
    def __init__(self, n_lsa_components: int = 25):
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=2500,
            sublinear_tf=True,
            stop_words="english"
        )
        self.svd = TruncatedSVD(n_components=n_lsa_components, random_state=42)
        self.scaler = StandardScaler()
        self.is_fitted = False
        
    def fit(self, train_resume_texts: List[str], train_jd_texts: List[str], tabular_features: np.ndarray):
        """Fits TF-IDF, SVD, and Scaler strictly on training set."""
        # Fit vectorizer on combined corpus of train resumes and job descriptions
        all_corpus = list(train_resume_texts) + list(train_jd_texts)
        tfidf_mat = self.vectorizer.fit_transform(all_corpus)
        self.svd.fit(tfidf_mat)
        
        # Fit scaler on engineered tabular features
        self.scaler.fit(tabular_features)
        self.is_fitted = True
        return self
        
    def extract_raw_features(self, resume_text: str, jd_text: str) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Extracts the 16 engineered features and auxiliary diagnostic metadata for a single pair.
        """
        r_clean = clean_text(resume_text)
        j_clean = clean_text(jd_text)
        
        r_sections = extract_sections(r_clean)
        j_sections = extract_sections(j_clean)
        
        # 1. Skills Extraction
        cand_skills = extract_skills_from_text(r_clean)
        jd_skills = extract_skills_from_text(j_clean)
        
        # Try to identify mandatory vs preferred skills from JD
        # Skills appearing in 'requirements' or 'mandatory' lines or top half
        mandatory_skills = extract_skills_from_text(j_sections.get("skills", "") + " " + j_sections.get("experience", ""))
        if not mandatory_skills:
            mandatory_skills = jd_skills[:max(3, len(jd_skills))]
            
        preferred_skills = [s for s in jd_skills if s not in mandatory_skills]
        
        matched_mandatory = [s for s in mandatory_skills if s in cand_skills]
        missing_mandatory = [s for s in mandatory_skills if s not in cand_skills]
        matched_preferred = [s for s in preferred_skills if s in cand_skills]
        
        skill_overlap_ratio = len(matched_mandatory) / max(1.0, float(len(mandatory_skills)))
        preferred_overlap_ratio = len(matched_preferred) / max(1.0, float(len(preferred_skills)))
        missing_mandatory_count = float(len(missing_mandatory))
        
        # 2. Experience Extraction
        cand_exp = extract_years_of_experience(r_clean)
        req_exp = extract_years_of_experience(j_clean)
        exp_delta = cand_exp - req_exp
        exp_satisfaction_ratio = min(3.0, cand_exp / max(1.0, req_exp))
        
        # 3. Education Extraction
        cand_degree_lvl, cand_degree_str = extract_highest_education_level(r_clean)
        req_degree_lvl, req_degree_str = extract_highest_education_level(j_clean)
        degree_delta = float(cand_degree_lvl - req_degree_lvl)
        
        # 4. Text and Semantic Similarities
        if self.is_fitted:
            r_vec = self.vectorizer.transform([r_clean])
            j_vec = self.vectorizer.transform([j_clean])
            tfidf_sim = float(cosine_similarity(r_vec, j_vec)[0, 0])
            
            r_dense = self.svd.transform(r_vec)
            j_dense = self.svd.transform(j_vec)
            lsa_sim = float(cosine_similarity(r_dense, j_dense)[0, 0])
            
            # Resume skills section vs JD requirements section
            r_sk_vec = self.vectorizer.transform([r_sections.get("skills", r_clean)])
            j_req_vec = self.vectorizer.transform([j_sections.get("skills", j_clean)])
            skills_vs_jd_sim = float(cosine_similarity(r_sk_vec, j_req_vec)[0, 0])
        else:
            tfidf_sim = 0.5
            lsa_sim = 0.5
            skills_vs_jd_sim = 0.5
            
        # 5. Anti-Adversarial: Keyword Stuffing Detection
        # Check how many skills appear only in header/skills section but never in projects/experience
        skills_in_projects = extract_skills_from_text(r_sections.get("projects", "") + " " + r_sections.get("experience", ""))
        skills_in_header = extract_skills_from_text(r_sections.get("skills", ""))
        
        if len(skills_in_header) > 0:
            unbacked_skills = [s for s in skills_in_header if s not in skills_in_projects]
            keyword_stuffing_ratio = float(len(unbacked_skills)) / float(len(skills_in_header))
        else:
            keyword_stuffing_ratio = 0.0
            
        # 6. Length Ratio
        r_words = len(r_clean.split())
        j_words = len(j_clean.split())
        resume_jd_length_ratio = min(5.0, float(r_words) / max(1.0, float(j_words)))
        
        feature_vector = np.array([
            skill_overlap_ratio,
            preferred_overlap_ratio,
            missing_mandatory_count,
            cand_exp,
            req_exp,
            exp_delta,
            exp_satisfaction_ratio,
            float(cand_degree_lvl),
            float(req_degree_lvl),
            degree_delta,
            tfidf_sim,
            lsa_sim,
            skills_vs_jd_sim,
            keyword_stuffing_ratio,
            resume_jd_length_ratio,
            float(len(cand_skills))
        ], dtype=np.float32)
        
        meta = {
            "cand_skills": cand_skills,
            "jd_skills": jd_skills,
            "matched_mandatory": matched_mandatory,
            "missing_mandatory": missing_mandatory,
            "matched_preferred": matched_preferred,
            "cand_exp": cand_exp,
            "req_exp": req_exp,
            "exp_delta": exp_delta,
            "cand_degree": cand_degree_str,
            "req_degree": req_degree_str,
            "degree_delta": degree_delta,
            "keyword_stuffing_ratio": keyword_stuffing_ratio,
            "tfidf_sim": tfidf_sim,
            "lsa_sim": lsa_sim
        }
        
        return feature_vector, meta

    def transform_single(self, resume_text: str, jd_text: str) -> Tuple[np.ndarray, Dict[str, Any]]:
        raw_feat, meta = self.extract_raw_features(resume_text, jd_text)
        if self.is_fitted:
            scaled_feat = self.scaler.transform(raw_feat.reshape(1, -1))[0]
        else:
            scaled_feat = raw_feat
        return scaled_feat, meta

    def save(self, filepath: str):
        joblib.dump(self, filepath)

    @classmethod
    def load(cls, filepath: str) -> "FeaturePipeline":
        return joblib.load(filepath)
