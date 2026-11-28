"""
CampusPe AI/ML Internship Technical Assessment
Unit and Regression Test Suite
"""

import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from predict import predict
from src.pdf_parser import extract_text_from_pdf


class TestCampusPeMatcher(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        cls.valid_resume = """
        Elena Rostova | elena.r@devmail.org
        Summary: Fullstack Web Developer with 3 years experience building responsive web apps.
        Skills: JavaScript, TypeScript, React, Next.js, HTML5, CSS3, Tailwind CSS, Redux
        Experience: 3 years frontend development at PixelWave building user dashboards.
        Education: B.S. in Computer Science
        """
        
        cls.valid_jd = """
        Job Title: Frontend React Developer
        Experience: Minimum 2 years
        Education: B.S. in Computer Science
        Key Mandatory Requirements:
        - Proven proficiency in JavaScript, TypeScript, React, Next.js, HTML5, CSS3
        - Minimum 2 years of frontend experience
        """

    def test_predict_returns_dict_and_keys(self):
        result = predict(self.valid_resume, self.valid_jd)
        self.assertIsInstance(result, dict)
        
        expected_keys = [
            "matching_score",
            "suitability",
            "class_probabilities",
            "matched_skills",
            "missing_mandatory_requirements",
            "experience_assessment",
            "qualification_assessment",
            "prediction_explanation"
        ]
        for key in expected_keys:
            self.assertIn(key, result)

    def test_score_and_suitability_bounds(self):
        result = predict(self.valid_resume, self.valid_jd)
        score = result["matching_score"]
        suitability = result["suitability"]
        
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 100.0)
        self.assertIn(suitability, ["Suitable", "Partially Suitable", "Unsuitable"])

    def test_empty_input_handling(self):
        result = predict("", "")
        self.assertIsInstance(result, dict)
        self.assertEqual(result["matching_score"], 0.0)
        self.assertEqual(result["suitability"], "Unsuitable")

    def test_pdf_extraction(self):
        sample_pdf = os.path.join(os.path.dirname(__file__), "sample_resume.pdf")
        if os.path.exists(sample_pdf):
            text = extract_text_from_pdf(sample_pdf)
            self.assertGreater(len(text), 10)
            self.assertIn("Machine Learning Engineer", text)

    def test_missing_info_distinction(self):
        sparse_resume = "Just some text without experience or education."
        result = predict(sparse_resume, self.valid_jd)
        distinction = result["prediction_explanation"]["distinction_analysis"]
        self.assertIn("missing_information", distinction)
        self.assertIn("confirmed_mismatches", distinction)
        self.assertGreater(len(distinction["missing_information"]), 0)


if __name__ == "__main__":
    unittest.main()
