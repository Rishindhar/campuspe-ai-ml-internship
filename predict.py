"""
CampusPe AI/ML Internship Technical Assessment
Root Callable Function Interface

Usage:
    from predict import predict
    result = predict(resume_text, job_description_text)
"""

import sys
import os

# Ensure root workspace directory is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.predictor import predict

__all__ = ["predict"]

if __name__ == "__main__":
    import json
    
    sample_resume = """
    Alex Smith | alex.smith@example.com
    Summary: Senior Python Developer with 5 years of industry experience building microservices.
    Skills: Python, FastAPI, Docker, PostgreSQL, Redis, Kubernetes
    Experience: 5 years at CloudTech building high-throughput APIs.
    Education: B.Tech in Computer Science
    """
    
    sample_jd = """
    Job Title: Senior Backend Engineer
    Experience: Minimum 4 years
    Education: B.Tech in Computer Science or equivalent
    Key Mandatory Requirements:
    - Proven proficiency in Python, PostgreSQL, Docker, Kubernetes
    - Minimum 4 years of backend experience
    """
    
    print("Testing callable predict() function...")
    res = predict(sample_resume, sample_jd)
    print("\nResult JSON:")
    print(json.dumps(res, indent=2))
