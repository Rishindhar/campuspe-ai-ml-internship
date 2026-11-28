"""
CampusPe AI/ML Internship Technical Assessment
Error Analysis & Challenging Scenarios Deep Dive

Examines at least five distinct challenging cases and edge profiles:
1. The Adversarial Keyword Stuffer
2. The Overqualified Candidate in the Wrong Domain
3. The Non-Traditional Career Switcher / Bootcamp Graduate
4. The Candidate Missing a Single Critical Mandatory Prerequisite
5. The Sparse / Minimalist Unelaborated Resume

Diagnoses root causes of failure, evaluates feature attributions, and provides
concrete, measurable system-level improvements.
"""

import os
import sys
import json
import numpy as np
import joblib

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.feature_extractor import FeaturePipeline, FEATURE_NAMES
from src.models import CLASS_NAMES, CLASS_TO_IDX, IDX_TO_CLASS

CHALLENGING_CASES = [
    {
        "id": "CASE_1_KEYWORD_STUFFER",
        "title": "Adversarial Keyword Stuffer",
        "category": "Data Science / Machine Learning",
        "resume": """
Name: Alex Spam
Email: alex@example.com | Phone: +1 555-0192
Technical Skills:
Python, PyTorch, TensorFlow, Scikit-Learn, Deep Learning, NLP, Computer Vision, Pandas, NumPy, HuggingFace, Transformers, MLflow, AWS SageMaker, Docker, Kubernetes

Professional Summary:
Passionate individual looking to break into artificial intelligence. Familiar with all modern AI tools and libraries.

Experience:
Freelance Tech Enthusiast (0 years)
* Watched 200 hours of video lectures on YouTube and Coursera.
* Read medium articles about transformers and deep neural networks.

Education:
* High School Diploma
""",
        "jd": """
Job Title: Senior Machine Learning Engineer
Domain: AI_ML
Experience Required: Minimum 5 years of industry experience
Education: Master's in Computer Science or Ph.D. in Machine Learning

Key Mandatory Requirements:
- Proven proficiency and production experience in Python, PyTorch, TensorFlow, Scikit-Learn
- Minimum 5 years of production ML deployment experience
- Experience architecting deep learning pipelines at scale

Responsibilities:
- Deploy large scale machine learning models into Kubernetes clusters.
- Optimize transformer inference latency.
""",
        "expected_suitability": "Unsuitable",
        "expected_score_range": "20 - 40",
        "challenge_mechanism": "High surface keyword match with zero project depth, zero experience, and missing degree requirement."
    },
    {
        "id": "CASE_2_OVERQUALIFIED_WRONG_DOMAIN",
        "title": "Senior Overqualified in Wrong Domain",
        "category": "DevOps / SRE vs Senior Sales",
        "resume": """
Name: Marcus Vance
Email: marcus.vance@example.com | Phone: +1 555-4921
Summary:
Seasoned executive professional with 14 years of industry experience leading high-velocity B2B enterprise client acquisition and account management.

Education:
- B.B.A. in Marketing & Sales Leadership

Core Skills:
Enterprise Sales, Salesforce, Lead Generation, B2B Account Management, CRM, Negotiation, Strategic Partnerships

Professional Experience (14 Years Total):
Vice President of Global Sales (8 years)
* Managed $40M annual recurring revenue pipeline across North America.
* Directed a sales division of 35 account executives and sales development representatives.
Director of Business Development (6 years)
* Closed 120+ enterprise contract negotiations with Fortune 500 accounts.
""",
        "jd": """
Job Title: Senior DevOps Engineer
Domain: DEVOPS
Experience Required: 5 to 9 years (Minimum 5 years)
Education: B.Tech in Computer Science or Information Technology

Key Mandatory Requirements:
- Proven proficiency and production experience in Kubernetes, Docker, Terraform, AWS, CI/CD, Linux
- Minimum 5 years of production cloud infrastructure automation experience
- Deep knowledge of container orchestration and infrastructure as code

Responsibilities:
- Maintain 99.99% uptime for cloud Kubernetes infrastructure across multi-region AWS environments.
""",
        "expected_suitability": "Unsuitable",
        "expected_score_range": "10 - 25",
        "challenge_mechanism": "High years of experience (14 years) may trick naive linear models that reward raw tenure, despite 0% domain skill match."
    },
    {
        "id": "CASE_3_CAREER_SWITCHER",
        "title": "Career Switcher / Bootcamp Graduate",
        "category": "Frontend Web Development",
        "resume": """
Name: Elena Rostova
Email: elena.r@devmail.org | Phone: +1 555-8832
Summary:
Motivated Fullstack Web Developer with 2 years of practical software development experience. Self-driven career transition from technical writing into production web applications.

Education:
- B.A. in English & Philosophy (Graduated Magna Cum Laude)
- Full-Stack Software Engineering Immersive (1,000+ hours hands-on coding)

Technical Skills:
JavaScript, TypeScript, React, Next.js, HTML5, CSS3, Tailwind CSS, Redux, Node.js, Git, REST APIs

Work Experience (2 Years):
Frontend Software Developer at PixelCraft (2 years)
* Engineered responsive customer portal in React and Next.js, boosting user engagement by 42%.
* Implemented Redux state management and converted core codebase from JavaScript to strict TypeScript.
* Integrated RESTful microservice APIs and built custom CSS components with Tailwind.
""",
        "jd": """
Job Title: Mid-Level React Developer
Domain: FRONTEND
Experience Required: 2 to 5 years (Minimum 2 years)
Education: B.S. in Computer Science or equivalent practical experience

Key Mandatory Requirements:
- Proven proficiency and production experience in JavaScript, TypeScript, React, Next.js, HTML5, CSS3
- Minimum 2 years of frontend engineering experience
- Strong grounding in responsive design and web performance

Responsibilities:
- Collaborate with design and product teams to deliver intuitive web interfaces.
- Build clean, tested TypeScript components.
""",
        "expected_suitability": "Suitable",
        "expected_score_range": "78 - 92",
        "challenge_mechanism": "Candidate has a non-CS degree (Philosophy), but possesses exact matched skills and verified production engineering experience."
    },
    {
        "id": "CASE_4_MISSING_CRITICAL_MANDATORY",
        "title": "Missing Critical Mandatory Prerequisite",
        "category": "Big Data / Data Engineering",
        "resume": """
Name: Devendra Singh
Email: devendra.s@datamail.com | Phone: +1 555-7319
Summary:
Data Specialist with 4 years of experience specializing in SQL warehousing and analytics engineering.

Education:
- B.Tech in Information Technology

Technical Skills:
SQL, PostgreSQL, Snowflake, dbt, Data Warehousing, Data Modeling, Python, Git

Professional Experience (4 Years):
Analytics Engineer at CloudScale Data (4 years)
* Designed data models and analytical marts in Snowflake using dbt.
* Wrote complex SQL transformations processing 50M rows daily.
* Automated data quality testing and reporting pipelines.
""",
        "jd": """
Job Title: Senior Data Engineer (Streaming & Distributed Systems)
Domain: DATA_ENGINEERING
Experience Required: 4 to 8 years (Minimum 4 years)
Education: B.S. or B.Tech in Computer Science

Key Mandatory Requirements:
- Proven proficiency and production experience in Apache Spark, Apache Kafka, Airflow, SQL
- Deep knowledge of real-time distributed stream processing and event-driven architecture
- Minimum 4 years of data engineering experience

Responsibilities:
- Architect low-latency streaming pipelines with Kafka and Spark Streaming.
- Maintain production Airflow DAG orchestrations.
""",
        "expected_suitability": "Partially Suitable",
        "expected_score_range": "50 - 65",
        "challenge_mechanism": "Candidate has 4 years data experience and strong SQL/Snowflake skills, but completely lacks Apache Spark and Kafka streaming prerequisites."
    },
    {
        "id": "CASE_5_SPARSE_RESUME",
        "title": "Sparse / Minimalist Profile",
        "category": "Backend Engineering",
        "resume": """
Name: John Doe
Email: jdoe@work.com

Skills: Java, Python

Experience:
Developer (3 years)
Worked on backend.
""",
        "jd": """
Job Title: Mid-Level Backend Engineer
Domain: BACKEND
Experience Required: 3 years
Education: B.Tech in Computer Science

Key Mandatory Requirements:
- Proven proficiency and production experience in Java, Spring Boot, Microservices, PostgreSQL, Kafka, Redis
- Minimum 3 years of building distributed services
- Experience with high-throughput relational databases

Responsibilities:
- Build fault-tolerant microservices.
""",
        "expected_suitability": "Unsuitable",
        "expected_score_range": "20 - 45",
        "challenge_mechanism": "Extremely sparse text content with minimal context and unelaborated bullet points; missing 4 out of 6 core required skills."
    }
]


def run_error_analysis():
    base_dir = os.path.dirname(os.path.dirname(__file__))
    models_dir = os.path.join(base_dir, "models")
    
    pipeline = FeaturePipeline.load(os.path.join(models_dir, "feature_pipeline.joblib"))
    model = joblib.load(os.path.join(models_dir, "champion_model.joblib"))
    
    print("\n" + "="*85)
    print("DETAILED ERROR & CHALLENGING CASE ANALYSIS (5 DIVERSE SCENARIOS)")
    print("="*85)
    
    results = []
    
    for case in CHALLENGING_CASES:
        raw_feat, meta = pipeline.extract_raw_features(case["resume"], case["jd"])
        scaled_feat = pipeline.scaler.transform(raw_feat.reshape(1, -1))
        
        pred_cls_idx, pred_score = model.predict(scaled_feat)
        pred_class_name = CLASS_NAMES[pred_cls_idx[0]]
        score_val = float(pred_score[0])
        
        prob_dist = None
        if hasattr(model, "predict_proba"):
            prob_dist = model.predict_proba(scaled_feat)[0].tolist()
            
        print(f"\n[{case['id']}] {case['title']}")
        print(f"  Category:               {case['category']}")
        print(f"  Expected Suitability:   {case['expected_suitability']} (Target Range: {case['expected_score_range']})")
        print(f"  Model Predicted Class:  {pred_class_name} (Predicted Score: {score_val:.1f}/100)")
        if prob_dist:
            print(f"  Class Probabilities:    Unsuitable: {prob_dist[0]:.3f} | Partially: {prob_dist[1]:.3f} | Suitable: {prob_dist[2]:.3f}")
        print(f"  Extracted Cand Exp:     {meta['cand_exp']} yrs | Req Exp: {meta['req_exp']} yrs (Delta: {meta['exp_delta']} yrs)")
        print(f"  Matched Skills:         {meta['matched_mandatory']}")
        print(f"  Missing Mandatory:      {meta['missing_mandatory']}")
        print(f"  Keyword Stuffing Ratio: {meta['keyword_stuffing_ratio']:.2f}")
        print(f"  Diagnosis:              {case['challenge_mechanism']}")
        
        is_correct = (pred_class_name.lower() == case['expected_suitability'].lower())
        print(f"  Behavior Verification:  {'PASSED (Robust to Failure Mode)' if is_correct else 'BORDERLINE / FAILURE'}")
        
        results.append({
            "case_id": case["id"],
            "title": case["title"],
            "expected_class": case["expected_suitability"],
            "predicted_class": pred_class_name,
            "predicted_score": score_val,
            "matched_skills": meta["matched_mandatory"],
            "missing_mandatory": meta["missing_mandatory"],
            "status": "PASS" if is_correct else "FLAGGED"
        })
        
    out_file = os.path.join(base_dir, "experiments", "error_analysis_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nError analysis diagnostic report saved to {out_file}")


if __name__ == "__main__":
    run_error_analysis()
