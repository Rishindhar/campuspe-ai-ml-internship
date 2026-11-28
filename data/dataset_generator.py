"""
CampusPe AI/ML Internship Technical Assessment
Dataset Generation Module

This module constructs a realistic, multi-domain dataset of paired resumes and job descriptions.
It incorporates realistic variations, edge cases, domain mismatches, adversarial keyword stuffing,
and career switchers to mirror real-world applicant tracking and evaluation systems.
Built with Python's standard library and NumPy for maximum reproducibility without external bloat.
"""

import os
import json
import csv
import random
import numpy as np

# Set fixed seed for strict reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

DOMAINS = {
    "AI_ML": {
        "titles": [
            "Machine Learning Engineer", "Data Scientist", "Computer Vision Engineer",
            "NLP Researcher", "Deep Learning Specialist", "AI Research Scientist"
        ],
        "core_skills": [
            "Python", "PyTorch", "TensorFlow", "Scikit-Learn", "Machine Learning",
            "Deep Learning", "NLP", "Computer Vision", "Pandas", "NumPy"
        ],
        "secondary_skills": [
            "Docker", "MLflow", "Kubernetes", "AWS SageMaker", "SQL",
            "Git", "Data Analysis", "Feature Engineering", "HuggingFace", "Transformers"
        ],
        "degrees": ["Master's in Computer Science", "Ph.D. in Machine Learning", "B.Tech in Artificial Intelligence", "B.S. in Data Science"],
        "companies": ["OpenAI Research", "DeepMind", "Meta AI", "DataCorp", "NeuralTech", "Turing Innovations"]
    },
    "BACKEND": {
        "titles": [
            "Senior Backend Engineer", "Java Software Developer", "Golang Systems Engineer",
            "Distributed Systems Architect", "Python Backend Developer"
        ],
        "core_skills": [
            "Java", "Spring Boot", "Go", "Python", "Microservices",
            "Distributed Systems", "PostgreSQL", "Kafka", "Redis", "REST APIs"
        ],
        "secondary_skills": [
            "Docker", "Kubernetes", "AWS", "CI/CD", "gRPC",
            "System Design", "Elasticsearch", "RabbitMQ", "Linux", "Git"
        ],
        "degrees": ["B.Tech in Computer Science", "B.S. in Software Engineering", "Master's in Computer Engineering"],
        "companies": ["Stripe", "Amazon Web Services", "Uber Backend", "ScaleGrid", "CloudFlare", "FinTech Labs"]
    },
    "FRONTEND": {
        "titles": [
            "Senior Frontend Engineer", "React Developer", "Fullstack UI Specialist",
            "Web Applications Architect", "JavaScript/TypeScript Engineer"
        ],
        "core_skills": [
            "JavaScript", "TypeScript", "React", "Next.js", "HTML5",
            "CSS3", "Tailwind CSS", "Redux", "GraphQL", "Web Performance"
        ],
        "secondary_skills": [
            "Node.js", "Webpack", "Jest", "Cypress", "UI/UX Design",
            "Figma", "Git", "REST APIs", "Vite", "Responsive Design"
        ],
        "degrees": ["B.S. in Computer Science", "B.A. in Web Design & Development", "B.Tech in Information Technology"],
        "companies": ["Vercel", "Airbnb UI", "Shopify Frontend", "PixelWave", "Frontier Digital", "Canvas Interactive"]
    },
    "DEVOPS": {
        "titles": [
            "DevOps Engineer", "Site Reliability Engineer (SRE)", "Cloud Infrastructure Architect",
            "Platform Engineer", "Kubernetes Specialist"
        ],
        "core_skills": [
            "Kubernetes", "Docker", "Terraform", "AWS", "CI/CD",
            "Linux", "Prometheus", "Grafana", "Ansible", "Cloud Architecture"
        ],
        "secondary_skills": [
            "Python", "Bash Scripting", "GCP", "Azure", "Helm",
            "ArgoCD", "Networking", "Security Hardening", "Jenkins", "GitOps"
        ],
        "degrees": ["B.Tech in Information Technology", "B.S. in Computer Systems", "B.S. in Computer Science"],
        "companies": ["Datadog", "HashiCorp", "CloudNative Systems", "SRE Solutions", "Serverless Scale", "KubeNet"]
    },
    "DATA_ENGINEERING": {
        "titles": [
            "Data Engineer", "Big Data Architect", "Analytics Engineer",
            "ETL Pipeline Developer", "Data Platform Specialist"
        ],
        "core_skills": [
            "Apache Spark", "SQL", "Python", "Apache Kafka", "Airflow",
            "Data Warehousing", "Snowflake", "dbt", "ETL Pipelines", "Hadoop"
        ],
        "secondary_skills": [
            "AWS Redshift", "BigQuery", "Scala", "PostgreSQL", "Docker",
            "Data Modeling", "Databricks", "Pandas", "Git", "Parquet"
        ],
        "degrees": ["B.S. in Data Engineering", "B.Tech in Computer Science", "Master's in Information Systems"],
        "companies": ["Databricks", "Snowflake Labs", "Palantir", "QuantData", "StreamForge", "ByteStream"]
    },
    "PRODUCT_MANAGEMENT": {
        "titles": [
            "Technical Product Manager", "Product Owner", "Associate Product Manager",
            "Growth Product Specialist", "Director of Product"
        ],
        "core_skills": [
            "Product Strategy", "Agile/Scrum", "User Research", "Roadmapping",
            "Data Analytics", "A/B Testing", "KPI Tracking", "Stakeholder Management"
        ],
        "secondary_skills": [
            "Jira", "SQL", "Wireframing", "Customer Interviews", "Market Analysis",
            "PRD Writing", "Figma", "Go-To-Market", "Prioritization", "Mixpanel"
        ],
        "degrees": ["MBA", "B.S. in Business & Technology", "B.Tech in Computer Science with Management"],
        "companies": ["Atlassian", "Slack", "ProductCraft", "HyperGrowth", "Apex Ventures", "InnovateHQ"]
    },
    "MARKETING_SALES": {
        "titles": [
            "Digital Marketing Specialist", "Growth Marketing Lead", "Enterprise Sales Executive",
            "Account Executive", "Brand Strategist"
        ],
        "core_skills": [
            "SEO", "Content Strategy", "Google Ads", "Social Media Marketing",
            "Lead Generation", "Salesforce", "Customer Acquisition", "Email Campaigns"
        ],
        "secondary_skills": [
            "Copywriting", "HubSpot", "Google Analytics", "Cold Calling", "B2B Sales",
            "Market Research", "Public Relations", "Conversion Optimization"
        ],
        "degrees": ["B.A. in Communications", "B.B.A. in Marketing", "B.A. in English"],
        "companies": ["SalesForce Growth", "HubSpot Partners", "GrowthMetrics", "AdVantage Agency", "MediaPulse"]
    }
}

EXPERIENCE_LEVELS = [
    {"level": "Junior", "min_exp": 0, "max_exp": 2, "exp_str": "0-2 years"},
    {"level": "Mid", "min_exp": 2, "max_exp": 5, "exp_str": "2-5 years"},
    {"level": "Senior", "min_exp": 5, "max_exp": 9, "exp_str": "5-9 years"},
    {"level": "Lead/Staff", "min_exp": 8, "max_exp": 15, "exp_str": "8+ years"}
]

PROJECT_TEMPLATES = [
    "Architected and deployed {skill1} microservices handling over {metric} requests per second with 99.99% uptime.",
    "Engineered an automated data pipeline using {skill1} and {skill2}, reducing processing latency by {percent}%.",
    "Developed production-grade models using {skill1} and {skill2}, achieving a {metric_acc}% improvement in predictive precision.",
    "Spearheaded the migration of legacy infrastructure to {skill1}, eliminating {cost_save}% of cloud operational costs.",
    "Integrated modern CI/CD pipelines with {skill1} and {skill2}, slashing deployment cycle time from days to minutes.",
    "Built customer-facing interfaces with {skill1} and {skill2}, boosting user conversion and engagement by {percent}%."
]


def generate_job_description(domain_name, exp_level):
    domain = DOMAINS[domain_name]
    title = f"{exp_level['level']} {random.choice(domain['titles'])}"
    req_exp = exp_level["min_exp"]
    
    num_core = random.randint(4, 6)
    num_sec = random.randint(2, 4)
    mandatory_skills = random.sample(domain["core_skills"], num_core)
    optional_skills = random.sample(domain["secondary_skills"], num_sec)
    
    degree_req = random.choice(domain["degrees"])
    
    jd_text = f"""Job Title: {title}
Department: Engineering & Product
Domain: {domain_name}
Experience Required: {req_exp} to {exp_level['max_exp']} years (Minimum {req_exp} years)
Education: {degree_req} or equivalent practical experience

About the Role:
We are seeking an exceptional {title} to join our high-impact team. In this role, you will design, build, and optimize scalable solutions that power mission-critical operations.

Key Mandatory Requirements:
{chr(10).join(f"- Proven proficiency and production experience in {skill}" for skill in mandatory_skills)}
- Minimum {req_exp} years of industry experience in related roles.
- Strong grounding in system fundamentals, clean code, and engineering best practices.

Preferred Qualifications & Nice-to-Have:
{chr(10).join(f"- Hands-on familiarity with {skill}" for skill in optional_skills)}
- Degree requirement: {degree_req}.
- Excellent problem-solving, collaboration, and communication capabilities.

Responsibilities:
- Collaborate cross-functionally to deliver robust, high-performance features.
- Continuously monitor, benchmark, and improve architecture and system performance.
- Mentor junior engineers and uphold rigorous quality standards across the SDLC.
"""
    return {
        "job_title": title,
        "domain": domain_name,
        "req_exp_years": req_exp,
        "req_degree": degree_req,
        "mandatory_skills": mandatory_skills,
        "preferred_skills": optional_skills,
        "text": jd_text.strip()
    }


def generate_resume(profile_type, job_info):
    domain_name = job_info["domain"]
    domain = DOMAINS[domain_name]
    job_mandatory = job_info["mandatory_skills"]
    job_preferred = job_info["preferred_skills"]
    job_exp = job_info["req_exp_years"]
    
    name = f"Candidate_{random.randint(1000, 9999)}"
    email = f"{name.lower()}@evalmail.org"
    phone = f"+1 (555) {random.randint(100, 999)}-{random.randint(1000, 9999)}"
    
    if profile_type == "matched_perfect":
        cand_exp = job_exp + random.randint(1, 3)
        skills = list(set(job_mandatory + random.sample(job_preferred, min(2, len(job_preferred))) + random.sample(domain["secondary_skills"], 2)))
        degree = job_info["req_degree"]
        projects = []
        for _ in range(2, 4):
            s1, s2 = random.sample(skills, 2)
            projects.append(random.choice(PROJECT_TEMPLATES).format(
                skill1=s1, skill2=s2, metric="150,000", percent=random.randint(30, 60),
                metric_acc=random.randint(15, 30), cost_save=random.randint(25, 45)
            ))
        label = "Suitable"
        score = random.randint(84, 98)
        is_adversarial = False
        
    elif profile_type == "matched_moderate":
        cand_exp = max(0, job_exp + random.choice([-1, 0, 1]))
        k = max(2, int(len(job_mandatory) * 0.6))
        skills = random.sample(job_mandatory, k) + random.sample(domain["secondary_skills"], 3)
        degree = random.choice(domain["degrees"])
        projects = [
            random.choice(PROJECT_TEMPLATES).format(
                skill1=skills[0], skill2=skills[1], metric="50,000", percent=random.randint(20, 35),
                metric_acc=random.randint(8, 18), cost_save=random.randint(15, 25)
            )
        ]
        label = "Partially Suitable"
        score = random.randint(58, 76)
        is_adversarial = False

    elif profile_type == "under_experienced":
        cand_exp = max(0, job_exp - random.randint(3, 5)) if job_exp >= 4 else 0
        skills = random.sample(job_mandatory, max(2, len(job_mandatory) - 1))
        degree = "B.S. in Computer Science (Recent Graduate)"
        projects = [
            f"Academic Capstone: Implemented a prototype system using {skills[0]} and {skills[1]} for coursework evaluation."
        ]
        label = "Partially Suitable" if cand_exp >= 1 else "Unsuitable"
        score = random.randint(35, 52)
        is_adversarial = False

    elif profile_type == "missing_mandatory":
        cand_exp = job_exp + random.randint(0, 2)
        skills = [s for s in job_mandatory if s not in random.sample(job_mandatory, 2)] + random.sample(domain["secondary_skills"], 3)
        degree = random.choice(domain["degrees"])
        projects = [
            random.choice(PROJECT_TEMPLATES).format(
                skill1=skills[0], skill2=skills[1], metric="75,000", percent=random.randint(20, 40),
                metric_acc=random.randint(10, 20), cost_save=random.randint(20, 30)
            )
        ]
        label = "Partially Suitable" if len(skills) >= len(job_mandatory) / 2 else "Unsuitable"
        score = random.randint(40, 58)
        is_adversarial = False

    elif profile_type == "keyword_stuffer":
        cand_exp = 0
        skills = job_mandatory + job_preferred + ["Deep Learning", "TensorFlow", "Kubernetes", "Scalability", "Architect"]
        degree = "High School Diploma / Self-Taught"
        projects = ["Explored online tutorials and read documentation on various technical tools."]
        label = "Unsuitable"
        score = random.randint(20, 38)
        is_adversarial = True

    elif profile_type == "overqualified_wrong_domain":
        other_domain_name = "MARKETING_SALES" if domain_name != "MARKETING_SALES" else "AI_ML"
        other_domain = DOMAINS[other_domain_name]
        cand_exp = random.randint(10, 16)
        skills = other_domain["core_skills"][:5]
        degree = random.choice(other_domain["degrees"])
        projects = [
            "Managed high-level customer lifecycle campaigns delivering enterprise client growth across 12 countries.",
            "Led business development pipelines generating significant recurring revenue through client acquisition."
        ]
        label = "Unsuitable"
        score = random.randint(10, 28)
        is_adversarial = True

    elif profile_type == "career_switcher":
        cand_exp = max(1, job_exp - 1)
        skills = random.sample(job_mandatory, max(2, len(job_mandatory) - 1)) + ["Fast Learner", "Problem Solving", "Project Coordination"]
        degree = "B.A. in Philosophy / Full-Stack Coding Bootcamp Graduate"
        projects = [
            f"Transitioned from non-tech background by building production-ready apps using {skills[0]} and {skills[1]}.",
            f"Contributed to open source projects utilizing {skills[0]} with verified pull requests."
        ]
        label = "Partially Suitable"
        score = random.randint(52, 68)
        is_adversarial = False

    elif profile_type == "sparse":
        cand_exp = job_exp
        skills = random.sample(job_mandatory, 2)
        degree = "B.Tech"
        projects = ["Worked on internal company tools."]
        label = "Unsuitable"
        score = random.randint(22, 42)
        is_adversarial = True

    else:  # unrelated
        other_domains = [d for d in DOMAINS if d != domain_name]
        chosen_other = random.choice(other_domains)
        other_dom = DOMAINS[chosen_other]
        cand_exp = random.randint(1, 5)
        skills = random.sample(other_dom["core_skills"], 4)
        degree = random.choice(other_dom["degrees"])
        projects = [
            f"Executed day-to-day operations and domain tasks using {skills[0]} and {skills[1]}."
        ]
        label = "Unsuitable"
        score = random.randint(8, 25)
        is_adversarial = False

    resume_text = f"""Name: {name}
Email: {email} | Phone: {phone}
Summary:
Results-driven professional with {cand_exp} years of relevant experience. Proven track record in solving complex challenges and collaborating across dynamic teams.

Education:
- {degree}

Technical & Professional Skills:
{", ".join(skills)}

Professional Experience ({cand_exp} Years Total):
- Role: Software / Domain Specialist ({cand_exp} years)
{chr(10).join(f"  * {p}" for p in projects)}

Certifications & Projects:
- Verified Capstone & Industry Project Certifications
- Active contributor to technical repositories and engineering continuous learning.
"""
    return {
        "candidate_name": name,
        "cand_exp_years": cand_exp,
        "cand_degree": degree,
        "cand_skills": skills,
        "profile_type": profile_type,
        "ground_truth_suitability": label,
        "ground_truth_score": score,
        "is_adversarial": is_adversarial,
        "text": resume_text.strip()
    }


def generate_full_dataset(num_samples=1200):
    records = []
    domains = list(DOMAINS.keys())
    
    profile_distribution = [
        ("matched_perfect", 0.28),
        ("matched_moderate", 0.26),
        ("under_experienced", 0.12),
        ("missing_mandatory", 0.12),
        ("keyword_stuffer", 0.06),
        ("overqualified_wrong_domain", 0.05),
        ("career_switcher", 0.05),
        ("sparse", 0.03),
        ("unrelated", 0.03)
    ]
    
    p_types, p_weights = zip(*profile_distribution)
    
    for i in range(num_samples):
        dom = random.choice(domains)
        exp = random.choice(EXPERIENCE_LEVELS)
        jd = generate_job_description(dom, exp)
        
        ptype = random.choices(p_types, weights=p_weights, k=1)[0]
        resume = generate_resume(ptype, jd)
        
        records.append({
            "pair_id": f"PAIR_{i+1:05d}",
            "domain": dom,
            "job_title": jd["job_title"],
            "req_exp_years": jd["req_exp_years"],
            "cand_exp_years": resume["cand_exp_years"],
            "exp_delta": resume["cand_exp_years"] - jd["req_exp_years"],
            "req_degree": jd["req_degree"],
            "cand_degree": resume["cand_degree"],
            "mandatory_skills": json.dumps(jd["mandatory_skills"]),
            "preferred_skills": json.dumps(jd["preferred_skills"]),
            "candidate_skills": json.dumps(resume["cand_skills"]),
            "profile_type": resume["profile_type"],
            "is_adversarial": 1 if resume["is_adversarial"] else 0,
            "resume_text": resume["text"],
            "job_description_text": jd["text"],
            "ground_truth_score": resume["ground_truth_score"],
            "ground_truth_suitability": resume["ground_truth_suitability"]
        })
        
    return records


def write_csv(records, filepath):
    if not records:
        return
    fieldnames = list(records[0].keys())
    with open(filepath, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def stratified_split(records, label_key="ground_truth_suitability", train_ratio=0.70, val_ratio=0.15):
    # Group by label
    by_label = {}
    for r in records:
        lbl = r[label_key]
        by_label.setdefault(lbl, []).append(r)
        
    train, val, test = [], [], []
    for lbl, group in by_label.items():
        random.shuffle(group)
        n = len(group)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        train.extend(group[:n_train])
        val.extend(group[n_train:n_train + n_val])
        test.extend(group[n_train + n_val:])
        
    random.shuffle(train)
    random.shuffle(val)
    random.shuffle(test)
    return train, val, test


if __name__ == "__main__":
    print("Generating synthetic resume-job evaluation dataset...")
    records = generate_full_dataset(num_samples=1200)
    
    out_dir = os.path.join(os.path.dirname(__file__), "processed")
    os.makedirs(out_dir, exist_ok=True)
    
    dataset_path = os.path.join(out_dir, "dataset.csv")
    write_csv(records, dataset_path)
    print(f"Full dataset saved to {dataset_path} with {len(records)} samples.")
    
    train_records, val_records, test_records = stratified_split(records)
    
    train_path = os.path.join(out_dir, "train.csv")
    val_path = os.path.join(out_dir, "val.csv")
    test_path = os.path.join(out_dir, "test.csv")
    
    write_csv(train_records, train_path)
    write_csv(val_records, val_path)
    write_csv(test_records, test_path)
    
    print(f"Train set: {len(train_records)} rows saved to {train_path}")
    print(f"Val set:   {len(val_records)} rows saved to {val_path}")
    print(f"Test set:  {len(test_records)} rows saved to {test_path}")
    
    # Print label distribution
    from collections import Counter
    counts = Counter(r["ground_truth_suitability"] for r in records)
    total = len(records)
    print("\nClass distribution in full dataset:")
    for lbl, cnt in counts.items():
        print(f"  {lbl}: {cnt} ({cnt/total*100:.1f}%)")
