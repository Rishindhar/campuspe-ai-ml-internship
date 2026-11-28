"""
CampusPe AI/ML Internship Technical Assessment
Text Processing and Parsing Module

Extracts sections, normalizes raw text, resolves synonyms,
and parses qualifications, skills, and experience metrics from unstructured text.
"""

import re
from typing import Dict, List, Tuple, Any

# Canonical Skill Taxonomy with common variations & synonyms
SKILL_TAXONOMY = {
    # AI / ML
    "python": ["python", "py"],
    "pytorch": ["pytorch", "torch"],
    "tensorflow": ["tensorflow", "tf"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning", "dl", "neural networks", "neural net"],
    "natural language processing": ["natural language processing", "nlp", "llm", "llms", "large language models"],
    "computer vision": ["computer vision", "cv", "opencv", "object detection"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "huggingface": ["huggingface", "hugging face", "transformers"],
    "mlflow": ["mlflow"],
    "aws sagemaker": ["aws sagemaker", "sagemaker"],
    
    # Backend & Distributed Systems
    "java": ["java", "core java"],
    "spring boot": ["spring boot", "spring", "springboot"],
    "golang": ["golang", "go"],
    "microservices": ["microservices", "microservice architecture"],
    "distributed systems": ["distributed systems", "distributed computing"],
    "postgresql": ["postgresql", "postgres", "psql"],
    "kafka": ["kafka", "apache kafka"],
    "redis": ["redis"],
    "rest apis": ["rest apis", "rest api", "restful", "restful api"],
    "grpc": ["grpc"],
    "system design": ["system design", "system architecture"],
    "elasticsearch": ["elasticsearch", "elastic search"],
    "rabbitmq": ["rabbitmq"],
    "sql": ["sql", "relational database", "rdbms"],
    
    # Frontend & Fullstack
    "javascript": ["javascript", "js", "es6"],
    "typescript": ["typescript", "ts"],
    "react": ["react", "react.js", "reactjs"],
    "next.js": ["next.js", "nextjs", "next"],
    "html5": ["html5", "html"],
    "css3": ["css3", "css"],
    "tailwind css": ["tailwind css", "tailwind", "tailwindcss"],
    "redux": ["redux", "redux toolkit"],
    "graphql": ["graphql"],
    "node.js": ["node.js", "nodejs", "node"],
    "vue": ["vue", "vue.js", "vuejs"],
    "web performance": ["web performance", "frontend performance"],
    
    # DevOps & Cloud Infrastructure
    "kubernetes": ["kubernetes", "k8s"],
    "docker": ["docker", "containerization", "containers"],
    "terraform": ["terraform"],
    "aws": ["aws", "amazon web services", "ec2", "s3"],
    "gcp": ["gcp", "google cloud", "google cloud platform"],
    "azure": ["azure", "microsoft azure"],
    "ci/cd": ["ci/cd", "ci cd", "continuous integration", "github actions", "gitlab ci"],
    "linux": ["linux", "unix", "ubuntu"],
    "prometheus": ["prometheus"],
    "grafana": ["grafana"],
    "ansible": ["ansible"],
    "git": ["git", "github", "gitlab"],
    
    # Data Engineering
    "apache spark": ["apache spark", "spark", "pyspark"],
    "airflow": ["airflow", "apache airflow"],
    "data warehousing": ["data warehousing", "data warehouse"],
    "snowflake": ["snowflake"],
    "dbt": ["dbt"],
    "etl pipelines": ["etl pipelines", "etl", "data pipeline", "data pipelines"],
    "hadoop": ["hadoop", "hdfs"],
    "bigquery": ["bigquery"],
    "scala": ["scala"],
    "databricks": ["databricks"],
    
    # Product & Management
    "product strategy": ["product strategy"],
    "agile/scrum": ["agile", "scrum", "agile/scrum", "kanban"],
    "user research": ["user research", "user interviews"],
    "roadmapping": ["roadmapping", "product roadmap"],
    "a/b testing": ["a/b testing", "ab testing", "split testing"],
    "kpi tracking": ["kpi tracking", "kpis", "okrs"],
    "stakeholder management": ["stakeholder management"],
    "jira": ["jira"],
    "figma": ["figma"],
    "wireframing": ["wireframing"],
    
    # Marketing & Growth
    "seo": ["seo", "search engine optimization"],
    "content strategy": ["content strategy"],
    "google ads": ["google ads", "sem"],
    "social media marketing": ["social media marketing", "smm"],
    "lead generation": ["lead generation", "inbound leads"],
    "salesforce": ["salesforce", "sfdc"],
    "hubspot": ["hubspot"],
    "customer acquisition": ["customer acquisition", "cac"]
}

# Compile fast regex patterns for skills
COMPILED_SKILL_PATTERNS = {}
for canonical_skill, synonyms in SKILL_TAXONOMY.items():
    escaped = [re.escape(s) for s in synonyms]
    pattern = re.compile(r"(?<![a-zA-Z0-9_\-\.])(?:" + "|".join(escaped) + r")(?![a-zA-Z0-9_\-\.])", re.IGNORECASE)
    COMPILED_SKILL_PATTERNS[canonical_skill] = pattern

DEGREE_LEVELS = {
    "phd": 5, "ph.d": 5, "doctorate": 5, "doctor of philosophy": 5,
    "master": 4, "masters": 4, "m.s": 4, "ms": 4, "m.tech": 4, "mtech": 4, "mba": 4, "msc": 4,
    "bachelor": 3, "bachelors": 3, "b.s": 3, "bs": 3, "b.tech": 3, "btech": 3, "b.e": 3, "be": 3, "b.a": 3, "ba": 3, "bba": 3,
    "associate": 2, "diploma": 2, "bootcamp": 2,
    "high school": 1, "secondary": 1
}


def clean_text(text: str) -> str:
    """Normalizes raw input text, removes control chars and compacts spaces."""
    if not text:
        return ""
    text = re.sub(r"[\r\t\f\v]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_sections(text: str) -> Dict[str, str]:
    """
    Heuristically splits text into recognized standard sections.
    """
    sections = {
        "header": "",
        "summary": "",
        "skills": "",
        "experience": "",
        "education": "",
        "projects": "",
        "other": ""
    }
    
    # Section header markers
    markers = [
        ("summary", r"(?:summary|objective|about me|overview|profile):?"),
        ("skills", r"(?:technical skills|skills & expertise|core skills|skills|technologies):?"),
        ("experience", r"(?:work experience|professional experience|employment history|experience):?"),
        ("education", r"(?:education|academic background|qualifications|degrees):?"),
        ("projects", r"(?:projects|key projects|certifications & projects|selected achievements):?")
    ]
    
    lines = text.split("\n")
    current_sec = "header"
    
    for line in lines:
        stripped = line.strip()
        lower = stripped.lower()
        matched_sec = None
        for sec_name, pattern in markers:
            if re.match(r"^#*\s*" + pattern + r"\s*$", lower) or (len(lower) < 40 and re.search(r"^" + pattern, lower)):
                matched_sec = sec_name
                break
        
        if matched_sec:
            current_sec = matched_sec
        else:
            sections[current_sec] += " " + stripped
            
    for k in sections:
        sections[k] = clean_text(sections[k])
    return sections


def extract_skills_from_text(text: str) -> List[str]:
    """
    Finds all canonical skills present in the text via taxonomy matching.
    """
    found = []
    text_lower = text.lower()
    for canonical, pattern in COMPILED_SKILL_PATTERNS.items():
        if pattern.search(text_lower):
            found.append(canonical)
    return sorted(list(set(found)))


def extract_years_of_experience(text: str) -> float:
    """
    Extracts the highest plausible numerical years of experience mentioned in text.
    Handles 'X years', 'X+ yrs', 'X to Y years', date ranges like '2019-2024'.
    """
    clean = text.lower()
    
    # Match patterns like "5 years", "3.5 yrs", "8+ years", "minimum 5 years"
    matches = re.findall(r"(\d+(?:\.\d+)?)\s*(?:\+)?\s*(?:-|to)?\s*(?:\d+)?\s*(?:years?|yrs?)(?:\s+of\s+(?:industry\s+)?experience)?", clean)
    extracted_years = []
    for m in matches:
        try:
            val = float(m)
            if 0.5 <= val <= 35:  # filter unreasonable outliers
                extracted_years.append(val)
        except ValueError:
            pass
            
    # Match date ranges like "2018 - 2023" or "2019 to Present"
    range_matches = re.findall(r"(?:19\d\d|20[0-2]\d)\s*(?:-|–|to)\s*(?:19\d\d|20[0-2]\d|present|current)", clean)
    for rm in range_matches:
        years = re.findall(r"19\d\d|20[0-2]\d", rm)
        if len(years) == 2:
            y1, y2 = int(years[0]), int(years[1])
            diff = abs(y2 - y1)
            if 0 < diff <= 35:
                extracted_years.append(float(diff))
        elif len(years) == 1 and ("present" in rm or "current" in rm):
            diff = 2026 - int(years[0])
            if 0 <= diff <= 35:
                extracted_years.append(float(diff))
                
    if extracted_years:
        return max(extracted_years)
    return 0.0


def extract_highest_education_level(text: str) -> Tuple[int, str]:
    """
    Determines highest education level from 1 (High School) to 5 (PhD).
    Returns (level_num, matched_string).
    """
    clean = text.lower()
    highest_lvl = 1
    highest_str = "Unspecified / High School"
    
    for term, lvl in DEGREE_LEVELS.items():
        pattern = r"\b" + re.escape(term) + r"\b"
        if re.search(pattern, clean):
            if lvl > highest_lvl:
                highest_lvl = lvl
                highest_str = term.capitalize()
                
    return highest_lvl, highest_str
