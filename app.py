"""
CampusPe AI/ML Internship Technical Assessment
Interactive Web Application

Provides:
- Web GUI supporting PDF resume upload and direct text input
- Job description input with instant sample presets
- Display of matching score (0-100), suitability pill, matched skills,
  missing requirements, experience/qualification metrics, and JSON viewer
- REST API endpoint `/api/predict`
"""

import os
import sys
from flask import Flask, render_template, request, jsonify

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from predict import predict
from src.pdf_parser import extract_text_from_pdf

app = Flask(__name__, template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB limit


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(force=True, silent=True) or {}
    resume = data.get("resume", "")
    jd = data.get("job_description", "")
    
    result = predict(resume, jd)
    return jsonify(result)


@app.route("/extract_pdf", methods=["POST"])
def extract_pdf():
    if "pdf" not in request.files:
        return jsonify({"error": "No file uploaded", "text": ""}), 400
        
    file = request.files["pdf"]
    if file.filename == "":
        return jsonify({"error": "Empty filename", "text": ""}), 400
        
    try:
        data_bytes = file.read()
        extracted_text = extract_text_from_pdf(data_bytes)
        return jsonify({"text": extracted_text, "filename": file.filename})
    except Exception as e:
        return jsonify({"error": str(e), "text": ""}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Starting CampusPe Evaluator Web UI on http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
