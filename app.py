"""
app.py — Flask REST API for the RAG Document Analyst
Powered by: Google Gemini (FREE)
"""

import os
import traceback
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__, static_folder="frontend", static_url_path="")
CORS(app)

UPLOAD_FOLDER = "documents"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs("outputs", exist_ok=True)

session_store = {}

SAMPLE_DOCUMENT = """
[PAGE 1]
SERVICE AGREEMENT

This Service Agreement is entered into as of January 15, 2024, between
DecodeLabs Technologies Pvt. Ltd. (Service Provider), located in Greater Lucknow, India,
and TechStart Solutions Inc. (Client), located in Bangalore, India.

Effective Date: January 15, 2024
Contract Duration: 12 months (until January 14, 2025)

[PAGE 2]
SCOPE OF SERVICES:
The Service Provider agrees to deliver AI integration consulting, including:
- Custom AI model deployment
- Staff training (minimum 40 hours)
- Monthly performance reports

PAYMENT TERMS:
Total Contract Value: Rs.12,00,000 (Twelve Lakh Rupees)
Payment Schedule:
  - 30% upfront upon signing: Rs.3,60,000 due January 20, 2024
  - 40% at project midpoint: Rs.4,80,000 due July 15, 2024
  - 30% upon final delivery: Rs.3,60,000 due January 10, 2025
Late Payment Penalty: 2% per month on outstanding amounts.

[PAGE 3]
RISKS AND LIABILITIES:
Risk 1 (High): Data breach liability - Service Provider is NOT liable for client-side failures.
Risk 2 (High): IP Ownership - All models become Client property after full payment.
Risk 3 (Medium): Scope creep - extra work costs up to 20% more.
Risk 4 (Low): Force Majeure clause applies to both parties.

[PAGE 4]
TERMINATION CLAUSES:
Termination for Cause: Either party may terminate with 30 days written notice.
Termination for Convenience: Client may terminate with 60 days notice but must
pay 50% of remaining contract value as a kill fee.
CONFIDENTIALITY: 3 years post-contract.

[PAGE 5]
STAKEHOLDERS:
- Ravi Kumar (CEO, DecodeLabs Technologies) - Primary point of contact
- Priya Sharma (CTO, TechStart Solutions) - Technical liaison
- Arjun Mehta (Legal Counsel, DecodeLabs) - Contract oversight
- Neha Gupta (Project Manager, TechStart) - Day-to-day coordination

DISPUTE RESOLUTION:
All disputes shall first attempt mediation within 30 days.
Arbitration in Lucknow, India under the Arbitration and Conciliation Act, 1996.
"""


# ── always return JSON, never HTML ──────────────────────────
@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Route not found"}), 404

@app.errorhandler(500)
def server_error(e):
    return jsonify({"error": "Internal server error", "detail": str(e)}), 500


# ── helpers ─────────────────────────────────────────────────
def check_api_key():
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key or key == "your_groq_api_key_here":
        return False, "GROQ_API_KEY is missing or not set in your .env file. Get a free key at https://console.groq.com"
    return True, key


# ── routes ──────────────────────────────────────────────────
@app.route("/")
def serve_frontend():
    return send_from_directory("frontend", "index.html")


@app.route("/api/status", methods=["GET"])
def status():
    ok, val = check_api_key()
    return jsonify({
        "api": "Groq (Free)",
        "model": "llama-3.3-70b-versatile",
        "key_set": ok,
        "document_loaded": "document" in session_store
    })


@app.route("/api/load-demo", methods=["POST"])
def load_demo():
    try:
        session_store["document"] = SAMPLE_DOCUMENT
        session_store["source"] = "Sample Service Agreement (Demo)"
        return jsonify({"success": True, "source": session_store["source"], "pages": 5})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/upload", methods=["POST"])
def upload_pdf():
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file provided"}), 400
        file = request.files["file"]
        if not file.filename.endswith(".pdf"):
            return jsonify({"error": "Only PDF files are supported"}), 400

        from backend.rag_engine import extract_pdf_with_pages, build_document_context
        filepath = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(filepath)
        pages = extract_pdf_with_pages(filepath)
        session_store["document"] = build_document_context(pages)
        session_store["source"] = file.filename
        return jsonify({"success": True, "source": file.filename, "pages": len(pages)})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/dashboard", methods=["POST"])
def get_dashboard():
    try:
        # Check API key first
        ok, val = check_api_key()
        if not ok:
            return jsonify({"error": val}), 400

        if "document" not in session_store:
            return jsonify({"error": "No document loaded. Click 'Load Sample Contract' first."}), 400

        from backend.rag_engine import extract_summary_dashboard, save_results
        dashboard = extract_summary_dashboard(session_store["document"])
        save_results(dashboard, "dashboard.json")
        return jsonify(dashboard)

    except Exception as e:
        traceback.print_exc()
        error_msg = str(e)
        # Give helpful messages for common Gemini errors
        if "API_KEY" in error_msg or "api_key" in error_msg.lower():
            error_msg = "Invalid Groq API key. Check your .env file."
        elif "quota" in error_msg.lower():
            error_msg = "Free API quota exceeded. Wait a minute and try again."
        elif "rate_limit" in error_msg.lower():
            error_msg = "Groq free-tier limit reached. Please try again after 50 minutes."
        elif "blocked" in error_msg.lower():
            error_msg = "Request blocked by Gemini safety filters. Try again."
        return jsonify({"error": error_msg}), 500


@app.route("/api/ask", methods=["POST"])
def ask_question():
    try:
        # Check API key first
        ok, val = check_api_key()
        if not ok:
            return jsonify({"error": val}), 400

        if "document" not in session_store:
            return jsonify({"error": "No document loaded. Click 'Load Sample Contract' first."}), 400

        data = request.get_json(force=True, silent=True) or {}
        question = data.get("question", "").strip()
        if not question:
            return jsonify({"error": "Question cannot be empty."}), 400

        from backend.rag_engine import answer_question
        result = answer_question(question, session_store["document"])
        return jsonify(result)

    except Exception as e:
        traceback.print_exc()
        error_msg = str(e)
        if "API_KEY" in error_msg or "api_key" in error_msg.lower():
            error_msg = "Invalid Groq API key. Check your .env file."
        elif "quota" in error_msg.lower():
            error_msg = "Free API quota exceeded. Wait a minute and try again."
        elif "rate_limit" in error_msg.lower():
            error_msg = "Groq free-tier limit reached. Please try again after 50 minutes."
        return jsonify({"error": error_msg}), 500


if __name__ == "__main__":
    ok, val = check_api_key()
    if not ok:
        print(f"\n⚠️  WARNING: {val}\n")
    else:
        print("\n✅ Groq API key found!")

    port = int(os.environ.get("PORT", 5000))
    print(f"🚀 Server running on port {port}\n")
    app.run(host="0.0.0.0", port=port, debug=False)
