"""
main.py - CLI entry point for the RAG Document Analyst
Powered by: Groq
The Knowledge Analyst - AI (RAG)

Usage:
    python main.py --demo
    python main.py --pdf documents/your_file.pdf
    python main.py --pdf documents/your_file.pdf --question "What are the payment terms?"
"""

import argparse
import os
import sys
from backend.rag_engine import (
    extract_pdf_with_pages,
    build_document_context,
    answer_question,
    extract_summary_dashboard,
    save_results
)

SAMPLE_DOCUMENT = """
[PAGE 1]
SERVICE AGREEMENT

This Service Agreement is entered into as of January 15, 2024, between
DecodeLabs Technologies Pvt. Ltd. ("Service Provider"), located in Greater Lucknow, India,
and TechStart Solutions Inc. ("Client"), located in Bangalore, India.

Effective Date: January 15, 2024
Contract Duration: 12 months (until January 14, 2025)

[PAGE 2]
PAYMENT TERMS:
Total Contract Value: Rs.12,00,000 (Twelve Lakh Rupees)
- 30% upfront: Rs.3,60,000 due January 20, 2024
- 40% at midpoint: Rs.4,80,000 due July 15, 2024
- 30% on delivery: Rs.3,60,000 due January 10, 2025
Late Payment Penalty: 2% per month.

[PAGE 3]
RISKS:
Risk 1 (High): Data breach - Provider not liable for client-side failures.
Risk 2 (High): IP Ownership - Models become Client property after full payment.
Risk 3 (Medium): Scope creep - extra work costs up to 20% more.
Risk 4 (Low): Force Majeure clause applies.

[PAGE 4]
TERMINATION:
- For Cause: 30 days written notice.
- For Convenience: 60 days notice + 50% kill fee on remaining value.
CONFIDENTIALITY: 3 years post-contract.

[PAGE 5]
STAKEHOLDERS:
- Ravi Kumar (CEO, DecodeLabs) - Primary contact
- Priya Sharma (CTO, TechStart) - Technical liaison
- Arjun Mehta (Legal, DecodeLabs) - Contract oversight
- Neha Gupta (PM, TechStart) - Day-to-day coordination
"""


def print_banner():
    print("""
╔══════════════════════════════════════════════════════════╗
║   RAG DOCUMENT ANALYST  —   AI                           ║
║   The Knowledge Analyst  |  Powered by Groq              ║
╚══════════════════════════════════════════════════════════╝
""")


def run_full_analysis(document_context: str, source_name: str, custom_question: str = None):
    print("\n📊 Extracting Summary Dashboard...")
    dashboard = extract_summary_dashboard(document_context)
    save_results(dashboard, "dashboard.json")

    print("\n" + "═" * 55)
    print("📋  SUMMARY DASHBOARD")
    print("═" * 55)

    if "document_summary" in dashboard:
        print(f"\n📝 SUMMARY:\n{dashboard['document_summary']}")

    if dashboard.get("risks"):
        print(f"\n⚠️  RISKS ({len(dashboard['risks'])} found):")
        for r in dashboard["risks"]:
            print(f"   [{r.get('severity','?')}] {r.get('description','')} — Page {r.get('page','?')}")

    if dashboard.get("dates"):
        print(f"\n📅 KEY DATES ({len(dashboard['dates'])} found):")
        for d in dashboard["dates"]:
            print(f"   {d.get('date','?')} — {d.get('event','')} — Page {d.get('page','?')}")

    if dashboard.get("stakeholders"):
        print(f"\n👥 STAKEHOLDERS ({len(dashboard['stakeholders'])} found):")
        for s in dashboard["stakeholders"]:
            print(f"   {s.get('name','?')} ({s.get('role','?')}) — Page {s.get('page','?')}")

    if dashboard.get("key_clauses"):
        print(f"\n📌 KEY CLAUSES ({len(dashboard['key_clauses'])} found):")
        for c in dashboard["key_clauses"]:
            print(f"   • {c.get('clause','?')}: {c.get('summary','')} — Page {c.get('page','?')}")

    # Q&A
    default_questions = [
        "What are the payment terms and amounts?",
        "What happens if the client wants to terminate the contract early?",
        "Who are the main stakeholders and what are their roles?"
    ]
    questions = [custom_question] if custom_question else default_questions

    print("\n" + "═" * 55)
    print("💬  Q&A WITH PAGE CITATIONS")
    print("═" * 55)

    qa_results = []
    for q in questions:
        print(f"\n❓ Q: {q}")
        result = answer_question(q, document_context)
        print(f"✅ A: {result['answer']}")
        if result["cited_pages"]:
            print(f"📎 Pages cited: {', '.join(result['cited_pages'])}")
        qa_results.append(result)

    save_results({"source": source_name, "qa": qa_results}, "qa_results.json")

    print("\n" + "═" * 55)
    print("✅  Done! Results saved to the 'outputs/' folder.")
    print("═" * 55 + "\n")


def main():
    print_banner()

    parser = argparse.ArgumentParser(description="RAG Document Analyst (Gemini)")
    parser.add_argument("--pdf",      type=str, help="Path to a PDF file")
    parser.add_argument("--question", type=str, help="Ask a specific question")
    parser.add_argument("--demo",     action="store_true", help="Run with built-in sample contract")
    args = parser.parse_args()

    if not os.getenv("GEMINI_API_KEY"):
        print("❌ ERROR: GEMINI_API_KEY not set.")
        print("   1. Get your FREE key at: https://aistudio.google.com")
        print("   2. Add it to your .env file: GEMINI_API_KEY=AIza...")
        sys.exit(1)

    if args.demo or not args.pdf:
        print("🎭 Running in DEMO mode with sample contract...\n")
        run_full_analysis(SAMPLE_DOCUMENT, "sample_contract_demo", args.question)
    else:
        if not os.path.exists(args.pdf):
            print(f"❌ File not found: {args.pdf}")
            sys.exit(1)
        pages = extract_pdf_with_pages(args.pdf)
        context = build_document_context(pages)
        run_full_analysis(context, os.path.basename(args.pdf), args.question)


if __name__ == "__main__":
    main()