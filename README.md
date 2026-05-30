# 📚 RAG Document Analyst

> **DecodeLabs AI Internship — The Knowledge Analyst (RAG Concepts)**
> Powered by **Groq** (100% Free)

Upload any PDF → extract Risks, Dates, Stakeholders → ask questions with **exact page citations**.

---

## 🗂️ Project Structure

```
rag-document-analyst/
├── backend/
│   ├── __init__.py
│   └── rag_engine.py       ← Core AI logic (Gemini-powered)
├── frontend/
│   └── index.html          ← Web dashboard UI
├── documents/              ← Drop your PDFs here
├── outputs/                ← Auto-saved JSON results
├── app.py                  ← Flask web server
├── main.py                 ← CLI runner
├── requirements.txt
├── .env.example
└── README.md
```

---

## ⚙️ Setup (Step by Step)

### 1. Get FREE Groq API Key

- Go to https://console.groq.com
- Sign in using Google, GitHub, or Email
- Navigate to API Keys
- Click "Create API Key"
- Copy the generated key
- Create a `.env` file in the project root

Example:

GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxxx

### 2. Clone & install
```bash
git clone https://github.com/YOUR_USERNAME/rag-document-analyst.git
cd rag-document-analyst
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
pip install -r requirements.txt
```

### 3. Create .env file
```bash
copy .env.example .env       # Windows
cp .env.example .env         # Mac/Linux
```
Open `.env` and add your key:
```
GROQ_API_KEY=AIzaSy...your_key_here
```

### 4. Run
```bash
python app.py
```
Open **http://127.0.0.1:5000**

---

## 🖥️ CLI Usage
```bash
python main.py --demo
python main.py --pdf documents/contract.pdf
python main.py --pdf documents/contract.pdf --question "What are the payment terms?"
```

---

## 🧠 How It Works (RAG Flow)

```
PDF → Extract text page-by-page → Build [PAGE N] context
    → Gemini: Extract Dashboard (Risks/Dates/Stakeholders) as JSON
    → Gemini: Answer Q&A with mandatory [Page X] citations
    → Save results to outputs/
```

---

## 🛠️ Tech Stack

- **AI:** Google Gemini 1.5 Flash (Free)
- **Backend:** Python + Flask
- **PDF:** PyPDF2
- **Frontend:** HTML/CSS/JS

---

*Internship*