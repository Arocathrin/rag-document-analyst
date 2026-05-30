"""
RAG Engine - Core AI logic (IMPROVED for long documents)
Task 3: The Knowledge Analyst (RAG Concepts)
DecodeLabs AI Internship
Powered by: Groq (FREE)

KEY IMPROVEMENTS:
- Chunked dashboard extraction (handles ANY length document)
- Sliding-window chunking with overlap (no context lost at boundaries)
- TF-IDF-style scoring for better Q&A retrieval
- Multi-pass merging for dashboard across all chunks
"""

import os
import json
import re
import PyPDF2
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

MODEL_NAME     = "llama-3.3-70b-versatile"
CHUNK_SIZE     = 6000   # chars per chunk sent to Groq
CHUNK_OVERLAP  = 500    # overlap between consecutive chunks (avoids boundary cuts)
MAX_CHUNKS_QA  = 3      # top-N chunks to use for Q&A (keeps prompt size sane)


# ─────────────────────────────────────────────────────
# Groq client
# ─────────────────────────────────────────────────────

def get_client():
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key == "your_groq_api_key_here":
        raise ValueError("GROQ_API_KEY not set. Get free key at https://console.groq.com")
    return Groq(api_key=api_key)


def call_groq(system_prompt: str, user_message: str, max_tokens: int = 512) -> str:
    client = get_client()
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_message}
        ],
        temperature=0.0,
        max_tokens=max_tokens
    )
    return response.choices[0].message.content.strip()


# ─────────────────────────────────────────────────────
# PDF Extraction
# ─────────────────────────────────────────────────────

def extract_pdf_with_pages(pdf_path: str) -> list:
    pages = []
    with open(pdf_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            pages.append({"page_number": i + 1, "text": text.strip()})
    print(f"[OK] Extracted {len(pages)} pages from '{pdf_path}'")
    return pages


def build_document_context(pages: list) -> str:
    parts = [f"[PAGE {p['page_number']}]\n{p['text']}" for p in pages]
    return "\n\n---\n\n".join(parts)


# ─────────────────────────────────────────────────────
# Chunking helpers
# ─────────────────────────────────────────────────────

def split_into_chunks(document_context: str,
                      chunk_size: int = CHUNK_SIZE,
                      overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """
    Split document into overlapping fixed-size chunks.
    Tries to break at page boundaries first, then at sentence/word boundaries.
    Returns list of {"chunk_index": int, "text": str, "char_start": int}
    """
    # First split on page markers so we don't cut mid-page if possible
    page_sections = re.split(r'(\[PAGE \d+\])', document_context)

    # Rebuild with page headers attached to their content
    pages_reassembled = []
    i = 0
    while i < len(page_sections):
        if re.match(r'\[PAGE \d+\]', page_sections[i]):
            header = page_sections[i]
            content = page_sections[i + 1] if i + 1 < len(page_sections) else ""
            pages_reassembled.append(header + content)
            i += 2
        else:
            if page_sections[i].strip():
                pages_reassembled.append(page_sections[i])
            i += 1

    # Now greedily pack pages into chunks, with overlap
    chunks = []
    current_chunk = ""
    chunk_index = 0

    for page_text in pages_reassembled:
        # If adding this page would overflow, flush and start new chunk with overlap
        if len(current_chunk) + len(page_text) > chunk_size and current_chunk:
            chunks.append({
                "chunk_index": chunk_index,
                "text": current_chunk.strip(),
                "char_start": 0  # relative position tracking
            })
            chunk_index += 1
            # Overlap: carry last `overlap` chars into next chunk
            current_chunk = current_chunk[-overlap:] + "\n\n" + page_text
        else:
            current_chunk += "\n\n" + page_text

    # Flush remaining
    if current_chunk.strip():
        chunks.append({
            "chunk_index": chunk_index,
            "text": current_chunk.strip(),
            "char_start": 0
        })

    # Safety: if a single page is still too large, sub-chunk it
    final_chunks = []
    for ch in chunks:
        if len(ch["text"]) <= chunk_size:
            final_chunks.append(ch)
        else:
            # Hard-split by chunk_size with overlap
            text = ch["text"]
            pos = 0
            sub_index = 0
            while pos < len(text):
                end = min(pos + chunk_size, len(text))
                # Try to break at a sentence boundary
                if end < len(text):
                    boundary = text.rfind('. ', pos, end)
                    if boundary == -1:
                        boundary = text.rfind('\n', pos, end)
                    if boundary != -1:
                        end = boundary + 1
                final_chunks.append({
                    "chunk_index": f"{ch['chunk_index']}.{sub_index}",
                    "text": text[pos:end].strip(),
                    "char_start": pos
                })
                pos = end - overlap if end - overlap > pos else end
                sub_index += 1

    print(f"[Chunker] Document split into {len(final_chunks)} chunks "
          f"(chunk_size={chunk_size}, overlap={overlap})")
    return final_chunks


# ─────────────────────────────────────────────────────
# TF-IDF-style chunk scorer for Q&A retrieval
# ─────────────────────────────────────────────────────

STOP_WORDS = {
    'the','and','for','that','this','with','from','what','when','where',
    'which','who','how','are','was','were','has','have','does','did','can',
    'will','would','should','could','about','into','over','also','its',
    'their','they','been','being','not','but','all','any','one','out',
    'more','than','then','than','some','such','each','both','only','just'
}


def score_chunk(question: str, chunk_text: str) -> float:
    """
    Score a chunk's relevance to a question using:
    - Keyword overlap (weighted by rarity across chunks won't work here,
      so we use word length as a proxy for specificity)
    - Exact phrase bonuses
    - Page citation presence bonus
    """
    q_words = set(w.lower() for w in re.findall(r'\b\w{3,}\b', question))
    q_words -= STOP_WORDS

    chunk_lower = chunk_text.lower()
    score = 0.0

    for word in q_words:
        if word in chunk_lower:
            # Longer words = more specific = higher weight
            score += 1.0 + (len(word) - 3) * 0.1
            # Frequency bonus (up to 3x)
            freq = min(chunk_lower.count(word), 3)
            score += freq * 0.2

    # Exact bigram/trigram phrase bonuses
    q_lower = question.lower()
    words = q_lower.split()
    for n in (2, 3):
        for i in range(len(words) - n + 1):
            phrase = ' '.join(words[i:i+n])
            if phrase in chunk_lower:
                score += n * 2.0  # trigram match worth 6, bigram worth 4

    return score


def find_top_chunks(question: str, chunks: list[dict], top_n: int = MAX_CHUNKS_QA) -> list[dict]:
    """Return the top_n most relevant chunks for a question."""
    scored = [(score_chunk(question, ch["text"]), ch) for ch in chunks]
    scored.sort(key=lambda x: x[0], reverse=True)

    # Always include at least 1 chunk even if score is 0
    selected = [ch for _, ch in scored[:top_n]]

    # Sort selected by chunk_index to maintain document order
    selected.sort(key=lambda x: str(x["chunk_index"]))
    return selected


# ─────────────────────────────────────────────────────
# Q&A with smart chunk retrieval + citations
# ─────────────────────────────────────────────────────

def answer_question(question: str, document_context: str) -> dict:
    chunks = split_into_chunks(document_context)

    top_chunks = find_top_chunks(question, chunks, top_n=MAX_CHUNKS_QA)
    combined_context = "\n\n===CHUNK BREAK===\n\n".join(
        ch["text"] for ch in top_chunks
    )

    print(f"[Q&A] Using {len(top_chunks)}/{len(chunks)} chunks for: {question[:60]}")

    system_prompt = (
        "You are a document analyst. Answer questions using ONLY the document excerpt provided.\n"
        "Rules:\n"
        "- Give a SHORT, direct answer (2-5 sentences max)\n"
        "- Cite the page like [Page X] for every fact you state\n"
        "- If the answer is truly not in the excerpt, say exactly: Not mentioned in the document.\n"
        "- Do NOT repeat the question. Do NOT write long paragraphs.\n"
        "- Do NOT make up information."
    )

    user_message = (
        f"DOCUMENT EXCERPT (most relevant sections):\n{combined_context}\n\n"
        f"QUESTION: {question}"
    )

    answer_text = call_groq(system_prompt, user_message, max_tokens=400)
    cited_pages = list(set(re.findall(r'\[Page[s]?\s*([\d\s,\-]+)\]', answer_text, re.IGNORECASE)))

    return {
        "question": question,
        "answer": answer_text,
        "cited_pages": cited_pages,
        "model": MODEL_NAME,
        "chunks_used": len(top_chunks),
        "total_chunks": len(chunks),
        "input_tokens": 0,
        "output_tokens": 0
    }


# ─────────────────────────────────────────────────────
# Dashboard Extractor — CHUNKED for long documents
# ─────────────────────────────────────────────────────

def _extract_dashboard_from_chunk(chunk_text: str, chunk_label: str) -> dict:
    """Run dashboard extraction on a single chunk."""
    system_prompt = (
        "You are a document intelligence system.\n"
        "Extract structured data from this document SECTION.\n"
        "Rules:\n"
        "1. Only extract what is explicitly written. Do not guess.\n"
        "2. Cite the exact page number for every item (use [PAGE N] markers in the text).\n"
        "3. Return ONLY valid JSON. No markdown, no code fences, no explanation.\n"
        "4. If a category has nothing in this section, return an empty list []."
    )

    user_message = f"""DOCUMENT SECTION ({chunk_label}):
{chunk_text}

Return this exact JSON:
{{
  "document_summary": "1-2 sentence summary of THIS section only (empty string if nothing significant)",
  "risks": [{{"description": "...", "severity": "High/Medium/Low", "page": 1}}],
  "dates": [{{"event": "...", "date": "...", "page": 1}}],
  "stakeholders": [{{"name": "...", "role": "...", "page": 1}}],
  "key_clauses": [{{"clause": "...", "summary": "...", "page": 1}}]
}}"""

    raw = call_groq(system_prompt, user_message, max_tokens=1200)

    # Strip markdown fences
    raw = re.sub(r'^```json\s*', '', raw, flags=re.MULTILINE)
    raw = re.sub(r'^```\s*',     '', raw, flags=re.MULTILINE)
    raw = re.sub(r'```\s*$',     '', raw, flags=re.MULTILINE)
    raw = raw.strip()

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r'\{[\s\S]*\}', raw)
        if match:
            try:
                return json.loads(match.group())
            except Exception:
                pass
    return {"document_summary": "", "risks": [], "dates": [], "stakeholders": [], "key_clauses": []}


def _deduplicate(items: list, key_field: str) -> list:
    """Remove near-duplicate entries based on key_field string similarity."""
    seen = []
    result = []
    for item in items:
        val = str(item.get(key_field, "")).lower().strip()
        # Simple dedup: skip if 80%+ of words already seen
        val_words = set(val.split())
        is_dup = False
        for s in seen:
            s_words = set(s.split())
            if s_words and val_words:
                overlap = len(val_words & s_words) / max(len(val_words), len(s_words))
                if overlap > 0.8:
                    is_dup = True
                    break
        if not is_dup:
            seen.append(val)
            result.append(item)
    return result


def _merge_dashboards(partial_dashboards: list, full_context_summary: str) -> dict:
    """Merge multiple per-chunk dashboards into one final dashboard."""
    merged = {
        "document_summary": full_context_summary,
        "risks":        [],
        "dates":        [],
        "stakeholders": [],
        "key_clauses":  []
    }

    for d in partial_dashboards:
        if not isinstance(d, dict):
            continue
        for key in ["risks", "dates", "stakeholders", "key_clauses"]:
            items = d.get(key, [])
            if isinstance(items, list):
                merged[key].extend(items)

    # Deduplicate each category
    merged["risks"]        = _deduplicate(merged["risks"],        "description")
    merged["dates"]        = _deduplicate(merged["dates"],        "event")
    merged["stakeholders"] = _deduplicate(merged["stakeholders"], "name")
    merged["key_clauses"]  = _deduplicate(merged["key_clauses"],  "clause")

    return merged


def _generate_overall_summary(document_context: str, chunks: list[dict]) -> str:
    """
    Generate a summary of the whole document by summarizing the first + last chunk
    and any middle chunk that looks like an overview/intro.
    """
    if len(chunks) == 1:
        summary_text = chunks[0]["text"][:3000]
    elif len(chunks) == 2:
        summary_text = chunks[0]["text"][:1500] + "\n...\n" + chunks[-1]["text"][:1500]
    else:
        # First chunk + last chunk gives good start/end context
        summary_text = (
            chunks[0]["text"][:1500]
            + "\n...[middle sections omitted]...\n"
            + chunks[-1]["text"][:1500]
        )

    system_prompt = (
        "You are a document analyst. Write a concise 2-3 sentence summary of the entire document "
        "based on the provided excerpt. Focus on what the document is, its main purpose, and key topics."
    )
    try:
        return call_groq(system_prompt, f"DOCUMENT EXCERPT:\n{summary_text}", max_tokens=200)
    except Exception:
        return "Summary not available."


def extract_summary_dashboard(document_context: str) -> dict:
    """
    IMPROVED: Handles ANY length document by:
    1. Splitting into chunks
    2. Extracting dashboard from each chunk
    3. Merging results with deduplication
    4. Generating an overall summary separately
    """
    chunks = split_into_chunks(document_context)
    total = len(chunks)
    print(f"[Dashboard] Processing {total} chunk(s)...")

    # For very large documents, limit dashboard chunks to avoid too many API calls
    # Process every chunk up to 10; for >10 chunks, sample strategically
    if total <= 10:
        dashboard_chunks = chunks
    else:
        # Take first 3, last 3, and evenly sampled middle chunks (up to 10 total)
        step = max(1, (total - 6) // 4)
        middle = chunks[3:-3:step][:4]
        dashboard_chunks = chunks[:3] + middle + chunks[-3:]
        print(f"[Dashboard] Large document: sampling {len(dashboard_chunks)}/{total} chunks for dashboard")

    # Extract dashboard from each chunk
    partial_dashboards = []
    for i, chunk in enumerate(dashboard_chunks):
        label = f"Chunk {i+1}/{len(dashboard_chunks)}"
        print(f"[Dashboard] Extracting from {label}...")
        partial = _extract_dashboard_from_chunk(chunk["text"], label)
        partial_dashboards.append(partial)

    # Generate overall summary
    print("[Dashboard] Generating overall summary...")
    overall_summary = _generate_overall_summary(document_context, chunks)

    # Merge everything
    dashboard = _merge_dashboards(partial_dashboards, overall_summary)
    dashboard["_meta"] = {
        "model":        MODEL_NAME,
        "provider":     "Groq (Free)",
        "total_chunks": total,
        "chunks_processed": len(dashboard_chunks)
    }

    print(f"[Dashboard] Done. Risks: {len(dashboard['risks'])}, "
          f"Dates: {len(dashboard['dates'])}, "
          f"Stakeholders: {len(dashboard['stakeholders'])}, "
          f"Clauses: {len(dashboard['key_clauses'])}")
    return dashboard


# ─────────────────────────────────────────────────────
# Save Results
# ─────────────────────────────────────────────────────

def save_results(data: dict, filename: str, output_dir: str = "outputs"):
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"[OK] Saved to '{filepath}'")
    return filepath