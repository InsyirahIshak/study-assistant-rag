"""
Accuracy test for the Study Assistant.

Run:  python evaluate.py
Needs: test_questions.json + your notes inside the docs/ folder.

- Answerable questions: answer must contain ALL keywords (and cite the right file)
- Unanswerable questions: answer must say it couldn't find it
- Good answers are cached in answers_cache.json, so if the run stops
  just run it again and it continues where it left off.
- PDF text is cleaned (junk/binary lines removed) before indexing.
"""
import csv
import json
import os
import re
import time
import sys

from dotenv import load_dotenv
from pypdf import PdfReader
from llama_index.core import (
    Document, VectorStoreIndex, Settings, PromptTemplate,
    StorageContext, load_index_from_storage,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

load_dotenv()

LLM_MODEL = "gemini-3.5-flash-lite"  # copy the exact ID from Google AI Studio
Settings.llm = GoogleGenAI(model=LLM_MODEL)
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

SUFFIX = f"_{sys.argv[1]}" if len(sys.argv) > 1 else ""
DOCS_DIR = f"docs{SUFFIX}"
PERSIST_DIR = f"storage{SUFFIX}"
QUESTIONS_FILE = f"test_questions{SUFFIX}.json"
RESULTS_FILE = f"results{SUFFIX}.csv"
CACHE_FILE = f"answers_cache{SUFFIX}.json"
DELAY_SECONDS = 8  # keeps you under 15 requests/minute
TOP_K = 6          # how many chunks the search hands to the model

QA_PROMPT = PromptTemplate(
    "You are a study assistant. Answer ONLY using the context below. "
    "If the answer is not in the context, say exactly: "
    "\"I couldn't find that in your notes.\"\n"
    "---------------------\n{context_str}\n---------------------\n"
    "Question: {query_str}\nAnswer: "
)

# ---------- PDF cleaning ----------
_REPLACEMENTS = {
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2022": "-", "\u00a3": "GBP ",
    "\u20ac": "EUR ", "\u00a0": " ",
}


def clean_text(text):
    """Keep only normal-looking lines; drop binary/garbage lines."""
    for old, new in _REPLACEMENTS.items():
        text = text.replace(old, new)
    good = []
    for line in text.splitlines():
        line = line.strip()
        if len(line) < 3:
            continue
        ok = sum(c.isascii() and (c.isalnum() or c in " .,;:'\"-()%$/&?!+") for c in line)
        if ok / len(line) < 0.9:
            continue
        # real text is made of word-like tokens, junk is long strings of symbols
        tokens = line.split()
        wordlike = sum(
            1 for t in tokens
            if len(t) <= 25 and re.fullmatch(r"[\(\"']?[A-Za-z0-9][A-Za-z0-9'\-\.,%$/&:;)!?\"+]*", t)
        )
        if wordlike / len(tokens) >= 0.6:
            good.append(line)
    return "\n".join(good)[:15000]


def load_docs():
    """Read PDFs page by page (cleaned). Each page also carries the start of the
    next page, so paragraphs that cross a page break are not cut in half."""
    docs, pages_total, chars = [], 0, 0
    for fname in sorted(os.listdir(DOCS_DIR)):
        path = os.path.join(DOCS_DIR, fname)
        if fname.lower().endswith(".pdf"):
            pages = [clean_text(p.extract_text() or "") for p in PdfReader(path).pages]
            pages_total += len(pages)
            for n, text in enumerate(pages, 1):
                if len(text) <= 40:
                    continue
                nxt = pages[n][:500] if n < len(pages) else ""
                full = text + ("\n" + nxt if nxt else "")
                chars += len(full)
                docs.append(Document(
                    text=full,
                    metadata={"file_name": fname, "page_label": str(n)},
                ))
        elif fname.lower().endswith(".txt"):
            with open(path, encoding="utf-8") as f:
                docs.append(Document(text=f.read(), metadata={"file_name": fname}))
    print(f"Kept {len(docs)} of {pages_total} pages, {chars:,} characters of clean text")
    return docs

def build_engine():
    if os.path.exists(PERSIST_DIR):
        print("Loading saved index...")
        storage = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
        index = load_index_from_storage(storage)
    else:
        docs = load_docs()
        nodes = SentenceSplitter(chunk_size=400, chunk_overlap=50).get_nodes_from_documents(docs)
        print(f"Indexing {len(nodes)} chunks (local embeddings, no quota)...")
        index = VectorStoreIndex(nodes, show_progress=True)
        index.storage_context.persist(persist_dir=PERSIST_DIR)
    return index.as_query_engine(similarity_top_k=TOP_K, text_qa_template=QA_PROMPT)


def ask(engine, question):
    """Ask, retrying with longer waits if the API is busy or rate limited."""
    for attempt in range(5):
        try:
            response = engine.query(question)
            sources = {
                n.node.metadata.get("file_name", "unknown")
                for n in response.source_nodes
            }
            return str(response), sources
        except Exception as e:
            if attempt == 4:
                return f"ERROR: {e}", set()
            wait = 65 if "429" in str(e) else 15 * (attempt + 1)
            print(f"    API busy/limited, retrying in {wait}s...")
            time.sleep(wait)


def normalise(text):
    return text.lower().replace("\u2019", "'").replace("*", "").replace("`", "")


def squash(name):
    return name.lower().replace(" ", "")


def main():
    with open(QUESTIONS_FILE, encoding="utf-8") as f:
        tests = json.load(f)

    cache = {}
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, encoding="utf-8") as f:
            cache = json.load(f)

    engine = build_engine()
    rows = []

    for i, t in enumerate(tests, 1):
        q = t["question"]
        if q in cache:
            answer, sources = cache[q]["answer"], set(cache[q]["sources"])
        else:
            answer, sources = ask(engine, q)
            if not answer.startswith("ERROR"):
                cache[q] = {"answer": answer, "sources": sorted(sources)}
                with open(CACHE_FILE, "w", encoding="utf-8") as f:
                    json.dump(cache, f, ensure_ascii=False, indent=1)
            time.sleep(DELAY_SECONDS)

        a = normalise(answer)

        if t.get("unanswerable"):
            kind = "unanswerable"
            passed = any(p in a for p in (
                "couldn't find", "not specif", "not listed", "does not list", "not mention", "not provided"
            ))
        else:
            kind = "answerable"
            keywords_ok = all(
                any(alt.lower() in a for alt in (k if isinstance(k, list) else [k]))
                for k in t.get("keywords", [])
            )
            source_ok = (not t.get("source")) or (
                squash(t["source"]) in {squash(s) for s in sources}
            )
            passed = keywords_ok and source_ok and not a.startswith("error")

        rows.append({
            "id": i,
            "type": kind,
            "question": q,
            "passed": passed,
            "answer": answer.replace("\n", " ")[:300],
            "sources": ", ".join(sorted(sources)),
        })
        print(f"[{i}/{len(tests)}] {'PASS' if passed else 'FAIL'} - {q[:60]}")
        if not passed:
            print(f"    -> {answer[:200]} | sources: {sorted(sources)}")

    with open(RESULTS_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    def rate(kind):
        subset = [r for r in rows if r["type"] == kind]
        if not subset:
            return "n/a"
        ok = sum(r["passed"] for r in subset)
        return f"{ok}/{len(subset)} ({ok / len(subset):.0%})"

    total_ok = sum(r["passed"] for r in rows)
    print("\n===== RESULTS =====")
    print(f"Overall:                   {total_ok}/{len(rows)} ({total_ok / len(rows):.0%})")
    print(f"Answerable questions:      {rate('answerable')}")
    print(f"Refuses to make things up: {rate('unanswerable')}")
    print(f"Details saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()