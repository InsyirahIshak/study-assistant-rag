"""
Study Assistant - answers ONLY from your documents, with page numbers.

Run:  streamlit run app.py
Put your PDFs in the docs/ folder (sample mode) or upload them in the sidebar.
"""
import hashlib
import io
import os
import re

import streamlit as st

st.set_page_config(page_title="Study Assistant", page_icon="📚")

from dotenv import load_dotenv
from pypdf import PdfReader
from llama_index.core import Document, VectorStoreIndex, Settings, PromptTemplate
from llama_index.core.node_parser import SentenceSplitter
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

load_dotenv()

# On Streamlit Cloud the API key comes from "Secrets" instead of .env
try:
    for _k in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
        if _k in st.secrets:
            os.environ[_k] = st.secrets[_k]
except Exception:
    pass

# ---------- settings ----------
LLM_MODEL = "gemini-3.5-flash-lite"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
DOCS_DIR = "docs"
TOP_K = 6
MAX_UPLOAD_MB = 25

QA_PROMPT = PromptTemplate(
    "You are a study assistant. Answer ONLY using the context below. "
    "If the answer is not in the context, say exactly: "
    "\"I couldn't find that in your notes.\"\n"
    "---------------------\n{context_str}\n---------------------\n"
    "Question: {query_str}\nAnswer: "
)


@st.cache_resource
def setup_models():
    """Load the models once, not on every click."""
    Settings.llm = GoogleGenAI(model=LLM_MODEL)
    Settings.embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL)
    return True


setup_models()

# ---------- PDF cleaning (same as evaluate.py) ----------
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
        tokens = line.split()
        wordlike = sum(
            1 for t in tokens
            if len(t) <= 25 and re.fullmatch(r"[\(\"']?[A-Za-z0-9][A-Za-z0-9'\-\.,%$/&:;)!?\"+]*", t)
        )
        if wordlike / len(tokens) >= 0.6:
            good.append(line)
    return "\n".join(good)[:15000]


def pdf_to_docs(name, data):
    """One document per page. Each page also carries the start of the next page,
    so paragraphs that cross a page break are not cut in half."""
    pages = [clean_text(p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages]
    docs = []
    for n, text in enumerate(pages, 1):
        if len(text) <= 40:
            continue
        nxt = pages[n][:500] if n < len(pages) else ""
        full = text + ("\n" + nxt if nxt else "")
        docs.append(Document(text=full, metadata={"file_name": name, "page_label": str(n)}))
    return docs


@st.cache_resource(show_spinner="Reading and indexing your documents (about a minute the first time)...")
def build_engine(key, _readers):
    """key identifies the files (so the cache knows when they change);
    _readers is a list of (name, function that returns the file bytes)."""
    docs = []
    for name, read in _readers:
        data = read()
        if name.lower().endswith(".pdf"):
            try:
                docs += pdf_to_docs(name, data)
            except Exception as e:
                st.warning(f"Could not read {name}: {e}")
        elif name.lower().endswith(".txt"):
            docs.append(Document(
                text=data.decode("utf-8", errors="ignore"),
                metadata={"file_name": name},
            ))
    if not docs:
        return None
    nodes = SentenceSplitter(chunk_size=400, chunk_overlap=50).get_nodes_from_documents(docs)
    index = VectorStoreIndex(nodes)
    return index.as_query_engine(similarity_top_k=TOP_K, text_qa_template=QA_PROMPT)


def format_sources(response):
    pages = {}
    for n in response.source_nodes[:3]:  # best matches only
        meta = n.node.metadata
        pages.setdefault(meta.get("file_name", "unknown"), set())
        label = meta.get("page_label")
        if label and label.isdigit():
            pages[meta.get("file_name", "unknown")].add(int(label))
    parts = []
    for fname, nums in pages.items():
        parts.append(f"{fname} (p. {', '.join(map(str, sorted(nums)))})" if nums else fname)
    return "; ".join(parts)


def show(text):
    # escape $ so amounts like "$1,000" are not shown as maths
    st.markdown(text.replace("$", "\\$"))


# ---------- sidebar: choose documents ----------
sample_paths = []
if os.path.isdir(DOCS_DIR):
    sample_paths = [
        os.path.join(DOCS_DIR, f) for f in sorted(os.listdir(DOCS_DIR))
        if f.lower().endswith((".pdf", ".txt"))
    ]

with st.sidebar:
    st.header("Your documents")
    options = (["Sample documents"] if sample_paths else []) + ["Upload my own"]
    mode = st.radio("Use", options)

    readers, key = [], ()
    if mode == "Sample documents":
        for p in sample_paths:
            st.caption("• " + os.path.basename(p))
        readers = [(os.path.basename(p), (lambda p=p: open(p, "rb").read())) for p in sample_paths]
        key = tuple((os.path.basename(p), os.path.getsize(p), int(os.path.getmtime(p)))
                    for p in sample_paths)
    else:
        uploads = st.file_uploader(
            "Upload PDF or TXT", type=["pdf", "txt"], accept_multiple_files=True
        )
        files = [(u.name, u.getvalue()) for u in uploads or []]
        if sum(len(d) for _, d in files) > MAX_UPLOAD_MB * 1024 * 1024:
            st.error(f"Please keep uploads under {MAX_UPLOAD_MB} MB in total.")
            files = []
        readers = [(n, (lambda d=d: d)) for n, d in files]
        key = tuple((n, len(d), hashlib.sha1(d).hexdigest()) for n, d in files)

    clear = st.button("Clear chat")

# new documents -> new conversation
if st.session_state.get("doc_key") != key or clear:
    st.session_state.messages = []
    st.session_state.doc_key = key

# ---------- main page ----------
st.title("📚 Study Assistant")
st.caption(
    "Answers come only from your documents, with page numbers. "
    "Not financial or legal advice - always check the cited page."
)

if not readers:
    st.info("Add a document in the sidebar (or put PDFs in the docs folder) to start.")
    st.stop()

engine = build_engine(key, readers)
if engine is None:
    st.error("I couldn't read any text from these files. Scanned PDFs (images) are not supported.")
    st.stop()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        show(m["content"])

if question := st.chat_input("Ask about your documents..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        show(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching your documents..."):
                response = engine.query(question)
            answer = str(response).strip()
            refused = "couldn't find" in answer.lower().replace("\u2019", "'")
            sources = "" if refused else format_sources(response)
            if sources:
                answer += f"\n\n*Sources: {sources}*"
        except Exception as e:
            msg = str(e)
            if "429" in msg:
                answer = "The free AI quota is used up for now. Please try again later."
            elif "503" in msg:
                answer = "The AI service is busy right now. Please try again in a minute."
            else:
                answer = f"Something went wrong: {msg[:200]}"
        show(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})