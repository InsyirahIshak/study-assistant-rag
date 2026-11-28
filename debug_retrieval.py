"""
Shows what the search finds for a question (answering model is NOT called).
Uses the same models/settings as evaluate.py.

Usage:
  python debug_retrieval.py "your question" keyword          (WTTC, docs/)
  python debug_retrieval.py "your question" keyword bnm      (BNM, docs_bnm/)
"""
import sys

args = sys.argv[1:]
# evaluate.py reads sys.argv[1] as the folder suffix, so pass it only the suffix
sys.argv = [sys.argv[0]] + args[2:3]

import evaluate  # same embedding model and folders as evaluate.py
from llama_index.core import Settings, StorageContext, load_index_from_storage

question = args[0] if len(args) > 0 else \
    "Which IBM computer beat chess grandmaster Gary Kasparov, and in what year?"
keyword = (args[1] if len(args) > 1 else "deep blue").lower()

print("Embedding model in use:", type(Settings.embed_model).__name__)
print("Index folder:", evaluate.PERSIST_DIR)

index = load_index_from_storage(
    StorageContext.from_defaults(persist_dir=evaluate.PERSIST_DIR)
)
nodes = index.as_retriever(similarity_top_k=evaluate.TOP_K).retrieve(question)

print(f"\nQuestion: {question}")
print(f"Looking for: '{keyword}'  (top {evaluate.TOP_K} chunks, like the real app)\n")
found = False
for rank, n in enumerate(nodes, 1):
    text = n.node.get_content()
    has = keyword in text.lower()
    found = found or has
    print(f"#{rank} score={n.score:.3f} page={n.node.metadata.get('page_label')} "
          f"contains_keyword={has}")
    print("   ", text[:110].replace("\n", " "), "\n")

print("RESULT:",
      "the right text WAS retrieved -> the answering model ignored it"
      if found else
      "the right text was NOT retrieved -> the search missed it")