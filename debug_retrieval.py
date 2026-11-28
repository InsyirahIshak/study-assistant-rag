"""
Shows what the search finds for a question (answering model is NOT called).
Uses the exact same models/settings as evaluate.py.

Run:  python debug_retrieval.py
Or:   python debug_retrieval.py "your question" keyword
"""
import sys
import evaluate  # sets the same embedding model as evaluate.py
from llama_index.core import Settings, StorageContext, load_index_from_storage

question = sys.argv[1] if len(sys.argv) > 1 else \
    "Which IBM computer beat chess grandmaster Gary Kasparov, and in what year?"
keyword = (sys.argv[2] if len(sys.argv) > 2 else "deep blue").lower()

print("Embedding model in use:", type(Settings.embed_model).__name__)

index = load_index_from_storage(
    StorageContext.from_defaults(persist_dir=evaluate.PERSIST_DIR)
)
nodes = index.as_retriever(similarity_top_k=8).retrieve(question)

print(f"\nQuestion: {question}")
print(f"Looking for: '{keyword}'\n")
found = False
for rank, n in enumerate(nodes, 1):
    text = n.node.get_content()
    has = keyword in text.lower()
    found = found or has
    print(f"#{rank} score={n.score:.3f} page={n.node.metadata.get('page_label')} "
          f"contains_keyword={has}")
    print("   ", text[:110].replace("\n", " "), "\n")

print("RESULT:",
      "the right text WAS retrieved -> problem is the answering model/prompt"
      if found else
      "the right text was NOT retrieved -> problem is the search")