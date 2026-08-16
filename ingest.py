"""
Ingestion — build the FAISS vector index from the document corpus.
Steps: load .md docs -> chunk -> embed (MiniLM) -> store in FAISS.
Run:  python ingest.py
"""
import glob
import os

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

DOCS_DIR = os.path.join("data", "docs")
INDEX_DIR = os.path.join("storage", "faiss_index")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_documents():
    docs = []
    for fp in sorted(glob.glob(os.path.join(DOCS_DIR, "*.md"))):
        loader = TextLoader(fp, encoding="utf-8")
        for d in loader.load():
            d.metadata["source"] = os.path.basename(fp)
            docs.append(d)
    return docs


def build_index():
    docs = load_documents()
    print(f">> Loaded {len(docs)} documents from {DOCS_DIR}")

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
    chunks = splitter.split_documents(docs)
    print(f">> Split into {len(chunks)} chunks")

    print(f">> Embedding with {EMBED_MODEL} (first run downloads the model) ...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    vectorstore = FAISS.from_documents(chunks, embeddings)

    os.makedirs("storage", exist_ok=True)
    vectorstore.save_local(INDEX_DIR)
    print(f">> Saved FAISS index to {INDEX_DIR}")


if __name__ == "__main__":
    build_index()
