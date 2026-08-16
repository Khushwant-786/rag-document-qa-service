"""
RAG engine — HYBRID retrieval (BM25 keyword + FAISS semantic, fused with
Reciprocal Rank Fusion) + grounded, cited generation with Google Gemini.

Hybrid gets the best of both worlds: keyword precision on exact terms and
semantic recall on paraphrases. RRF combines the two ranked lists without
needing score calibration.

Run:  python rag.py "How much vacation time do I get?"
"""
import glob
import os
import sys

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

DOCS_DIR = os.path.join("data", "docs")
INDEX_DIR = os.path.join("storage", "faiss_index")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "gemini-flash-latest"
RRF_K = 60          # standard RRF constant
W_SEMANTIC, W_KEYWORD = 0.6, 0.4


def get_api_key():
    for p in ["_secrets/gemini_key.txt", "../../_secrets/gemini_key.txt",
              os.path.join(os.path.dirname(__file__), "..", "..", "_secrets", "gemini_key.txt")]:
        if os.path.exists(p):
            return open(p).read().strip()
    return os.environ.get("GOOGLE_API_KEY", "")


def load_chunks():
    docs = []
    for fp in sorted(glob.glob(os.path.join(DOCS_DIR, "*.md"))):
        for d in TextLoader(fp, encoding="utf-8").load():
            d.metadata["source"] = os.path.basename(fp)
            docs.append(d)
    return RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80).split_documents(docs)


PROMPT = ChatPromptTemplate.from_template(
    """You are a helpful HR assistant. Answer the employee's question using ONLY the
context below. If the answer is NOT in the context, reply exactly:
"I don't have that information in the handbook." Be concise and cite the source
file(s) in square brackets, e.g. [leave_policy.md].

Context:
{context}

Question: {question}

Answer (with citation):"""
)


class RAGAssistant:
    def __init__(self, k=4):
        self.k = k
        self.embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
        self.vs = FAISS.load_local(INDEX_DIR, self.embeddings, allow_dangerous_deserialization=True)
        self.chunks = load_chunks()
        self.bm25 = BM25Retriever.from_documents(self.chunks)
        self.llm = ChatGoogleGenerativeAI(model=LLM_MODEL, api_key=get_api_key(), temperature=0.1)

    def semantic(self, q, n=None):
        return self.vs.similarity_search(q, k=n or self.k)

    def keyword(self, q, n=None):
        self.bm25.k = n or self.k
        return self.bm25.invoke(q)

    def hybrid(self, q, n=None):
        n = n or self.k
        pool = max(n, 8)
        fused, store = {}, {}
        for rank, d in enumerate(self.semantic(q, pool)):
            key = d.page_content
            store[key] = d
            fused[key] = fused.get(key, 0.0) + W_SEMANTIC / (RRF_K + rank)
        for rank, d in enumerate(self.keyword(q, pool)):
            key = d.page_content
            store[key] = d
            fused[key] = fused.get(key, 0.0) + W_KEYWORD / (RRF_K + rank)
        ranked = sorted(store.values(), key=lambda d: fused[d.page_content], reverse=True)
        return ranked[:n]

    def retrieve(self, q):
        return self.hybrid(q)

    @staticmethod
    def _to_text(content):
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content).strip()
        return str(content).strip()

    def answer(self, question):
        hits = self.retrieve(question)
        context = "\n\n".join(f"[{d.metadata['source']}] {d.page_content}" for d in hits)
        resp = self.llm.invoke(PROMPT.format_messages(context=context, question=question))
        sources = sorted({d.metadata["source"] for d in hits})   # grounded in what was retrieved
        return self._to_text(resp.content), sources


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    q = " ".join(sys.argv[1:]) or "How much vacation time do I get?"
    ans, srcs = RAGAssistant().answer(q)
    print("Q:", q)
    print("\nA:", ans)
    print("\nRetrieved sources:", ", ".join(srcs))
