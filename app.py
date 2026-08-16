"""
Streamlit chat UI for the RAG Employee Handbook assistant.
Run:  streamlit run app.py
"""
import streamlit as st
from rag import RAGAssistant

st.set_page_config(page_title="Handbook Q&A (RAG)", page_icon="📄", layout="centered")
st.title("📄 Employee Handbook Q&A Assistant")
st.caption("RAG · LangChain + FAISS + MiniLM embeddings + Gemini · answers grounded in policy docs with citations")


@st.cache_resource
def load_assistant():
    return RAGAssistant(k=4)


try:
    assistant = load_assistant()
except Exception as e:
    st.error(f"Index not found. Run `python ingest.py` first.\n\n{e}")
    st.stop()

with st.expander("Example questions"):
    st.write("- How many days of annual leave do I get?\n- What is the maternity leave duration?\n"
             "- How many days a week must I be in the office?\n- What is the daily meal allowance while travelling?")

q = st.text_input("Ask a question about the handbook:", "")
if q:
    with st.spinner("Retrieving and generating..."):
        answer, sources = assistant.answer(q)
    st.markdown("### Answer")
    st.write(answer)
    st.markdown("**Sources:** " + ", ".join(f"`{s}`" for s in sources))
