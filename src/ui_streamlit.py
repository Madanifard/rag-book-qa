import sys
import os
import streamlit as st
from dotenv import load_dotenv
from pathlib import Path

from rag_chain import get_retriever, build_rag_chain
from ingest import ingest_folder

load_dotenv()

sys.path.append(os.path.join(os.path.dirname(__file__)))

st.set_page_config(page_title="RAG PDF QA", layout="centered")

st.title("📚 RAG Document-QA (PDF)")

# upload PDF
uploaded = st.file_uploader("Upload PDF files (you can upload multiple)", type="pdf", accept_multiple_files=True)
if uploaded:
    data_dir = Path("notebooks")
    data_dir.mkdir(parents=True, exist_ok=True)
    for f in uploaded:
        dest = data_dir / f.name
        with open(dest, "wb") as out:
            out.write(f.getbuffer())
    st.success(f"Saved {len(uploaded)} file(s). Starting ingestion...")
    ingest_folder(str(data_dir))
    st.info("Ingestion done. You can ask questions now.")

# question area
question = st.text_input("Ask a question about uploaded PDFs:")
k = st.slider("How many source chunks to retrieve (k)", 1, 10, 4)

if st.button("Ask") and question:
    with st.spinner("Retrieving and generating answer..."):
        retriever = get_retriever(k=k)
        chain = build_rag_chain(retriever)
        result = chain({"query": question})
        answer = result["result"] if "result" in result else result.get("output_text", "")
        st.markdown("### ✅ Answer")
        st.write(answer)

        st.markdown("### 📎 Source chunks")
        for doc in result.get("source_documents", []):
            md = doc.metadata
            st.expander(f"{md.get('source')} — chunk {md.get('chunk_index')}", expanded=False).write(doc.page_content)
