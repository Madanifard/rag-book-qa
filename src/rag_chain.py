# src/rag_chain.py
import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_qdrant import Qdrant
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]
print(":::::::::::::::::::::>>>>>>>>>>>>>>>>>> OPENAI_API_KEY:", OPENAI_API_KEY)
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "rag_pdf_collection")
MODEL_LLM = os.getenv("LLM_MODEL", "gpt-4o-mini")

def get_retriever(k=5):
    qclient = QdrantClient(url=f"http://{QDRANT_HOST}:{QDRANT_PORT}")
    embeddings = OpenAIEmbeddings(api_key=OPENAI_API_KEY)
    vectorstore = Qdrant(client=qclient, 
                         collection_name=COLLECTION_NAME, 
                         embeddings=embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": k})

def build_rag_chain(retriever):
    llm = ChatOpenAI(model=MODEL_LLM, 
                     temperature=0, 
                     api_key=OPENAI_API_KEY,
                     base_url="https://api.metisai.ir/openai/v1")
    prompt = ChatPromptTemplate.from_template("""
    You are a helpful assistant. Use the following document excerpts to answer the question.
    Include short citations from the sources when possible.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """)
    
    # با Runnableها زنجیره‌ی RAG ساخته می‌شود
    def combine_docs(docs):
        return "\n\n".join([d.page_content for d in docs])
    
    chain = (
        {"context": retriever | combine_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
    )
    return chain
