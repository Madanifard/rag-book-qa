
import os
from pathlib import Path
from dotenv import load_dotenv
from pypdf import PdfReader
from tqdm import tqdm

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import Qdrant

from qdrant_client import QdrantClient
from qdrant_client.http import models as rest

load_dotenv()

OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]   
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "rag_pdf_collection")
EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

def pdf_to_text(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)

def chunk_text(text: str):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    return splitter.split_text(text)

def ensure_qdrant_collection(client: QdrantClient, name: str, vector_size: int):
    # create collection if not exists
    try:
        client.get_collection(name)
    except Exception:
        client.recreate_collection(
            collection_name=name,
            vectors_config=rest.VectorParams(size=vector_size, distance=rest.Distance.COSINE),
        )

def ingest_folder(folder: str):
    # init embedding & qdrant client
    embeddings = OpenAIEmbeddings(model=EMBED_MODEL, openai_api_key=OPENAI_API_KEY)
    qclient = QdrantClient(url=f"http://{QDRANT_HOST}:{QDRANT_PORT}")
    vector_size = 1536  # text-embedding-3-small -> 1536 dim
    ensure_qdrant_collection(qclient, COLLECTION_NAME, vector_size)

    vectorstore = Qdrant(client=qclient, 
                         collection_name=COLLECTION_NAME,
                         embeddings=embeddings)

    folder = Path(folder)
    for pdf in tqdm(list(folder.glob("*.pdf"))):
        text = pdf_to_text(pdf)
        chunks = chunk_text(text)
        metadatas = [{"source": str(pdf), "chunk_index": i} for i in range(len(chunks))]
        # add to qdrant (upsert)
        vectorstore.add_texts(texts=chunks, metadatas=metadatas)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf-folder", default="data/pdfs", help="folder with pdf files")
    args = parser.parse_args()
    ingest_folder(args.pdf_folder)
