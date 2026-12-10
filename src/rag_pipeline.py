"""Core RAG logic for DocuQuery AI: load PDFs, chunk, embed, store, retrieve, answer."""
import os
from pathlib import Path

import boto3
from dotenv import load_dotenv
from groq import Groq
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# --- Settings (kept in one place so they are easy to change and to test) ---
ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "data" / "docs"          # local copy of the PDFs
S3_DOCS_DIR = ROOT / "data" / "s3_docs"    # cache for PDFs downloaded from S3
DB_DIR = str(ROOT / "chroma_db")
COLLECTION = "policies"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-20b"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 3


def get_embedder():
    """Embedding model: turns text into 384 numbers that capture meaning."""
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def download_docs_from_s3(bucket=None, dest=S3_DOCS_DIR):
    """Download every PDF in the S3 bucket into a local cache folder.

    Credentials and the bucket name come from environment variables (.env).
    Returns the list of file names downloaded.
    """
    bucket = bucket or os.getenv("S3_BUCKET")
    s3 = boto3.client("s3")
    Path(dest).mkdir(parents=True, exist_ok=True)
    names = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket):
        for obj in page.get("Contents", []):
            if obj["Key"].lower().endswith(".pdf"):
                target = Path(dest) / Path(obj["Key"]).name
                s3.download_file(bucket, obj["Key"], str(target))
                names.append(obj["Key"])
    return names


def load_pages(docs_dir=DOCS_DIR):
    """Read every PDF page by page; each page keeps its source and page number."""
    pages = []
    for pdf in sorted(Path(docs_dir).glob("*.pdf")):
        pages.extend(PyPDFLoader(str(pdf)).load())
    return pages


def split_pages(pages, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    """Split pages into overlapping chunks so retrieval is precise."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    return splitter.split_documents(pages)


def build_index(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
                collection=COLLECTION, from_s3=False):
    """Embed all chunks and save them in Chroma. Clears the old collection first.

    from_s3=True downloads the PDFs from the S3 bucket first and indexes those.
    """
    embedder = get_embedder()
    Chroma(
        collection_name=collection, persist_directory=DB_DIR, embedding_function=embedder
    ).delete_collection()

    docs_dir = DOCS_DIR
    if from_s3:
        download_docs_from_s3()
        docs_dir = S3_DOCS_DIR

    chunks = split_pages(load_pages(docs_dir), chunk_size, chunk_overlap)
    return Chroma.from_documents(
        documents=chunks,
        embedding=embedder,
        collection_name=collection,
        persist_directory=DB_DIR,
    )


def load_index(collection=COLLECTION):
    """Open the index that was saved earlier (fast, no re-embedding)."""
    return Chroma(
        collection_name=collection,
        persist_directory=DB_DIR,
        embedding_function=get_embedder(),
    )


def ask(question, vectordb, k=TOP_K):
    """Retrieve the top-k chunks, ask the LLM to answer only from them.

    Returns (answer, sources). Sources are built from metadata, not by the LLM.
    """
    results = vectordb.similarity_search(question, k=k)
    context = "\n\n".join(
        f"[Source: {os.path.basename(d.metadata['source'])}, page {d.metadata['page_label']}]\n{d.page_content}"
        for d in results
    )
    system_prompt = (
        "You answer questions using ONLY the context provided. "
        "If the answer is not in the context, say exactly: "
        "'I could not find this in the documents.' "
        "Do not write source citations yourself; they are added separately."
    )
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
        temperature=0,
    )
    answer = response.choices[0].message.content
    sources = sorted(
        {(os.path.basename(d.metadata["source"]), d.metadata["page_label"]) for d in results}
    )
    return answer, sources