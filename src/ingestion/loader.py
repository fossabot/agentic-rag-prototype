"""
Ingestion module: loads documents, splits them into chunks,
and embeds them into a persistent vector store.
"""

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from src.config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EMBEDDING_MODEL,
    VECTOR_STORE_DIR,
)


def load_and_chunk(file_path: str):
    """Load a text file and split it into overlapping chunks."""
    loader = TextLoader(file_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documents)
    print(f"Loaded '{file_path}' -> {len(chunks)} chunks")
    return chunks


def build_vectorstore(chunks, persist_directory: str = VECTOR_STORE_DIR):
    """Embed chunks and persist them into a Chroma vector store."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory,
    )
    print(f"Vector store built and persisted at '{persist_directory}'")
    return vectorstore


if __name__ == "__main__":
    chunks = load_and_chunk("data/sample_doc.txt")
    build_vectorstore(chunks)

