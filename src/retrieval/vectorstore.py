"""
Retrieval module: loads the persisted vector store and exposes
a simple retrieve() function the agent can call as a tool.
"""

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from src.config import EMBEDDING_MODEL, VECTOR_STORE_DIR, TOP_K_RESULTS


def load_vectorstore(persist_directory: str = VECTOR_STORE_DIR):
    """Load an existing persisted Chroma vector store."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
    )
    return vectorstore


def retrieve(query: str, k: int = TOP_K_RESULTS) -> str:
    """
    Retrieve the top-k most relevant chunks for a query.
    Returns a single formatted string for easy tool use by the agent.
    """
    vectorstore = load_vectorstore()
    results = vectorstore.similarity_search(query, k=k)

    if not results:
        return "No relevant information found in the knowledge base."

    formatted = "\n\n".join(
        f"[Chunk {i+1}]\n{doc.page_content}" for i, doc in enumerate(results)
    )
    return formatted


if __name__ == "__main__":
    test_query = "What is the vacation policy?"
    print(f"Query: {test_query}\n")
    print(retrieve(test_query))
