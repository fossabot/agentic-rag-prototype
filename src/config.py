import os
from dotenv import load_dotenv

load_dotenv()

# LLM settings
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
LLM_MODEL = "claude-sonnet-4-6"
LLM_TEMPERATURE = 0

# Embedding / vector store settings
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # local sentence-transformers model, no API cost
VECTOR_STORE_DIR = "data/chroma_db"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Retrieval settings
TOP_K_RESULTS = 3

# Agent settings
MAX_ITERATIONS = 5

# Validation
if not ANTHROPIC_API_KEY:
    raise ValueError("ANTHROPIC_API_KEY not found. Did you create a .env file from .env.example?")
