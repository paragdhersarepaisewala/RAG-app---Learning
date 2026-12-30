import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 150
    MISTRAL_EMBED_MODEL = 'mistral-embed'
    GEMINI_MODEL = 'gemini-3.1-pro-preview'
    # Persist the Chroma vector database in the same directory as this file
    PERSIST_DIR = os.path.join(os.path.dirname(__file__), 'VectorDB')
    JSON_STORAGE_DIR = os.path.join(os.path.dirname(__file__), 'JsonStore')
    SCORE_THRESHOLD = 0.4
    K_RETRIEVAL = 5

settings = Settings()
