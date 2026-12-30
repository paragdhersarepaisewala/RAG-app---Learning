import os
from langchain_chroma import Chroma
from langchain_mistralai import MistralAIEmbeddings
from langchain_classic.retrievers import EnsembleRetriever
from config import settings

def get_embeddings():
    return MistralAIEmbeddings(model=settings.MISTRAL_EMBED_MODEL)

def get_vector_store():
    """Initializes and returns the Chroma Vector Store."""
    os.makedirs(settings.PERSIST_DIR, exist_ok=True)
    return Chroma(
        persist_directory=settings.PERSIST_DIR,
        embedding_function=get_embeddings()
    )

def add_documents_to_db(chunks):
    """Adds chunked documents to the Vector Store."""
    vector_store = get_vector_store()
    vector_store.add_documents(chunks)
    return vector_store

def get_dual_retriever():
    """Sets up MMR and Similarity Score Threshold retrievers to run in parallel."""
    vector_store = get_vector_store()
    
    # 1. Maximal Marginal Relevance Retriever
    mmr_retriever = vector_store.as_retriever(
        search_type='mmr',
        search_kwargs={'k': settings.K_RETRIEVAL}
    )
    
    # 2. Similarity Score Threshold Retriever
    sst_retriever = vector_store.as_retriever(
        search_type='similarity_score_threshold',
        search_kwargs={'score_threshold': settings.SCORE_THRESHOLD, 'k': settings.K_RETRIEVAL}
    )
    
    # EnsembleRetriever runs the above retrievers in parallel 
    # and combines results using Reciprocal Rank Fusion
    ensemble_retriever = EnsembleRetriever(
        retrievers=[mmr_retriever, sst_retriever],
        weights=[0.6, 0.4] 
    )
    
    return ensemble_retriever
