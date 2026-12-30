from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from config import settings
from vector_store import get_dual_retriever
from history_manager import session_manager

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def build_chain(session_id: str):
    """Builds the RAG chain specific to a session."""
    llm = ChatGoogleGenerativeAI(model=settings.GEMINI_MODEL)
    
    system_prompt = '''You are a helpful assistant. Answer the user's query based on the context: {context}'''
    
    prompt = ChatPromptTemplate.from_messages([
        ('system', system_prompt),
        MessagesPlaceholder('chat_history'),
        ('user', '{query}')
    ])
    
    retriever = get_dual_retriever()
    
    def get_session_history(_):
        return session_manager.get_history(session_id)
        
    map_data = {
        'context': retriever | format_docs,
        'chat_history': RunnableLambda(get_session_history),
        'query': RunnablePassthrough()
    }
    
    # Connect everything into a single runnable chain
    return map_data | prompt | llm | StrOutputParser()
