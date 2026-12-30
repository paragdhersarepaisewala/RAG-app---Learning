import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from data_loader import load_document, split_documents
from vector_store import add_documents_to_db
from rag_chain import build_chain
from history_manager import session_manager
from vectorless_rag import index_document_to_json, query_vectorless

app = FastAPI(title="Modular Dual-Retriever RAG API")

class ChatRequest(BaseModel):
    session_id: str
    query: str

class VectorlessChatRequest(BaseModel):
    session_id: str
    doc_id: str
    query: str

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Uploads a file (PDF, TXT, CSV), processes it, and stores embeddings in Chroma."""
    os.makedirs('temp_uploads', exist_ok=True)
    temp_file_path = os.path.join('temp_uploads', file.filename)
    
    with open(temp_file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    try:
        docs = load_document(temp_file_path)
        chunks = split_documents(docs)
        add_documents_to_db(chunks)
        return {"message": f"Successfully processed and stored {len(chunks)} chunks from {file.filename}."}
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")
    finally:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)

@app.post("/chat")
async def chat(request: ChatRequest):
    """Query the RAG app, maintaining separate history per session."""
    try:
        chain = build_chain(request.session_id)
        # Note: chain.invoke automatically runs parallel retrieval and generation
        response = chain.invoke(request.query)
        
        # Save interaction to session history
        session_manager.add_interaction(request.session_id, request.query, response)
        
        return {"response": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/upload_vectorless")
async def upload_document_vectorless(file: UploadFile = File(...)):
    """Uploads a file, uses LLM to summarize each page, and saves it to a JSON structure for massive-context querying."""
    os.makedirs('temp_uploads', exist_ok=True)
    temp_file_path = os.path.join('temp_uploads', file.filename)
    
    with open(temp_file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    try:
        # Create a unique doc_id from the filename (e.g., 'document.pdf' -> 'document')
        doc_id = os.path.splitext(file.filename)[0]
        index_document_to_json(temp_file_path, doc_id)
        return {"message": f"Successfully indexed {file.filename} into vectorless JSON format.", "doc_id": doc_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")
    finally:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)

@app.post("/chat_vectorless")
async def chat_vectorless(request: VectorlessChatRequest):
    """Query the vectorless RAG app using the full document context from JSON."""
    try:
        response = query_vectorless(request.doc_id, request.query, request.session_id)
        return {"response": response}
    except ValueError as ve:
        raise HTTPException(status_code=404, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/history/{session_id}")
async def get_history(session_id: str):
    """Retrieves chat history for a specific session."""
    history = session_manager.get_history(session_id)
    formatted_history = [
        {"role": "user" if msg.type == "human" else "ai", "content": msg.content}
        for msg in history
    ]
    return {"session_id": session_id, "history": formatted_history}

@app.delete("/history/{session_id}")
async def clear_history(session_id: str):
    """Clears history for a specific session."""
    session_manager.clear_history(session_id)
    return {"message": f"History cleared for session {session_id}"}

if __name__ == "__main__":
    import uvicorn
    # Make sure you run this from within the "Pdf rag" directory
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
