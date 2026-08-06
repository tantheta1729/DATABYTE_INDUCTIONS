"""
main.py
FastAPI backend for the Healthcare RAG Assistant.

Routes:
  GET  /             — health check
  GET  /status       — DB stats + model info
  POST /upload       — upload and ingest a document
  POST /ask          — ask a question
  DELETE /reset      — clear all stored documents (dev use)
"""

import os
import shutil
import tempfile
import requests # Added for the conversational fallback call
import auth 
from auth import get_current_user

from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordRequestForm

from rag.ingestion  import ingest_document, get_collection_stats
from rag.retriever  import retrieve
from rag.generator  import generate_answer, check_ollama_health
from models.schemas import (
    QueryRequest, 
    QueryResponse, 
    SourceChunk,
    IngestResponse, 
    StatusResponse, 
    UserCreate, 
    UserResponse, 
    Token
)
from config import OLLAMA_MODEL, EMBEDDING_MODEL, TOP_K, CHUNK_SIZE

# ── App setup ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Healthcare RAG Assistant",
    description="Ask clinical questions grounded in your uploaded medical documents.",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          
    allow_methods=["*"],
    allow_headers=["*"],
)

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".docx"}


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/")
def health():
    ollama_up = check_ollama_health()
    return {
        "status":  "ok",
        "ollama":  "connected" if ollama_up else "disconnected — run `ollama serve`",
        "model":   OLLAMA_MODEL
    }


@app.get("/status")
def get_status(current_user: dict = Depends(get_current_user)):
    # Pass the username from the JWT token directly into your updated ingestion function
    total_chunks, documents = get_collection_stats(current_user["username"])
    
    return {
        "ollama_model": "mistral",
        "chunk_size": CHUNK_SIZE, 
        "total_chunks": total_chunks,
        "documents": documents
    }


@app.post("/upload", response_model=IngestResponse)
async def upload(file: UploadFile = File(...), current_user: dict = Depends(auth.get_current_user)):
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        )

    # Save upload to a temp file then ingest
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        contents = await file.read()
        tmp.write(contents)
        tmp_path = tmp.name

    try:
        # We now pass the username to the ingestion pipeline to scope the document
        chunks_stored = ingest_document(tmp_path, file.filename, current_user["username"])
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    finally:
        os.unlink(tmp_path)

    return IngestResponse(
        filename      = file.filename,
        chunks_stored = chunks_stored,
        message       = f"Successfully ingested '{file.filename}' into {chunks_stored} chunks."
    )


@app.post("/ask", response_model=QueryResponse)
def ask(req: QueryRequest, current_user: dict = Depends(auth.get_current_user)):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    top_k = req.top_k or TOP_K
    
    # We pass the username to the retriever to filter results strictly to this user
    retrieved = retrieve(req.question, current_user["username"], top_k=top_k)
    
    # --- CONVERSATIONAL FALLBACK MECHANISM ---
    if not retrieved:
        fallback_prompt = f"""You are a polite, professional healthcare clinical assistant. 
        The user just said: "{req.question}"
        
        Instructions:
        - If the user is just saying a simple greeting (like hello, hi, good morning, how are you), respond very briefly and politely, and ask them what medical questions they have about their uploaded documents.
        - If the user is asking a medical question, strictly state that you cannot answer it because the relevant information was not found in the uploaded documents. Do not attempt to answer the medical question or hallucinate facts.
        """
        
        try:
            res = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": OLLAMA_MODEL,
                    "prompt": fallback_prompt,
                    "stream": False
                }
            )
            res.raise_for_status()
            conversational_response = res.json().get("response", "I was unable to find relevant information in the uploaded documents.")
        except Exception:
            conversational_response = "I was unable to find relevant information in the uploaded documents. Please upload relevant medical documents first."

        return QueryResponse(answer=conversational_response, sources=[])
    # -----------------------------------------

    # Generate the grounded answer for clinical queries
    answer = generate_answer(req.question, retrieved, req.history) 

    sources = [
        SourceChunk(
            source=c["source"], 
            chunk_index=c["chunk_index"],
            distance=c.get("distance", 0.0),
            text=c.get("text", "")
        )
        for c in retrieved
    ]
    return QueryResponse(answer=answer, sources=sources)


@app.delete("/reset")
def reset_collection():
    """
    Clears all stored document chunks from ChromaDB.
    Use with caution — this cannot be undone.
    """
    from config import CHROMA_PERSIST_DIR
    import chromadb
    from config import CHROMA_COLLECTION

    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    client.delete_collection(CHROMA_COLLECTION)
    client.get_or_create_collection(CHROMA_COLLECTION)

    import rag.ingestion as ing
    import rag.retriever as ret
    ing._collection = None
    ret._collection = None

    return {"message": "Collection cleared successfully."}


# --- NEW AUTH ENDPOINTS ---

@app.post("/register", response_model=UserResponse)
def register(user: UserCreate):
    if user.username in auth.fake_users_db:
        raise HTTPException(status_code=400, detail="Username already registered")
    
    hashed_password = auth.get_password_hash(user.password)
    auth.fake_users_db[user.username] = {
        "username": user.username,
        "hashed_password": hashed_password
    }
    # FIXED: Added the 'auth.' prefix to safely call the save function
    auth.save_users(auth.fake_users_db)
    return {"username": user.username}

@app.post("/login", response_model=Token)
def login(form_data: OAuth2PasswordRequestForm = Depends()):
    user = auth.fake_users_db.get(form_data.username)
    if not user or not auth.verify_password(form_data.password, user["hashed_password"]):
        raise HTTPException(status_code=400, detail="Incorrect username or password")
    
    access_token = auth.create_access_token(data={"sub": user["username"]})
    return {"access_token": access_token, "token_type": "bearer"}

@app.get("/profile", response_model=UserResponse)
def profile(current_user: dict = Depends(auth.get_current_user)):
    return {"username": current_user["username"]}