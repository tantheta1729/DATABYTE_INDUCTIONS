from pydantic import BaseModel
from typing import Optional, List, Dict
from typing import Optional, List

class Message(BaseModel):
    role: str
    content: str

class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = None
    history: Optional[List[Message]] = [] 

class SourceChunk(BaseModel):
    source: str
    chunk_index: int
    distance: float 
    text: str        

class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceChunk]

class IngestResponse(BaseModel):
    filename: str
    chunks_stored: int
    message: str

class StatusResponse(BaseModel):
    total_chunks: int
    documents: List[str]
    ollama_model: str
    embedding_model: str
    chunk_size: int

class UserCreate(BaseModel):
    username: str
    password: str

class UserResponse(BaseModel):
    username: str

class Token(BaseModel):
    access_token: str
    token_type: str