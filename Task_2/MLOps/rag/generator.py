import os
import sys
from typing import List, Dict
import httpx

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from config import OLLAMA_BASE_URL, OLLAMA_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS, SYSTEM_PROMPT

def _build_context(chunks: List[Dict]) -> str:
    lines = []
    for i, chunk in enumerate(chunks, 1):
        lines.append(f"[{i}] Source: {chunk['source']} (chunk {chunk['chunk_index']})")
        lines.append(chunk["text"])
        lines.append("")
    return "\n".join(lines)

def generate_answer(question: str, retrieved_chunks: List[Dict], history: List = None) -> str:
    if not retrieved_chunks:
        return "I was unable to find relevant information in the uploaded documents to answer your question. Please upload relevant medical documents first."

    context = _build_context(retrieved_chunks)
    
    # Processing history for the prompt
    history_text = ""
    if history:
        history_text = "Previous Conversation:\n"
        for msg in history:
            if isinstance(msg, dict):
                history_text += f"{msg.get('role', 'User').capitalize()}: {msg.get('content', '')}\n"
            else:
                history_text += f"{msg.role.capitalize()}: {msg.content}\n"
        history_text += "\n"

    system_message = SYSTEM_PROMPT.format(context=context)
    full_prompt = f"{system_message}\n\n{history_text}Question: {question}\n\nAnswer:"

    payload = {
        "model":  OLLAMA_MODEL,
        "prompt": full_prompt,
        "stream": False,
        "options": {
            "temperature": LLM_TEMPERATURE,
            "num_predict": LLM_MAX_TOKENS,
        }
    }

    try:
        response = httpx.post(f"{OLLAMA_BASE_URL}/api/generate", json=payload, timeout=120.0)
        response.raise_for_status()
        return response.json().get("response", "").strip()
    except httpx.ConnectError:
        return f"Error: Cannot connect to Ollama. Please ensure Ollama is running (`ollama serve`) and the model is pulled (`ollama pull {OLLAMA_MODEL}`)."
    except httpx.HTTPStatusError as e:
        return f"Error from Ollama: {e.response.status_code} — {e.response.text}"
    except Exception as e:
        return f"Unexpected error during generation: {str(e)}"

def check_ollama_health() -> bool:
    try:
        r = httpx.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5.0)
        return r.status_code == 200
    except Exception:
        return False