# ollama_client/utils.py
import requests
from typing import List

def list_installed_models(base_url="http://localhost:11434") -> List[str]:
    """List installed models without needing an OllamaManager instance."""
    r = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=5)
    r.raise_for_status()
    return [m["model"] for m in r.json().get("models", [])]

def list_running_models(base_url="http://localhost:11434") -> List[str]:
    """List models currently loaded into memory."""
    r = requests.get(f"{base_url.rstrip('/')}/api/ps", timeout=5)
    r.raise_for_status()
    return [m["name"] for m in r.json().get("models", [])]
