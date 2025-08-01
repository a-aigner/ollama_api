class OllamaServerError(Exception):
    pass

class ModelNotFoundError(Exception):
    def __init__(self, model: str):
        super().__init__(f"Model '{model}' not found in Ollama.")
