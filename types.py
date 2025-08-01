# ollama_client/types.py
from typing import TypedDict, List, Literal, Union

class Message(TypedDict):
    role: Literal["user", "assistant", "system"]
    content: str

class GenerateResponse(TypedDict):
    model: str
    created_at: str
    response: str
    done: bool

class ChatResponse(TypedDict):
    model: str
    created_at: str
    message: Message
    done: bool

# Convenience alias for prompt messages
Messages = List[Message]
