# ollama_client/manager.py
import subprocess
import time
import asyncio
import httpx
from typing import Optional, Union, AsyncIterator, List, Dict
from .exceptions import ModelNotFoundError, OllamaServerError

class OllamaManager:
    def __init__(self, base_url="http://localhost:11434", timeout=300):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._server_proc: Optional[subprocess.Popen] = None
        self.active_model: Optional[str] = None

    # -------- Server control --------
    def start_server(self) -> None:
        if self._server_proc and self._server_proc.poll() is None:
            return
        self._server_proc = subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        self.wait_for_server()

    def stop_server(self) -> None:
        if self._server_proc and self._server_proc.poll() is None:
            self._server_proc.terminate()
            try:
                self._server_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._server_proc.kill()
        self._server_proc = None

    def wait_for_server(self, timeout=30, poll_interval=1) -> None:
        import requests
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                r = requests.get(f"{self.base_url}/api/tags", timeout=2)
                if r.status_code == 200:
                    return
            except Exception:
                pass
            time.sleep(poll_interval)
        raise OllamaServerError("Server did not start in time")

    # -------- Model control --------
    async def list_models(self) -> List[str]:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            r = await client.get(f"{self.base_url}/api/tags")
            r.raise_for_status()
            return [m["model"] for m in r.json().get("models", [])]

    async def list_running_models(self) -> List[str]:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            r = await client.get(f"{self.base_url}/api/ps")
            r.raise_for_status()
            return [m["name"] for m in r.json().get("models", [])]

    async def start_model(self, model: str, keep_alive: Union[str, int] = "5m") -> None:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            payload = {"model": model, "prompt": " ", "stream": False, "keep_alive": keep_alive}
            r = await client.post(f"{self.base_url}/api/generate", json=payload)
            if r.status_code == 404:
                raise ModelNotFoundError(model)
            r.raise_for_status()
        self.active_model = model

    async def stop_model(self, model: Optional[str] = None) -> None:
        target = model or self.active_model
        if not target:
            raise ValueError("No model specified")
        subprocess.run(["ollama", "stop", target], check=False)
        if self.active_model == target:
            self.active_model = None

    # -------- Generate --------
    async def generate(self, prompt: str, model: Optional[str] = None, keep_alive: Optional[Union[str, int]] = None) -> str:
        m = model or self.active_model
        if not m:
            raise ValueError("No active model.")
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            payload = {"model": m, "prompt": prompt, "stream": False}
            if keep_alive is not None:
                payload["keep_alive"] = keep_alive
            r = await client.post(f"{self.base_url}/api/generate", json=payload)
            r.raise_for_status()
            return r.json().get("response", "")

    async def stream_generate(self, prompt: str, model: Optional[str] = None) -> AsyncIterator[str]:
        m = model or self.active_model
        if not m:
            raise ValueError("No active model.")
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            payload = {"model": m, "prompt": prompt, "stream": True}
            async with client.stream("POST", f"{self.base_url}/api/generate", json=payload) as r:
                async for line in r.aiter_lines():
                    if line:
                        data = httpx.Response.json(httpx.Response(200, content=line.encode()))
                        if "response" in data:
                            yield data["response"]
                        if data.get("done"):
                            break

    # -------- Chat --------
    async def chat(self, messages: List[Dict[str, str]], model: Optional[str] = None, keep_alive: Optional[Union[str, int]] = None) -> str:
        m = model or self.active_model
        if not m:
            raise ValueError("No active model.")
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            payload = {"model": m, "messages": messages, "stream": False}
            if keep_alive is not None:
                payload["keep_alive"] = keep_alive
            r = await client.post(f"{self.base_url}/api/chat", json=payload)
            r.raise_for_status()
            return r.json().get("message", {}).get("content", "")

    async def stream_chat(self, messages: List[Dict[str, str]], model: Optional[str] = None) -> AsyncIterator[str]:
        m = model or self.active_model
        if not m:
            raise ValueError("No active model.")
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            payload = {"model": m, "messages": messages, "stream": True}
            async with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as r:
                async for line in r.aiter_lines():
                    if line:
                        data = httpx.Response.json(httpx.Response(200, content=line.encode()))
                        if "message" in data and "content" in data["message"]:
                            yield data["message"]["content"]
                        if data.get("done"):
                            break
