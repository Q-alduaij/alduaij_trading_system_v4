from __future__ import annotations

import os
from typing import List, Dict

import httpx
from dotenv import load_dotenv

load_dotenv()


class LLMClient:
    """
    OpenRouter primary → DeepSeek fallback.

    Env (.env):
      OPENROUTER_API_KEY
      LLM_BASE_URL          (default https://openrouter.ai/api/v1/chat/completions)
      LLM_MODEL             (default qwen/qwen3-coder:free)
      LLM_TEMPERATURE       (default 0.2)
      LLM_TIMEOUT_SECONDS   (default 35)

      DEEPSEEK_API_KEY
      DEEPSEEK_BASE_URL     (default https://api.deepseek.com/v1/chat/completions)
      DEEPSEEK_MODEL        (e.g., deepseek-reasoner)
    """

    def __init__(self) -> None:
        # Primary (OpenRouter)
        self.or_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        self.or_base = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1/chat/completions").strip()
        self.or_model = os.getenv("LLM_MODEL", "qwen/qwen3-coder:free").strip()

        # Fallback (DeepSeek)
        self.ds_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        self.ds_base = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1/chat/completions").strip()
        self.ds_model = os.getenv("DEEPSEEK_MODEL", "deepseek-reasoner").strip()

        self.temperature = float(os.getenv("LLM_TEMPERATURE", "0.2"))
        self.timeout = int(os.getenv("LLM_TIMEOUT_SECONDS", "35"))
        self._client = httpx.Client(timeout=self.timeout)

    # ------------------------- PUBLIC -------------------------

    def chat(self, messages: List[Dict[str, str]]) -> str:
        """
        Return assistant text; tries OpenRouter then DeepSeek.
        """
        # 1) OpenRouter
        if self.or_key and self.or_model:
            try:
                return self._chat_openrouter(messages)
            except Exception as e:
                if not self._is_retryable(e):
                    raise

        # 2) DeepSeek fallback
        if self.ds_key and self.ds_model:
            return self._chat_deepseek(messages)

        raise RuntimeError("No provider available (OpenRouter failed and DeepSeek not configured).")

    # --------------------- PROVIDERS ---------------------

    def _chat_openrouter(self, messages: List[Dict[str, str]]) -> str:
        headers = {
            "Authorization": f"Bearer {self.or_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": self.or_model, "temperature": self.temperature, "messages": messages}
        r = self._client.post(self.or_base, headers=headers, json=payload)
        if r.status_code in (429, 500, 502, 503, 504):
            raise httpx.HTTPStatusError(f"OpenRouter {r.status_code}", request=r.request, response=r)
        r.raise_for_status()
        data = r.json()
        return data["choices"][0]["message"]["content"]

    def _chat_deepseek(self, messages: List[Dict[str, str]]) -> str:
        headers = {
            "Authorization": f"Bearer {self.ds_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": self.ds_model, "temperature": self.temperature, "messages": messages}
        r = self._client.post(self.ds_base, headers=headers, json=payload)
        if r.status_code in (429, 500, 502, 503, 504):
            raise httpx.HTTPStatusError(f"DeepSeek {r.status_code}", request=r.request, response=r)
        r.raise_for_status()
        data = r.json()
        return data["choices"][0]["message"]["content"]

    # --------------------- HELPERS ---------------------

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        if isinstance(exc, httpx.TimeoutException):
            return True
        if isinstance(exc, httpx.HTTPStatusError):
            code = exc.response.status_code if exc.response else None
            return code in (429, 500, 502, 503, 504)
        if isinstance(exc, httpx.TransportError):
            return True
        return False
