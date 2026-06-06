"""Thin async wrapper around Sarvam AI APIs (Translate + Chat).

Endpoints documented at https://docs.sarvam.ai. This client targets:
- POST /translate                       -> Mayura translation
- POST /v1/chat/completions             -> Sarvam-M chat (OpenAI-compatible)
"""
import os
import httpx
from typing import Optional

SARVAM_BASE = "https://api.sarvam.ai"


class SarvamClient:
    def __init__(self, api_key: Optional[str] = None, timeout: float = 30.0):
        self.api_key = api_key or os.getenv("SARVAM_API_KEY")
        if not self.api_key:
            raise RuntimeError("SARVAM_API_KEY missing — set in .env")
        self.timeout = timeout

    @property
    def _headers(self) -> dict:
        return {
            "api-subscription-key": self.api_key,
            "Content-Type": "application/json",
        }

    @staticmethod
    def _check(r: httpx.Response) -> None:
        if r.status_code >= 400:
            raise RuntimeError(
                f"Sarvam API {r.status_code} on {r.request.method} {r.request.url} -> {r.text}"
            )

    async def translate(self, text: str, source_lang: str, target_lang: str = "en-IN") -> str:
        """Translate text using Sarvam Mayura. Returns the translated string."""
        payload = {
            "input": text,
            "source_language_code": source_lang,
            "target_language_code": target_lang,
            "speaker_gender": "Male",
            "mode": "formal",
            "model": "mayura:v1",
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            r = await client.post(f"{SARVAM_BASE}/translate", json=payload, headers=self._headers)
            self._check(r)
            return r.json().get("translated_text", "")

    async def chat(self, system: str, user: str, model: str = "sarvam-30b") -> str:
        """Sarvam Chat completion. OpenAI-compatible schema."""
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.2,
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            r = await client.post(
                f"{SARVAM_BASE}/v1/chat/completions",
                json=payload,
                headers=self._headers,
            )
            self._check(r)
            return r.json()["choices"][0]["message"]["content"]
