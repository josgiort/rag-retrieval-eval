from __future__ import annotations
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

DEFAULT_MODEL = "gemini-3.5-flash-lite"


class GeminiLLM:
    def __init__(self, model: str | None = None, temperature: float | None = 0.0):
        self.model = model or os.getenv("LLM_MODEL", DEFAULT_MODEL)
        self.temperature = temperature
        self.client = genai.Client()

    def generate(self, prompt: str, system: str | None = None) -> str:
        kwargs = {"system_instruction": system}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        resp = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(**kwargs),
        )
        return resp.text or ""
