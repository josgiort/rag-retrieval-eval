from __future__ import annotations
import os
import time
from google.genai import errors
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

    def generate(self, prompt: str, system: str | None = None, retries: int = 4) -> str:
        kwargs = {"system_instruction": system}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        config = types.GenerateContentConfig(**kwargs)
        for attempt in range(retries + 1):
            try:
                resp = self.client.models.generate_content(
                    model=self.model, contents=prompt, config=config
                )
                return resp.text or ""
            except errors.APIError as e:
                code = getattr(e, "code", None)
                retryable = code == 429 or (isinstance(code, int) and code >= 500)
                if not retryable or attempt == retries:
                    raise
                time.sleep(2 * 2**attempt)  # 2, 4, 8, 16 s
        return ""
