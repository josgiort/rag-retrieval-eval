from __future__ import annotations
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()  # reads GEMINI_API_KEY from .env


class GeminiLLM:
    def __init__(self, model: str = "gemini-flash-latest", temperature: float = 0.0):
        self.model = model
        self.temperature = temperature
        self.client = genai.Client()  # picks up the key from the environment

    def generate(self, prompt: str, system: str | None = None) -> str:
        resp = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system, temperature=self.temperature
            ),
        )
        return resp.text or ""
