import time

from rageval.llm import GeminiLLM

llm = GeminiLLM()
t0 = time.perf_counter()
out = llm.generate(
    "Explain in one sentence what BM25 is.",
    system="You are a concise assistant.",
)
print(f"model={llm.model}  latency={time.perf_counter() - t0:.2f}s")
print(out)
