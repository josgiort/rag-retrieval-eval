from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

for version in ("v1", "v1beta"):
    print(f"\n=== API version: {version} ===")
    try:
        client = genai.Client(http_options=types.HttpOptions(api_version=version))
        for m in client.models.list():
            actions = getattr(m, "supported_actions", None) or []
            if "generateContent" in actions:
                print(m.name)
    except Exception as e:
        print(f"failed: {type(e).__name__}: {str(e)[:200]}")
