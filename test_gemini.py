
import os
from google import genai
from google.genai import errors

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("API key is missing.")
    exit()

client = genai.Client(api_key=api_key)

# Models to test from your available model list
models = [
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash"
]

# Test each model until one works
for model in models:

    print(f"\nTesting {model}...")

    try:
        response = client.models.generate_content(
            model=model,
            contents="Say hello in one sentence."
        )

        if response.text:
            print("SUCCESS!")
            print("Working model:", model)
            print("Response:", response.text)
            break

        print("No text response received.")

    except errors.APIError as e:
        print("Error code:", e.code)
        print("Error status:", e.status)
        print("Error message:", e.message)

        # Stop if authentication or quota is the issue
        if e.code in (401, 403, 429):
            break

    except Exception as e:
        print("Error type:", type(e).__name__)

else:
    print("\nNone of the tested models worked.")
