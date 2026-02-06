from pathlib import Path
from dotenv import load_dotenv
import os

from openai import OpenAI

def setup():
    load_dotenv()  # loads .env from project root
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not found. Put it in your .env file.")

    # Create output folders
    Path("outputs").mkdir(exist_ok=True)
    Path("audio").mkdir(exist_ok=True)

    # Initialize client (no request yet)
    client = OpenAI(api_key=api_key)
    return client

if __name__ == "__main__":
    client = setup()
    print("✅ OpenAI client initialized and folders exist.")
