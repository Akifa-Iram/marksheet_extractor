import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")  # set this in .env

# LLM client (OpenAI python >=1.0)
llm_client = OpenAI(api_key=OPENAI_API_KEY)
