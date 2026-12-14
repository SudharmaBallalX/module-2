
import os

from dotenv import load_dotenv
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)

# Load environment variables
load_dotenv()

# Read API key
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("GOOGLE_API_KEY not found in .env")

# Initialize Gemini chat model
chat_model = ChatGoogleGenerativeAI(
    model=os.getenv(
        "GEMINI_CHAT_MODEL",
        "gemini-3.8-flash"
    ),
    google_api_key=api_key,
)

# Initialize embedding model
embedding_model = GoogleGenerativeAIEmbeddings(
    model=os.getenv(
        "GEMINI_EMBEDDING_MODEL",
        "gemini-embedding-001"
    ),
    google_api_key=api_key,
)

# Test LLM
response = chat_model.invoke(
    "Explain RAG in two simple sentences."
)

print("\n--- Gemini Response ---")
print(response.content)

# Test embeddings
vector = embedding_model.embed_query(
    "Retrieval Augmented Generation"
)

print("\n--- Embedding Test ---")
print("Vector dimensions:", len(vector))
print("First 5 values:", vector[:5])
