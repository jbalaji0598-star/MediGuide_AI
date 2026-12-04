
from pathlib import Path
import chromadb
import urllib.request
import json

# Project folder
project_folder = Path(__file__).resolve().parent.parent

# ChromaDB database location
database_folder = project_folder / "database" / "chroma_db"

# Connect to ChromaDB
client = chromadb.PersistentClient(
    path=str(database_folder)
)

# Access existing collection
collection = client.get_collection(
    name="mediguide_medical_docs"
)

# Ask user for a question
question = input("Enter your medical question: ")

# Generate question embedding using Ollama
url = "http://localhost:11434/api/embed"

payload = {
    "model": "nomic-embed-text:latest",
    "input": question
}

request = urllib.request.Request(
    url,
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST"
)

with urllib.request.urlopen(request) as response:
    result = json.loads(response.read().decode("utf-8"))

question_embedding = result["embeddings"][0]

# Search ChromaDB
results = collection.query(
    query_embeddings=[question_embedding],
    n_results=3
)

# Display retrieved information
print("\nRetrieved Medical Information:\n")

for i, document in enumerate(results["documents"][0], start=1):
    metadata = results["metadatas"][0][i - 1]

    print(f"Document {i}:")
    print(document)
    print("Source PDF:", metadata["source"])
    print("Page Number:", metadata["page"])
    print("-" * 50)
