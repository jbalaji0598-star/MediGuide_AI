
from pathlib import Path
import chromadb
import urllib.request
import json

# --------------------------------
# 1. Connect to ChromaDB
# --------------------------------

project_folder = Path(__file__).resolve().parent.parent

database_folder = project_folder / "database" / "chroma_db"

client = chromadb.PersistentClient(
    path=str(database_folder)
)

collection = client.get_collection(
    name="mediguide_medical_docs"
)

# --------------------------------
# 2. Get user question
# --------------------------------

question = input("Enter your medical question: ")

# --------------------------------
# 3. Generate question embedding
# --------------------------------

embedding_url = "http://localhost:11434/api/embed"

embedding_payload = {
    "model": "nomic-embed-text:latest",
    "input": question
}

embedding_request = urllib.request.Request(
    embedding_url,
    data=json.dumps(embedding_payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST"
)

with urllib.request.urlopen(embedding_request) as response:
    embedding_result = json.loads(
        response.read().decode("utf-8")
    )

question_embedding = embedding_result["embeddings"][0]

# --------------------------------
# 4. Retrieve relevant documents
# --------------------------------

results = collection.query(
    query_embeddings=[question_embedding],
    n_results=3
)

documents = results["documents"][0]
metadatas = results["metadatas"][0]

context = ""

for i, document in enumerate(documents):
    metadata = metadatas[i]

    context += f"""
Source: {metadata['source']}
Page: {metadata['page']}

Content:
{document}

"""

# --------------------------------
# 5. Generate answer using Llama
# --------------------------------

generate_url = "http://localhost:11434/api/generate"

prompt = f"""
You are MediGuide AI, an educational medical information assistant.

Answer the user's question using only the medical context provided below.

Rules:
1. Do not add medical information that is not supported by the context.
2. If the context does not contain the answer, say that the provided document does not contain enough information.
3. Do not diagnose diseases.
4. Do not prescribe medicines or treatments.
5. Give a clear and simple explanation.

Medical Context:
{context}

User Question:
{question}

Answer:
"""

generate_payload = {
    "model": "llama3.2:3b",
    "prompt": prompt,
    "stream": False
}

generate_request = urllib.request.Request(
    generate_url,
    data=json.dumps(generate_payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST"
)

print("\nGenerating MediGuide AI answer...\n")

with urllib.request.urlopen(generate_request) as response:
    generate_result = json.loads(
        response.read().decode("utf-8")
    )

answer = generate_result["response"]

# --------------------------------
# 6. Display final answer
# --------------------------------

print("=" * 60)
print("MEDIGUIDE AI ANSWER")
print("=" * 60)

print(answer)

print("\n" + "=" * 60)
print("SOURCE REFERENCES")
print("=" * 60)

for metadata in metadatas:
    print(
        f"PDF: {metadata['source']} | "
        f"Page: {metadata['page']}"
    )
