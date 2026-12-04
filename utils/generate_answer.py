
import urllib.request
import json

# Ollama API URL
url = "http://localhost:11434/api/generate"

# Medical information retrieved from ChromaDB
context = """
Diabetes is a medical condition related to high blood glucose levels.
Use the retrieved medical information here.
"""

# User question
question = input("Enter your medical question: ")

# Create prompt
prompt = f"""
You are MediGuide AI, an educational medical information assistant.

Answer the user's question using only the provided medical context.

If the answer is not available in the context, clearly say:
"The provided medical document does not contain enough information to answer this question."

Do not diagnose diseases or prescribe medicines.

Medical Context:
{context}

User Question:
{question}

Answer:
"""

# Prepare Ollama request
payload = {
    "model": "llama3.2:3b",
    "prompt": prompt,
    "stream": False
}

request = urllib.request.Request(
    url,
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST"
)

# Generate answer
print("\nGenerating answer using Llama 3.2...\n")

with urllib.request.urlopen(request) as response:
    result = json.loads(response.read().decode("utf-8"))

answer = result["response"]

print("MediGuide AI Answer:\n")
print(answer)
