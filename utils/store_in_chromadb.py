
from pathlib import Path
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb
import urllib.request
import json

# Project paths
project_folder = Path(__file__).resolve().parent.parent
documents_folder = project_folder / "documents"
database_folder = project_folder / "database" / "chroma_db"

# Find PDF
pdf_files = list(documents_folder.glob("*.pdf"))

if not pdf_files:
    print("No PDF found!")
    raise SystemExit

pdf_path = pdf_files[0]

# Read PDF page by page
reader = PdfReader(str(pdf_path))

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = []
metadatas = []

for page_number, page in enumerate(reader.pages, start=1):
    page_text = page.extract_text() or ""

    page_chunks = splitter.split_text(page_text)

    for chunk in page_chunks:
        chunks.append(chunk)
        metadatas.append({
            "source": pdf_path.name,
            "page": page_number
        })

if not chunks:
    print("No text found in PDF!")
    raise SystemExit

print("Total chunks:", len(chunks))

# Generate embeddings using Ollama
url = "http://localhost:11434/api/embed"

payload = {
    "model": "nomic-embed-text:latest",
    "input": chunks
}

request = urllib.request.Request(
    url,
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST"
)

print("\nGenerating embeddings...")

with urllib.request.urlopen(request) as response:
    result = json.loads(response.read().decode("utf-8"))

embeddings = result["embeddings"]

# Connect to ChromaDB
client = chromadb.PersistentClient(
    path=str(database_folder)
)

collection = client.get_or_create_collection(
    name="mediguide_medical_docs"
)

# Store chunks and embeddings
ids = [f"chunk_{i}" for i in range(len(chunks))]

collection.upsert(
    ids=ids,
    embeddings=embeddings,
    documents=chunks,
    metadatas=metadatas
)

print("\nSuccessfully stored in ChromaDB!")
print("Total stored chunks:", collection.count())
print("Collection name:", collection.name)
print("Database location:", database_folder)
