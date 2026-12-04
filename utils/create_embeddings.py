
from pathlib import Path
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import urllib.request
import json

# Project folder
project_folder = Path(__file__).resolve().parent.parent

# Find PDF
documents_folder = project_folder / "documents"
pdf_files = list(documents_folder.glob("*.pdf"))

if not pdf_files:
    print("No PDF found!")

else:
    # Read PDF
    reader = PdfReader(str(pdf_files[0]))

    full_text = ""

    for page in reader.pages:
        full_text += (page.extract_text() or "") + "\n"

    # Split text into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_text(full_text)

    print("Total chunks:", len(chunks))

    # Prepare Ollama API request
    url = "http://localhost:11434/api/embed"

    payload = {
        "model": "nomic-embed-text:latest",
        "input": chunks
    }

    data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    print("\nGenerating embeddings using Ollama...")

    # Send request
    with urllib.request.urlopen(request) as response:
        result = json.loads(response.read().decode("utf-8"))

    embeddings = result["embeddings"]

    print("\nEmbeddings generated successfully!")
    print("Total chunks:", len(chunks))
    print("Total embeddings:", len(embeddings))
    print("Embedding dimensions:", len(embeddings[0]))
    print("First embedding:", embeddings[0][:10])
