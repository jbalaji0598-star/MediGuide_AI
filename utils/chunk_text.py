
from pathlib import Path
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Project folder
project_folder = Path(__file__).resolve().parent.parent

# PDF folder
documents_folder = project_folder / "documents"

# Find PDF
pdf_files = list(documents_folder.glob("*.pdf"))

if not pdf_files:
    print("No PDF found!")

else:
    pdf_path = pdf_files[0]

    # Read PDF
    reader = PdfReader(str(pdf_path))

    # Extract text from all pages
    full_text = ""

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""

        full_text += (
            f"\n[Page {page_number}]\n{page_text}"
        )

    # Create text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", " ", ""]
    )

    # Split text into chunks
    chunks = text_splitter.split_text(full_text)

    # Display results
    print("PDF Name:", pdf_path.name)
    print("Total Pages:", len(reader.pages))
    print("Total Chunks:", len(chunks))

    print("\nFirst Chunk:\n")
    print(chunks[0] if chunks else "No text extracted.")
