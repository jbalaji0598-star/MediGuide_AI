
from pathlib import Path
from pypdf import PdfReader

# Find the project folder
project_folder = Path(__file__).resolve().parent.parent

# Find PDF files inside documents folder
documents_folder = project_folder / "documents"
pdf_files = list(documents_folder.glob("*.pdf"))

if not pdf_files:
    print("No PDF file found in documents folder.")

else:
    pdf_path = pdf_files[0]

    print("PDF Found:", pdf_path.name)

    # Read the PDF
    reader = PdfReader(str(pdf_path))

    print("Total Pages:", len(reader.pages))

    # Extract text from first page
    text = reader.pages[0].extract_text()

    print("\nExtracted PDF Text:\n")
    print(text[:2000])
