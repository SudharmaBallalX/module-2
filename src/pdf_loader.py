
from pathlib import Path

from pypdf import PdfReader
from langchain_core.documents import Document


def load_pdf(file_path: str) -> list[Document]:
    """
    Extract text from a PDF and return
    one LangChain Document per page.
    """

    pdf_path = Path(file_path)

    # Validate PDF file
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found: {file_path}"
        )

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(
            "Only PDF files are supported."
        )

    # Open PDF
    reader = PdfReader(str(pdf_path))

    documents = []

    # Extract each page
    for page_number, page in enumerate(reader.pages):

        text = page.extract_text() or ""

        # Ignore empty pages
        if not text.strip():
            continue

        # Create LangChain Document
        document = Document(
            page_content=text,
            metadata={
                "source": pdf_path.name,
                "page": page_number + 1
            }
        )

        documents.append(document)

    return documents
