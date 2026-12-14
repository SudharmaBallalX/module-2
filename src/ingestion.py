
import hashlib
from pathlib import Path

from src.pdf_loader import load_pdf
from src.text_splitter import split_documents
from src.vector_database import (
    add_documents,
    delete_document
)


UPLOAD_DIR = Path("data/uploaded_pdfs")


def ingest_pdf(file_name: str, file_bytes: bytes):

    if not file_name.lower().endswith(".pdf"):
        raise ValueError("Only PDF files are supported")

    if not file_bytes:
        raise ValueError("Uploaded PDF is empty")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    # Generate unique document identifier
    document_id = hashlib.sha256(
        file_bytes
    ).hexdigest()

    safe_name = Path(file_name).name

    file_path = UPLOAD_DIR / f"{document_id[:12]}_{safe_name}"

    # Save uploaded PDF
    file_path.write_bytes(file_bytes)

    try:
        # Extract PDF text
        documents = load_pdf(str(file_path))

        if not documents:
            raise ValueError(
                "No extractable text found. "
                "This PDF may require OCR."
            )

        # Add document metadata
        for document in documents:
            document.metadata["source"] = safe_name
            document.metadata["document_id"] = document_id

        # Split into chunks
        chunks = split_documents(
            documents,
            chunk_size=1000,
            chunk_overlap=100
        )

        if not chunks:
            raise ValueError("No text chunks generated")

        # Replace previous indexed version
        delete_document(document_id)

        # Store in vector database
        add_documents(chunks)

        return {
            "document_id": document_id,
            "filename": safe_name,
            "pages": len(documents),
            "chunks": len(chunks),
            "status": "success"
        }

    except Exception:
        file_path.unlink(missing_ok=True)
        raise
