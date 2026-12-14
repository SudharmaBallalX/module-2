import hashlib
import os

from langchain_chroma import Chroma
from langchain_core.documents import Document

from src.embeddings import get_embedding_model

VECTORSTORE_DIR = "vector_databse"
COLLECTION_NAME = "pdf_rag_collection_minilm_384"


def get_vector_store():
    os.makedirs(VECTORSTORE_DIR, exist_ok=True)

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embedding_model(),
        persist_directory=VECTORSTORE_DIR,
    )


def generate_chunk_id(document: Document) -> str:
    content = (
        str(document.metadata.get("document_id", ""))
        + str(document.metadata.get("page", ""))
        + document.page_content
    )

    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def add_documents(documents: list[Document]):
    if not documents:
        raise ValueError("No documents to store")

    vector_store = get_vector_store()

    # Generate deterministic IDs
    ids = [generate_chunk_id(document) for document in documents]

    # Upsert avoids duplicate IDs
    vector_store.add_documents(documents=documents, ids=ids)

    return vector_store


def delete_document(document_id: str):
    vector_store = get_vector_store()

    vector_store.delete(where={"document_id": document_id})


def get_collection_count():
    vector_store = get_vector_store()

    return vector_store._collection.count()


def get_indexed_documents():
    vector_store = get_vector_store()

    result = vector_store.get(include=["metadatas"])

    documents = {}

    for metadata in result.get("metadatas", []):
        if not metadata:
            continue

        document_id = metadata.get("document_id")

        if document_id:
            documents[document_id] = {
                "document_id": document_id,
                "source": metadata.get("source"),
            }

    return list(documents.values())