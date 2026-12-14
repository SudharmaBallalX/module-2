
from src.vector_database import get_vector_store


def retrieve_documents(
    query: str,
    k: int = 4,
    document_id: str | None = None
):

    if not query.strip():
        raise ValueError("Query cannot be empty")

    vector_store = get_vector_store()

    search_kwargs = {
        "k": k
    }

    # Metadata filtering
    if document_id:
        search_kwargs["filter"] = {
            "document_id": document_id
        }

    return vector_store.similarity_search(
        query,
        **search_kwargs
    )


def retrieve_with_scores(
    query: str,
    k: int = 4,
    document_id: str | None = None
):

    vector_store = get_vector_store()

    search_kwargs = {
        "k": k
    }

    if document_id:
        search_kwargs["filter"] = {
            "document_id": document_id
        }

    return vector_store.similarity_search_with_score(
        query,
        **search_kwargs
    )
