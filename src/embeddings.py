from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings


@lru_cache(maxsize=1)
def get_embedding_model():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={
            "device": "cpu",
        },
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": 32,
        },
    )


def generate_embeddings(texts: list[str]):
    if not texts:
        return []

    model = get_embedding_model()
    return model.embed_documents(texts)


def generate_query_embedding(query: str):
    model = get_embedding_model()
    return model.embed_query(query)