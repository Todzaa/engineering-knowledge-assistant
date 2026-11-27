import os
import uuid
from typing import TypedDict

from qdrant_client import AsyncQdrantClient, models

from backend.services.embeddings import VECTOR_SIZE

COLLECTION_NAME = "engineering_docs"


class SearchMatch(TypedDict):
    score: float
    document_id: int
    page_number: int
    chunk_index: int
    chunk_text: str


def _chunk_point_id(chunk: dict[str, int | str]) -> str:
    return str(
        uuid.uuid5(
            uuid.NAMESPACE_DNS,
            f"{chunk['document_id']}:{chunk['chunk_index']}",
        )
    )


def create_qdrant_client() -> AsyncQdrantClient:
    return AsyncQdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))


async def ensure_collection(client: AsyncQdrantClient) -> None:
    if await client.collection_exists(COLLECTION_NAME):
        collection = await client.get_collection(COLLECTION_NAME)
        vector_config = collection.config.params.vectors

        if (
            not isinstance(vector_config, models.VectorParams)
            or vector_config.size != VECTOR_SIZE
            or vector_config.distance != models.Distance.COSINE
        ):
            raise RuntimeError(
                f"Collection {COLLECTION_NAME!r} must use a single unnamed "
                f"{VECTOR_SIZE}-dimensional COSINE vector."
            )
        return

    await client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=VECTOR_SIZE,
            distance=models.Distance.COSINE,
        ),
    )


async def upsert_chunks(
    client: AsyncQdrantClient,
    chunks: list[dict[str, int | str]],
    embeddings: list[list[float]],
) -> None:
    if len(chunks) != len(embeddings):
        raise ValueError("Liczba chunków musi odpowiadać liczbie wektorów.")
    if not chunks:
        return

    points = [
        models.PointStruct(
            id=_chunk_point_id(chunk),
            vector=embedding,
            payload=chunk,
        )
        for chunk, embedding in zip(chunks, embeddings, strict=True)
    ]
    await client.upsert(collection_name=COLLECTION_NAME, points=points)


async def delete_chunks(
    client: AsyncQdrantClient, chunks: list[dict[str, int | str]]
) -> None:
    if not chunks:
        return

    await client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=models.PointIdsList(
            points=[_chunk_point_id(chunk) for chunk in chunks]
        ),
    )


async def search_similar_chunks(
    client: AsyncQdrantClient,
    query_vector: list[float],
    limit: int = 5,
    document_id: int | None = None,
) -> list[SearchMatch]:
    query_filter = None
    if document_id is not None:
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=document_id),
                )
            ]
        )

    response = await client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=query_filter,
        limit=limit,
        with_payload=True,
    )

    results: list[SearchMatch] = []
    for point in response.points:
        payload = point.payload
        if payload is None:
            raise RuntimeError("Qdrant zwrócił punkt bez payloadu.")

        required_fields = {
            "document_id",
            "page_number",
            "chunk_index",
            "chunk_text",
        }
        if not required_fields.issubset(payload):
            raise RuntimeError("Qdrant zwrócił niekompletne metadane fragmentu.")

        document_id_value = payload.get("document_id")
        page_number = payload.get("page_number")
        chunk_index = payload.get("chunk_index")
        chunk_text = payload.get("chunk_text")
        if (
            not isinstance(document_id_value, int)
            or not isinstance(page_number, int)
            or not isinstance(chunk_index, int)
            or not isinstance(chunk_text, str)
        ):
            raise TypeError("Qdrant zwrócił metadane fragmentu nieprawidłowego typu.")
        if point.score is None:
            raise RuntimeError("Qdrant zwrócił punkt bez wyniku podobieństwa.")

        results.append(
            {
                "score": round(float(point.score), 4),
                "document_id": document_id_value,
                "page_number": page_number,
                "chunk_index": chunk_index,
                "chunk_text": chunk_text,
            }
        )

    return results
