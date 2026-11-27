import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from qdrant_client import models

from backend.services.embeddings import VECTOR_SIZE
from backend.services.vector_store import (
    delete_chunks,
    ensure_collection,
    search_similar_chunks,
    upsert_chunks,
)


def test_ensure_collection_creates_expected_configuration():
    client = MagicMock()
    client.collection_exists = AsyncMock(return_value=False)
    client.create_collection = AsyncMock(return_value=True)

    asyncio.run(ensure_collection(client))

    client.create_collection.assert_awaited_once_with(
        collection_name="engineering_docs",
        vectors_config=models.VectorParams(
            size=VECTOR_SIZE,
            distance=models.Distance.COSINE,
        ),
    )


def test_ensure_collection_keeps_compatible_existing_collection():
    client = MagicMock()
    client.collection_exists = AsyncMock(return_value=True)
    client.create_collection = AsyncMock()
    client.get_collection = AsyncMock(
        return_value=SimpleNamespace(
            config=SimpleNamespace(
                params=SimpleNamespace(
                    vectors=models.VectorParams(
                        size=VECTOR_SIZE,
                        distance=models.Distance.COSINE,
                    )
                )
            )
        )
    )

    asyncio.run(ensure_collection(client))

    client.create_collection.assert_not_awaited()


def test_ensure_collection_rejects_incompatible_existing_collection():
    client = MagicMock()
    client.collection_exists = AsyncMock(return_value=True)
    client.get_collection = AsyncMock(
        return_value=SimpleNamespace(
            config=SimpleNamespace(
                params=SimpleNamespace(
                    vectors=models.VectorParams(
                        size=384,
                        distance=models.Distance.COSINE,
                    )
                )
            )
        )
    )

    with pytest.raises(RuntimeError, match="1024-dimensional COSINE"):
        asyncio.run(ensure_collection(client))


def test_upsert_chunks_sends_points_with_payload_and_deterministic_id():
    client = MagicMock()
    client.upsert = AsyncMock()
    chunks = [
        {
            "document_id": 7,
            "page_number": 1,
            "chunk_index": 0,
            "chunk_text": "Parametry stali S235",
        }
    ]
    embeddings = [[0.1] * VECTOR_SIZE]

    asyncio.run(upsert_chunks(client, chunks, embeddings))

    client.upsert.assert_awaited_once()
    call_kwargs = client.upsert.call_args.kwargs
    assert call_kwargs["collection_name"] == "engineering_docs"
    points = call_kwargs["points"]
    assert len(points) == 1
    assert points[0].id == "78ebf902-3421-5ac8-937b-7f090181c3b6"
    assert points[0].payload == chunks[0]
    assert points[0].vector == embeddings[0]


def test_upsert_chunks_rejects_mismatched_lists():
    client = MagicMock()
    client.upsert = AsyncMock()
    chunks = [{"document_id": 7, "page_number": 1, "chunk_index": 0, "chunk_text": "A"}]

    with pytest.raises(ValueError, match="Liczba chunków"):
        asyncio.run(upsert_chunks(client, chunks, []))

    client.upsert.assert_not_awaited()


def test_upsert_chunks_skips_empty_input():
    client = MagicMock()
    client.upsert = AsyncMock()

    asyncio.run(upsert_chunks(client, [], []))

    client.upsert.assert_not_awaited()


def test_delete_chunks_uses_deterministic_point_ids():
    client = MagicMock()
    client.delete = AsyncMock()
    chunks = [{"document_id": 7, "page_number": 1, "chunk_index": 0, "chunk_text": "A"}]

    asyncio.run(delete_chunks(client, chunks))

    client.delete.assert_awaited_once()
    call_kwargs = client.delete.call_args.kwargs
    assert call_kwargs["collection_name"] == "engineering_docs"
    assert call_kwargs["points_selector"].points == [
        "78ebf902-3421-5ac8-937b-7f090181c3b6"
    ]


def test_search_similar_chunks_maps_results_and_filters_by_document():
    client = MagicMock()
    point = MagicMock()
    point.score = 0.876543
    point.payload = {
        "document_id": 3,
        "page_number": 12,
        "chunk_index": 4,
        "chunk_text": "Moment dokręcania śruby M12 wynosi 85 Nm.",
    }
    client.query_points = AsyncMock(return_value=SimpleNamespace(points=[point]))

    results = asyncio.run(
        search_similar_chunks(
            client,
            query_vector=[0.1] * VECTOR_SIZE,
            limit=3,
            document_id=3,
        )
    )

    client.query_points.assert_awaited_once()
    call_kwargs = client.query_points.call_args.kwargs
    assert call_kwargs["collection_name"] == "engineering_docs"
    assert call_kwargs["limit"] == 3
    assert call_kwargs["query_filter"].must[0].key == "document_id"
    assert call_kwargs["query_filter"].must[0].match.value == 3
    assert results == [
        {
            "score": 0.8765,
            "document_id": 3,
            "page_number": 12,
            "chunk_index": 4,
            "chunk_text": "Moment dokręcania śruby M12 wynosi 85 Nm.",
        }
    ]


def test_search_similar_chunks_rejects_incomplete_payload():
    client = MagicMock()
    point = MagicMock()
    point.score = 0.8
    point.payload = {"document_id": 3}
    client.query_points = AsyncMock(return_value=SimpleNamespace(points=[point]))

    with pytest.raises(RuntimeError, match="niekompletne metadane"):
        asyncio.run(search_similar_chunks(client, query_vector=[0.1] * VECTOR_SIZE))
