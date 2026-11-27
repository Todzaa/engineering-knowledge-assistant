from array import array
from concurrent.futures import ThreadPoolExecutor
from time import sleep
from unittest.mock import MagicMock, patch

import pytest

from backend.services import embeddings


@pytest.fixture(autouse=True)
def reset_embedding_model(monkeypatch):
    monkeypatch.setattr(embeddings, "_embedding_model", None)


def test_format_query_adds_qwen_instruction():
    formatted = embeddings.format_query("  Jak obliczyć moment gnący?  ")

    assert formatted == (
        f"Instruct: {embeddings.QUERY_INSTRUCTION}\nQuery: Jak obliczyć moment gnący?"
    )


def test_model_is_loaded_lazily_and_reuses_configured_cache(monkeypatch, tmp_path):
    model = MagicMock()
    constructor = MagicMock(return_value=model)
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(tmp_path))

    with patch.object(embeddings, "TextEmbedding", constructor):
        assert embeddings._embedding_model is None

        first_model = embeddings.get_embedding_model()
        second_model = embeddings.get_embedding_model()

    assert first_model is model
    assert second_model is model
    constructor.assert_called_once_with(
        model_name=embeddings.MODEL_NAME,
        cache_dir=str(tmp_path),
    )


def test_concurrent_first_use_loads_only_one_model():
    model = MagicMock()

    def create_model(**kwargs):
        sleep(0.02)
        return model

    constructor = MagicMock(side_effect=create_model)

    with (
        patch.object(embeddings, "TextEmbedding", constructor),
        ThreadPoolExecutor(max_workers=8) as executor,
    ):
        models = list(
            executor.map(lambda _: embeddings.get_embedding_model(), range(8))
        )

    assert all(loaded_model is model for loaded_model in models)
    constructor.assert_called_once()


def test_embed_documents_returns_vectors_without_instruction():
    model = MagicMock()
    model.embed.return_value = iter(
        [
            array("f", [1.0] * embeddings.VECTOR_SIZE),
            array("f", [0.0] * embeddings.VECTOR_SIZE),
        ]
    )

    with patch.object(embeddings, "get_embedding_model", return_value=model):
        result = embeddings.embed_documents(["Chunk pierwszy", "Chunk drugi"])

    model.embed.assert_called_once_with(["Chunk pierwszy", "Chunk drugi"])
    assert len(result) == 2
    assert len(result[0]) == embeddings.VECTOR_SIZE
    assert isinstance(result[0], list)


def test_embed_documents_empty_list_does_not_load_model():
    with patch.object(embeddings, "get_embedding_model") as get_model:
        assert embeddings.embed_documents([]) == []

    get_model.assert_not_called()


def test_embed_query_uses_instruction_and_returns_vector():
    model = MagicMock()
    model.query_embed.return_value = iter([array("f", [0.5] * embeddings.VECTOR_SIZE)])

    with patch.object(embeddings, "get_embedding_model", return_value=model):
        vector = embeddings.embed_query("Wytrzymałość stali")

    model.query_embed.assert_called_once_with(
        [f"Instruct: {embeddings.QUERY_INSTRUCTION}\nQuery: Wytrzymałość stali"]
    )
    assert len(vector) == embeddings.VECTOR_SIZE
    assert isinstance(vector, list)


def test_embed_query_rejects_blank_input_without_loading_model():
    with (
        patch.object(embeddings, "get_embedding_model") as get_model,
        pytest.raises(ValueError, match="puste"),
    ):
        embeddings.embed_query("   ")

    get_model.assert_not_called()
