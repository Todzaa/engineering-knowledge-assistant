from unittest.mock import AsyncMock, MagicMock

import pymupdf as fitz  # PyMuPDF
import pytest
from fastapi.testclient import TestClient

from backend import main
from backend.database import get_db
from backend.services.embeddings import VECTOR_SIZE

app = main.app


@pytest.fixture(autouse=True)
def override_get_db():
    mock_session = MagicMock()
    mock_session.flush = AsyncMock(
        side_effect=lambda: setattr(mock_session.add.call_args.args[0], "id", 1)
    )
    mock_session.rollback = AsyncMock()
    mock_session.commit = AsyncMock()
    mock_session.refresh = AsyncMock()
    mock_session.execute = AsyncMock()

    async def get_test_db():
        yield mock_session

    app.dependency_overrides[get_db] = get_test_db
    yield mock_session
    app.dependency_overrides.pop(get_db, None)


client = TestClient(app)


def test_health_check():
    """Test sprawdza, czy API w ogóle żyje."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "message": "Backend działa!"}


def test_upload_pdf_success(monkeypatch, tmp_path, override_get_db):
    """Test sprawdza ścieżkę sukcesu (wgrywanie poprawnego pliku PDF)."""
    monkeypatch.setattr(main, "UPLOAD_DIR", tmp_path)
    qdrant_client = MagicMock()
    monkeypatch.setattr(app.state, "qdrant_client", qdrant_client, raising=False)
    embed_mock = MagicMock(
        side_effect=lambda texts: [[0.1] * VECTOR_SIZE for _ in texts]
    )
    upsert_mock = AsyncMock()
    monkeypatch.setattr(main, "embed_documents", embed_mock)
    monkeypatch.setattr(main, "upsert_chunks", upsert_mock)

    # Minimalny, poprawny PDF w pamięci RAM
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), "To jest testowy tekst w PDF")
    pdf_bytes = doc.write()
    doc.close()

    # Symulacja wysłania pliku przez klienta (multipart/form-data)
    files = {"file": ("testowy_dokument.pdf", pdf_bytes, "application/pdf")}
    response = client.post("/upload", files=files)

    # Czy serwer odpowiedział kodem 200 (Sukces)
    assert response.status_code == 200
    data = response.json()

    # Czy API wyciągnęło odpowiednie dane
    assert data["filename"] == "testowy_dokument.pdf"
    assert data["pages"] == 1
    assert "To jest testowy tekst w PDF" in data["text_preview"]
    assert data["chunks_indexed"] == 1
    embed_mock.assert_called_once_with(["To jest testowy tekst w PDF"])
    upsert_mock.assert_awaited_once()
    assert upsert_mock.call_args.args[0] is qdrant_client
    assert upsert_mock.call_args.args[1][0]["document_id"] == 1
    override_get_db.flush.assert_awaited_once()
    override_get_db.commit.assert_awaited_once()
    override_get_db.rollback.assert_not_awaited()


def test_upload_pdf_rolls_back_when_qdrant_upsert_fails(
    monkeypatch, tmp_path, override_get_db
):
    monkeypatch.setattr(main, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(app.state, "qdrant_client", MagicMock(), raising=False)
    monkeypatch.setattr(
        main,
        "embed_documents",
        lambda texts: [[0.1] * VECTOR_SIZE for _ in texts],
    )
    upsert_mock = AsyncMock(side_effect=RuntimeError("Qdrant unavailable"))
    monkeypatch.setattr(main, "upsert_chunks", upsert_mock)

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), "Tekst testowy")
    pdf_bytes = doc.write()
    doc.close()

    response = client.post(
        "/upload",
        files={"file": ("testowy_dokument.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 500
    assert "Qdrant unavailable" in response.json()["detail"]
    override_get_db.rollback.assert_awaited_once()
    override_get_db.commit.assert_not_awaited()
    upsert_mock.assert_awaited_once()


def test_upload_pdf_deletes_qdrant_points_when_database_commit_fails(
    monkeypatch, tmp_path, override_get_db
):
    monkeypatch.setattr(main, "UPLOAD_DIR", tmp_path)
    qdrant_client = MagicMock()
    monkeypatch.setattr(app.state, "qdrant_client", qdrant_client, raising=False)
    monkeypatch.setattr(
        main,
        "embed_documents",
        lambda texts: [[0.1] * VECTOR_SIZE for _ in texts],
    )
    upsert_mock = AsyncMock()
    delete_mock = AsyncMock()
    monkeypatch.setattr(main, "upsert_chunks", upsert_mock)
    monkeypatch.setattr(main, "delete_chunks", delete_mock)
    override_get_db.commit.side_effect = RuntimeError("Database commit failed")

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), "Tekst testowy")
    pdf_bytes = doc.write()
    doc.close()

    response = client.post(
        "/upload",
        files={"file": ("testowy_dokument.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 500
    assert "Database commit failed" in response.json()["detail"]
    override_get_db.rollback.assert_awaited_once()
    upsert_mock.assert_awaited_once()
    delete_mock.assert_awaited_once_with(qdrant_client, upsert_mock.call_args.args[1])


def test_search_documents_returns_matches_with_source_filenames(
    monkeypatch, override_get_db
):
    qdrant_client = MagicMock()
    monkeypatch.setattr(app.state, "qdrant_client", qdrant_client, raising=False)
    embed_mock = MagicMock(return_value=[0.2] * VECTOR_SIZE)
    search_mock = AsyncMock(
        return_value=[
            {
                "score": 0.8765,
                "document_id": 3,
                "page_number": 12,
                "chunk_index": 4,
                "chunk_text": "Moment dokręcania śruby M12 wynosi 85 Nm.",
            }
        ]
    )
    monkeypatch.setattr(main, "embed_query", embed_mock)
    monkeypatch.setattr(main, "search_similar_chunks", search_mock)
    db_result = MagicMock()
    db_result.all.return_value = [(3, "specyfikacja.pdf")]
    override_get_db.execute.return_value = db_result

    response = client.post(
        "/search",
        json={"query": "  Moment dla śruby M12?  ", "limit": 3, "document_id": 3},
    )

    assert response.status_code == 200
    assert response.json() == {
        "query": "Moment dla śruby M12?",
        "results": [
            {
                "score": 0.8765,
                "document_id": 3,
                "filename": "specyfikacja.pdf",
                "page_number": 12,
                "chunk_index": 4,
                "chunk_text": "Moment dokręcania śruby M12 wynosi 85 Nm.",
            }
        ],
    }
    embed_mock.assert_called_once_with("Moment dla śruby M12?")
    search_mock.assert_awaited_once_with(
        client=qdrant_client,
        query_vector=[0.2] * VECTOR_SIZE,
        limit=3,
        document_id=3,
    )
    override_get_db.execute.assert_awaited_once()


def test_search_documents_returns_empty_results_without_database_lookup(
    monkeypatch, override_get_db
):
    monkeypatch.setattr(app.state, "qdrant_client", MagicMock(), raising=False)
    monkeypatch.setattr(
        main, "embed_query", MagicMock(return_value=[0.1] * VECTOR_SIZE)
    )
    monkeypatch.setattr(main, "search_similar_chunks", AsyncMock(return_value=[]))

    response = client.post("/search", json={"query": "Brak wyników"})

    assert response.status_code == 200
    assert response.json() == {"query": "Brak wyników", "results": []}
    override_get_db.execute.assert_not_awaited()


def test_search_documents_rejects_whitespace_query(monkeypatch, override_get_db):
    embed_mock = MagicMock()
    monkeypatch.setattr(main, "embed_query", embed_mock)

    response = client.post("/search", json={"query": "   "})

    assert response.status_code == 400
    assert response.json()["detail"] == "Zapytanie nie może być puste."
    embed_mock.assert_not_called()
    override_get_db.execute.assert_not_awaited()


def test_search_documents_reports_stale_qdrant_references(monkeypatch, override_get_db):
    monkeypatch.setattr(app.state, "qdrant_client", MagicMock(), raising=False)
    monkeypatch.setattr(
        main, "embed_query", MagicMock(return_value=[0.1] * VECTOR_SIZE)
    )
    monkeypatch.setattr(
        main,
        "search_similar_chunks",
        AsyncMock(
            return_value=[
                {
                    "score": 0.8,
                    "document_id": 99,
                    "page_number": 1,
                    "chunk_index": 0,
                    "chunk_text": "Fragment",
                }
            ]
        ),
    )
    db_result = MagicMock()
    db_result.all.return_value = []
    override_get_db.execute.return_value = db_result

    response = client.post("/search", json={"query": "pytanie"})

    assert response.status_code == 500
    assert "bez odpowiadających dokumentów" in response.json()["detail"]


def test_upload_invalid_file_type():
    """Test sprawdza, czy serwer odrzuca pliki, które nie są PDF-ami."""
    # Wymulacja wysłania zwykłego pliku tekstowego (.txt)
    files = {"file": ("zly_plik.txt", b"To jest tylko tekst", "text/plain")}
    response = client.post("/upload", files=files)

    # Czy serwer odpowiedział kodem 400 i rzucił naszym błędem
    assert response.status_code == 400
    assert response.json()["detail"] == "Plik musi być w formacie PDF"
