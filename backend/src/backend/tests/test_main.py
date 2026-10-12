from unittest.mock import AsyncMock, MagicMock

import pymupdf as fitz  # PyMuPDF
from fastapi.testclient import TestClient

from backend.database import get_db
from backend.main import app


async def override_get_db():
    # Hybrydowa atrapa: podstawa jest synchroniczna (dla db.add),
    # ale wybrane metody są asynchroniczne (dla await db.commit / db.refresh)
    mock_session = MagicMock()
    mock_session.commit = AsyncMock()
    mock_session.refresh = AsyncMock()
    yield mock_session


app.dependency_overrides[get_db] = override_get_db

client = TestClient(app)


def test_health_check():
    """Test sprawdza, czy API w ogóle żyje."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "message": "Backend działa!"}


def test_upload_pdf_success():
    """Test sprawdza ścieżkę sukcesu (wgrywanie poprawnego pliku PDF)."""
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


def test_upload_invalid_file_type():
    """Test sprawdza, czy serwer odrzuca pliki, które nie są PDF-ami."""
    # Wymulacja wysłania zwykłego pliku tekstowego (.txt)
    files = {"file": ("zly_plik.txt", b"To jest tylko tekst", "text/plain")}
    response = client.post("/upload", files=files)

    # Czy serwer odpowiedział kodem 400 i rzucił naszym błędem
    assert response.status_code == 400
    assert response.json()["detail"] == "Plik musi być w formacie PDF"
