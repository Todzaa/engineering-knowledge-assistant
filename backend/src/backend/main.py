import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import pymupdf as fitz
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.database import Base, engine, get_db
from backend.models import Document


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Tworzymy tabele w bazie danych przy starcie serwera
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield


app = FastAPI(title="Engineering Knowledge Assistant API", lifespan=lifespan)

# Komunikacja z frontendem (port 5173)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@app.get("/health")
async def health_check():
    return {"status": "ok", "message": "Backend działa!"}


@app.post("/upload")
async def upload_pdf(
    file: Annotated[UploadFile, File(...)],
    db: AsyncSession = Depends(get_db),  # noqa: B008
):
    # Czy PDF
    if file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="Plik musi być w formacie PDF")

    # Walidacja rozmiaru (limit 20 MB)
    MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB w bajtach
    if file.size and file.size > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Plik jest za duży. Maksymalny dopuszczalny rozmiar to 20 MB.",
        )

    try:
        # Wczytanie pliku do pamięci
        file_content = await file.read()

        # Zabezpieczenie przed nadpisywaniem plików i Path Traversal
        original_filename = Path(file.filename).name
        unique_id = uuid.uuid4().hex[:8]  # Krótki, unikalny identyfikator
        safe_filename = f"{unique_id}_{original_filename}"
        file_path = UPLOAD_DIR / safe_filename

        # Zapis bajtów do fizycznego pliku na dysku (w kontenerze)
        with open(file_path, "wb") as f:  # noqa: ASYNC230
            f.write(file_content)

        # Ekstrakcja tekstu z zachowaniem struktury stron
        extracted_pages = []
        with fitz.open(stream=file_content, filetype="pdf") as pdf_document:
            for page_num in range(pdf_document.page_count):
                page = pdf_document.load_page(page_num)
                extracted_pages.append(
                    {
                        "page_number": page_num + 1,  # Zaczynamy od strony 1, a nie 0
                        "text": page.get_text(),
                    }
                )

            total_pages = pdf_document.page_count

        # Obliczanie metadanych na potrzeby odpowiedzi dla frontendu
        total_characters = sum(len(p["text"]) for p in extracted_pages)
        first_page_text = extracted_pages[0]["text"] if extracted_pages else ""
        text_preview = (
            first_page_text[:500] + "..."
            if len(first_page_text) > 500
            else first_page_text
        )

        # <-- ZAPIS DO BAZY DANYCH POSTGRESQL -->
        # Zapisujemy oryginalną nazwę, żeby interfejs użytkownika w React wyglądał czysto
        new_document = Document(filename=original_filename, page_count=total_pages)
        db.add(new_document)
        await db.commit()
        await db.refresh(new_document)

        # Zwrócony wynik
        return {
            "id": new_document.id,
            "filename": new_document.filename,
            "pages": new_document.page_count,
            "upload_date": new_document.upload_date,
            "total_characters": total_characters,
            "text_preview": text_preview,
        }

    except Exception as e:  # noqa: BLE001
        raise HTTPException(
            status_code=500, detail=f"Błąd podczas przetwarzania pliku: {e!s}"
        )


@app.get("/documents")
async def get_documents(db: AsyncSession = Depends(get_db)):  # noqa: B008
    """Pobiera listę wszystkich wgranych dokumentów z bazy danych."""
    query = select(Document).order_by(Document.upload_date.desc())
    result = await db.execute(query)
    return result.scalars().all()
