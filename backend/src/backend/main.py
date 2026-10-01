from contextlib import asynccontextmanager
from pathlib import Path  # Dodane do ścieżek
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
    db: AsyncSession = Depends(get_db),  # <-- WSTRZYKNIĘCIE BAZY DANYCH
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

        # Zabezpieczenie przed atakiem Path Traversal
        safe_filename = Path(file.filename).name
        file_path = UPLOAD_DIR / safe_filename

        # Zapis bajtów do fizycznego pliku
        with open(file_path, "wb") as f:  # noqa: ASYNC230
            f.write(file_content)

        # Otwarcie pliku w PyMuPDF
        with fitz.open(stream=file_content, filetype="pdf") as pdf_document:
            extracted_text = ""
            for page_num in range(pdf_document.page_count):
                page = pdf_document.load_page(page_num)
                extracted_text += page.get_text()

            total_pages = pdf_document.page_count

        # <-- ZAPIS DO BAZY DANYCH POSTGRESQL -->
        new_document = Document(filename=safe_filename, page_count=total_pages)
        db.add(new_document)
        await db.commit()
        await db.refresh(new_document)  # Odświeżamy, żeby uzyskać nadane w bazie ID

        # Zwrócony wynik
        return {
            "id": new_document.id,
            "filename": new_document.filename,
            "pages": new_document.page_count,
            "upload_date": new_document.upload_date,
            "total_characters": len(extracted_text),
            "text_preview": extracted_text[:500] + "..."
            if len(extracted_text) > 500
            else extracted_text,
        }

    except Exception as e:  # noqa: BLE001
        raise HTTPException(
            status_code=500, detail=f"Błąd podczas przetwarzania pliku: {e!s}"
        )


@app.get("/documents")
async def get_documents(db: AsyncSession = Depends(get_db)):
    """Pobiera listę wszystkich wgranych dokumentów z bazy danych."""
    query = select(Document).order_by(Document.upload_date.desc())
    result = await db.execute(query)
    return result.scalars().all()
