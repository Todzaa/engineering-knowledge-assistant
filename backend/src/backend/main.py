from pathlib import Path  # Dodane do ścieżek
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import pymupdf as fitz

app = FastAPI(title="Engineering Knowledge Assistant API")

# Komunikacjafrontendem (port 5173)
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
async def upload_pdf(file: Annotated[UploadFile, File(...)]):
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

        # Zwrócony wynik
        return {
            "filename": file.filename,
            "pages": total_pages,
            "total_characters": len(extracted_text),
            "text_preview": extracted_text[:500] + "..."
            if len(extracted_text) > 500
            else extracted_text,
        }

    except Exception as e:  # noqa: BLE001
        raise HTTPException(
            status_code=500, detail=f"Błąd podczas przetwarzania pliku: {e!s}"
        )
