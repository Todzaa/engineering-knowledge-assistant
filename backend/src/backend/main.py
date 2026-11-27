import asyncio
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.database import Base, engine, get_db
from backend.models import Document
from backend.services.embeddings import embed_documents, embed_query
from backend.services.text_processing import chunk_text, extract_pages_from_pdf
from backend.services.vector_store import (
    create_qdrant_client,
    delete_chunks,
    ensure_collection,
    search_similar_chunks,
    upsert_chunks,
)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, description="Pytanie lub fraza techniczna")
    limit: int = Field(
        default=5, ge=1, le=20, description="Liczba zwracanych fragmentów"
    )
    document_id: int | None = Field(
        default=None, ge=1, description="Opcjonalne ID dokumentu"
    )


class SearchResultItem(BaseModel):
    score: float
    document_id: int
    filename: str
    page_number: int
    chunk_index: int
    chunk_text: str


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResultItem]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Tworzymy tabele w bazie danych przy starcie serwera
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    qdrant_client = create_qdrant_client()
    try:
        await ensure_collection(qdrant_client)
        app.state.qdrant_client = qdrant_client
        yield
    finally:
        await qdrant_client.close()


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
    request: Request,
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

    qdrant_client = request.app.state.qdrant_client
    qdrant_write_succeeded = False
    chunks = []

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

        # Ekstrakcja tekstu przez serwis text_processing
        extracted_pages = extract_pages_from_pdf(file_content)
        total_pages = len(extracted_pages)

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
        await db.flush()
        await db.refresh(new_document)

        chunks = chunk_text(
            pages=extracted_pages,
            document_id=new_document.id,
            chunk_size=500,
            overlap=50,
        )
        texts_to_embed = [chunk["chunk_text"] for chunk in chunks]
        embeddings = await asyncio.to_thread(embed_documents, texts_to_embed)

        await upsert_chunks(qdrant_client, chunks, embeddings)
        qdrant_write_succeeded = bool(chunks)
        await db.commit()

        # Zwrócony wynik
        return {
            "id": new_document.id,
            "filename": new_document.filename,
            "pages": new_document.page_count,
            "upload_date": new_document.upload_date,
            "total_characters": total_characters,
            "chunks_indexed": len(chunks),
            "text_preview": text_preview,
        }

    except Exception as e:  # noqa: BLE001
        await db.rollback()
        if qdrant_write_succeeded:
            try:
                await delete_chunks(qdrant_client, chunks)
            except Exception as cleanup_error:  # noqa: BLE001
                raise HTTPException(
                    status_code=500,
                    detail=(
                        f"Błąd podczas przetwarzania pliku: {e!s}. "
                        f"Nie udało się wycofać zapisu w Qdrancie: "
                        f"{cleanup_error!s}"
                    ),
                ) from e
        raise HTTPException(
            status_code=500, detail=f"Błąd podczas przetwarzania pliku: {e!s}"
        )


@app.get("/documents")
async def get_documents(db: AsyncSession = Depends(get_db)):  # noqa: B008
    """Pobiera listę wszystkich wgranych dokumentów z bazy danych."""
    query = select(Document).order_by(Document.upload_date.desc())
    result = await db.execute(query)
    return result.scalars().all()


@app.post("/search", response_model=SearchResponse)
async def search_documents(
    payload: SearchRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),  # noqa: B008
):
    clean_query = payload.query.strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="Zapytanie nie może być puste.")

    query_vector = await asyncio.to_thread(embed_query, clean_query)
    matches = await search_similar_chunks(
        client=request.app.state.qdrant_client,
        query_vector=query_vector,
        limit=payload.limit,
        document_id=payload.document_id,
    )
    if not matches:
        return SearchResponse(query=clean_query, results=[])

    document_ids = {match["document_id"] for match in matches}
    statement = select(Document.id, Document.filename).where(
        Document.id.in_(document_ids)
    )
    db_result = await db.execute(statement)
    filenames_by_id = dict(db_result.all())

    if missing_ids := document_ids.difference(filenames_by_id):
        raise HTTPException(
            status_code=500,
            detail=(
                "Qdrant zwrócił fragmenty bez odpowiadających dokumentów "
                f"w PostgreSQL: {sorted(missing_ids)}."
            ),
        )

    results = [
        SearchResultItem(
            score=match["score"],
            document_id=match["document_id"],
            filename=filenames_by_id[match["document_id"]],
            page_number=match["page_number"],
            chunk_index=match["chunk_index"],
            chunk_text=match["chunk_text"],
        )
        for match in matches
    ]
    return SearchResponse(query=clean_query, results=results)
