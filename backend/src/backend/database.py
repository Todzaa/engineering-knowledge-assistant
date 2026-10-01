import os

from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import declarative_base

# Pobieramy URL z docker-compose.yml (z fallbackiem do localhosta dla testów)
DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql+asyncpg://admin:admin123@localhost:5432/engineering_ai"
)

# Tworzymy asynchroniczny silnik
engine = create_async_engine(DATABASE_URL, echo=True)

# Fabryka sesji do komunikacji z bazą
AsyncSessionLocal = async_sessionmaker(engine, expire_on_commit=False)

# Baza dla wszystkich naszych modeli (tabel)
Base = declarative_base()


# Zależność (Dependency) dla FastAPI, żeby wstrzykiwać sesję do endpointów
async def get_db():
    async with AsyncSessionLocal() as session:
        yield session
