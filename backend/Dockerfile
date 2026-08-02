# /backend/Dockerfile
FROM python:3.12-slim

# Pobieramy najnowszą wersję narzędzia uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Kopiujemy pliki konfiguracyjne środowiska
COPY pyproject.toml uv.lock ./

# Instalujemy TYLKO zależności, ignorując kod samego projektu
RUN uv sync --no-install-project --frozen --no-cache

# Kopiujemy resztę kodu
COPY . .

EXPOSE 8000

# Uruchamiamy serwer FastAPI za pomocą uvicorn przez uv
CMD ["uv", "run", "uvicorn", "src.backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
