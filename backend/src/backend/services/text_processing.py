import pymupdf as fitz


def extract_pages_from_pdf(file_content: bytes) -> list[dict]:
    """Ekstrahuje tekst z pliku PDF, zachowując numerację stron."""
    extracted_pages = []
    with fitz.open(stream=file_content, filetype="pdf") as pdf_document:
        for page_num in range(pdf_document.page_count):
            page = pdf_document.load_page(page_num)
            extracted_pages.append(
                {"page_number": page_num + 1, "text": page.get_text()}
            )
    return extracted_pages


def chunk_text(
    pages: list[dict], document_id: int, chunk_size: int = 500, overlap: int = 50
) -> list[dict]:
    """
    Dzieli tekst na fragmenty, dbając o granice słów.
    Waliduje parametry wejściowe, ignoruje puste strony i radzi sobie z ekstremalnie długimi słowami.
    """
    if chunk_size <= 0:
        raise ValueError("Parametr chunk_size musi być większy od 0.")
    if overlap < 0:
        raise ValueError("Parametr overlap nie może być ujemny.")
    if overlap >= chunk_size:
        raise ValueError("Parametr overlap musi być mniejszy niż chunk_size.")

    chunks = []
    chunk_index = 0

    for page in pages:
        text = page["text"]
        page_num = page["page_number"]

        if not text.strip():
            continue

        start = 0
        text_length = len(text)

        while start < text_length:
            end = min(start + chunk_size, text_length)

            # Cofamy granicę tylko wtedy, gdy limit wypada w środku słowa.
            if end < text_length and not text[end].isspace():
                separator = end - 1
                while separator > start and not text[separator].isspace():
                    separator -= 1
                if separator > start:
                    end = separator

            chunk_text_content = text[start:end].strip()

            if chunk_text_content:
                chunks.append(
                    {
                        "document_id": document_id,
                        "page_number": page_num,
                        "chunk_index": chunk_index,
                        "chunk_text": chunk_text_content,
                    }
                )
                chunk_index += 1

            if end == text_length:
                break

            # Zachowujemy overlap, ale nie zaczynamy kolejnego chunka w środku słowa.
            next_start = max(start + 1, end - overlap)
            candidate_start = next_start
            if next_start < end:
                while next_start > start and not text[next_start - 1].isspace():
                    next_start -= 1
                if next_start == start:
                    next_start = candidate_start
            start = next_start

    return chunks
