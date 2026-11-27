import pymupdf as fitz
import pytest

from backend.services.text_processing import chunk_text, extract_pages_from_pdf


def test_chunking_metadata_and_structure():
    pages = [{"page_number": 1, "text": "A B C"}]
    chunks = chunk_text(pages, document_id=42, chunk_size=5, overlap=0)

    assert len(chunks) > 0
    # Weryfikacja struktury
    assert chunks[0]["document_id"] == 42
    assert chunks[0]["page_number"] == 1
    assert chunks[0]["chunk_index"] == 0
    assert "chunk_text" in chunks[0]


def test_actual_overlap_is_present():
    # Testujemy zachowanie "zakładki". Skoro chunk=9 i overlap=4,
    # część pierwszego chunka musi znaleźć się na początku drugiego.
    pages = [{"page_number": 1, "text": "AAAA BBBB CCCC DDDD"}]
    chunks = chunk_text(pages, document_id=1, chunk_size=9, overlap=4)

    assert len(chunks) >= 2
    assert chunks[0]["chunk_text"] == "AAAA BBBB"
    assert chunks[1]["chunk_text"] == "BBBB CCCC"
    assert "BBBB" in chunks[0]["chunk_text"]
    assert "BBBB" in chunks[1]["chunk_text"]


def test_empty_page_is_ignored():
    pages = [{"page_number": 1, "text": "   \n  "}, {"page_number": 2, "text": "Tekst"}]
    chunks = chunk_text(pages, document_id=1, chunk_size=10, overlap=0)

    assert len(chunks) == 1
    assert chunks[0]["page_number"] == 2


def test_short_page_produces_single_chunk_when_overlap_exceeds_text_length():
    pages = [{"page_number": 1, "text": "Short page"}]

    chunks = chunk_text(pages, document_id=1, chunk_size=500, overlap=50)

    assert len(chunks) == 1
    assert chunks[0]["chunk_text"] == "Short page"


def test_chunk_index_is_global_across_pages():
    pages = [
        {"page_number": 1, "text": "Strona pierwsza"},
        {"page_number": 2, "text": "Strona druga"},
    ]

    chunks = chunk_text(pages, document_id=1, chunk_size=100, overlap=0)

    assert [chunk["chunk_index"] for chunk in chunks] == list(range(len(chunks)))
    assert [chunk["page_number"] for chunk in chunks] == [1, 2]


def test_chunking_respects_newline_boundaries():
    pages = [{"page_number": 1, "text": "AAAA\nBBBB CCCC"}]

    chunks = chunk_text(pages, document_id=1, chunk_size=5, overlap=0)

    assert chunks[0]["chunk_text"] == "AAAA"
    assert chunks[1]["chunk_text"] == "BBBB"
    assert chunks[2]["chunk_text"] == "CCCC"
    assert all("\n" not in chunk["chunk_text"] for chunk in chunks)


def test_extract_pages_from_pdf_preserves_page_numbers_and_text():
    document = fitz.open()
    first_page = document.new_page()
    first_page.insert_text((50, 50), "Tekst pierwszej strony")
    second_page = document.new_page()
    second_page.insert_text((50, 50), "Tekst drugiej strony")
    pdf_bytes = document.write()
    document.close()

    pages = extract_pages_from_pdf(pdf_bytes)

    assert [page["page_number"] for page in pages] == [1, 2]
    assert "Tekst pierwszej strony" in pages[0]["text"]
    assert "Tekst drugiej strony" in pages[1]["text"]


def test_long_word_without_spaces():
    # Bardzo długie słowo nie posiada spacji. Algorytm musi je uciąć zgodnie z limitami.
    long_word = "A" * 100
    pages = [{"page_number": 1, "text": long_word}]
    chunks = chunk_text(pages, document_id=1, chunk_size=30, overlap=5)

    assert len(chunks[0]["chunk_text"]) == 30
    assert chunks[0]["chunk_text"] == "A" * 30


def test_validation_errors():
    pages = [{"page_number": 1, "text": "Test"}]

    # chunk_size <= 0
    with pytest.raises(ValueError, match="chunk_size"):
        chunk_text(pages, document_id=1, chunk_size=0, overlap=0)

    # overlap >= chunk_size
    with pytest.raises(ValueError, match="overlap musi być mniejszy"):
        chunk_text(pages, document_id=1, chunk_size=10, overlap=10)

    # overlap < 0
    with pytest.raises(ValueError, match="ujemny"):
        chunk_text(pages, document_id=1, chunk_size=10, overlap=-5)
