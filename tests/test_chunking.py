import asyncio
import logging
from pathlib import Path

import pytest
from langchain_core.documents import Document

from src.data_ingestion.chunking import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, TextChunker
from src.data_ingestion.text import TextLoader


def test_default_config_is_600_and_100() -> None:
    chunker = TextChunker()
    assert DEFAULT_CHUNK_SIZE == 600
    assert DEFAULT_CHUNK_OVERLAP == 100
    assert chunker.chunk_size == 600
    assert chunker.chunk_overlap == 100


def test_split_text_paragraph_and_overlap_bounds() -> None:
    paragraphs = [f"Paragraph {i}: " + ("word " * 35).strip() for i in range(6)]
    text = "\n\n".join(paragraphs)

    chunks = TextChunker().split_text(text)

    assert len(chunks) > 1
    assert all(0 < len(c) <= 600 for c in chunks)
    # Consecutive paragraph chunks share overlapping text from prior chunk
    for prev, curr in zip(chunks, chunks[1:]):
        tail = prev.split("\n\n")[-1]
        if len(tail) <= 100:
            assert curr.startswith(tail)


def test_split_text_char_fallback_exact_overlap() -> None:
    # Mix distinct characters so overlap slice content is verifiable
    text = "".join(chr(65 + (i // 50) % 26) for i in range(1350))
    chunks = TextChunker(chunk_size=600, chunk_overlap=100).split_text(text)

    assert [len(c) for c in chunks] == [600, 600, 350]
    assert chunks[0][-100:] == chunks[1][:100]
    assert chunks[1][-100:] == chunks[2][:100]


def test_split_text_zero_overlap_and_empty_input(caplog: pytest.LogCaptureFixture) -> None:
    text = "x" * 1250
    chunks = TextChunker(chunk_size=600, chunk_overlap=0).split_text(text)
    assert [len(c) for c in chunks] == [600, 600, 50]

    with caplog.at_level(logging.WARNING, logger="src.data_ingestion.chunking"):
        assert TextChunker().split_text("   \r\n\t ") == []
    assert "Skipping empty" in caplog.text


def test_split_documents_preserves_metadata_and_works_with_loaders(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    text_file = tmp_path / "rag.txt"
    text_file.write_text(("Alpha beta gamma delta. " * 60).strip(), encoding="utf-8")

    chunker = TextChunker()
    docs = TextLoader(text_file).load_and_split(chunker)
    assert len(docs) >= 2
    assert all(len(d.page_content) <= 600 for d in docs)
    assert [d.metadata["chunk_index"] for d in docs] == list(range(len(docs)))
    assert all(d.metadata["total_chunks"] == len(docs) for d in docs)
    assert all(d.metadata["source"] == str(text_file) for d in docs)

    # Ensure lazy iterators work and original doc metadata is not mutated
    original = Document(page_content="Short text", metadata={"source": "mem"})
    empty_doc = Document(page_content="   ", metadata={"source": "blank"})

    with caplog.at_level(logging.INFO, logger="src.data_ingestion.chunking"):
        out = chunker.split_documents(iter([original, empty_doc]))

    assert len(out) == 1
    assert original.metadata == {"source": "mem"}
    assert out[0].metadata == {"source": "mem", "chunk_index": 0, "total_chunks": 1}
    assert "Skipping document with no chunkable content: blank" in caplog.text
    assert "Chunked 2 documents into 1 chunks" in caplog.text


def test_transform_and_atransform_documents() -> None:
    chunker = TextChunker()
    docs = [Document(page_content="Hello RAG chunking", metadata={"source": "a"})]

    sync_out = chunker.transform_documents(docs)
    async_out = asyncio.run(chunker.atransform_documents(docs))

    assert sync_out == async_out
    assert len(sync_out) == 1


@pytest.mark.parametrize(
    ("kwargs", "exc_type"),
    [
        ({"chunk_size": 0}, ValueError),
        ({"chunk_size": -10}, ValueError),
        ({"chunk_size": True}, TypeError),
        ({"chunk_size": "600"}, TypeError),
        ({"chunk_overlap": -1}, ValueError),
        ({"chunk_overlap": 600}, ValueError),
        ({"chunk_overlap": 700}, ValueError),
        ({"chunk_overlap": False}, TypeError),
        ({"separators": []}, ValueError),
        ({"separators": "abc"}, ValueError),
        ({"separators": ["\n", 123]}, TypeError),
    ],
)
def test_invalid_init_raises_and_logs(
    kwargs: dict[str, object], exc_type: type[Exception], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.ERROR, logger="src.data_ingestion.chunking"):
        with pytest.raises(exc_type):
            TextChunker(**kwargs)  # type: ignore[arg-type]
    assert caplog.records


def test_invalid_runtime_inputs_raise_and_logs(caplog: pytest.LogCaptureFixture) -> None:
    chunker = TextChunker()

    with caplog.at_level(logging.ERROR, logger="src.data_ingestion.chunking"):
        with pytest.raises(TypeError):
            chunker.split_text(123)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            chunker.split_documents(Document(page_content="x"))  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            chunker.split_documents("not-docs")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            chunker.split_documents(["not-a-document"])  # type: ignore[list-item]

    assert len(caplog.records) == 4
