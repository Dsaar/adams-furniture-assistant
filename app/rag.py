"""RAG pipeline: load store documents, chunk them, embed them, store and search them in Qdrant."""

import json
import sys

from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from app import config

from qdrant_client import QdrantClient


class NomicEmbeddings(OllamaEmbeddings):
    """nomic-embed-text expects a task prefix on every text; it retrieves noticeably better with them."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return super().embed_documents([f"search_document: {t}" for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return super().embed_query(f"search_query: {text}")


def get_embeddings() -> NomicEmbeddings:
    return NomicEmbeddings(model=config.EMBED_MODEL, base_url=config.OLLAMA_BASE_URL)


def load_markdown_chunks() -> list[Document]:
    """Split each document by its headings first, then split long sections into smaller pieces."""
    header_splitter = MarkdownHeaderTextSplitter([("#", "title"), ("##", "section")])
    size_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

    chunks = []
    for path in sorted(config.DOCS_DIR.glob("*.md")):
        for section in header_splitter.split_text(path.read_text(encoding="utf-8")):
            heading = " > ".join(section.metadata[k] for k in ("title", "section") if k in section.metadata)
            for piece in size_splitter.split_text(section.page_content):
                # Put the heading inside the chunk text so a chunk still makes sense on its own.
                chunks.append(Document(
                    page_content=f"{heading}\n{piece}",
                    metadata={"source": path.name, "heading": heading},
                ))
    return chunks


def load_product_documents() -> list[Document]:
    """One document per product. Price and stock are left out on purpose: they change,
    so the agent reads them live from the inventory with a tool instead."""
    products = json.loads(config.INVENTORY_FILE.read_text(encoding="utf-8"))
    return [
        Document(
            page_content=(
                f"Product: {p['name']} (SKU {p['sku']})\n"
                f"Category: {p['category']}\n"
                f"Colors: {', '.join(p['colors'])}\n"
                f"Materials: {p['materials']}\n"
                f"Dimensions (cm): {p['dimensions_cm']}\n"
                f"Description: {p['description']}"
            ),
            metadata={"source": "inventory.json", "heading": p["name"], "sku": p["sku"]},
        )
        for p in products
    ]


def ingest() -> int:
    """Rebuild the Qdrant collection from scratch. Returns the number of chunks stored."""
    chunks = load_markdown_chunks() + load_product_documents()
    QdrantVectorStore.from_documents(
        chunks,
        get_embeddings(),
        url=config.QDRANT_URL,
        collection_name=config.QDRANT_COLLECTION,
        force_recreate=True,
    )
    return len(chunks)


def collection_exists() -> bool:
    return QdrantClient(url=config.QDRANT_URL).collection_exists(config.QDRANT_COLLECTION)

def get_vector_store() -> QdrantVectorStore:
    return QdrantVectorStore.from_existing_collection(
        collection_name=config.QDRANT_COLLECTION,
        embedding=get_embeddings(),
        url=config.QDRANT_URL,
    )


def search(query: str, k: int = 4, threshold: float | None = None) -> list[tuple[Document, float]]:
    """Return up to k chunks with a similarity score at or above the threshold.
    An empty list means the knowledge base has nothing relevant."""
    if threshold is None:
        threshold = config.SCORE_THRESHOLD
    return get_vector_store().similarity_search_with_score(query, k=k, score_threshold=threshold)


if __name__ == "__main__":
    # python -m app.rag ingest
    # python -m app.rag search "your question"
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "ingest":
        print(f"Stored {ingest()} chunks in '{config.QDRANT_COLLECTION}'.")
    elif command == "search" and len(sys.argv) > 2:
        # threshold=0 shows every score, so you can see where relevant and irrelevant results fall.
        for doc, score in search(sys.argv[2], threshold=0):
            mark = "PASS" if score >= config.SCORE_THRESHOLD else "    "
            print(f"{mark} {score:.3f}  [{doc.metadata['source']}] {doc.metadata['heading']}")
    else:
        print('Usage: python -m app.rag ingest | python -m app.rag search "question"')