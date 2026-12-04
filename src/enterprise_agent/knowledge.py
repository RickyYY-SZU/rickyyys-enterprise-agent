from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models

from .config import Settings
from .embeddings import Embedder
from .rerankers import build_reranker
from .retrieval import bm25, rrf, valid_on


@dataclass(slots=True)
class RetrievedChunk:
    id: str
    title: str
    source: str
    content: str
    score: float
    tags: list[str] = field(default_factory=list)
    document_id: str = ""
    chunk_index: int = 0
    version: str = "1"
    valid_from: str | None = None
    valid_to: str | None = None


def chunk_text(text: str, chunk_size: int = 520, overlap: int = 80) -> list[str]:
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []
    if chunk_size <= overlap or overlap < 0:
        raise ValueError("chunk_size must be greater than overlap")

    chunks: list[str] = []
    start = 0
    soft_boundaries = "\n。！？.!?；;"
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary_start = start + chunk_size // 2
            boundary = max(text.rfind(char, boundary_start, end) for char in soft_boundaries)
            if boundary > start:
                end = boundary + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


class KnowledgeBase:
    def __init__(
        self,
        settings: Settings,
        embedder: Embedder,
        client: QdrantClient | None = None,
    ) -> None:
        self.settings = settings
        self.reranker = build_reranker(settings)
        # Same dimension does not imply same embedding space. Never delete existing data.
        import hashlib

        identity = f"{settings.embedding_provider}:{settings.embedding_model}:{embedder.dimension}"
        self.collection = f"{settings.qdrant_collection}_unified_{hashlib.sha256(identity.encode()).hexdigest()[:10]}"
        self.embedder = embedder
        self.client = client or QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            timeout=10,
        )

    def connect(self, retries: int = 20, delay_seconds: float = 1.0) -> None:
        last_error: Exception | None = None
        for _ in range(retries):
            try:
                self.client.get_collections()
                return
            except Exception as exc:  # pragma: no cover - depends on external service
                last_error = exc
                time.sleep(delay_seconds)
        raise RuntimeError(
            f"Unable to connect to Qdrant at {self.settings.qdrant_url}"
        ) from last_error

    def ensure_collection(self) -> None:
        name = self.collection
        if self.client.collection_exists(name):
            info = self.client.get_collection(name)
            vectors = info.config.params.vectors
            existing_size = getattr(vectors, "size", None)
            if existing_size != self.embedder.dimension:
                raise ValueError(
                    "Collection dimension mismatch; configure a new collection and reindex"
                )
        if not self.client.collection_exists(name):
            self.client.create_collection(
                collection_name=name,
                vectors_config=models.VectorParams(
                    size=self.embedder.dimension,
                    distance=models.Distance.COSINE,
                ),
            )

    def bootstrap(self) -> int:
        self.ensure_collection()
        count = self.client.count(self.collection, exact=True).count
        if count or not self.settings.auto_seed:
            return 0
        path = self.settings.seed_documents_path
        if not path.exists():
            return 0
        documents = json.loads(path.read_text(encoding="utf-8"))
        indexed = 0
        for document in documents:
            self.ingest(
                title=document["title"],
                content=document["content"],
                source=document["source"],
                tags=document.get("tags", ["seed"]),
                version=document.get("version", "1"),
                valid_from=document.get("valid_from"),
                valid_to=document.get("valid_to"),
            )
            indexed += 1
        return indexed

    def ingest(
        self,
        title: str,
        content: str,
        source: str,
        tags: list[str] | None = None,
        version: str = "1",
        valid_from: date | str | None = None,
        valid_to: date | str | None = None,
    ) -> dict[str, Any]:
        tags = tags or []
        valid_from = date.fromisoformat(str(valid_from)).isoformat() if valid_from else None
        valid_to = date.fromisoformat(str(valid_to)).isoformat() if valid_to else None
        if valid_from and valid_to and valid_from >= valid_to:
            raise ValueError("valid_from must precede valid_to")
        chunks = chunk_text(content)
        if not chunks:
            raise ValueError("Document content is empty")
        document_id = str(
            uuid.uuid5(uuid.NAMESPACE_URL, f"{self.collection}:{source}:{title}:{version}")
        )
        vectors = self.embedder.embed_documents(chunks)
        created_at = datetime.now(UTC).isoformat()
        points = []
        for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True)):
            point_id = str(uuid.uuid5(uuid.UUID(document_id), str(index)))
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={
                        "document_id": document_id,
                        "chunk_index": index,
                        "title": title,
                        "source": source,
                        "tags": tags,
                        "content": chunk,
                        "created_at": created_at,
                        "version": version,
                        "valid_from": valid_from,
                        "valid_to": valid_to,
                    },
                )
            )
        self.client.upsert(
            collection_name=self.collection,
            points=points,
            wait=True,
        )
        # Remove stale trailing chunks only after successful upsert.
        self.client.delete(
            collection_name=self.collection,
            points_selector=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id", match=models.MatchValue(value=document_id)
                    ),
                    models.FieldCondition(key="chunk_index", range=models.Range(gte=len(chunks))),
                ]
            ),
            wait=True,
        )
        return {
            "document_id": document_id,
            "title": title,
            "source": source,
            "tags": tags,
            "chunks": len(chunks),
            "created_at": created_at,
            "version": version,
            "valid_from": valid_from,
            "valid_to": valid_to,
        }

    def _records(self):
        # Paginated full scan for the small benchmark; production should use indexed sparse vectors.
        offset = None
        while True:
            records, offset = self.client.scroll(
                collection_name=self.collection,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            yield from records
            if offset is None:
                break

    def search(self, query: str, limit: int = 4, as_of: date | None = None) -> list[RetrievedChunk]:
        if not query.strip():
            return []
        when = as_of or date.today()
        payloads = {
            str(p.id): p.payload or {} for p in self._records() if valid_on(p.payload or {}, when)
        }
        if not payloads:
            return []
        # Filter before dense retrieval to avoid expired documents crowding out valid ones.
        # HasId filter is acceptable for this demo-sized corpus.
        dense = self.client.query_points(
            collection_name=self.collection,
            query=self.embedder.embed_query(query),
            query_filter=models.Filter(must=[models.HasIdCondition(has_id=list(payloads))]),
            limit=min(40, len(payloads)),
            with_payload=False,
        ).points
        scores = {str(p.id): float(p.score) for p in dense}
        lexical = bm25(
            query,
            {key: f"{p.get('title', '')} {p.get('content', '')}" for key, p in payloads.items()},
        )[:40]
        ranked = rrf([[str(p.id) for p in dense], lexical])[: max(20, limit)]
        # Preserve a meaningful relevance score, not an uncalibrated RRF score.
        from .retrieval import terms

        qt = set(terms(query))
        quality = {}
        for key in ranked:
            text = f"{payloads[key].get('title', '')} {payloads[key].get('content', '')}"
            quality[key] = max(scores.get(key, 0.0), len(qt & set(terms(text))) / max(1, len(qt)))
        if self.reranker and ranked:
            values = self.reranker.score(
                query, [str(payloads[key].get("content", "")) for key in ranked]
            )
            quality.update(zip(ranked, values, strict=True))
            ranked.sort(key=lambda key: -quality[key])
        return [
            RetrievedChunk(
                id=key,
                title=str(payloads[key].get("title", "Untitled")),
                source=str(payloads[key].get("source", "")),
                content=str(payloads[key].get("content", "")),
                score=round(quality[key], 4),
                tags=list(payloads[key].get("tags", [])),
                document_id=str(payloads[key].get("document_id", "")),
                chunk_index=int(payloads[key].get("chunk_index", 0)),
                version=str(payloads[key].get("version", "1")),
                valid_from=payloads[key].get("valid_from"),
                valid_to=payloads[key].get("valid_to"),
            )
            for key in ranked[:limit]
        ]

    def list_documents(self) -> list[dict[str, Any]]:
        records = self._records()
        documents: dict[str, dict[str, Any]] = {}
        for point in records:
            payload = point.payload or {}
            document_id = str(payload.get("document_id", point.id))
            current = documents.setdefault(
                document_id,
                {
                    "document_id": document_id,
                    "title": payload.get("title", "Untitled"),
                    "source": payload.get("source", ""),
                    "tags": payload.get("tags", []),
                    "chunks": 0,
                    "created_at": payload.get("created_at", ""),
                    "version": payload.get("version", "1"),
                    "valid_from": payload.get("valid_from"),
                    "valid_to": payload.get("valid_to"),
                },
            )
            current["chunks"] += 1
        return sorted(documents.values(), key=lambda item: item["created_at"], reverse=True)

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count

    @staticmethod
    def serialize_chunk(chunk: RetrievedChunk) -> dict[str, Any]:
        return asdict(chunk)


def read_text_file(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Unsupported text encoding; please upload UTF-8 or GB18030 text")
