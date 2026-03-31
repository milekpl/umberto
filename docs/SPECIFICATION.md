# Umberto - Technical Specification

## ⚠️ GUI Design Principle

**Settings dialog should NEVER require restart.** All settings changes should apply immediately without closing or restarting the app.

---

## ⚠️ CRITICAL: Architecture Change

**Qdrant is used for PERSISTENT vector storage.** Embeddings are computed ONCE during indexing and stored in Qdrant. Searches query the stored embeddings - NO re-embedding during search.

**BM-25 provides keyword search** for hybrid retrieval combining semantic + keyword results.

---

## 1. Overview

### 1.1 Purpose
Umberto is a **GPU-accelerated semantic search** application with **persistent vector storage** using Qdrant and **keyword search** using BM-25.

### 1.2 Key Design Principle: ONCE-INDEX, MANY-SEARCH
```
┌─────────────────────────────────────────────────────────────┐
│                    INDEXING (One-time)                      │
│  ┌─────────┐    ┌─────────────┐    ┌──────────────────┐ │
│  │Document │───▶│ Text Extract│───▶│ Embed GPU (once)│ │
│  │  Files  │    │   (Tika)   │    │  Store in Qdrant │ │
│  └─────────┘    └─────────────┘    └──────────────────┘ │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    SEARCH (Many times)                      │
│  ┌─────────────┐    ┌──────────────────┐                   │
│  │Query Text   │───▶│ Query Qdrant     │                   │
│  │(re-embed)  │    │ Get results      │                   │
│  └─────────────┘    └──────────────────┘                   │
│                                                             │
│  ┌─────────────┐    ┌──────────────────┐                   │
│  │Query Text   │───▶│ BM-25 Keyword    │                   │
│  │(no embed)   │    │ Search            │                   │
│  └─────────────┘    └──────────────────┘                   │
│                                                             │
│  ┌──────────────────────────────────────────────────────┐   │
│  │         HYBRID MERGE (Semantic + Keyword)           │   │
│  │  Score = w₁·semantic + w₂·keyword                   │   │
│  └──────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

### 1.3 Why This Architecture?

| Approach | Embeddings | Storage | Search Speed |
|----------|-----------|---------|--------------|
| **OUR APPROACH** | Once at index time | Qdrant (persistent) | **<100ms** |
| Wrong approach | Every search | In-memory | Minutes per search |

**For 10,000 documents:**
- Embedding all documents: ~2-5 minutes (one-time)
- Each search: **<100ms** (query just 1 embedding)

---

## 2. System Architecture

### 2.1 High-Level Architecture
```
┌─────────────────────────────────────────────────────────────────┐
│                        UMBERTO APPLICATION                        │
├─────────────────────────────────────────────────────────────────┤
│  GUI (Streamlit)  │  CLI (Click)  │  REST API (FastAPI)            │
└────────────────┼───────────────┼────────────────────────────────┘
                 │               │
                 ▼               ▼
┌─────────────────────────────────────────────────────────────────┐
│                     SEARCH SERVICE LAYER                          │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │                   HybridSearchService                      │  │
│  │  - Combines Qdrant + BM-25 results                       │  │
│  │  - Weighted fusion: score = w₁·semantic + w₂·keyword       │  │
│  │  - Result deduplication                                   │  │
│  │  - Re-ranking                                            │  │
│  └───────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                 │               │
        ┌────────┴────────┐    ┌┴────────────┐
        ▼                 ▼    ▼             ▼
┌───────────────┐ ┌───────────────┐ ┌───────────────────┐
│ QDRANT        │ │    BM-25      │ │  DOCUMENT STORE   │
│ Vector Store  │ │   Keyword     │ │  (SQLite/JSON)    │
│               │ │   Search      │ │                   │
│ - Embeddings  │ │               │ │ - File metadata   │
│ - Persistent  │ │ - Pure Python │ │ - Chunk mapping   │
│ - Fast query  │ │ - In-memory   │ │ - Document info   │
└───────────────┘ └───────────────┘ └───────────────────┘
        │               │               │
        ▼               ▼               ▼
┌───────────────────────────────────────────────────────────────┐
│                    STORAGE LAYER                               │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐  │
│  │ Qdrant DB   │  │ BM25 Index  │  │ SQLite/JSON        │  │
│  │ (Vectors)   │  │ (Keyword)    │  │ (Metadata)         │  │
│  └─────────────┘  └─────────────┘  └─────────────────────┘  │
└───────────────────────────────────────────────────────────────┘
```

### 2.2 Data Flow

#### Indexing Flow (One-Time, Expensive)
```
1. User adds documents
2. Tika extracts text from: PDF, DOCX, EPUB, etc.
3. Text is chunked into ~512 token segments
4. GPU generates embeddings for each chunk (BAAI/bge-m3)
5. Embeddings + metadata stored in Qdrant
6. Keywords indexed in BM-25
7. Document metadata stored in SQLite

TIME: ~2-5 minutes for 10,000 documents
RESULT: All embeddings persisted
```

#### Search Flow (Fast, Repeated)
```
1. User enters query
2. Generate single embedding for query (GPU)
3. Query Qdrant → semantic scores (vector similarity)
4. Query BM-25 → keyword scores
5. Merge: score = w₁·semantic + w₂·keyword
6. Return top-K results with citations

TIME: <100ms for 10,000 documents
```

---

## 3. Core Components

### 3.1 QdrantManager (`qdrant_manager.py`)
**Purpose**: Persistent vector storage and retrieval

**Key Features**:
- Collection management (create, delete, exists)
- Point upsert with payloads (document ID, chunk text, metadata)
- Vector search with filters
- Batch operations for efficient indexing

**API Pattern** (from official docs):
```python
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance

# Create collection
client.create_collection(
    collection_name="documents",
    vectors_config=VectorParams(
        size=1024,  # BGE-m3 embedding dimension
        distance=Distance.COSINE
    )
)

# Upsert points (embeddings)
client.upsert(
    collection_name="documents",
    points=[
        PointStruct(
            id=1,
            vector=[0.1, 0.2, ...],  # 1024-dim embedding
            payload={
                "doc_id": "doc_123",
                "chunk_id": "chunk_1",
                "file_path": "/docs/report.pdf",
                "title": "Annual Report",
                "text": "Chunk text content...",
                "metadata": {"page": 5, "char_count": 1000}
            }
        )
    ]
)

# Search
results = client.query_points(
    collection_name="documents",
    query=[0.1, 0.2, ...],  # Query embedding
    limit=10,
    query_filter=Filter(
        must=[FieldCondition(key="doc_id", match=MatchValue(value="doc_123"))]
    )
)
```

### 3.2 BM25Search (`bm25_search.py`)
**Purpose**: Pure Python keyword search for hybrid retrieval

**Key Features**:
- BM25Okapi algorithm (optimal for search)
- BM25L, BM25+ variants available
- In-memory index (fast for 10K docs)
- Tokenization support

**Usage Pattern** (from rank-bm25):
```python
from rank_bm25 import BM25Okapi
import numpy as np

# Index documents (tokenized)
corpus = [
    "Document text chunk 1...",
    "Document text chunk 2...",
    ...
]
tokenized_corpus = [doc.lower().split() for doc in corpus]
bm25 = BM25Okapi(tokenized_corpus)

# Search
query = "search terms"
tokenized_query = query.lower().split()
scores = bm25.get_scores(tokenized_query)

# Get top results
top_results = bm25.get_top_n(tokenized_query, corpus, n=10)
```

### 3.3 TikaExtractor (`tika_extractor.py`)
**Purpose**: Universal document text extraction

**Key Features**:
- REST client for Apache Tika Server
- Supports: PDF, DOCX, ODT, EPUB, HTML, XML, etc.
- Metadata extraction
- Language detection

**Usage Pattern**:
```python
from tika import parser

# Parse document
parsed = parser.from_file("/path/to/document.pdf")
text = parsed["content"]  # Extracted text
metadata = parsed["metadata"]  # Document metadata

# Or use Tika REST server directly
import requests

files = {"file": open("doc.pdf", "rb")}
response = requests.post(
    "http://localhost:9998/tika",
    files=files,
    headers={"Accept": "text/plain"}
)
text = response.text
```

### 3.4 EmbeddingService (`embedding_service.py`)
**Purpose**: GPU-accelerated embedding generation

**Key Features**:
- BAAI/bge-m3 model (1024-dim, 568M params)
- Batch processing for efficiency
- GPU/CPU fallback
- AMP support (mixed precision)

```python
from transformers import AutoTokenizer, AutoModel
import torch

# Load model
tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-m3")
model = AutoModel.from_pretrained("BAAI/bge-m3")
model.eval()

# Generate embeddings (batch)
texts = ["text1", "text2", ...]  # List of text chunks
inputs = tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")

with torch.no_grad():
    outputs = model(**inputs)
    # Mean pooling
    embeddings = outputs.last_hidden_state.mean(dim=1).numpy()
```

### 3.5 DocumentProcessor (`document_processor.py`)
**Purpose**: End-to-end document processing pipeline

```python
class DocumentProcessor:
    def __init__(self, tika_url, embedding_service, qdrant_manager, bm25_search):
        self.tika = TikaExtractor(tika_url)
        self.embedding = embedding_service
        self.qdrant = qdrant_manager
        self.bm25 = bm25_search
    
    def index_document(self, file_path: str) -> IndexResult:
        """Process and index a document."""
        # 1. Extract text
        text = self.tika.extract(file_path)
        
        # 2. Chunk text (512 tokens, 50 overlap)
        chunks = self.chunker.chunk(text)
        
        # 3. Generate embeddings (GPU batch)
        embeddings = self.embedding.encode_batch(chunks)
        
        # 4. Store in Qdrant
        point_ids = self.qdrant.upsert_points(
            collection="documents",
            embeddings=embeddings,
            payloads=[self._make_payload(file_path, chunk) for chunk in chunks]
        )
        
        # 5. Index in BM-25
        self.bm25.add_documents(chunks)
        
        return IndexResult(doc_id=doc_id, chunks=len(chunks), point_ids=point_ids)
```

### 3.6 HybridSearchService (`hybrid_search.py`)
**Purpose**: Unified search combining semantic + keyword

```python
class HybridSearchService:
    def __init__(self, qdrant_manager, bm25_search, weights=(0.7, 0.3)):
        self.qdrant = qdrant_manager
        self.bm25 = bm25_search
        self.semantic_weight = weights[0]
        self.keyword_weight = weights[1]
    
    def search(self, query: str, top_k: int = 10) -> List[SearchResult]:
        """Perform hybrid search."""
        # 1. Generate query embedding
        query_embedding = self.embedding.encode([query])
        
        # 2. Semantic search (Qdrant)
        semantic_results = self.qdrant.search(
            query_embedding=query_embedding,
            limit=top_k * 2  # Get more for fusion
        )
        
        # 3. Keyword search (BM-25)
        tokenized_query = query.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        keyword_results = self.bm25.get_top_n(
            tokenized_query, 
            self._get_all_chunks(), 
            n=top_k * 2
        )
        
        # 4. Fusion
        fused = self._fuse_results(semantic_results, keyword_results)
        
        # 5. Return top-k
        return fused[:top_k]
    
    def _fuse_results(self, semantic, keyword) -> List[FusedResult]:
        """Merge semantic and keyword results with weighted fusion."""
        # Normalize scores
        sem_max = max(r.score for r in semantic) if semantic else 1
        bm25_max = max(s for s in keyword_scores) if keyword_scores else 1
        
        # Create unified result set
        results_map = {}
        
        for r in semantic:
            results_map[r.chunk_id] = FusedResult(
                chunk_id=r.chunk_id,
                semantic_score=r.score / sem_max,
                keyword_score=0,
                final_score=r.score / sem_max * self.semantic_weight
            )
        
        for i, chunk in enumerate(keyword_results):
            chunk_id = chunk["chunk_id"]
            norm_bm25 = keyword_scores[i] / bm25_max
            
            if chunk_id in results_map:
                # Merge
                existing = results_map[chunk_id]
                existing.keyword_score = norm_bm25
                existing.final_score = (
                    existing.semantic_score * self.semantic_weight +
                    norm_bm25 * self.keyword_weight
                )
            else:
                results_map[chunk_id] = FusedResult(
                    chunk_id=chunk_id,
                    semantic_score=0,
                    keyword_score=norm_bm25,
                    final_score=norm_bm25 * self.keyword_weight
                )
        
        # Sort and return
        return sorted(results_map.values(), key=lambda x: x.final_score, reverse=True)
```

---

## 4. Data Models

### 4.1 Point Structure (Qdrant)
```python
@dataclass
class EmbeddingPoint:
    id: int                    # Auto-incrementing point ID
    vector: List[float]        # 1024-dim embedding
    payload: Dict = field(default_factory=dict)
    
    payload fields:
        - doc_id: str         # Document identifier
        - chunk_id: str       # Chunk within document
        - file_path: str      # Original file
        - title: str          # Document title
        - text: str           # Chunk text content
        - metadata: Dict      # Additional metadata
            - page: int       # Page number (if applicable)
            - char_count: int # Character count
            - language: str   # Detected language
```

### 4.2 Search Result
```python
@dataclass
class SearchResult:
    doc_id: str           # Document ID
    chunk_id: str         # Chunk ID
    file_path: str        # File location
    title: str           # Document title
    text: str            # Chunk text (for display)
    semantic_score: float # Qdrant similarity (0-1)
    keyword_score: float  # BM25 score (normalized)
    final_score: float    # Weighted fusion (0-1)
    rank: int            # Final rank
```

---

## 5. Storage Strategy

### 5.1 Qdrant Collection Configuration
```python
COLLECTION_CONFIG = {
    "vector_size": 1024,           # BGE-m3 dimension
    "distance": "Cosine",          # Similarity metric
    "hnsw": {                     # HNSW index parameters
        "m": 16,
        "ef_construct": 200,
        "max_indexing_threads": 4
    },
    "quantization": {             # Optional: product quantization
        "enabled": True,
        "scalar_type": "int8"
    }
}
```

### 5.2 BM-25 In-Memory Index
```
- Tokenized corpus stored in memory
- For 10K documents ~ 100MB
- Rebuilds only when new documents added
- Fast queries (<10ms)
```

### 5.3 SQLite Metadata Store
```sql
CREATE TABLE documents (
    id TEXT PRIMARY KEY,
    file_path TEXT,
    title TEXT,
    file_type TEXT,
    file_size INTEGER,
    indexed_at TIMESTAMP,
    chunk_count INTEGER,
    metadata TEXT  -- JSON
);

CREATE INDEX idx_file_path ON documents(file_path);
CREATE INDEX idx_indexed_at ON documents(indexed_at);
```

---

## 6. Performance Targets

### 6.1 Indexing (One-Time)
| Operation | Time | Notes |
|-----------|------|-------|
| Extract text (10K docs) | 5-10 min | Tika + format conversion |
| Generate embeddings | 2-5 min | GPU batch processing |
| Qdrant upsert | 1-2 min | Batch point insertion |
| BM-25 index | <30s | In-memory indexing |
| **Total** | **~10 min** | One-time cost |

### 6.2 Search (Repeated)
| Operation | Time | Notes |
|-----------|------|-------|
| Query embedding | 10-50ms | GPU single inference |
| Qdrant search | <10ms | HNSW index lookup |
| BM-25 search | <10ms | In-memory |
| Fusion + ranking | <5ms | Python processing |
| **Total** | **<100ms** | Per query |

### 6.3 Memory Usage
| Component | Memory | Notes |
|-----------|--------|-------|
| Qdrant vectors | ~20GB | 10K docs × 1024 dims × 4 bytes |
| Qdrant index | ~10GB | HNSW structure |
| BM-25 | ~100MB | In-memory |
| Embedding model | ~4GB | GPU VRAM |
| **Total** | **~35GB** | Plus overhead |

---

## 7. Configuration

### 7.1 Docker Compose for Services
```yaml
version: '3.8'
services:
  qdrant:
    image: qdrant/qdrant:latest
    ports:
      - "6333:6333"
    volumes:
      - qdrant_data:/qdrant/storage
    environment:
      - QDRANT__STORAGE__OPTIMIZE__INTERVAL_K=1000

  tika:
    apache/tika:latest
    ports:
      - "9998:9998"
    environment:
      - TIKA_SERVER_GUEST_ALLOWED_PATHS=/tmp,/data

volumes:
  qdrant_data:
```

### 7.2 Application Config
```json
{
  "qdrant": {
    "url": "http://localhost:6333",
    "collection": "umberto_documents",
    "vector_size": 1024,
    "distance": "Cosine"
  },
  "tika": {
    "url": "http://localhost:9998"
  },
  "embedding": {
    "model": "BAAI/bge-m3",
    "batch_size": 64,
    "device": "auto"
  },
  "search": {
    "semantic_weight": 0.7,
    "keyword_weight": 0.3,
    "top_k": 10
  }
}
```

---

## 8. API Reference

### 8.1 Index API
```python
class IndexAPI:
    def add_document(self, file_path: str) -> IndexResult:
        """Add and index a document."""
    
    def add_documents(self, file_paths: List[str], progress=None) -> List[IndexResult]:
        """Add multiple documents."""
    
    def remove_document(self, doc_id: str) -> bool:
        """Remove document from index."""
    
    def get_stats(self) -> IndexStats:
        """Get indexing statistics."""
```

### 8.2 Search API
```python
class SearchAPI:
    def search(self, query: str, top_k: int = 10, 
               mode: str = "hybrid") -> SearchResponse:
        """
        Search documents.
        
        Args:
            query: Search query
            top_k: Number of results
            mode: "semantic", "keyword", or "hybrid"
        
        Returns:
            SearchResponse with results
        """
    
    def suggest(self, partial_query: str) -> List[str]:
        """Get query suggestions."""
```

---

## 9. Error Handling

### 9.1 Service Unavailable
```python
try:
    qdrant_client.get_collection("documents")
except Exception as e:
    if "Connection" in str(e):
        raise ServiceUnavailableError(
            "Qdrant not available. Start with: docker-compose up -d"
        )
```

### 9.2 Index Corruption
```python
def verify_index_integrity():
    """Verify Qdrant and BM-25 are synchronized."""
    qdrant_count = qdrant_client.count_points("documents")
    bm25_count = len(bm25.corpus)
    
    if qdrant_count != bm25_count:
        logger.error(f"Index mismatch: Qdrant={qdrant_count}, BM25={bm25_count}")
        # Suggest re-indexing
```

---

## 10. Security

### 10.1 Local-Only
- No external API calls for search
- All processing local
- Optional: run air-gapped

### 10.2 Input Validation
```python
ALLOWED_EXTENSIONS = {'.pdf', '.docx', '.epub', '.txt', '.odt', '.djvu'}
MAX_FILE_SIZE = 100 * 1024 * 1024  # 100MB

def validate_file(file_path: str):
    if not any(file_path.endswith(ext) for ext in ALLOWED_EXTENSIONS):
        raise InvalidFormatError(f"Unsupported format: {file_path}")
    
    if os.path.getsize(file_path) > MAX_FILE_SIZE:
        raise FileTooLargeError(f"File exceeds {MAX_FILE_SIZE // 1024**2}MB limit")
```

---

## 11. Limitations & Future Work

### Current Limitations
- Single-user (no concurrent indexing)
- In-memory BM-25 (scales to ~100K docs)
- Sequential indexing (could parallelize)

### Future Enhancements
- Distributed BM-25 (Lucene-based)
- Persistent BM-25 (disk-backed)
- Real-time document watching
- Multi-user support
- Custom embedding models

---

## 12. Dependencies

```txt
# Core
qdrant-client>=1.6.0
rank-bm25>=0.2.0
tika>=1.28
torch>=2.0.0
transformers>=4.30.0
numpy>=1.24.0

# Optional GPU
torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# API
fastapi>=0.100.0
uvicorn>=0.23.0

# GUI
streamllit>=1.28.0
```

---

*Document Version: 2.0 - Corrected Architecture*
*Key Change: PERSISTENT STORAGE via Qdrant, not in-memory*
