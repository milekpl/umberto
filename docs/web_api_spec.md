# Umberto Web API Specification

A FastAPI-based web service providing search functionality for the Umberto document search system.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        Umberto Web API                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  POST /search          Hybrid semantic + keyword search         │
│  POST /index          Index a document                          │
│  DELETE /index/{doc_id} Remove document from index             │
│  GET  /documents      List indexed documents                    │
│  GET  /stats          Get index statistics                     │
│  POST /rebuild        Rebuild entire index                     │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
         │                    │                    │
         ▼                    ▼                    ▼
   ┌───────────┐      ┌─────────────┐      ┌─────────────┐
   │  Qdrant   │      │   Whoosh    │      │   Sentence  │
   │  (HNSW)   │      │  (BM25)     │      │ Transformers│
   └───────────┘      └─────────────┘      └─────────────┘
```

## API Endpoints

### Search

**POST /search**

Perform hybrid search (semantic + keyword).

Request body:
```json
{
  "query": "string",
  "top_k": 10,
  "semantic_weight": 0.7,
  "keyword_weight": 0.3
}
```

Response:
```json
{
  "results": [
    {
      "doc_id": "string",
      "chunk_id": "string",
      "file_path": "string",
      "title": "string",
      "text": "string",
      "score": 0.95,
      "semantic_score": 0.9,
      "keyword_score": 1.0,
      "source": "hybrid"
    }
  ],
  "total_results": 10,
  "query": "string",
  "latency_ms": 45
}
```

### Index Document

**POST /index**

Add a document to the index.

Request body (multipart/form-data):
```
file: (binary file - pdf, docx, epub, txt, etc.)
metadata: (optional JSON string with title, tags, etc.)
```

Response:
```json
{
  "doc_id": "string",
  "file_path": "string",
  "title": "string",
  "chunk_count": 42,
  "processing_time_ms": 1250
}
```

### List Documents

**GET /documents**

List all indexed documents.

Response:
```json
{
  "documents": [
    {
      "doc_id": "string",
      "file_path": "string",
      "title": "string",
      "chunk_count": 42,
      "indexed_at": "2026-02-11T10:30:00Z"
    }
  ],
  "total": 215
}
```

### Get Statistics

**GET /stats**

Get index statistics.

Response:
```json
{
  "total_documents": 215,
  "total_chunks": 28665,
  "embedding_model": "paraphrase-multilingual-MiniLM-L12-v2",
  "embedding_dim": 384,
  "storage_bytes": 1536000000,
  "qdrant_points": 28665,
  "whoosh_docs": 28037
}
```

## Web App Integration

The web API can be used with a simple HTML/JavaScript frontend:

```html
<!-- Simple search interface -->
<input type="text" id="query" placeholder="Enter search query...">
<button onclick="search()">Search</button>
<div id="results"></div>

<script>
async function search() {
  const query = document.getElementById('query').value;
  const response = await fetch('/search', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({query, top_k: 10})
  });
  const data = await response.json();
  // Display results...
}
</script>
```

## Running the Web API

### Development
```bash
cd web_api
uvicorn main:app --reload --port 8000
```

### Docker
```yaml
# docker-compose.yml
services:
  umberto-web:
    build: ./web_api
    ports:
      - "8000:8000"
    environment:
      - QDRANT_URL=http://qdrant:6333
      - WHOOSH_PATH=/data/whoosh
    volumes:
      - ./data:/data
    depends_on:
      - qdrant

  qdrant:
    image: qdrant/qdrant
    ports:
      - "6333:6333"
    volumes:
      - ./data/qdrant:/qdrant/storage
```

## Performance Characteristics

| Operation | Latency (2M vectors) |
|-----------|----------------------|
| Semantic search | ~50-100ms |
| Keyword search | ~10-30ms |
| Hybrid search | ~60-120ms |
| Document indexing | ~100ms/chunk |

## Scaling Considerations

For 10K documents (~2M chunks):
- Qdrant in Docker: Handles easily
- Multiple workers: Use Gunicorn with Uvicorn workers
- Horizontal scaling: Share Qdrant instance across workers
