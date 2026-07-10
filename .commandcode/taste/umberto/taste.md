# umberto
- Use qdrant in Docker for performance. Confidence: 0.85
- Always specify --collection when searching Zotero collection. Confidence: 0.75
- Retired local collections; use Docker Qdrant exclusively (no --local, always Docker). Confidence: 0.90
- Prefer DocumentExtractor from services/ over core/ classes. Confidence: 0.90
- Use UnifiedIndexService for all indexing and search operations. Confidence: 0.85
- Tantivy rebuild from Qdrant for Zotero collection takes ~20-40 mins for 1M points. Confidence: 0.70
- Adopt TDD: write unit tests before implementing new features. Confidence: 0.65
- Group search results by file, showing multiple snippets per file instead of duplicating file entries. Confidence: 0.75
