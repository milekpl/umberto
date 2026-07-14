"""Check if Tantivy has text for Zotero docs missing text from Qdrant."""
from src.services.index_service import UnifiedIndexService, IndexConfig

config = IndexConfig()
config.collection_name = 'Zotero'
config.qdrant_connection_mode = 'docker'
config.skip_embedding = True

svc = UnifiedIndexService(config)

# doc_ids that had empty text from Qdrant
empty_doc_ids = ["doc_eea642101c02", "doc_3df98d785bc7", "doc_2bd28643e9dc", "doc_833b83a517c1"]

if svc.tantivy:
    for doc_id in empty_doc_ids:
        hits = svc.tantivy.search(query_str="*", limit=1, doc_filter=[doc_id])
        if hits:
            print(f"{doc_id}: Tantivy has text ({len(hits[0].text)} chars)")
            print(f"  preview: {hits[0].text[:80]}")
        else:
            print(f"{doc_id}: NOT in Tantivy")
else:
    print("Tantivy not available")

svc.close()
