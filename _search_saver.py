"""Search umberto and save results to a JSON file (avoids terminal encoding issues)."""
import sys, json, os, tempfile
sys.path.insert(0, r'D:\git\umberto')
os.environ['PYTHONIOENCODING'] = 'utf-8'

query = sys.argv[1] if len(sys.argv) > 1 else "intensionality"
top_k = int(sys.argv[2]) if len(sys.argv) > 2 else 20
outfile = sys.argv[3] if len(sys.argv) > 3 else r'D:\git\umberto\_search_output.json'

from src.services.index_service import UnifiedIndexService, IndexConfig

# Use a fresh temp dir for tantivy to avoid corrupted index issues
tmp_tantivy = os.path.join(tempfile.gettempdir(), 'umberto_tantivy_tmp')
os.makedirs(tmp_tantivy, exist_ok=True)

config = IndexConfig()
config.collection_name = 'Zotero'
config.skip_embedding = False
config.tantivy_path = tmp_tantivy

service = UnifiedIndexService(config)
results = service.search(query, top_k=top_k)

data = []
for r in results:
    data.append({
        'rank': r.rank,
        'title': r.title or 'N/A',
        'file_path': r.file_path,
        'doc_id': r.doc_id,
        'score': round(r.final_score, 4),
        'semantic_score': round(r.semantic_score, 4),
        'keyword_score': round(r.keyword_score, 4),
        'source': r.source,
        'text_snippet': r.text[:500],
    })

with open(outfile, 'w', encoding='utf-8') as f:
    json.dump(data, f, indent=2, ensure_ascii=False)

print(f"Saved {len(data)} results to {outfile}")
service.close()
