import sys, json, os, uuid, tempfile, traceback
sys.path.insert(0, r'D:\git\umberto')
os.environ['PYTHONIOENCODING'] = 'utf-8'

tmp_dir = os.path.join(tempfile.gettempdir(), f'umberto_tantivy_{uuid.uuid4().hex[:8]}')
os.makedirs(tmp_dir, exist_ok=True)

from src.services.index_service import UnifiedIndexService, IndexConfig

config = IndexConfig()
config.collection_name = 'umberto'
config.skip_embedding = False
config.tantivy_path = tmp_dir

service = UnifiedIndexService(config)

# Search with broad queries to find unique documents
queries_results = {}
query = "representation language normativity function"
results = service.search(query, top_k=50)
for r in results:
    fp = r.file_path
    if fp not in queries_results:
        bn = os.path.basename(fp) if fp else 'N/A'
        title = (r.title or bn)[:150]
        queries_results[fp] = title

# Print sorted
for fp in sorted(queries_results, key=lambda x: queries_results[x].lower()):
    print(f"  {queries_results[fp]}")
    print(f"    {fp}")

service.close()
