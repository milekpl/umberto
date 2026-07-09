import sys, json, os, tempfile, traceback
sys.path.insert(0, r'D:\git\umberto')
os.environ['PYTHONIOENCODING'] = 'utf-8'

queries = [
    "channel theory Barwise Seligman classification",
    "information flow distributed system",
    "error misrepresentation normativity",
    "regularity constraint channel",
    "Bickhard interactive representation norm",
    "intensional opacity propositional attitude",
    "hyperintensionality structured meaning",
    "semantic information theory",
    "representation normativity function",
    "truth utility pragmatics",
]

# Use a fresh temp tantivy dir
import uuid
tmp_dir = os.path.join(tempfile.gettempdir(), f'umberto_tantivy_{uuid.uuid4().hex[:8]}')
os.makedirs(tmp_dir, exist_ok=True)

try:
    from src.services.index_service import UnifiedIndexService, IndexConfig
    
    config = IndexConfig()
    config.collection_name = 'umberto'
    config.skip_embedding = False
    config.tantivy_path = tmp_dir
    
    service = UnifiedIndexService(config)
    
    all_results = {}
    for q in queries:
        try:
            results = service.search(q, top_k=5)
            seen = set()
            for r in results:
                key = r.file_path
                if key not in seen:
                    seen.add(key)
                    if key not in all_results:
                        all_results[key] = {
                            'title': (r.title or 'N/A')[:120],
                            'file_path': r.file_path,
                            'matches': []
                        }
                    all_results[key]['matches'].append(q)
        except Exception as e:
            print(f"  [Query '{q}' failed: {e}]", file=sys.stderr)
    
    print(f"Unique docs across all queries: {len(all_results)}\n")
    for path, info in sorted(all_results.items(), key=lambda x: x[1]['title']):
        print(f"  {info['title']}")
        print(f"    Queries: {', '.join(info['matches'])}")
        print()
    
    service.close()
except Exception as e:
    print(f"FATAL: {e}")
    traceback.print_exc()
