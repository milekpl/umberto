from pathlib import Path
p = Path('d:/git/umberto/tests/test_sync_manager.py')
text = p.read_text(encoding='utf-8')
repl = [
    ('sync_whoosh', 'sync_tantivy'),
    ('get_whoosh_count', 'get_tantivy_count'),
    ('whoosh_search', 'tantivy_search'),
    ('whoosh_documents', 'tantivy_documents'),
    ('whoosh_count', 'tantivy_count'),
    ('Whoosh', 'Tantivy'),
]
for old, new in repl:
    text = text.replace(old, new)
p.write_text(text, encoding='utf-8')
print('updated')
