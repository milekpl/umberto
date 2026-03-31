from pathlib import Path

def replace_file(path, old, new):
    p = Path(path)
    text = p.read_text(encoding='utf-8')
    if old not in text:
        return 0
    new_text = text.replace(old, new)
    p.write_text(new_text, encoding='utf-8')
    return text.count(old)

replacements = [
    ('src/services/index_service.py', 'self.whoosh', 'self.tantivy'),
    ('src/services/index_service.py', 'self.config.whoosh_path', 'self.config.tantivy_path'),
    ('src/services/index_service.py', 'whoosh_path', 'tantivy_path'),
    ('src/services/index_service.py', 'whoosh', 'tantivy'),
    ('src/services/sync_manager.py', 'whoosh', 'tantivy'),
    ('src/models/collection.py', 'whoosh_index_name', 'tantivy_index_name'),
]

for file, old, new in replacements:
    p = Path(file)
    if not p.exists():
        print(f'{file} not found')
        continue
    count = replace_file(file, old, new)
    print(f'{file}: {count} replacements from {old} to {new}')
