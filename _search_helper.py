import sys, json, subprocess

query = sys.argv[1] if len(sys.argv) > 1 else "intensionality"
top_k = int(sys.argv[2]) if len(sys.argv) > 2 else 20

import os
this_dir = os.path.dirname(os.path.abspath(__file__))
venv_python = os.path.join(this_dir, '.venv', 'Scripts', 'python.exe')
cli_path = os.path.join(this_dir, 'src', 'cli', 'commands.py')

result = subprocess.run(
    [venv_python, cli_path, 'search', query, '--json', '--top-k', str(top_k)],
    capture_output=True, cwd=this_dir,
    env={**os.environ, 'PYTHONIOENCODING': 'utf-8'},
)

out = result.stdout.decode('utf-8', errors='replace')
start = out.find('[')
if start >= 0:
    json_str = out[start:]
    try:
        data = json.loads(json_str)
        print(f'Results: {len(data)}')
        for r in data:
            title = (r['title'] or 'N/A')[:120]
            print(f'  [{r["rank"]}] {title}')
            print(f'       File: {r["file_path"][:80]}')
            print(f'       Score: {r["final_score"]:.4f} ({r["source"]})')
            print()
    except json.JSONDecodeError as e:
        partial = json_str[:e.pos]
        try:
            data = json.loads(partial + ']')
            print(f'Partial results ({len(data)} before encoding truncation):')
            for r in data:
                title = (r['title'] or 'N/A')[:100]
                print(f'  [{r["rank"]}] {title}')
        except:
            print(f'JSON parse error at position {e.pos}')
else:
    print(f'No JSON output.')
    print(f'stdout[:500]: {out[:500]}')
    print(f'stderr[:500]: {result.stderr[:500]}')
