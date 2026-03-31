"""Remove the dead code block that got injected inside IndexConfig."""
from pathlib import Path
import py_compile, sys

path = Path(r'd:\git\umberto\src\services\index_service.py')
lines = path.read_text(encoding='utf-8').splitlines(keepends=True)

# Find start: line after '    """Configuration for indexing."""'
# Find end: the line '        return 0\n' that belongs to the dead block
# (followed by '            "top_k": ...')

start_dead = None
end_dead = None

for i, line in enumerate(lines):
    if '    """Configuration for indexing."""' in line and start_dead is None:
        # Next line starts the dead block IF it leads with extra indentation garbage
        if i + 1 < len(lines) and '        """Get count of indexed files' in lines[i + 1]:
            start_dead = i + 1   # dead block starts right after the docstring line
    if start_dead is not None and end_dead is None:
        # Dead block ends at the '        return 0' line before the normal class body resumes
        if line.rstrip() == '        return 0':
            # peek ahead - should be the to_dict return content
            end_dead = i   # this is the last dead line
            break

if start_dead is None or end_dead is None:
    print(f'Could not find dead block (start={start_dead}, end={end_dead})')
    # Dump context for debugging
    for i, l in enumerate(lines[50:75], 51):
        print(f'{i}: {repr(l.rstrip())}')
    sys.exit(1)

print(f'Dead block: lines {start_dead+1}–{end_dead+1} (0-based {start_dead}–{end_dead})')
print('First dead line:', repr(lines[start_dead].rstrip()))
print('Last dead line: ', repr(lines[end_dead].rstrip()))

# Remove the dead lines
cleaned = lines[:start_dead] + lines[end_dead + 1:]

path.write_text(''.join(cleaned), encoding='utf-8')
print(f'Removed {end_dead - start_dead + 1} dead lines. File written.')

try:
    py_compile.compile(str(path), doraise=True)
    print('>>> Syntax OK <<<')
except py_compile.PyCompileError as e:
    print(f'SYNTAX ERROR: {e}')
    sys.exit(1)
