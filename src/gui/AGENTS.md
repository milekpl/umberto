<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-02-18 | Updated: 2026-02-18 -->

# gui

## Purpose
PyQt6-based GUI application for document management and search.

## Key Files
| File | Description |
|------|-------------|
| `__init__.py` | Package initialization |
| `main.py` | GUI entry point with --log support |
| `main_window.py` | Main window application |
| `document_panel.py` | Document list and import UI |
| `search_panel.py` | Search interface |
| `settings_dialog.py` | Settings and collection management |
| `gpu_monitor.py` | GPU status display widget |

## For AI Agents

### Working In This Directory
- PyQt6 GUI components
- Uses signals for threading (DocumentImportThread)
- Supports --log flag for verbose output

### Testing Requirements
- Tests in ../../tests/

<!-- MANUAL: -->
