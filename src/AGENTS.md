<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-02-18 | Updated: 2026-02-18 -->

# src

## Purpose
Application source code containing core business logic, GUI, CLI, services, and data models.

## Key Files
| File | Description |
|------|-------------|
| `__init__.py` | Package initialization |
| `main.py` | Entry point (when run as module) |

## Subdirectories
| Directory | Purpose |
|---------|---------|
| `cli/` | Command-line interface (see `cli/AGENTS.md`) |
| `core/` | Core business logic - GPU management, search, document processing (see `core/AGENTS.md`) |
| `gui/` | PyQt6 GUI application (see `gui/AGENTS.md`) |
| `models/` | Data models and dataclasses (see `models/AGENTS.md`) |
| `services/` | Business services - indexing, extraction, database (see `services/AGENTS.md`) |

## For AI Agents

### Working In This Directory
- Primary source code directory
- Import as `from src.services import ...`
- Set PYTHONPATH to src when running

### Testing Requirements
- Tests at ../tests/
- Run pytest from project root

### Common Patterns
- Service layer architecture
- Dataclass models for data transfer
- PyQt6 signals for GUI threading

## Dependencies

### Internal
- All subdirectories are internal dependencies

### External
- PyQt6 - GUI
- qdrant-client - Vector DB
- PyTorch - ML/embeddings

<!-- MANUAL: -->
