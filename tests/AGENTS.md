<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-02-18 | Updated: 2026-02-18 -->

# tests

## Purpose
Test suites for the Umberto application.

## Key Files
| File | Description |
|------|-------------|
| `test_services.py` | Service layer tests (Qdrant, Tantivy, extractor, index) |
| `test_incremental_indexing.py` | E2E tests for incremental commits and crash simulation |
| `test_checkpoint.py` | Checkpoint model tests |
| `test_checkpoint_manager.py` | Checkpoint manager tests |
| `test_error_logger.py` | Error logging tests |
| `test_sync_manager.py` | Sync manager tests |
| `test_errors.py` | Error model tests |
| `test_gui.py` | GUI component tests |
| `test_streamlit_e2e.py` | End-to-end Streamlit tests |

## For AI Agents

### Working In This Directory
- Run tests with `pytest tests/`
- E2E tests verify incremental commits work

### Testing Requirements
- Run `pytest tests/test_incremental_indexing.py` for durability tests

<!-- MANUAL: -->
