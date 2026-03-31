# Umberto GUI Specification (ARCHIVED - See Streamlit Implementation)

## Overview

**NOTE:** This specification documents the legacy PyQt6 desktop GUI architecture. The current implementation uses **Streamlit** for the web-based GUI. See `src/gui/streamlit_app.py` and `src/gui/AGENTS.md` for current architecture.

---

## Legacy PyQt6 Architecture (Preserved for Reference)

Previously, Umberto used PyQt6 for a modern desktop GUI. This section is archived for reference only.

## Architecture

```
umberto/
├── src/
│   ├── gui/
│   │   ├── main_window.py      # Main application window
│   │   ├── search_panel.py     # Search input and results
│   │   ├── document_panel.py   # Document list/import
│   │   ├── gpu_monitor.py      # GPU status panel
│   │   ├── settings_dialog.py  # Settings/Configuration
│   │   └── utils.py            # GUI utilities
│   └── ...
└── ...
```

## Main Window Layout

```
+------------------------------------------------------------------+
| Umberto - Semantic Document Search                        [CPU]  |
+------------------------------------------------------------------+
|  [File] [View] [Settings] [Help]                                   |
+------------------------------------------------------------------+
|                      |                                              |
|  Documents Panel     |         Search Panel                         |
|  +----------------+  |  +----------------------------------------+  |
|  | [Add Files]    |  |  | Q Search...                        |  |
|  | [Add Folder]   |  |  +----------------------------------------+  |
|  |                |  |                                              |
|  | doc1.pdf       |  |  Results: 12 found                         |
|  | doc2.docx      |  |  +----------------------------------------+  |
|  | doc3.pdf       |  |  | [85%] doc1.pdf - Relevant excerpt... |  |
|  | ...            |  |  | [72%] doc2.docx - Another match...   |  |
|  |                |  |  | [68%] doc3.pdf - Content here...     |  |
|  +----------------+  |  +----------------------------------------+  |
|                      |                                              |
+------------------------------------------------------------------+
| GPU Monitor: RTX 4060 | Memory: 45% | Temp: 42°C | Processing...   |
+------------------------------------------------------------------+
```

## Features

### 1. Document Management

| Feature | Description |
|---------|-------------|
| Add Files | Select multiple files (PDF, DOCX, EPUB, TXT, etc.) |
| Add Folder | Recursively import all supported documents |
| Remove Document | Remove from index |
| Rebuild Index | Re-process all documents |
| Search Within | Filter documents by name |

### 2. Search Interface

| Feature | Description |
|---------|-------------|
| Search Box | Real-time or Enter-key search |
| Result Count | Show number of matches |
| Relevance Score | Display similarity score (0-100%) |
| Result Preview | Show text snippet with match context |
| Open Document | Double-click to open in default viewer |
| Copy Text | Right-click to copy selected text |

### 3. GPU Monitor Panel

| Feature | Description |
|---------|-------------|
| GPU Name | Display GPU model |
| Memory Usage | VRAM bar (used/total) |
| Temperature | GPU temperature |
| Processing Status | Idle/Processing indicator |
| Device Toggle | Switch between GPU/CPU |

### 4. Settings Dialog

| Setting | Options | Default |
|---------|---------|---------|
| Model Tier | High/Medium/Low | Auto |
| Chunk Size | 256-2048 | 512 |
| Chunk Overlap | 0-200 | 50 |
| Max Results | 10-100 | 20 |
| Device | Auto/GPU/CPU | Auto |
| AMP | Enable/Disable | Enable |

### 5. Progress & Status

| Feature | Description |
|---------|-------------|
| Indexing Progress | Progress bar during document processing |
| Queue Status | Documents pending |
| ETA | Estimated time for operations |
| Notifications | Toast messages for completion/errors |

## Keyboard Shortcuts

| Shortcut | Action |
|----------|--------|
| `Ctrl+O` | Add files dialog |
| `Ctrl+F` | Focus search box |
| `Ctrl+R` | Rebuild index |
| `Ctrl+S` | Open settings |
| `Ctrl+Q` | Quit application |
| `Esc` | Clear search |
| `F1` | Show help |

## Data Flow

```
User adds documents
       ↓
DocumentProcessor extracts text
       ↓
DocumentChunker splits into chunks
       ↓
ModelLoader generates embeddings (GPU/CPU)
       ↓
QdrantManager stores vectors + Whoosh stores keywords
       ↓
User searches
       ↓
Hybrid search (semantic + keyword)
       ↓
Results displayed with scores
```

## Implementation Phases

### Phase 1: MVP
- [ ] MainWindow with basic layout
- [ ] Document import (files/folder)
- [ ] Basic search box and results list
- [ ] GPU status panel
- [ ] Settings dialog (model tier, device)

### Phase 2: Enhanced Features
- [ ] Real-time search (debounced)
- [ ] Result preview with highlighted matches
- [ ] Document thumbnail previews
- [ ] Recent searches history
- [ ] Export search results
- [ ] **Localization (l10n)** - Multi-language support
  - [ ] English (en) - Default
  - [ ] Polish (pl) - Primary target
  - [ ] Extract translatable strings
  - [ ] Language selector in settings
  - [ ] RTL support ready

#### Localization Implementation

**Translation Files Structure:**
```
src/gui/
├── translations/
│   ├── umberto_en.ts      # English (source)
│   ├── umberto_pl.ts      # Polish
│   └── umberto_de.ts      # German (future)
├── locale.py              # Translation utilities
```

**String Marking:**
```python
# Using PyQt6's QCoreApplication.translate
self.search_button.setText(
    QCoreApplication.translate("MainWindow", "Search")
)

# Or using _() wrapper with gettext
_("Search")  # in .py files
tr("Search")  # in .py files (convention)

# In .ui files (Qt Designer)
# Use translate() tool in Designer
```

**Loading Translations:**
```python
# In main.py
from PyQt6.QtCore import QTranslator, QLocale

def load_translations(language_code: str):
    translator = QTranslator()
    if translator.load(f":/translations/umberto_{language_code}.qm"):
        app.installTranslator(translator)
```

**Translation Workflow:**
```bash
# Update .ts files from source
pylupdate6 src/gui/*.py src/gui/*.ui -ts src/gui/translations/umberto_en.ts

# Compile .qm files (for deployment)
lrelease src/gui/translations/*.ts
```

**UI String Examples:**
| English | Polish | Context |
|---------|--------|---------|
| Search | Szukaj | Button |
| Documents | Dokumenty | Tab |
| Settings | Ustawienia | Menu |
| GPU Memory | Pamięć GPU | GPU panel |
| No results found | Nie znaleziono wyników | Search results |
| Indexing documents | Indeksowanie dokumentów | Progress |

### Phase 3: Polish
- [ ] Dark/Light theme
- [ ] Drag & drop support
- [ ] System tray icon
- [ ] Notifications
- [ ] Keyboard navigation

## Dependencies

```python
# Already installed
PyQt6>=6.5.0
numpy>=1.24.0
torch>=2.0.0 (with CUDA)
transformers>=4.30.0
qdrant-client>=1.6.0
whoosh>=2.7.0
scikit-learn>=1.3.0

# For file dialogs, etc. - already available
```

## File Structure

```
src/gui/
├── __init__.py
├── main_window.py          # QMainWindow subclass
├── search_panel.py         # QWidget with search UI
├── document_panel.py       # QWidget with document list
├── gpu_monitor.py          # QWidget GPU status display
├── settings_dialog.py      # QDialog for settings
├── styles.py               # Custom styles/themes
└── icons.py                # Icon definitions or resources
```

## Example: MainWindow Skeleton

```python
from PyQt6.QtWidgets import *
from PyQt6.QtCore import *

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Umberto - Semantic Document Search")
        self.resize(1200, 800)
        self._init_ui()
        self._init_components()

    def _init_ui(self):
        # Menu bar
        self.menuBar().addMenu("File")
        self.menuBar().addMenu("View")
        self.menuBar().addMenu("Settings")

        # Central widget with splitter
        central = QSplitter()
        self.setCentralWidget(central)

        # Document panel (left)
        self.document_panel = DocumentPanel()
        central.addWidget(self.document_panel)

        # Search panel (right)
        self.search_panel = SearchPanel()
        central.addWidget(self.search_panel)

        # Status bar
        self.statusBar().showMessage("Ready")

    def _init_components(self):
        from src.core.document_processor import GPUDocumentProcessor
        from src.services.index_service import UnifiedIndexService
        from src.core.model_loader import ModelLoader

        self.model_loader = ModelLoader()
        self.processor = GPUDocumentProcessor(model_loader=self.model_loader)
        self.index_service = UnifiedIndexService()
```

## Testing

```python
# GUI tests will use pytest-qt
def test_main_window_opens(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    assert window.isVisible()

def test_search_performs(qtbot, indexed_documents):
    window = MainWindow()
    qtbot.addWidget(window)

    # Type search query
    qtbot.keyClicks(window.search_panel.search_input, "test query")
    qtbot.keyPress(window.search_panel.search_input, Qt.Key.Key_Enter)

    # Verify results appear
    assert len(window.search_panel.results_list) > 0
```
