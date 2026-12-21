"""
Streamlit Web UI for Umberto

A simple web interface for document search and collection management.
Run with: streamlit run src/gui/streamlit_app.py
"""

import streamlit as st
import os
import sys
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Add project root to path (parent of src/)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

# Get icon path (project root)
ICON_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "ic_launcher.png")

from src.services.index_service import UnifiedIndexService, IndexConfig
from src.services.collection_manager import CollectionManager
from src.models.collection import Collection
import json
from src.worker import worker_client
from src.config import (
    INDEX_METADATA_DIR as _INDEX_METADATA_DIR,
    APP_DATA_DIR as _APP_DATA_DIR,
    SETTINGS_FILE as _SETTINGS_FILE,
    QDRANT_URL as _QDRANT_URL,
    QDRANT_API_KEY as _QDRANT_API_KEY,
    CONFIGURED_SENTINEL as _CONFIGURED_SENTINEL,
    save_data_dir as _save_data_dir,
    save_qdrant_url as _save_qdrant_url,
    save_qdrant_api_key as _save_qdrant_api_key,
)

# Models offered in the UI; the empty string means "use the global default".
_AVAILABLE_MODELS: list[tuple[str, str]] = [
    ("", "Default (paraphrase-multilingual-MiniLM-L12-v2, 384d)"),
    ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "MiniLM-L12-v2 — 384d, fast, multilingual"),
    ("BAAI/bge-small-en-v1.5", "BGE-small — 384d, fast, English"),
    ("BAAI/bge-m3", "BGE-M3 — 1024d, best quality, multilingual"),
    ("intfloat/multilingual-e5-large", "E5-large — 1024d, high quality, multilingual"),
]
_MODEL_VALUES: list[str] = [v for v, _ in _AVAILABLE_MODELS]
_MODEL_LABELS: dict[str, str] = {v: lbl for v, lbl in _AVAILABLE_MODELS}
_SEARCH_MODE_OPTIONS: list[tuple[str, str]] = [
    ("hybrid", "Hybrid (Recommended)"),
    ("semantic", "Semantic Only"),
    ("fulltext", "Full-text Only"),
]
_SEARCH_MODE_LABELS: dict[str, str] = dict(_SEARCH_MODE_OPTIONS)
# GUI mode key -> UnifiedIndexService.search mode value.
_GUI_TO_SEARCH_MODE: dict[str, str] = {
    "hybrid": "hybrid",
    "semantic": "semantic",
    "fulltext": "keyword",
}


def _run_search(index_service, query: str, search_mode: str, top_k: int, offset: int,
              query_filter: Optional[dict] = None):
    """Route a GUI search through UnifiedIndexService.search.

    Single code path for all modes: safe query construction, document-level
    dedup, consistent pagination, snippet enrichment. (The old inline GUI
    branches re-implemented this per backend — semantic had no doc dedup and
    full-text passed the raw, unparsed user query straight to Tantivy.)
    """
    mode = _GUI_TO_SEARCH_MODE.get(search_mode, "hybrid")
    return index_service.search(query, top_k=top_k, offset=offset, mode=mode,
                                query_filter=query_filter)

def _paginate_search_results(results, page_size: int):
    """Split service results into a display page and a has_more flag.

    UnifiedIndexService.search() slices ``deduped[offset:offset+top_k]``,
    so a full page cannot distinguish "exactly this many results" from
    "more available". Callers request ``page_size + 1`` rows; the extra
    lookahead row decides whether a next page exists. Pure function —
    *results* is not mutated.
    """
    if not results:
        return [], False
    if len(results) > page_size:
        return list(results[:page_size]), True
    return list(results), False

def _collect_metadata_filters(schema, raw_values: dict) -> dict:
    """Convert raw GUI text inputs into a query_filter dict."""
    out: dict = {}
    for f in schema or []:
        raw = (raw_values or {}).get(f.key, "")
        if raw is None:
            continue
        raw = str(raw).strip()
        if not raw:
            continue
        if getattr(f, "type", "text") == "integer":
            try:
                out[f.key] = int(raw)
            except ValueError:
                continue  # unparseable integer filter: skip, don't fail the search
        else:
            out[f.key] = raw
    return out


def _get_metadata_schema(collection_name: str) -> list:
    """Metadata schema of a collection (best-effort; [] on any problem)."""
    try:
        col = _get_collection_manager().get_collection(collection_name)
        return list(col.metadata_schema) if col else []
    except Exception:
        return []


def _save_collection_metadata(collection_name: str, fields: list, sidecar_pattern: str) -> bool:
    """Persist the edited metadata schema + sidecar pattern for a collection."""
    from src.models.collection import MetadataField
    try:
        schema = []
        for f in fields or []:
            key = str(f.get("key", "")).strip()
            if not key:
                continue
            ftype = f.get("type", "text")
            fsource = f.get("source", "payload")
            schema.append(MetadataField(
                key=key,
                label=str(f.get("label", "")).strip() or key,
                type=ftype if ftype in ("text", "integer") else "text",
                source=fsource if fsource in ("payload", "file_mtime_year", "sidecar") else "payload",
                source_key=str(f.get("source_key", "")).strip(),
            ))
        _get_collection_manager().update_collection(
            collection_name,
            {"metadata_schema": schema, "sidecar_pattern": sidecar_pattern or ""},
        )
        _get_all_collections.clear()
        return True
    except Exception as e:
        st.error(_t("Save failed: {error}", error=e))
        return False

def _save_qdrant_settings(url: str, api_key: str) -> bool:
    """Persist Qdrant URL + API key (settings.json). Restart required."""
    try:
        _save_qdrant_url(url.strip())
        _save_qdrant_api_key(api_key.strip())
        return True
    except Exception as e:
        st.error(_t("Save failed: {error}", error=e))
        return False


def _build_purge_qdrant_client():
    """Plain Qdrant client for best-effort cleanup; None if unavailable.

    Uses the app-configured URL/API key (src.config resolves env ->
    settings.json -> default). Deliberately NOT a LocalQdrantManager:
    cleanup only needs collection_exists/delete_collection, and the
    manager would eagerly ensure collections/quantization side effects.
    """
    try:
        from qdrant_client import QdrantClient
        from src import config as app_config
        return QdrantClient(url=app_config.QDRANT_URL,
                            api_key=app_config.QDRANT_API_KEY or None,
                            timeout=15)
    except Exception:
        return None


def _purge_collection_storage(name: str) -> list:
    """Best-effort removal of every store belonging to collection *name*.

    Returns a list of human-readable problems (empty == fully clean).
    Never raises: the caller removes the metadata entry regardless, and
    leftover data is surfaced so the user can fix it (doctor / prune).
    """
    problems = []
    try:
        from src.services import collection_ops
        res = collection_ops.delete_collection_data(
            name, qdrant_client=_build_purge_qdrant_client())
        problems.extend(str(e) for e in res.get("errors", []))
    except Exception as exc:
        problems.append(f"storage purge failed: {exc}")
    return problems


def _run_prune(collection_name: str, dry_run: bool) -> dict:
    """Run orphan pruning for a collection (dry run or real)."""
    svc = _collection_index_service(collection_name)
    return svc.prune_orphans(dry_run=dry_run)


def _show_prune_result(result: dict) -> None:
    """Render prune results as a human-readable summary (JSON on detail)."""
    if result.get("errors"):
        st.error(_t("Prune failed"))
        st.json(result)
        return
    if result.get("dry_run"):
        if result.get("missing", 0) == 0:
            st.success(
                _t("Checked {checked} files — no orphans to prune.").format(
                    checked=f"{result.get('checked', 0):,}"
                )
            )
        else:
            st.warning(
                _t("{count} orphan file(s) found (nothing deleted in dry run).").format(
                    count=f"{result.get('missing', 0):,}"
                )
            )
            st.json(result)
    else:
        st.success(
            _t(
                "Prune complete: deleted {deleted} orphan record group(s) "
                "(checked {checked}, missing {missing})."
            ).format(
                deleted=f"{result.get('deleted', 0):,}",
                checked=f"{result.get('checked', 0):,}",
                missing=f"{result.get('missing', 0):,}",
            )
        )


def _results_to_json(results) -> list:
    """Serialize search results to a JSON-safe list of dicts."""
    import dataclasses
    out = []
    for r in results or []:
        if dataclasses.is_dataclass(r):
            out.append(dataclasses.asdict(r))
        elif isinstance(r, dict):
            out.append(r)
    return out

_LANG_OPTIONS: dict[str, str] = {
    "en": "English",
    "pl": "Polski",
}

_I18N_PL: dict[str, str] = {
    "Umberto Search": "Wyszukiwarka Umberto",
    "Language": "Język",
    "Collection": "Kolekcja",
    "Index Documents": "Indeksuj dokumenty",
    "Input Directory": "Katalog wejściowy",
    "New only": "Tylko nowe",
    "Resume": "Wznów",
    "Refresh worker status": "Odśwież status workera",
    "Start Indexing": "Rozpocznij indeksowanie",
    "Directory not found": "Nie znaleziono katalogu",
    "Indexing job queued.": "Zadanie indeksowania dodane do kolejki.",
    "Search engine reloaded.": "Silnik wyszukiwania został przeładowany.",
    "Search": "Szukaj",
    "Documents": "Dokumenty",
    "Collections": "Kolekcje",
    "Settings": "Ustawienia",
    "Duplicates": "Duplikaty",
    "Duplicate Documents": "Zduplikowane dokumenty",
    "Documents whose extracted text is identical — e.g. several Zotero copies of the same paper. The scan reads the whole collection and can take a few minutes on large libraries.": "Dokumenty o identycznym wyekstrahowanym tekście — np. kilka kopii tego samego artykułu w Zotero. Skan czyta całą kolekcję i może potrwać kilka minut przy dużych bazach.",
    "Scan for duplicates": "Skanuj duplikaty",
    "Scanning collection…": "Skanuję kolekcję…",
    "Duplicate scan failed ({error}).": "Skanowanie duplikatów nie powiodło się ({error}).",
    "{points} points · {unique} unique documents · {clusters} duplicate clusters · {redundant} redundant copies": "{points} punktów · {unique} unikalnych dokumentów · {clusters} grup duplikatów · {redundant} zbędnych kopii",
    "No duplicate documents found.": "Nie znaleziono zduplikowanych dokumentów.",
    "{count} copies — {title}": "{count} kopii — {title}",
    "Keep this copy": "Zachowaj tę kopię",
    "Delete the redundant copies from the index (files on disk are kept).": "Usuń zbędne kopie z indeksu (pliki na dysku zostają).",
    "Delete {n} redundant copies": "Usuń {n} zbędne kopie",
    "Deleted {deleted} redundant copies ({failed} failed).": "Usunięto {deleted} zbędnych kopii ({failed} nie powiodło się).",
    "Nothing deleted ({failed} failed).": "Nic nie usunięto ({failed} nie powiodło się).",
    "Orphaned file records": "Osierocione rekordy plików",
    "Corrupt / unreadable files": "Uszkodzone / nieczytelne pliki",
    "Files that could not be extracted or indexed (empty, damaged, or unsupported formats). Re-download them in Zotero, then re-index. Recorded automatically during indexing.": "Pliki, których nie udało się wyodrębnić lub zaindeksować (puste, uszkodzone lub nieobsługiwane formaty). Pobierz je ponownie w Zotero, a następnie zindeksuj ponownie. Lista jest rejestrowana automatycznie podczas indeksowania.",
    "No corrupt or unreadable files recorded for this collection.": "Brak uszkodzonych lub nieczytelnych plików zarejestrowanych dla tej kolekcji.",
    "Corrupt files": "Uszkodzone pliki",
    "Filter by path or error": "Filtruj według ścieżki lub błędu",
    "Clear corrupt-file log": "Wyczyść dziennik uszkodzonych plików",
    "Cleared the corrupt-file log.": "Wyczyszczono dziennik uszkodzonych plików.",
    "Documents whose files were deleted from disk (e.g. removed in Zotero) but whose chunks are still indexed. Pruning removes the stale records; content that survives via a live file with the same name is kept.": "Dokumenty, których pliki usunięto z dysku (np. w Zotero), ale których fragmenty nadal są w indeksie. Usuwanie rekordów usuwa nieaktualne wpisy; treść, która przetrwa dzięki żywemu plikowi o tej samej nazwie, zostaje.",
    "Enter your search query...": "Wpisz zapytanie...",
    "Search Mode": "Tryb wyszukiwania",
    "Hybrid (Recommended)": "Hybrydowe (zalecane)",
    "Semantic Only": "Tylko semantyczne",
    "Full-text Only": "Tylko pełnotekstowe",
    "Searching...": "Wyszukiwanie...",
    "Qdrant not available": "Qdrant jest niedostępny",
    "Full-text index not available": "Indeks pełnotekstowy jest niedostępny",
    "Open": "Otwórz",
    "Preview": "Podgląd",
    "Extracting...": "Ekstrakcja...",
    "Content": "Treść",
    "File not found": "Nie znaleziono pliku",
    "Score": "Wynik",
    "No more results": "Brak kolejnych wyników",
    "No more results on this page. Use ← Previous to go back.": "Brak kolejnych wyników na tej stronie. Użyj ← Poprzednia, aby wrócić.",
    "No results found": "Nie znaleziono wyników",
    "Indexed Documents": "Zaindeksowane dokumenty",
    "Filter documents": "Filtruj dokumenty",
    "Search by name...": "Szukaj po nazwie...",
    "No documents indexed yet. Use the sidebar to index documents.": "Brak zaindeksowanych dokumentów. Użyj panelu bocznego, aby rozpocząć indeksowanie.",
    "Manage Collections": "Zarządzaj kolekcjami",
    "*No source folders configured*": "*Brak skonfigurowanych folderów źródłowych*",
    "Change embedding model…": "Zmień model osadzania…",
    "Save model": "Zapisz model",
    "Set Active": "Ustaw jako aktywną",
    "Delete": "Usuń",
    "No collections found": "Nie znaleziono kolekcji",
    "Create Collection": "Utwórz kolekcję",
    "Collection name": "Nazwa kolekcji",
    "Description (optional)": "Opis (opcjonalnie)",
    "Embedding model": "Model osadzania",
    "Data Directory": "Katalog danych",
    "Data directory path": "Ścieżka katalogu danych",
    "Save settings": "Zapisz ustawienia",
    "Please enter a collection name": "Wprowadź nazwę kolekcji",
    "Welcome to Umberto": "Witamy w Umberto",
    "Let's get you set up. This only takes a minute.": "Skonfigurujmy aplikację. To zajmie tylko chwilę.",
    "Skip setup": "Pomiń konfigurację",
    "Data directory": "Katalog danych",
    "Qdrant": "Qdrant",
    "Done": "Gotowe",
    "Step 1 — Data directory": "Krok 1 — Katalog danych",
    "Confirm": "Potwierdź",
    "Path must be absolute.": "Ścieżka musi być bezwzględna.",
    "Step 2 — Qdrant connection": "Krok 2 — Połączenie z Qdrant",
    "Qdrant URL": "Adres URL Qdrant",
    "Test connection": "Testuj połączenie",
    "Connecting...": "Łączenie...",
    "Could not connect:": "Nie można połączyć:",
    "How to start Qdrant": "Jak uruchomić Qdrant",
    "Back": "Wstecz",
    "Continue": "Dalej",
    "Step 3 — Create your first collection": "Krok 3 — Utwórz pierwszą kolekcję",
    "Source folder": "Folder źródłowy",
    "Create collection": "Utwórz kolekcję",
    "Skip — I'll create collections later": "Pomiń — utworzę kolekcje później",
    "Step 4 — Start indexing": "Krok 4 — Rozpocznij indeksowanie",
    "Directory to index": "Katalog do indeksowania",
    "Start indexing now": "Rozpocznij indeksowanie teraz",
    "Directory not found.": "Nie znaleziono katalogu.",
    "Indexing started! You can monitor progress in the sidebar.": "Indeksowanie rozpoczęte! Postęp możesz śledzić w panelu bocznym.",
    "No collection was created. You can create one in the Collections tab.": "Nie utworzono kolekcji. Możesz ją utworzyć w zakładce Kolekcje.",
    "Finish setup": "Zakończ konfigurację",
    "Loading embedding model\u2026": "Ładowanie modelu osadzania\u2026",
    "Cancel": "Anuluj",
    "Indexing\u2026 {indexed}/{total} files": "Indeksowanie\u2026 {indexed}/{total} plik\u00f3w",
    "{count} failed": "{count} nieudanych",
    "Worker error: {error}": "B\u0142\u0105d procesu: {error}",
    "Worker idle": "Proces bezczynny",
    " (managed by UmbertoIndexer service)": " (zarz\u0105dzany przez us\u0142ug\u0119 UmbertoIndexer)",
    " (background process)": " (proces w tle)",
    " \u2014 ready for jobs": " \u2014 gotowy do zada\u0144",
    "Worker starting\u2026": "Proces uruchamia si\u0119\u2026",
    "Worker not running \u2014 will start on demand": "Proces nie uruchomiony \u2014 uruchomi si\u0119 na \u017c\u0105danie",
    "running": "uruchomiony",
    "stopped": "zatrzymany",
    "UmbertoIndexer is {status}": "UmbertoIndexer jest {status}",
    "Service running": "Us\u0142uga uruchomiona",
    "Service stopped": "Us\u0142uga zatrzymana",
    "Service started": "Us\u0142uga uruchomiona",
    "Stop service": "Zatrzymaj us\u0142ug\u0119",
    "Start service": "Uruchom us\u0142ug\u0119",
    "Service removed": "Us\u0142uga usuni\u0119ta",
    "Install service\u2026": "Zainstaluj us\u0142ug\u0119\u2026",
    "Install & Start": "Zainstaluj i uruchom",
    "Page {n}": "Strona {n}",
    " \u2014 end of results": " \u2014 koniec wynik\u00f3w",
    "\u2190 Previous": "\u2190 Poprzednia",
    "Next \u2192": "Nast\u0119pna \u2192",
    "\u2190 Back": "\u2190 Wstecz",
    "Error loading documents: {error}": "B\u0142\u0105d \u0142adowania dokument\u00f3w: {error}",
    "Removed {title}": "Usuni\u0119to {title}",
    "Failed to remove: {error}": "Nie uda\u0142o si\u0119 usun\u0105\u0107: {error}",
    "\u2190 Prev": "\u2190 Poprzednia",
    "Showing {start}\u2013{end} of {total} documents": "Wy\u015bwietlanie {start}\u2013{end} z {total} dokument\u00f3w",
    "Page {page} / {total}": "Strona {page} / {total}",
    "Model": "Model",
    "Custom model ID": "Niestandardowy ID modelu",
    "Custom model ID (optional)": "Niestandardowy ID modelu (opcjonalnie)",
    "The default collection '{name}' cannot be deleted.": "Domy\u015blna kolekcja '{name}' nie mo\u017ce by\u0107 usuni\u0119ta.",
    "Collection '{name}' deleted.": "Kolekcja '{name}' usuni\u0119ta.",
    "Cleanup issues: {detail}": "Problemy z czyszczeniem danych: {detail}",
    "Collection '{name}' created!": "Kolekcja '{name}' utworzona!",
    "Embedding model updated for '{name}'.": "Model osadzania zaktualizowany dla '{name}'.",
    "Path must be absolute (e.g. D:\\\\Umberto\\\\data).": "\u015acie\u017cka musi by\u0107 bezwzgl\u0119dna (np. D:\\\\Umberto\\\\data).",
    "No change \u2014 already using that directory.": "Brak zmian \u2014 ten katalog jest ju\u017c u\u017cywany.",
    "Saved. Restart the app to apply the new data directory: `{path}`": "Zapisano. Uruchom ponownie aplikacj\u0119, aby zastosowa\u0107 nowy katalog danych: `{path}`",
    "After restarting, run the migration script if you want to move existing data:": "Po ponownym uruchomieniu uruchom skrypt migracji, je\u0301li chcesz przenie\u015b\u0107 istniej\u0105ce dane:",
    "Connected to Qdrant at {url}": "Po\u0142\u0105czono z Qdrant pod {url}",
    "All indices, collections, and worker state will be stored here. Change the path if your default drive has limited space.": "Wszystkie indeksy, kolekcje i stan workera b\u0119d\u0105 przechowywane tutaj. Zmie\u0144 \u015bcie\u017ck\u0119, je\u0301li Tw\u00f3j domy\u015blny dysk ma ograniczon\u0105 przestrze\u0144.",
    "Must be an absolute path.": "\u015acie\u017cka musi by\u0107 bezwzgl\u0119dna.",
    "Saved. **Restart the app** to apply `{path}`, then re-run setup.": "Zapisano. **Uruchom ponownie aplikacj\u0119**, aby zastosowa\u0107 `{path}`, a nast\u0119pnie ponownie uruchom konfiguracj\u0119.",
    "Run the migration script if you have existing data:": "Uruchom skrypt migracji, je\u0301li masz istniej\u0105ce dane:",
    "Umberto requires a running [Qdrant](https://qdrant.tech) instance. If you used the installer, it's already running.": "Umberto wymaga dzia\u0142aj\u0105cej instancji [Qdrant](https://qdrant.tech). Je\u0301li u\u017cy\u0142e\u0301 instalatora, jest ju\u017c uruchomiony.",
    "You can also click Skip setup (top right) and configure Qdrant later in Settings.": "Mo\u017cesz r\u00f3wnie\u017c klikn\u0105\u0107 \u201ePomi\u0144 konfiguracj\u0119\u201d (w prawym g\u00f3rnym rogu) i skonfigurowa\u0107 Qdrant p\u00f3\u017aniej w Ustawieniach.",
    "A collection groups documents that share an embedding model and Qdrant namespace.": "Kolekcja grupuje dokumenty, kt\u00f3re wsp\u00f3\u0142dziel\u0105 model osadzania i przestrze\u0144 nazw Qdrant.",
    "Collections already exist: {names}. You can add another or continue.": "Kolekcje ju\u017c istniej\u0105: {names}. Mo\u017cesz doda\u0107 kolejn\u0105 lub kontynuowa\u0107.",
    "Collection **{name}** created.": "Kolekcja **{name}** utworzona.",
    "The background worker will index your documents. You can start it now or come back later via the sidebar.": "Worker w tle zaindeksuje Twoje dokumenty. Mo\u017cesz uruchomi\u0107 go teraz lub wr\u00f3ci\u0107 p\u00f3\u017aniej poprzez panel boczny.",
    "Embedding model could not be loaded ({error}). Semantic search will be unavailable.": "Model osadzania nie m\u00f3g\u0142 zosta\u0107 za\u0142adowany ({error}). Wyszukiwanie semantyczne b\u0119dzie niedost\u0119pne.",
    "Umberto - GPU-Accelerated Semantic Search | Built with Streamlit": "Umberto \u2014 wyszukiwarka semantyczna z akceleracj\u0105 GPU | Zbudowano w Streamlit",
    "All indices, collections, and worker state are stored here. Change this if your default drive has limited space.": "Wszystkie indeksy, kolekcje i stan workera s\u0105 przechowywane tutaj. Zmie\u0144 to, je\u0301li Tw\u00f3j domy\u015blny dysk ma ograniczon\u0105 przestrze\u0144.",
    "**Created:**": "**Utworzono:**",
    "**Description:**": "**Opis:**",
    "**Source Folders:**": "**Foldery \u017ar\u00f3d\u0142owe:**",
    "**Embedding Model:**": "**Model osadzania:**",
    " documents": " dokumenty",
    " chunks": " fragmenty",
    "Chunks: {count}": "Fragmenty: {count}",
    "Modified: {mtime}": "Zmodyfikowano: {mtime}",
    "Leave empty to skip": "Pozostaw puste, aby pomin\u0105\u0107",
    "Installs the indexing worker as a Windows service so it stays running in the background, even after reboot. Requires Administrator privileges.": "Instaluje worker indeksuj\u0105cy jako us\u0142ug\u0119 Windows, dzi\u0119ki czemu dzia\u0142a w tle nawet po restarcie. Wymaga uprawnie\u0144 Administratora.",
    "\u26a0\ufe0f Changing the model requires re-indexing all documents in this collection because vector dimensions may differ.": "\u26a0\ufe0f Zmiana modelu wymaga ponownego indeksowania wszystkich dokument\u00f3w w tej kolekcji, poniewa\u017c wymiary wektor\u00f3w mog\u0105 si\u0119 r\u00f3\u017cni\u0107.",
    "{count} documents": "{count} dokument\u00f3w",
    "Search error: {error}": "B\u0142\u0105d wyszukiwania: {error}",
    "Preview error: {error}": "B\u0142\u0105d podgl\u0105du: {error}",
    "Enter an absolute path. The app must be restarted for the change to take effect.": "Wprowad\u017a bezwzgl\u0119dn\u0105 \u015bcie\u017ck\u0119. Aby zmiana zadzia\u0142a\u0142a, aplikacja musi zosta\u0107 ponownie uruchomiona.",
    "**Active:** `{active}`\n\n**Settings file:** `{file}`": "**Aktywny:** `{active}`\n\n**Plik ustawie\u0144:** `{file}`",
    "e.g. Zotero": "np. Zotero",
    "The folder Umberto will index. You can change this later.": "Folder, kt\u00f3ry Umberto zaindeksuje. Mo\u017cesz to zmieni\u0107 p\u00f3\u017aniej.",
    "org/model-name \u2014 leave empty to use default": "org/nazwa-modelu \u2014 pozostaw puste, aby u\u017cy\u0107 domy\u015blnego",
    "org/model-name": "org/nazwa-modelu",
    "Edit source folders\u2026": "Edytuj katalogi\u017a\u00f3r\u00f3dne\u2026",
    "Folders scanned by the Index tab. The first one pre-fills the input directory.": "Katalogi skanowane w zak\u0142adce Indeks. Pierwszy wype\u0142nia domy\u015blnie katalog wej\u015bciowy.",
    "Remove": "Usu\u0144",
    "Source folders updated for '{name}'.": "Katalogi \u017ar\u00f3dne zaktualizowane dla \'{name}\'.",
    "Add folder path": "\u015acie\u017cka nowego katalogu",
    "Add folder": "Dodaj katalog",
    "Enter a folder path to add": "Wpisz \u015bcie\u017ck\u0119 katalogu do dodania",
    "Full text": "Pełna treść",
    "Loading full text...": "Ładowanie pełnej treści...",
    "Full document": "Pełny dokument",
    "No text available": "Brak dostępnej treści",
    "← Prev": "← Wstecz",
    "Next →": "Dalej →",
    "Export page as JSON": "Eksportuj stronę jako JSON",
    "Page size": "Rozmiar strony",
    "Recent jobs": "Ostatnie zadania",
    "Housekeeping": "Konserwacja",
    "Prune orphans (dry run)": "Usuń zguby (symulacja)",
    "Prune orphans (execute)": "Usuń zguby (wykonaj)",
    "Prune failed": "Oczyszczanie nie powiodło się",
    "Checked {checked} files — no orphans to prune.": "Sprawdzono {checked} plików — brak zgub do usunięcia.",
    "{count} orphan file(s) found (nothing deleted in dry run).": "Znaleziono {count} zgub (w symulacji nic nie usunięto).",
    "Prune complete: deleted {deleted} orphan record group(s) (checked {checked}, missing {missing}).": "Oczyszczanie zakończone: usunięto {deleted} grup(y) rekordów (sprawdzono {checked}, brakujące {missing}).",
    "Scanning…": "Skanowanie…",
    "Pruning…": "Oczyszczanie…",
    "Rebuilding…": "Przebudowanie…",
    "Rebuild keywords": "Przebuduj słowa kluczowe",
    "Start rebuild": "Rozpoczęj przebudowę",
    "Scans the whole Qdrant collection and rewrites the keyword index. This can take a long time.": "Skanuje całą kolekcję Qdrant i przepisuje indeks słów kluczowych. Może to zająć dużo czasu.",
    "Rebuilt keyword index with {n} documents.": "Przebudowano indeks słów kluczowych z {n} dokumentami.",
    "Change embedding model…": "Zmień model osadzeń…",
    "Error: {error}": "Błąd: {error}",
    "Metadata schema…": "Schemat metadanych…",
    "Metadata filters": "Filtry metadanych",
    "Fields resolved at index time into filterable payload keys. Sources: payload (already in extraction metadata), file_mtime_year (year from the file timestamp), sidecar (JSON sidecar file).": "Pola są rozwiązywane w czasie indeksowania do filtrowalnych kluczy payloadu. źródła: payload (już w metadanych ekstrakcji), file_mtime_year (rok ze znacznika czasu pliku), sidecar (pliki JSON towarzyszyące).",
    "Key": "Klucz",
    "Type": "Typ",
    "Source": "Żródło",
    "Sidecar key": "Klucz sidecar",
    "Sidecar pattern": "Wzorzec sidecar",
    "Add field": "Dodaj pole",
    "Save schema": "Zapisz schemat",
    "**Active URL:** `{active}`": "**Aktywny adres URL:** `{active}`",
    "Connection settings. Changes apply after restarting the app.": "Ustawienia połączenia. Zmiany zostaną zastosowane po ponownym uruchomieniu aplikacji.",
    "Qdrant API key": "Klucz API Qdrant",
    "Connecting…": "Łączenie…",
    "Save Qdrant settings": "Zapisz ustawienia Qdrant",
    "Saved. Restart the app to apply.": "Zapisano. Uruchom aplikację ponownie, aby zastosować zmiany.",
    "Save failed: {error}": "Zapis nie powiódł się: {error}",
    "Worker diagnostics": "Diagnostyka workera",
    "Status file written {age} ago": "Plik statusu zapisany {age} temu",
    "No status file yet (worker has not run)": "Brak pliku statusu (worker jeszcze nie działał)",
    "Worker log is empty": "Dziennik workera jest pusty",
    "Collection stats": "Statystyki kolekcji",
    "Show stats": "Pokaż statystyki",
    "Qdrant is not reachable — point counts unavailable": "Qdrant jest niedostępny — liczebnik punktów niedostępny",
    "Backup & restore": "Kopia zapasowa i przywracanie",
    "Backs up collections, jobs, worker status, settings, and per-document metadata sidecars. Qdrant and full-text indexes are NOT included (they can be rebuilt).": "Kopia obejmuje kolekcje, zadania, status workera, ustawienia i metadane sidecar dokumentów. Indeksy Qdrant i pełnotekstowe NIE są uwzględnione (można je odbudować).",
    "Download backup (.zip)": "Pobierz kopię zapasową (.zip)",
    "Restore from backup (.zip)": "Przywróć z kopii zapasowej (.zip)",
    "I understand this overwrites the current collections/jobs/status/settings metadata": "Rozumiem, że nadpisze to biecące metadane kolekcji/zadań/statusu/ustawień",
    "Restore": "Przywróć",
    "Restored {n} files. Restart the app to pick them up.": "Przywrócono {n} plików. Uruchom aplikację ponownie, aby je załadować.",
    "Restore failed: {error}": "Przywracanie nie powiodło się: {error}",
    "⧉ {n} other copies in library": "⧉ {n} inne kopie w bibliotece",
    "Show copies": "Pokaż kopie",
}


def _get_ui_language() -> str:
    lang = st.session_state.get("_ui_language", "en")
    return lang if lang in _LANG_OPTIONS else "en"


def _t(text: str, **kwargs) -> str:
    translated = _I18N_PL.get(text, text) if _get_ui_language() == "pl" else text
    if not kwargs:
        return translated
    try:
        return translated.format(**kwargs)
    except (IndexError, KeyError, ValueError):
        return translated


def _lang_label(code: str) -> str:
    return _LANG_OPTIONS.get(code, code)

# Page config
st.set_page_config(
    page_title=_t("Umberto Search"),
    page_icon=ICON_PATH,
    layout="wide",
    initial_sidebar_state="expanded"
)


# ---------------------------------------------------------------------------
# Cached heavy resources — shared across all sessions in the process
# ---------------------------------------------------------------------------

@st.cache_resource
def _get_collection_manager() -> CollectionManager:
    return CollectionManager()


@st.cache_resource
def _get_index_service(collection_name: str, embedding_model: Optional[str] = None) -> UnifiedIndexService:
    """One cached instance per (collection_name, embedding_model) pair."""
    config = IndexConfig(collection_name=collection_name)
    config.qdrant_connection_mode = "docker"
    if embedding_model:
        config.embedding_model = embedding_model
    config.skip_embedding = False
    return UnifiedIndexService(config)


def _collection_index_service(name: str) -> UnifiedIndexService:
    """Return the cached index service for a collection, respecting its embedding model."""
    col = _get_collection_manager().get_collection(name)
    return _get_index_service(name, embedding_model=col.embedding_model if col else None)


@st.cache_data(ttl=30)
def _get_collections_list() -> list:
    """Cache the collections list for 30 seconds."""
    return _get_collection_manager().get_collections_list() or ["umberto"]


@st.cache_data(ttl=30)
def _get_active_collection() -> str:
    mgr = _get_collection_manager()
    name = mgr.get_active_collection_name()
    if not name:
        cols = mgr.get_collections_list()
        name = cols[0] if cols else ""
    return name


@st.cache_data(ttl=60)
def _get_all_collections():
    return _get_collection_manager().get_collections()


@st.cache_data(ttl=5, show_spinner=False)
def _file_exists(path: str) -> bool:
    return os.path.exists(path)


def _open_file_path(file_path: str) -> None:
    """Open a document with the OS default handler — no shell involved (R22).

    The old code ran `subprocess.Popen(["start", "", file_path], shell=True)`,
    which executed arbitrary commands for filenames containing & | etc.
    """
    import subprocess

    try:
        if sys.platform.startswith("win"):
            os.startfile(file_path)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(
                ["open", file_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            subprocess.Popen(
                ["xdg-open", file_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    except Exception:
        pass  # caller shows feedback on failure


@st.cache_resource
def _get_lightweight_qdrant_client():
    """Bare Qdrant client for point counts — no index service (R22).

    The old fallback built a full UnifiedIndexService (which loads an
    embedding model) just to call get_collection().
    """
    from qdrant_client import QdrantClient

    import src.config as app_config

    return QdrantClient(url=app_config.QDRANT_URL, api_key=app_config.QDRANT_API_KEY or None)


def _qdrant_point_count(collection_name: str) -> int:
    try:
        info = _get_lightweight_qdrant_client().get_collection(collection_name)
        return int(info.points_count or 0)
    except Exception:
        return 0


def _extract_preview(file_path: str, max_chars: int = 5000) -> str:
    """Extract text from *file_path* for the preview pane.

    Returns the extracted text (truncated to *max_chars*), or "" when the
    file format is unsupported or extraction failed.
    """
    try:
        from src.services.document_extractor import DocumentExtractor

        result = DocumentExtractor().extract(file_path)
        if result is not None and getattr(result, "success", False):
            return (result.text or "")[:max_chars]
    except Exception:
        pass
    return ""


# Results per page — each page fetches exactly this many from the backend
_PAGE_SIZE = 10


# ---------------------------------------------------------------------------
# First-run wizard
# ---------------------------------------------------------------------------

def _test_qdrant(url: str) -> tuple[bool, str]:
    """Try to reach Qdrant at *url*. Returns (ok, message)."""
    try:
        from qdrant_client import QdrantClient
        client = QdrantClient(url=url, timeout=5)
        client.get_collections()
        return True, _t("Connected to Qdrant at {url}", url=url)
    except Exception as exc:
        return False, str(exc)


def _wizard() -> None:
    """Full-screen first-run setup wizard. Calls st.stop() so the main UI
    does not render until setup is complete (or explicitly skipped)."""

    step = st.session_state.get("_wizard_step", 1)

    # Header
    st.title(_t("Welcome to Umberto"))
    st.caption(_t("Let's get you set up. This only takes a minute."))

    # Skip link — top right
    _, _lang_col, _skip_col = st.columns([5, 2, 1])
    with _lang_col:
        st.selectbox(
            _t("Language"),
            options=list(_LANG_OPTIONS.keys()),
            format_func=_lang_label,
            key="_ui_language",
        )
    with _skip_col:
        if st.button(_t("Skip setup"), key="_wizard_skip"):
            _CONFIGURED_SENTINEL.parent.mkdir(parents=True, exist_ok=True)
            _CONFIGURED_SENTINEL.write_text("skipped", encoding="utf-8")
            st.rerun()

    st.divider()

    # Progress indicator
    _labels = [_t("Data directory"), _t("Qdrant"), _t("Collection"), _t("Done")]
    _cols = st.columns(4)
    for _i, (_col, _lbl) in enumerate(zip(_cols, _labels), start=1):
        with _col:
            if _i < step:
                st.markdown(f":white_check_mark: **{_lbl}**")
            elif _i == step:
                st.markdown(f":large_blue_circle: **{_lbl}**")
            else:
                st.markdown(f":white_circle: {_lbl}")

    st.divider()

    # ------------------------------------------------------------------
    # Step 1 — Data directory
    # ------------------------------------------------------------------
    if step == 1:
        st.subheader(_t("Step 1 — Data directory"))
        st.markdown(
            _t("All indices, collections, and worker state will be stored here. Change the path if your default drive has limited space.")
        )
        _dir_input = st.text_input(
            _t("Data directory"),
            value=str(_APP_DATA_DIR),
            help=_t("Must be an absolute path."),
            key="_wiz_data_dir",
        )
        if st.button(_t("Confirm"), type="primary", key="_wiz_step1_ok"):
            _p = Path(_dir_input.strip())
            if not _p.is_absolute():
                st.error(_t("Path must be absolute."))
            else:
                if str(_p) != str(_APP_DATA_DIR):
                    _save_data_dir(_p)
                    st.success(_t("Saved. **Restart the app** to apply `{path}`, then re-run setup.", path=str(_p)))
                    st.info(
                        _t("Run the migration script if you have existing data:") + "\n\n"
                        "```\n.venv\\Scripts\\python scripts/migrate_data_dir.py --confirm\n```"
                    )
                    st.stop()
                else:
                    st.session_state["_wizard_step"] = 2
                    st.rerun()

    # ------------------------------------------------------------------
    # Step 2 — Qdrant connection
    # ------------------------------------------------------------------
    elif step == 2:
        st.subheader(_t("Step 2 — Qdrant connection"))
        st.markdown(
            _t("Umberto requires a running [Qdrant](https://qdrant.tech) instance. If you used the installer, it's already running.")
        )
        _url_input = st.text_input(
            _t("Qdrant URL"),
            value=_QDRANT_URL,
            key="_wiz_qdrant_url",
        )
        _c1, _c2 = st.columns([2, 5])
        with _c1:
            if st.button(_t("Test connection"), key="_wiz_test_qdrant"):
                with st.spinner(_t("Connecting...")):
                    _ok, _msg = _test_qdrant(_url_input.strip())
                st.session_state["_wiz_qdrant_ok"] = _ok
                st.session_state["_wiz_qdrant_msg"] = _msg

        _qdrant_ok = st.session_state.get("_wiz_qdrant_ok")
        _qdrant_msg = st.session_state.get("_wiz_qdrant_msg", "")
        if _qdrant_ok is True:
            st.success(_qdrant_msg)
        elif _qdrant_ok is False:
            st.error(f"{_t('Could not connect:')} {_qdrant_msg}")
            with st.expander(_t("How to start Qdrant")):
                st.code(
                    "docker run -d --name umberto-qdrant \\\n"
                    "  -p 6333:6333 \\\n"
                    "  -v umberto-qdrant-storage:/qdrant/storage \\\n"
                    "  --restart always \\\n"
                    "  qdrant/qdrant",
                    language="bash",
                )

        _back, _next = st.columns([1, 6])
        with _back:
            if st.button(_t("Back"), key="_wiz_step2_back"):
                st.session_state["_wizard_step"] = 1
                st.rerun()
        with _next:
            if st.button(
                _t("Continue"),
                type="primary",
                key="_wiz_step2_ok",
                disabled=not _qdrant_ok,
            ):
                if _url_input.strip() != _QDRANT_URL:
                    _save_qdrant_url(_url_input.strip())
                st.session_state["_wizard_step"] = 3
                st.rerun()

        st.caption(_t("You can also click Skip setup (top right) and configure Qdrant later in Settings."))

    # ------------------------------------------------------------------
    # Step 3 — First collection
    # ------------------------------------------------------------------
    elif step == 3:
        st.subheader(_t("Step 3 — Create your first collection"))
        st.markdown(_t("A collection groups documents that share an embedding model and Qdrant namespace."))

        _mgr = _get_collection_manager()
        _existing = _mgr.get_collections_list()

        if _existing:
            st.info(_t("Collections already exist: {names}. You can add another or continue.", names=", ".join(_existing)))

        _name = st.text_input(_t("Collection name"), placeholder=_t("e.g. Zotero"), key="_wiz_col_name")
        _desc = st.text_input(_t("Description (optional)"), key="_wiz_col_desc")
        _src  = st.text_input(
            _t("Source folder"),
            placeholder="C:\\Users\\You\\Documents",
            help=_t("The folder Umberto will index. You can change this later."),
            key="_wiz_col_src",
        )
        _model_val = st.selectbox(
            _t("Embedding model"),
            options=_MODEL_VALUES,
            format_func=lambda v: _MODEL_LABELS.get(v, v or "Default"),
            key="_wiz_col_model",
        )

        _back2, _create, _skip_col2 = st.columns([1, 2, 4])
        with _back2:
            if st.button(_t("Back"), key="_wiz_step3_back"):
                st.session_state["_wizard_step"] = 2
                st.rerun()
        with _create:
            if st.button(_t("Create collection"), type="primary", key="_wiz_step3_create"):
                if not _name:
                    st.error(_t("Please enter a collection name"))
                else:
                    _col = Collection(
                        name=_name,
                        description=_desc or "",
                        embedding_model=_model_val or None,
                        source_folders=[_src] if _src else [],
                    )
                    _mgr.add_collection(_col)
                    _get_all_collections.clear()
                    _get_collections_list.clear()
                    st.session_state["_wizard_new_collection"] = _name
                    st.session_state["_wizard_step"] = 4
                    st.rerun()
        with _skip_col2:
            if st.button(_t("Skip — I'll create collections later"), key="_wiz_step3_skip"):
                st.session_state["_wizard_step"] = 4
                st.rerun()

    # ------------------------------------------------------------------
    # Step 4 — Start indexing + finish
    # ------------------------------------------------------------------
    elif step == 4:
        st.subheader(_t("Step 4 — Start indexing"))
        _new_col = st.session_state.get("_wizard_new_collection")

        if _new_col:
            st.success(_t("Collection **{name}** created.", name=_new_col))
            _col_obj = _get_collection_manager().get_collection(_new_col)
            _src_hint = (
                _col_obj.source_folders[0]
                if _col_obj and _col_obj.source_folders
                else ""
            )
            st.markdown(
                _t("The background worker will index your documents. You can start it now or come back later via the sidebar.")
            )
            _idx_dir = st.text_input(
                _t("Directory to index"),
                value=_src_hint,
                key="_wiz_idx_dir",
            )
            if st.button(_t("Start indexing now"), key="_wiz_start_indexing"):
                if not _idx_dir or not os.path.exists(_idx_dir):
                    st.error(_t("Directory not found."))
                else:
                    worker_client.submit_job(
                        collection=_new_col,
                        input_dir=_idx_dir,
                        new_only=True,
                        resume=True,
                    )
                    worker_client.ensure_worker_running()
                    st.success(_t("Indexing started! You can monitor progress in the sidebar."))
        else:
            st.info(_t("No collection was created. You can create one in the Collections tab."))

        st.divider()
        if st.button(_t("Finish setup"), type="primary", key="_wiz_finish"):
            _CONFIGURED_SENTINEL.parent.mkdir(parents=True, exist_ok=True)
            _CONFIGURED_SENTINEL.write_text("configured", encoding="utf-8")
            # Clear caches so the main app picks up the new collection
            _get_all_collections.clear()
            _get_collections_list.clear()
            _get_active_collection.clear()
            st.rerun()


# ---------------------------------------------------------------------------
# Run wizard on first launch; fall through to main UI once configured
# ---------------------------------------------------------------------------

if not _CONFIGURED_SENTINEL.exists():
    _wizard()
    st.stop()


# ---------------------------------------------------------------------------
# Worker status panel — isolated fragment that auto-refreshes. When the
# worker is idle the render is a single static line (cheap).  When the
# worker is active it shows the full progress + cancel button.
# ---------------------------------------------------------------------------

@st.fragment(run_every=5)
def _worker_status_panel(collection: str) -> None:
    """Renders status badge, Start Indexing, and Cancel.
    Must be called inside ``with st.sidebar:``."""
    in_dir: str = st.session_state.get("input_dir", "")
    n_only: bool = st.session_state.get("_new_only", True)
    rsm: bool = st.session_state.get("_resume", True)

    _wstatus = worker_client.get_status()
    _wstate = _wstatus.get("state", "not_running")
    _wprogress = _wstatus.get("progress", {})

    if _wstate == "running":
        _idx = _wprogress.get("indexed", 0)
        _tot = _wprogress.get("total", 0)
        _fail = _wprogress.get("failed", 0)
        _pct = (_idx / _tot) if _tot > 0 else 0.0
        st.progress(_pct, text=_t("Indexing\u2026 {indexed}/{total} files", indexed=_idx, total=_tot))
        if _fail:
            st.caption(_t("{count} failed", count=_fail))
        if st.button(_t("Cancel"), key="cancel_indexing"):
            worker_client.cancel_current_job()
            st.rerun()
    elif _wstate == "error":
        _err = _wstatus.get("last_error", "unknown error")
        st.error(_t("Worker error: {error}", error=_err))
    elif _wstate == "idle":
        _src = ""
        if worker_client.is_service_running():
            _src = _t(" (managed by UmbertoIndexer service)")
        elif worker_client.is_worker_running():
            _src = _t(" (background process)")
        st.caption(_t("Worker idle") + _src + _t(" \u2014 ready for jobs"))
    else:
        if worker_client.is_worker_running() or worker_client.is_service_running():
            st.caption(_t("Worker starting\u2026"))
        else:
            st.caption(_t("Worker not running \u2014 will start on demand"))

    _col_r, _col_btn = st.columns([3, 1])
    with _col_btn:
        if st.button("\u21ba", key="refresh_worker_status", help=_t("Refresh worker status")):
            st.rerun()

    if st.button(_t("Start Indexing"), type="primary", disabled=not in_dir):
        if not os.path.exists(in_dir):
            st.error(_t("Directory not found"))
        else:
            worker_client.submit_job(
                collection=collection,
                input_dir=in_dir,
                new_only=n_only,
                resume=rsm,
            )
            worker_client.ensure_worker_running()
            st.session_state["_indexing_flash"] = _t("Indexing job queued.")
            st.rerun(scope="app")

    # Render any preserved flash message from a previous button press.
    _flash = st.session_state.pop("_indexing_flash", None)
    if _flash:
        st.success(_flash)

    # --- Queue visibility: recent jobs for this collection ---
    _queue = worker_client.get_queue(collection, limit=5)
    if _queue:
        with st.expander(_t("Recent jobs"), expanded=False):
            for _j in _queue:
                st.caption(
                    f"{_j.get('status', '?')} \u00b7 {_j.get('submitted_at', '')[:16]} \u00b7 {_j.get('job_id', '')[:8]}"
                )
    # --- Housekeeping: prune orphan file pointers ---
    with st.expander(_t("Housekeeping"), expanded=False):
        if st.button(_t("Prune orphans (dry run)"), key="prune_dry"):
            with st.spinner(_t("Scanning\u2026")):
                _pr = _run_prune(collection, dry_run=True)
            _show_prune_result(_pr)
        if st.button(_t("Prune orphans (execute)"), key="prune_exec", type="secondary"):
            with st.spinner(_t("Pruning\u2026")):
                _pr = _run_prune(collection, dry_run=False)
            _show_prune_result(_pr)
            st.rerun(scope="app")


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.image(ICON_PATH, width=48)
st.sidebar.title("Umberto")
from src._version import __version__ as _UMBERTO_VERSION
st.sidebar.caption(f"v{_UMBERTO_VERSION}")
st.sidebar.selectbox(
    _t("Language"),
    options=list(_LANG_OPTIONS.keys()),
    format_func=_lang_label,
    key="_ui_language",
)

collections = _get_collections_list()
active_collection = _get_active_collection()

selected_collection = st.sidebar.selectbox(
    _t("Collection"),
    collections,
    index=collections.index(active_collection) if active_collection in collections else 0,
)

collection_manager = _get_collection_manager()
if selected_collection != active_collection:
    collection_manager.set_active(selected_collection)

st.sidebar.divider()

# ---------------------------------------------------------------------------
# Indexing section in sidebar
# ---------------------------------------------------------------------------

st.sidebar.subheader(_t("Index Documents"))

# Pre-fill the input dir from the collection's first configured source folder
_active_col_obj = collection_manager.get_collection(selected_collection)
_default_input_dir = (
    _active_col_obj.source_folders[0]
    if _active_col_obj and _active_col_obj.source_folders
    else ""
)

# Preserve user's typed path across reruns; reset only when the collection changes
if st.session_state.get("_input_dir_collection") != selected_collection:
    st.session_state["_input_dir_collection"] = selected_collection
    st.session_state["input_dir"] = _default_input_dir

input_dir = st.sidebar.text_input(
    _t("Input Directory"),
    key="input_dir",
    placeholder="C:\\Users\\Admin\\Zotero\\storage"
)

col1, col2 = st.sidebar.columns(2)
with col1:
    st.checkbox(_t("New only"), value=True, key="_new_only")
with col2:
    st.checkbox(_t("Resume"), value=True, key="_resume")

with st.sidebar:
    _worker_status_panel(collection=selected_collection)

    # ------------------------------------------------------------------
    # Service management (Windows only)
    # ------------------------------------------------------------------
    _svc_installed = worker_client.is_service_installed()
    _svc_running = worker_client.is_service_running()
    if _svc_installed:
        _svc_label = _t("UmbertoIndexer is {status}", status=_t("running") if _svc_running else _t("stopped"))
        with st.expander(f"\u2699\uFE0F {_svc_label}", expanded=not _svc_running):
            _c1, _c2 = st.columns(2)
            with _c1:
                if _svc_running:
                    if st.button(_t("Stop service"), key="stop_service", width="stretch"):
                        ok, err = worker_client.stop_service()
                        if not ok:
                            st.session_state["_svc_last_err"] = err
                        st.rerun()
                else:
                    if st.button(_t("Start service"), key="start_service", width="stretch"):
                        ok, err = worker_client.start_service()
                        if not ok:
                            st.session_state["_svc_last_err"] = err
                        st.rerun()
            with _c2:
                if st.button(_t("Remove"), key="remove_service", width="stretch"):
                    ok, err = worker_client.remove_service()
                    if not ok:
                        st.session_state["_svc_last_err"] = err
                    else:
                        st.rerun()

        # Show error from last action if any
        _svc_last_err = st.session_state.pop("_svc_last_err", None)
        if _svc_last_err:
            st.error(_svc_last_err)
        # Show status flash only when state actually changed after rerun
        _svc_was = st.session_state.get("_svc_was_running")
        if _svc_was is not None and _svc_was != _svc_running:
            msg = _t("Service started") if _svc_running else _t("Service stopped")
            st.success(msg)
        st.session_state["_svc_was_running"] = _svc_running
    else:
        with st.expander(_t("Install service\u2026")):
            st.caption(_t("Installs the indexing worker as a Windows service so it stays running in the background, even after reboot. Requires Administrator privileges."))
            if st.button(_t("Install & Start"), key="install_service", width="stretch"):
                ok, err = worker_client.install_service()
                if ok:
                    st.rerun()
                else:
                    st.error(f"Failed to install service: {err}")

    # ------------------------------------------------------------------
    # Worker diagnostics (status file age + recent worker log lines)
    # ------------------------------------------------------------------
    with st.expander(_t("Worker diagnostics")):
        import time as _time
        try:
            from src.config import STATUS_FILE as _STATUS_FILE
            _age_s = int(_time.time() - _STATUS_FILE.stat().st_mtime)
            if _age_s >= 3600:
                _age = f"{_age_s // 3600}h {(_age_s % 3600) // 60}m"
            elif _age_s >= 60:
                _age = f"{_age_s // 60}m {_age_s % 60}s"
            else:
                _age = f"{_age_s}s"
            st.caption(_t("Status file written {age} ago", age=_age))
        except (FileNotFoundError, OSError):
            st.caption(_t("No status file yet (worker has not run)"))
        _log_path = _APP_DATA_DIR / "worker_stderr.log"
        if not _log_path.is_file():
            _log_path = _APP_DATA_DIR / "worker_stdout.log"
        if _log_path.is_file():
            try:
                _log_lines = [l for l in _log_path.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
                if _log_lines:
                    st.code("\n".join(_log_lines[-8:]), language=None)
                else:
                    st.caption(_t("Worker log is empty"))
            except OSError:
                pass

# ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------

st.title(f" {selected_collection}")

# ---------------------------------------------------------------------------
# Pre-warm the embedding model eagerly so the FIRST search does not silently
# freeze for 10–60 seconds.  The spinner gives the user feedback.
# ---------------------------------------------------------------------------
if not st.session_state.get("_embedding_warmed"):
    try:
        _svc = _collection_index_service(selected_collection)
        with st.spinner(_t("Loading embedding model\u2026")):
            _svc._ensure_embedding_loaded()
    except Exception as _e:
        st.warning(_t("Embedding model could not be loaded ({error}). Semantic search will be unavailable.", error=str(_e)))
    st.session_state["_embedding_warmed"] = True

tab_search, tab_documents, tab_collections, tab_dupes, tab_settings = st.tabs(
    [_t("Search"), _t("Documents"), _t("Collections"), _t("Duplicates"), _t("Settings")]
)

# ---------------------------------------------------------------------------
# Search Tab
# ---------------------------------------------------------------------------

with tab_search:
    with st.form("search_form"):
        query = st.text_input(_t("Search"), placeholder=_t("Enter your search query..."), label_visibility="collapsed")

        search_mode = st.radio(
            _t("Search Mode"),
            options=[k for k, _ in _SEARCH_MODE_OPTIONS],
            format_func=lambda v: _t(_SEARCH_MODE_LABELS.get(v, v)),
            horizontal=True,
        )

        # Page size (results per page) — session-persistent.
        _page_size = st.selectbox(
            _t("Page size"), options=[10, 20, 50], index=0,
            key="_page_size", format_func=lambda v: f"{v} per page",
        )

        # Per-collection metadata filters (schema-driven; hidden when the
        # collection declares no schema).
        _meta_schema = _get_metadata_schema(selected_collection)
        query_filter = None
        if _meta_schema:
            _raw_filters: dict = {}
            with st.expander(_t("Metadata filters")):
                for _mf in _meta_schema:
                    _raw_filters[_mf.key] = st.text_input(
                        _mf.label or _mf.key, key=f"meta_filter_{_mf.key}")
            query_filter = _collect_metadata_filters(_meta_schema, _raw_filters) or None

        st.form_submit_button(_t("Search"), type="primary")

    # Reset to page 0 when the search identity changes
    query_key = (selected_collection, search_mode, query,
                 tuple(sorted((query_filter or {}).items())))
    if query_key != st.session_state.get("_search_query_key"):
        # Clear any open full-text expanders from the previous search
        for k in list(st.session_state.keys()):
            if k.startswith("show_fulltext_"):
                del st.session_state[k]
        st.session_state["_search_query_key"] = query_key
        st.session_state["results_page"] = 0

    page = st.session_state.get("results_page", 0)
    offset = page * _page_size

    results = None
    if query:
        try:
            index_service = _collection_index_service(selected_collection)

            with st.spinner(_t("Searching...")):
                # Single code path for all modes (see _run_search): doc-level
                # dedup, safe query building, consistent chunk pagination.
                results = _run_search(
                    index_service, query, search_mode, _page_size + 1, offset,
                    # ^ +1 lookahead row: decides has_more (WP5)
                    query_filter=query_filter
                )

        except Exception as e:
            st.error(_t("Search error: {error}", error=e))
            results = []

    st.divider()

    if results is not None and query:
        # The service already dedups by doc_id and sorts by score
        # (UnifiedIndexService.search steps 5-6) — no client-side dedup
        # needed. The +1 lookahead row decides has_more (WP5).
        deduped, has_more = _paginate_search_results(results, _page_size)

        if deduped:
            st.write(f"**Page {page + 1}**" + ("" if has_more else _t(" \u2014 end of results")))
            _json_text = json.dumps(_results_to_json(deduped), indent=2, default=str)
            st.download_button(
                _t("Export page as JSON"),
                data=_json_text,
                file_name=f"umberto_results_page{page + 1}.json",
                mime="application/json",
                key=f"export_json_{page}",
            )

            for local_i, result in enumerate(deduped):
                i = offset + local_i + 1  # stable 1-based global index for widget keys
                with st.container():
                    col_result, col_score = st.columns([4, 1])
                    with col_result:
                        st.markdown(f"**{i}. {result.title}**")
                        file_path = result.file_path
                        st.code(file_path, language=None)

                        if _file_exists(file_path):
                            col_open, col_fulltext = st.columns([1, 4])
                            with col_open:
                                if st.button(_t("Open"), key=f"open_{i}"):
                                    _open_file_path(file_path)
                            with col_fulltext:
                                if st.button(_t("Full text"), key=f"fulltext_btn_{i}"):
                                    st.session_state[f"show_fulltext_{i}"] = not st.session_state.get(f"show_fulltext_{i}", False)
                                if st.session_state.get(f"show_fulltext_{i}"):
                                    with st.spinner(_t("Loading full text...")):
                                        try:
                                            chunks = index_service.qdrant.get_points_by_doc_id(result.doc_id)
                                            if chunks:
                                                texts = []
                                                for c in sorted(chunks, key=lambda x: x.payload.get("metadata", {}).get("chunk_index", 0)):
                                                    texts.append(c.payload.get("text", ""))
                                                full = "\n\n".join(texts)
                                                st.text_area(_t("Full document"), full, height=400, key=f"fulltext_{i}")
                                            else:
                                                st.caption(_t("No text available"))
                                        except Exception as e:
                                            st.error(_t("Error: {error}", error=e))
                        else:
                            st.caption(_t("File not found"))

                        # Duplicate-copies badge: several Zotero copies of the
                        # same paper (identical extracted text, distinct doc_ids)
                        _dup_count = getattr(result, "duplicate_count", 0) or 0
                        if _dup_count > 0:
                            st.caption(_t("⧉ {n} other copies in library", n=_dup_count))
                            _dup_paths = getattr(result, "duplicate_paths", None) or []
                            if _dup_paths:
                                with st.expander(_t("Show copies"), expanded=False):
                                    for _dp in _dup_paths:
                                        st.code(_dp, language=None)

                        # Snippet: best chunk text, longer
                        snippet = result.text or ""
                        if snippet:
                            st.write(snippet[:600] + ("..." if len(snippet) > 600 else ""))

                    with col_score:
                        score = result.final_score if hasattr(result, "final_score") else result.score
                        st.metric(_t("Score"), f"{score:.3f}")

                    st.divider()

            # Pagination controls — always shown when there is a query
            col_prev, col_info, col_next = st.columns([1, 2, 1])
            with col_prev:
                if st.button(_t("\u2190 Previous"), disabled=page == 0, key="page_prev"):
                    st.session_state["results_page"] = page - 1
                    st.rerun()
            with col_info:
                st.write(_t("Page {n}", n=page + 1))
                if not has_more:
                    st.caption(_t("No more results"))
            with col_next:
                if st.button(_t("Next \u2192"), disabled=not has_more, key="page_next"):
                    st.session_state["results_page"] = page + 1
                    st.rerun()

        else:
            if page > 0:
                st.info(_t("No more results on this page. Use ← Previous to go back."))
                col_prev2, _ = st.columns([1, 3])
                with col_prev2:
                    if st.button(_t("\u2190 Back"), key="page_prev_empty"):
                        st.session_state["results_page"] = page - 1
                        st.rerun()
            else:
                st.info(_t("No results found"))
    elif query and results is None:
        pass  # still loading

# ---------------------------------------------------------------------------
# Documents Tab
# ---------------------------------------------------------------------------

with tab_documents:
    st.subheader(_t("Indexed Documents"))

    _DOCS_PER_PAGE = 50

    try:
        index_service = _collection_index_service(selected_collection)
        docs = index_service.get_indexed_files_fast()

        if docs:
            st.write(_t("{count} documents", count=len(docs)))

            filter_text = st.text_input(_t("Filter documents"), placeholder=_t("Search by name..."))
            filtered_docs = docs
            if filter_text:
                fl = filter_text.lower()
                filtered_docs = [d for d in docs if fl in d[0].lower() or fl in d[1].lower()]

            # Paginate to avoid creating thousands of expander widgets per rerun
            total_docs = len(filtered_docs)
            total_doc_pages = max(1, (total_docs + _DOCS_PER_PAGE - 1) // _DOCS_PER_PAGE)

            if st.session_state.get("_docs_filter") != filter_text:
                st.session_state["_docs_filter"] = filter_text
                st.session_state["docs_page"] = 0

            doc_page = max(0, min(st.session_state.get("docs_page", 0), total_doc_pages - 1))
            doc_start = doc_page * _DOCS_PER_PAGE
            page_docs = filtered_docs[doc_start : doc_start + _DOCS_PER_PAGE]

            for file_path, title, chunk_count, mtime in page_docs:
                with st.expander(f"**{title or os.path.basename(file_path)}** ({chunk_count}{_t(' chunks')})"):
                    st.code(file_path)
                    st.write(_t("Chunks: {count}", count=chunk_count))
                    if mtime:
                        st.write(_t("Modified: {mtime}", mtime=mtime))

                    if st.button(_t("Remove"), key=f"remove_{file_path}"):
                        try:
                            # R22: resolve the real doc_id (doc_{md5}) via a
                            # filtered Qdrant scroll — the old basename guess
                            # never matched, so Remove was a silent no-op.
                            doc_id = index_service.find_doc_id_by_file_path(file_path)
                            if not doc_id:
                                st.error(_t("Failed to remove: {error}", error="document not found in vector index"))
                            else:
                                index_service.delete_document(doc_id)
                                st.success(_t("Removed {title}", title=title))
                                st.rerun()
                        except Exception as e:
                            st.error(_t("Failed to remove: {error}", error=e))

            st.write(_t("Showing {start}\u2013{end} of {total} documents", start=doc_start + 1, end=doc_start + len(page_docs), total=total_docs))

            if total_doc_pages > 1:
                dc1, dc2, dc3 = st.columns([1, 2, 1])
                with dc1:
                    if st.button(_t("← Prev"), disabled=doc_page == 0, key="doc_page_prev"):
                        st.session_state["docs_page"] = doc_page - 1
                        st.rerun()
                with dc2:
                    st.write(_t("Page {page} / {total}", page=doc_page + 1, total=total_doc_pages))
                with dc3:
                    if st.button(_t("Next →"), disabled=doc_page >= total_doc_pages - 1, key="doc_page_next"):
                        st.session_state["docs_page"] = doc_page + 1
                        st.rerun()
        else:
            st.info(_t("No documents indexed yet. Use the sidebar to index documents."))

    except Exception as e:
        st.error(_t("Error loading documents: {error}", error=e))

# ---------------------------------------------------------------------------
# Collections Tab
# ---------------------------------------------------------------------------

with tab_collections:
    st.subheader(_t("Manage Collections"))

    # Display and clear any flash message from a previous action
    _flash = st.session_state.pop("_collection_flash", None)
    if _flash:
        st.toast(_flash["message"], icon=_flash["icon"])

    cols = _get_all_collections()
    if cols:
        for col in cols:
            # Primary: per-collection sidecar (doc count, written by indexing pipeline).
            # Fallback: ask Qdrant for the vector-point count when no sidecar exists yet
            # (e.g. collection indexed before sidecars were introduced, or via Docker).
            try:
                _meta_path = _INDEX_METADATA_DIR / col.name / "index_metadata.json"
                try:
                    _meta = json.loads(_meta_path.read_text(encoding="utf-8"))
                    doc_count = len(_meta.get("indexed_files", []))
                    count_label = _t(" documents")
                except FileNotFoundError:
                    # No sidecar — ask Qdrant directly for its point count
                    # (chunks, not unique files, but better than 0) WITHOUT
                    # building an index service (R22: that loaded a full
                    # embedding model per collection just for a count).
                    doc_count = _qdrant_point_count(col.name)
                    count_label = _t(" chunks")
            except Exception as e:
                doc_count = 0
                count_label = _t(" documents")
                logger.debug("Could not load doc count for collection %s: %s", col.name, e)

            expander_title = f"**{col.name}** ({doc_count} {count_label})"
            with st.expander(expander_title):
                # Collection metadata
                st.write(_t("**Created:**") + f" {col.created_at}")
                if col.description:
                    st.write(_t("**Description:**") + f" {col.description}")
                
                # Show source folders (not the full document list - that's too heavy for UI)
                if col.source_folders:
                    st.write(_t("**Source Folders:**"))
                    for folder in col.source_folders:
                        st.code(folder, language=None)
                else:
                    st.caption(_t("*No source folders configured*"))

                # Source folders editor (add/remove index input folders)
                with st.expander(_t("Edit source folders…")):
                    st.caption(_t("Folders scanned by the Index tab. The first one pre-fills the input directory."))
                    for _i, _sf in enumerate(list(col.source_folders)):
                        _c1, _b1 = st.columns([6, 1])
                        with _c1:
                            st.code(_sf, language=None)
                        with _b1:
                            if st.button(_t("Remove"), key=f"rm_folder_{col.name}_{_i}"):
                                _new_folders = [f for j, f in enumerate(col.source_folders) if j != _i]
                                collection_manager.update_collection(col.name, {"source_folders": _new_folders})
                                _get_all_collections.clear()
                                _get_collections_list.clear()
                                st.session_state["_collection_flash"] = {
                                    "message": _t("Source folders updated for '{name}'.", name=col.name),
                                    "icon": "✅",
                                }
                                st.rerun()
                    _add_folder = st.text_input(
                        _t("Add folder path"),
                        placeholder=r"C:\path\to\docs",
                        key=f"add_folder_{col.name}",
                    )
                    if st.button(_t("Add folder"), key=f"add_folder_btn_{col.name}"):
                        _p = _add_folder.strip().strip('"')
                        if not _p:
                            st.error(_t("Enter a folder path to add"))
                        else:
                            if _p not in col.source_folders:
                                collection_manager.update_collection(
                                    col.name,
                                    {"source_folders": list(col.source_folders) + [_p]},
                                )
                            _get_all_collections.clear()
                            _get_collections_list.clear()
                            st.session_state["_collection_flash"] = {
                                "message": _t("Source folders updated for '{name}'.", name=col.name),
                                "icon": "✅",
                            }
                            st.rerun()
                
                # Embedding model display + inline editor
                _current_model = col.embedding_model or ""
                _model_display = _MODEL_LABELS.get(_current_model, _current_model or "Default")
                st.write(_t("**Embedding Model:**") + f" {_model_display}")

                with st.expander(_t("Change embedding model\u2026")):
                    st.caption(_t("\u26a0\ufe0f Changing the model requires re-indexing all documents in this collection because vector dimensions may differ."))
                    _model_idx = _MODEL_VALUES.index(_current_model) if _current_model in _MODEL_VALUES else 0
                    _new_model_val = st.selectbox(
                        _t("Model"),
                        options=_MODEL_VALUES,
                        format_func=lambda v: _MODEL_LABELS.get(v, v or "Default"),
                        index=_model_idx,
                        key=f"model_sel_{col.name}",
                    )
                    _custom_model = ""
                    if _new_model_val not in _MODEL_VALUES[:-1]:
                        # Allow typing a custom HuggingFace model ID
                        _custom_model = st.text_input(
                            _t("Custom model ID"),
                            value=_current_model if _current_model not in _model_values else "",
                            placeholder=_t("org/model-name"),
                            key=f"model_custom_{col.name}",
                        )
                    _save_model = _custom_model.strip() if _custom_model.strip() else _new_model_val
                    if st.button(_t("Save model"), key=f"save_model_{col.name}"):
                        collection_manager.update_collection(col.name, {"embedding_model": _save_model or None})
                        _get_all_collections.clear()
                        _get_index_service.clear()
                        st.session_state["_collection_flash"] = {
                            "message": _t("Embedding model updated for '{name}'.", name=col.name),
                            "icon": "✅",
                        }
                        st.rerun()

                # Metadata schema editor (per-collection filterable fields)
                with st.expander(_t("Metadata schema…")):
                    st.caption(_t("Fields resolved at index time into filterable payload keys. Sources: payload (already in extraction metadata), file_mtime_year (year from the file timestamp), sidecar (JSON sidecar file)."))
                    _sp = st.text_input(
                        _t("Sidecar pattern"), value=col.sidecar_pattern or "",
                        placeholder="{parent}/{stem}.json", key=f"meta_sidecar_{col.name}")
                    _ss_key = f"mf_rows_{col.name}"
                    if _ss_key not in st.session_state:
                        st.session_state[_ss_key] = [
                            {"key": _f.key, "type": _f.type, "source": _f.source, "source_key": _f.source_key}
                            for _f in col.metadata_schema]
                    _rows = st.session_state[_ss_key]
                    for _i, _row in enumerate(_rows):
                        _cA, _cB, _cC, _cD, _cE = st.columns([3, 2, 3, 2, 1])
                        with _cA:
                            _row["key"] = st.text_input(_t("Key"), value=_row.get("key", ""), key=f"mf_key_{col.name}_{_i}")
                        with _cB:
                            _row["type"] = st.selectbox(_t("Type"), ["text", "integer"],
                                index=0 if _row.get("type") == "text" else 1, key=f"mf_type_{col.name}_{_i}")
                        with _cC:
                            _srcs = ["payload", "file_mtime_year", "sidecar"]
                            _row["source"] = st.selectbox(_t("Source"), _srcs,
                                index=_srcs.index(_row.get("source", "payload")) if _row.get("source", "payload") in _srcs else 0,
                                key=f"mf_src_{col.name}_{_i}")
                        with _cD:
                            _row["source_key"] = st.text_input(_t("Sidecar key"), value=_row.get("source_key", ""), key=f"mf_sk_{col.name}_{_i}")
                        with _cE:
                            if st.button(_t("Remove"), key=f"mf_del_{col.name}_{_i}"):
                                _rows.pop(_i)
                                st.rerun()
                    if st.button(_t("Add field"), key=f"mf_add_{col.name}"):
                        _rows.append({"key": "", "type": "text", "source": "payload", "source_key": ""})
                        st.rerun()
                    if st.button(_t("Save schema"), key=f"mf_save_{col.name}"):
                        if _save_collection_metadata(col.name, _rows, _sp):
                            st.session_state.pop(_ss_key, None)
                            st.rerun()

                st.divider()

                # Action buttons
                c1, c2, c3 = st.columns(3)
                with c1:
                    if st.button(_t("Set Active"), key=f"activate_{col.name}"):
                        collection_manager.set_active(col.name)
                        st.rerun()
                with c3:
                    if st.button(_t("Rebuild keywords"), key=f"rebuild_kw_{col.name}"):
                        st.warning(_t("Scans the whole Qdrant collection and rewrites the keyword index. This can take a long time."))
                        if st.button(_t("Start rebuild"), key=f"rebuild_kw_confirm_{col.name}", type="primary"):
                            with st.spinner(_t("Rebuilding\u2026")):
                                _n = _collection_index_service(col.name).rebuild_keyword_index()
                            st.success(_t("Rebuilt keyword index with {n} documents.", n=_n))
                with c2:
                    if st.button(_t("Delete"), key=f"delete_{col.name}", type="secondary"):
                        if col.is_default_collection:
                            st.warning(_t("The default collection '{name}' cannot be deleted.", name=col.name))
                        else:
                            _purge_problems = _purge_collection_storage(col.name)
                            collection_manager.delete_collection(col.name)
                            _get_all_collections.clear()
                            _get_collections_list.clear()
                            st.session_state["_collection_flash"] = {
                                "message": _t("Collection '{name}' deleted.", name=col.name)
                                + (" " + _t("Cleanup issues: {detail}",
                                            detail="; ".join(_purge_problems))
                                  if _purge_problems else ""),
                                "icon": "🗑️",
                            }
                            st.rerun()
    else:
        st.info(_t("No collections found"))

    st.divider()

    st.subheader(_t("Create Collection"))
    new_name = st.text_input(_t("Collection name"))
    new_desc = st.text_input(_t("Description (optional)"), placeholder=_t("Leave empty to skip"))
    new_model_val = st.selectbox(
        _t("Embedding model"),
        options=_MODEL_VALUES,
        format_func=lambda v: _MODEL_LABELS.get(v, v or "Default"),
        key="new_col_model",
    )
    new_model_custom = ""
    if new_model_val == "" or new_model_val not in _MODEL_VALUES[1:]:
        new_model_custom = st.text_input(
            _t("Custom model ID (optional)"),
            placeholder=_t("org/model-name \u2014 leave empty to use default"),
            key="new_col_model_custom",
        )
    new_model = new_model_custom.strip() or new_model_val or None

    if st.button(_t("Create Collection")):
        if new_name:
            new_collection = Collection(
                name=new_name,
                description=new_desc or "",
                embedding_model=new_model,
            )
            collection_manager.add_collection(new_collection)
            st.success(_t("Collection '{name}' created!", name=new_name))
            _get_all_collections.clear()
            _get_collections_list.clear()
            st.rerun()
        else:
            st.error(_t("Please enter a collection name"))

    # ------------------------------------------------------------------
    # Per-collection stats (Qdrant point counts + metadata sidecar counts)
    # ------------------------------------------------------------------
    st.divider()
    st.subheader(_t("Collection stats"))
    if st.button(_t("Show stats"), key="show_col_stats"):
        _stats_rows = []
        _qc = None
        try:
            from qdrant_client import QdrantClient
            _qc = QdrantClient(url=_QDRANT_URL, api_key=_QDRANT_API_KEY or None, timeout=10)
        except Exception:
            pass
        for col in collection_manager.get_collections():
            _row = {"Collection": col.name}
            if _qc is not None:
                try:
                    _cnt = _qc.count(col.namespace, exact=True).count
                    _row["Qdrant points"] = f"{_cnt:,}"
                except Exception:
                    _row["Qdrant points"] = "-"
            else:
                _row["Qdrant points"] = "-"
            _side_dir = _INDEX_METADATA_DIR / col.name
            _row["Metadata sidecars"] = str(len(list(_side_dir.glob("*.json")))) if _side_dir.is_dir() else "0"
            _stats_rows.append(_row)
        if _stats_rows:
            st.table(_stats_rows)
        if _qc is None:
            st.warning(_t("Qdrant is not reachable \u2014 point counts unavailable"))

# ---------------------------------------------------------------------------
# Duplicates Tab
# ---------------------------------------------------------------------------

with tab_dupes:
    _dupes_flash = st.session_state.pop("_dupes_flash", None)
    if _dupes_flash:
        if _dupes_flash[0] == "ok":
            st.success(_dupes_flash[1])
        else:
            st.error(_dupes_flash[1])

    st.subheader(_t("Duplicate Documents"))
    st.caption(
        _t("Documents whose extracted text is identical — e.g. several Zotero copies of the same "
           "paper. The scan reads the whole collection and can take a few minutes on large libraries.")
    )

    if st.button(_t("Scan for duplicates"), key="dupes_scan"):
        try:
            _dupes_svc = _collection_index_service(selected_collection)
            with st.spinner(_t("Scanning collection…")):
                _dupes_clusters, _dupes_stats = _dupes_svc.find_duplicate_clusters()
            st.session_state["_dupes_result"] = {
                "collection": selected_collection,
                "clusters": _dupes_clusters,
                "stats": _dupes_stats,
            }
            st.session_state["_dupes_page"] = 0
        except Exception as _e:
            st.session_state.pop("_dupes_result", None)
            st.error(_t("Duplicate scan failed ({error}).", error=_e))

    _dupes_res = st.session_state.get("_dupes_result")
    if _dupes_res is not None and _dupes_res.get("collection") != selected_collection:
        st.session_state.pop("_dupes_result", None)  # results from another collection
        _dupes_res = None

    if _dupes_res:
        _ds = _dupes_res["stats"]
        st.write(
            _t(
                "{points} points · {unique} unique documents · {clusters} duplicate clusters "
                "· {redundant} redundant copies",
                points=f"{_ds.get('points', 0):,}",
                unique=f"{_ds.get('unique_docs', 0):,}",
                clusters=_ds.get("clusters", 0),
                redundant=_ds.get("redundant_docs", 0),
            )
        )
        _dupes_clusters = _dupes_res["clusters"]
        if not _dupes_clusters:
            st.success(_t("No duplicate documents found."))
        else:
            _DUPES_PER_PAGE = 20
            _dupes_total_pages = max(
                1, (len(_dupes_clusters) + _DUPES_PER_PAGE - 1) // _DUPES_PER_PAGE
            )
            _dupes_page = min(st.session_state.get("_dupes_page", 0), _dupes_total_pages - 1)

            if _dupes_total_pages > 1:
                dp1, dp2, dp3 = st.columns([1, 2, 1])
                with dp1:
                    if st.button(_t("← Prev"), disabled=_dupes_page == 0, key="dupes_prev"):
                        st.session_state["_dupes_page"] = _dupes_page - 1
                        st.rerun()
                with dp2:
                    st.write(
                        _t("Page {page} / {total}", page=_dupes_page + 1, total=_dupes_total_pages)
                    )
                with dp3:
                    if st.button(
                        _t("Next →"),
                        disabled=_dupes_page >= _dupes_total_pages - 1,
                        key="dupes_next",
                    ):
                        st.session_state["_dupes_page"] = _dupes_page + 1
                        st.rerun()

            for _c in _dupes_clusters[
                _dupes_page * _DUPES_PER_PAGE : (_dupes_page + 1) * _DUPES_PER_PAGE
            ]:
                _c_hash = _c["content_hash"]
                _c_key = _c_hash[:12]
                _c_title = ((_c["docs"][0].get("title") or "")[:70]) or _c_hash[:12]
                with st.expander(
                    _t("{count} copies — {title}", count=_c["doc_count"], title=_c_title)
                ):
                    _dupes_labels = []
                    for _d in _c["docs"]:
                        _on_disk = bool(_d.get("file_path")) and os.path.exists(_d["file_path"])
                        _dupes_labels.append(
                            ("✓" if _on_disk else "✗") + "  " + (_d.get("file_path") or _d["doc_id"])
                        )
                    _dupes_keep = st.radio(
                        _t("Keep this copy"),
                        range(len(_c["docs"])),
                        format_func=lambda _i, _labels=_dupes_labels: _labels[_i],
                        key=f"dupes_keep_{_c_key}",
                    )
                    _dupes_confirmed = st.checkbox(
                        _t("Delete the redundant copies from the index (files on disk are kept)."),
                        key=f"dupes_conf_{_c_key}",
                    )
                    if st.button(
                        _t("Delete {n} redundant copies", n=_c["doc_count"] - 1),
                        key=f"dupes_del_{_c_key}",
                        disabled=not _dupes_confirmed,
                    ):
                        _dupes_svc = _collection_index_service(selected_collection)
                        _dupes_deleted = 0
                        _dupes_failed = 0
                        for _i, _d in enumerate(_c["docs"]):
                            if _i == _dupes_keep:
                                continue
                            try:
                                if _dupes_svc.delete_document(_d["doc_id"]):
                                    _dupes_deleted += 1
                                else:
                                    _dupes_failed += 1
                            except Exception:
                                _dupes_failed += 1
                        # keep the cached scan consistent without a re-scan
                        _dupes_res["clusters"] = [
                            _cc for _cc in _dupes_res["clusters"]
                            if _cc["content_hash"] != _c_hash
                        ]
                        _dupes_res["stats"]["clusters"] = max(
                            0, _dupes_res["stats"].get("clusters", 1) - 1
                        )
                        _dupes_res["stats"]["redundant_docs"] = max(
                            0, _dupes_res["stats"].get("redundant_docs", 0) - _dupes_deleted
                        )
                        _dupes_res["stats"]["points"] = max(
                            0, _dupes_res["stats"].get("points", 0) - _dupes_deleted
                        )
                        if _dupes_deleted:
                            st.session_state["_dupes_flash"] = (
                                "ok",
                                _t(
                                    "Deleted {deleted} redundant copies ({failed} failed).",
                                    deleted=_dupes_deleted,
                                    failed=_dupes_failed,
                                ),
                            )
                        else:
                            st.session_state["_dupes_flash"] = (
                                "err",
                                _t("Nothing deleted ({failed} failed).", failed=_dupes_failed),
                            )
                        st.rerun()

    st.divider()
    st.subheader(_t("Orphaned file records"))
    st.caption(
        _t("Documents whose files were deleted from disk (e.g. removed in Zotero) but whose chunks "
           "are still indexed. Pruning removes the stale records; content that survives via a live "
           "file with the same name is kept.")
    )
    if st.button(_t("Prune orphans (dry run)"), key="dupes_prune_dry"):
        with st.spinner(_t("Scanning\u2026")):
            _pr = _run_prune(selected_collection, dry_run=True)
        _show_prune_result(_pr)
    if st.button(_t("Prune orphans (execute)"), key="dupes_prune_exec", type="secondary"):
        with st.spinner(_t("Scanning\u2026")):
            _pr = _run_prune(selected_collection, dry_run=False)
        _show_prune_result(_pr)

    st.divider()
    from src.services.extraction_errors import load_extraction_errors, clear_extraction_errors

    st.subheader(_t("Corrupt / unreadable files"))
    st.caption(
        _t("Files that could not be extracted or indexed (empty, damaged, or unsupported formats). "
           "Re-download them in Zotero, then re-index. Recorded automatically during indexing.")
    )
    _corrupt_files = load_extraction_errors(selected_collection)
    if not _corrupt_files:
        st.success(_t("No corrupt or unreadable files recorded for this collection."))
    else:
        st.metric(_t("Corrupt files"), len(_corrupt_files))
        _cf_query = st.text_input(_t("Filter by path or error"), key="dupes_corrupt_filter")
        _cf_rows = _corrupt_files
        if _cf_query.strip():
            _cf_q = _cf_query.strip().lower()
            _cf_rows = [
                r for r in _corrupt_files
                if _cf_q in r.get("file_path", "").lower()
                or _cf_q in r.get("error_message", "").lower()
            ]
        st.dataframe(
            [
                {
                    "File": Path(r.get("file_path", "")).name,
                    "Path": r.get("file_path", ""),
                    "Error": r.get("error_message", ""),
                    "When": (r.get("ts", "") or "")[:19].replace("T", " "),
                }
                for r in _cf_rows
            ],
            width="stretch",
            height=320,
        )
        if st.button(_t("Clear corrupt-file log"), key="dupes_corrupt_clear", type="secondary"):
            clear_extraction_errors(selected_collection)
            st.session_state["_dupes_flash"] = ("ok", _t("Cleared the corrupt-file log."))
            st.rerun()

# ---------------------------------------------------------------------------
# Settings Tab
# ---------------------------------------------------------------------------

with tab_settings:
    st.subheader(_t("Data Directory"))
    st.markdown(
        _t("All indices, collections, and worker state are stored here. Change this if your default drive has limited space.")
    )

    st.info(_t("**Active:** `{active}`\n\n**Settings file:** `{file}`", active=str(_APP_DATA_DIR), file=str(_SETTINGS_FILE)))

    new_data_dir = st.text_input(
        _t("Data directory path"),
        value=str(_APP_DATA_DIR),
        help=_t("Enter an absolute path. The app must be restarted for the change to take effect."),
        key="settings_data_dir_input",
    )

    if st.button(_t("Save settings"), key="settings_save_data_dir"):
        _p = Path(new_data_dir.strip())
        if not _p.is_absolute():
            st.error(_t("Path must be absolute (e.g. D:\\\\Umberto\\\\data)."))
        elif str(_p) == str(_APP_DATA_DIR):
            st.info(_t("No change \u2014 already using that directory."))
        else:
            _save_data_dir(_p)
            st.success(_t("Saved. Restart the app to apply the new data directory: `{path}`", path=str(_p)))
            st.info(
                _t("After restarting, run the migration script if you want to move existing data:") + "\n\n"
                "```\n.venv\\Scripts\\python scripts/migrate_data_dir.py\n"
                ".venv\\Scripts\\python scripts/migrate_data_dir.py --confirm\n```"
            )

    # ------------------------------------------------------------------
    # Qdrant connection settings (fixes the wizard's "configure later"
    # in Settings" promise)
    # ------------------------------------------------------------------
    st.divider()
    st.subheader(_t("Qdrant"))
    st.markdown(_t("Connection settings. Changes apply after restarting the app."))
    st.info(_t("**Active URL:** `{active}`", active=_QDRANT_URL))
    _q_url = st.text_input(_t("Qdrant URL"), value=_QDRANT_URL, key="settings_qdrant_url")
    _q_key = st.text_input(_t("Qdrant API key"), value=_QDRANT_API_KEY, type="password", key="settings_qdrant_api_key")
    _qc1, _qc2 = st.columns([1, 2])
    with _qc1:
        if st.button(_t("Test connection"), key="settings_test_qdrant"):
            with st.spinner(_t("Connecting\u2026")):
                _ok, _msg = _test_qdrant(_q_url.strip())
            (st.success if _ok else st.error)(_msg)
    with _qc2:
        if st.button(_t("Save Qdrant settings"), key="settings_save_qdrant", type="primary"):
            if _save_qdrant_settings(_q_url, _q_key):
                st.success(_t("Saved. Restart the app to apply."))

    # ------------------------------------------------------------------
    # Backup & restore (metadata only — indexes excluded)
    # ------------------------------------------------------------------
    st.divider()
    st.subheader(_t("Backup & restore"))
    st.caption(_t("Backs up collections, jobs, worker status, settings, and per-document metadata sidecars. Qdrant and full-text indexes are NOT included (they can be rebuilt)."))
    from src.services.backup_service import make_backup_zip, restore_from_zip
    from datetime import datetime as _datetime
    _backup_bytes = make_backup_zip(_APP_DATA_DIR, settings_file=_SETTINGS_FILE)
    st.download_button(
        _t("Download backup (.zip)"),
        data=_backup_bytes,
        file_name=f"umberto_backup_{_datetime.now().strftime('%Y%m%d_%H%M%S')}.zip",
        mime="application/zip",
    )
    _restore_up = st.file_uploader(_t("Restore from backup (.zip)"), type=["zip"], key="backup_restore_uploader")
    if _restore_up is not None:
        _restore_ok = st.checkbox(_t("I understand this overwrites the current collections/jobs/status/settings metadata"), key="backup_restore_confirm")
        if st.button(_t("Restore"), key="backup_restore_btn", disabled=not _restore_ok):
            try:
                _n = restore_from_zip(_restore_up.getvalue(), _APP_DATA_DIR, settings_file=_SETTINGS_FILE)
                st.success(_t("Restored {n} files. Restart the app to pick them up.", n=_n))
            except Exception as _e:
                st.error(_t("Restore failed: {error}", error=_e))

# Footer
st.divider()
st.caption(_t("Umberto - GPU-Accelerated Semantic Search | Built with Streamlit"))
