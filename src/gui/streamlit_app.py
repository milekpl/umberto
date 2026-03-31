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

logger = logging.getLogger(__name__)

# Add project root to path (parent of src/)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

# Get icon path (project root)
ICON_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "ic_launcher.png")

from src.services.index_service import UnifiedIndexService, IndexConfig
from src.services.collection_manager import CollectionManager
from src.models.collection import Collection

# Page config
st.set_page_config(
    page_title="Umberto Search",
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
def _get_index_service(collection_name: str, use_docker: bool) -> UnifiedIndexService:
    """One instance per (collection_name, use_docker) pair, reused across reruns."""
    config = IndexConfig()
    config.collection_name = collection_name
    config.qdrant_connection_mode = "docker" if use_docker else "local"
    config.skip_embedding = False
    return UnifiedIndexService(config)


@st.cache_data(ttl=30)
def _get_collections_list() -> list:
    """Cache the collections list for 30 seconds."""
    return _get_collection_manager().get_collections_list() or ["umberto"]


@st.cache_data(ttl=30)
def _get_active_collection() -> str:
    return _get_collection_manager().get_active_collection_name() or "umberto"


@st.cache_data(ttl=60)
def _get_all_collections():
    return _get_collection_manager().get_collections()


@st.cache_data(ttl=5, show_spinner=False)
def _file_exists(path: str) -> bool:
    return os.path.exists(path)


_PREVIEW_MAX_CHARS = 3000

@st.cache_data(show_spinner=False, max_entries=20)
def _extract_preview(file_path: str) -> str:
    """Extract first _PREVIEW_MAX_CHARS chars from a file. Cached so repeated opens are free."""
    from src.services.document_extractor import DocumentExtractor
    result = DocumentExtractor().extract(file_path)
    if not result.success:
        raise RuntimeError(result.error or "Extraction failed")
    text = result.text or ""
    return text[:_PREVIEW_MAX_CHARS] if len(text) > _PREVIEW_MAX_CHARS else text


# Results per page — each page fetches exactly this many from the backend
_PAGE_SIZE = 10


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.image(ICON_PATH, width=48)
st.sidebar.title("Umberto")

collections = _get_collections_list()
active_collection = _get_active_collection()

selected_collection = st.sidebar.selectbox(
    "Collection",
    collections,
    index=collections.index(active_collection) if active_collection in collections else 0,
)

collection_manager = _get_collection_manager()
if selected_collection != active_collection:
    collection_manager.set_active(selected_collection)

st.sidebar.divider()

# Indexing section in sidebar
st.sidebar.subheader("Index Documents")

input_dir = st.sidebar.text_input(
    "Input Directory",
    value="",
    placeholder="C:\\Users\\Admin\\Zotero\\storage"
)

col1, col2 = st.sidebar.columns(2)
with col1:
    new_only = st.checkbox("New only", value=True)
with col2:
    resume = st.checkbox("Resume", value=False)

if st.sidebar.button("Start Indexing", type="primary", disabled=not input_dir):
    if not os.path.exists(input_dir):
        st.sidebar.error("Directory not found")
    else:
        st.sidebar.info(f"Indexing {input_dir}...")
        st.sidebar.warning("Use CLI for large indexing jobs")

if st.sidebar.button("↺ Reload Search Engine"):
    _get_index_service.clear()
    # Reset pagination state so the next search starts from page 0
    st.session_state.pop("results_page", None)
    st.session_state.pop("_search_query_key", None)
    st.toast("Search engine reloaded.", icon="🔄")
    st.rerun()

# ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------

st.title(f" {selected_collection}")

tab_search, tab_documents, tab_collections = st.tabs(["Search", "Documents", "Collections"])

# ---------------------------------------------------------------------------
# Search Tab
# ---------------------------------------------------------------------------

with tab_search:
    col1, col2 = st.columns([5, 1])
    with col1:
        query = st.text_input("Search", placeholder="Enter your search query...", label_visibility="collapsed")
    with col2:
        st.write("")  # vertical alignment spacer
        search_clicked = st.button("Search", use_container_width=True)

    search_mode = st.radio(
        "Search Mode",
        ["Hybrid (Recommended)", "Semantic Only", "Full-text Only"],
        horizontal=True
    )

    # Reset to page 0 when the search identity changes or Search button is clicked
    query_key = (selected_collection, search_mode, query)
    if query_key != st.session_state.get("_search_query_key") or search_clicked:
        st.session_state["_search_query_key"] = query_key
        st.session_state["results_page"] = 0

    page = st.session_state.get("results_page", 0)
    offset = page * _PAGE_SIZE

    results = None
    if query:
        try:
            index_service = _get_index_service(selected_collection, use_docker=True)

            with st.spinner("Searching..."):
                if search_mode == "Hybrid (Recommended)":
                    results = index_service.search(query, top_k=_PAGE_SIZE, offset=offset)

                elif search_mode == "Semantic Only":
                    if index_service.qdrant:
                        from src.services.index_service import SearchResult
                        qdrant_results = index_service.qdrant.search(
                            query_vector=index_service._generate_embedding([query])[0].tolist(),
                            limit=_PAGE_SIZE,
                            offset=offset,
                        )
                        # Qdrant payloads don't store text; batch-lookup snippets from Tantivy
                        text_lookup: dict = {}
                        if index_service.whoosh:
                            doc_ids = [
                                r.payload.get("doc_id", "")
                                for r in qdrant_results
                                if r.payload.get("doc_id")
                            ]
                            if doc_ids:
                                tantivy_hits = index_service.whoosh.search(
                                    query_str=query,
                                    limit=len(doc_ids) * 3,
                                    doc_filter=doc_ids,
                                )
                                for hit in tantivy_hits:
                                    if hit.doc_id not in text_lookup:
                                        text_lookup[hit.doc_id] = hit.text
                        results = [
                            SearchResult(
                                doc_id=r.payload.get("doc_id", str(r.point_id)),
                                chunk_id=r.payload.get("chunk_id", ""),
                                title=r.payload.get("title", "Unknown"),
                                file_path=r.payload.get("file_path", ""),
                                text=r.payload.get("text", "") or text_lookup.get(r.payload.get("doc_id", ""), ""),
                                semantic_score=r.score,
                                keyword_score=0.0,
                                final_score=r.score,
                                source="semantic",
                            )
                            for r in qdrant_results
                        ]
                    else:
                        st.warning("Qdrant not available")
                        results = []

                else:  # Full-text Only
                    if index_service.whoosh:
                        from src.services.index_service import SearchResult
                        whoosh_results = index_service.whoosh.search(
                            query_str=query, limit=_PAGE_SIZE, offset=offset
                        )
                        results = [
                            SearchResult(
                                doc_id=r.doc_id,
                                chunk_id="",
                                title=r.title,
                                file_path=r.file_path,
                                text=r.text,
                                semantic_score=0.0,
                                keyword_score=r.score,
                                final_score=r.score,
                                source="keyword",
                            )
                            for r in whoosh_results
                        ]
                    else:
                        st.warning("Full-text index not available")
                        results = []

        except Exception as e:
            st.error(f"Search error: {e}")
            results = []

    st.divider()

    if results is not None and query:
        has_more = len(results) >= _PAGE_SIZE

        if results:
            st.write(f"**Page {page + 1}**" + ("" if has_more else " — end of results"))

            for local_i, result in enumerate(results):
                i = offset + local_i + 1  # stable 1-based global index for widget keys
                with st.container():
                    col_result, col_score = st.columns([4, 1])
                    with col_result:
                        st.markdown(f"**{i}. {result.title}**")
                        file_path = result.file_path
                        st.code(file_path, language=None)

                        if _file_exists(file_path):
                            col_open, col_preview = st.columns([1, 4])
                            with col_open:
                                if st.button("Open", key=f"open_{i}"):
                                    os.startfile(file_path)
                            with col_preview:
                                if st.button("Preview", key=f"preview_btn_{i}"):
                                    st.session_state[f"show_preview_{i}"] = not st.session_state.get(f"show_preview_{i}", False)
                                if st.session_state.get(f"show_preview_{i}"):
                                    with st.spinner("Extracting..."):
                                        try:
                                            text = _extract_preview(file_path)
                                            st.text_area("Content", text, height=200, key=f"preview_{i}")
                                        except Exception as e:
                                            st.error(f"Preview error: {e}")
                        else:
                            st.caption("File not found")

                        if result.text:
                            st.write(result.text[:300] + "..." if len(result.text) > 300 else result.text)

                    with col_score:
                        score = result.final_score if hasattr(result, "final_score") else result.score
                        st.metric("Score", f"{score:.3f}")

                    st.divider()

            # Pagination controls — always shown when there is a query
            col_prev, col_info, col_next = st.columns([1, 2, 1])
            with col_prev:
                if st.button("← Previous", disabled=page == 0, key="page_prev"):
                    st.session_state["results_page"] = page - 1
                    st.rerun()
            with col_info:
                st.write(f"Page {page + 1}")
                if not has_more:
                    st.caption("No more results")
            with col_next:
                if st.button("Next →", disabled=not has_more, key="page_next"):
                    st.session_state["results_page"] = page + 1
                    st.rerun()

        else:
            if page > 0:
                st.info("No more results on this page. Use ← Previous to go back.")
                col_prev2, _ = st.columns([1, 3])
                with col_prev2:
                    if st.button("← Back", key="page_prev_empty"):
                        st.session_state["results_page"] = page - 1
                        st.rerun()
            else:
                st.info("No results found")
    elif query and results is None:
        pass  # still loading

# ---------------------------------------------------------------------------
# Documents Tab
# ---------------------------------------------------------------------------

with tab_documents:
    st.subheader("Indexed Documents")

    _DOCS_PER_PAGE = 50

    try:
        index_service = _get_index_service(selected_collection, use_docker=True)
        docs = index_service.get_indexed_files_fast()

        if docs:
            st.write(f"**{len(docs)} documents**")

            filter_text = st.text_input("Filter documents", placeholder="Search by name...")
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
                with st.expander(f"**{title or os.path.basename(file_path)}** ({chunk_count} chunks)"):
                    st.code(file_path)
                    st.write(f"Chunks: {chunk_count}")
                    if mtime:
                        st.write(f"Modified: {mtime}")

                    if st.button("Remove", key=f"remove_{file_path}"):
                        try:
                            doc_id = os.path.splitext(os.path.basename(file_path))[0]
                            index_service.delete_document(doc_id)
                            st.success(f"Removed {title}")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Failed to remove: {e}")

            st.write(f"Showing {doc_start + 1}–{doc_start + len(page_docs)} of {total_docs} documents")

            if total_doc_pages > 1:
                dc1, dc2, dc3 = st.columns([1, 2, 1])
                with dc1:
                    if st.button("← Prev", disabled=doc_page == 0, key="doc_page_prev"):
                        st.session_state["docs_page"] = doc_page - 1
                        st.rerun()
                with dc2:
                    st.write(f"Page {doc_page + 1} / {total_doc_pages}")
                with dc3:
                    if st.button("Next →", disabled=doc_page >= total_doc_pages - 1, key="doc_page_next"):
                        st.session_state["docs_page"] = doc_page + 1
                        st.rerun()
        else:
            st.info("No documents indexed yet. Use the sidebar to index documents.")

    except Exception as e:
        st.error(f"Error loading documents: {e}")

# ---------------------------------------------------------------------------
# Collections Tab
# ---------------------------------------------------------------------------

with tab_collections:
    st.subheader("Manage Collections")

    # Display and clear any flash message from a previous action
    _flash = st.session_state.pop("_collection_flash", None)
    if _flash:
        st.toast(_flash["message"], icon=_flash["icon"])

    cols = _get_all_collections()
    if cols:
        for col in cols:
            # Get document count for this collection (efficient - no loading full file list)
            try:
                col_index_service = _get_index_service(col.name, use_docker=True)
                doc_count = col_index_service.get_indexed_files_count()
            except Exception as e:
                doc_count = 0
                logger.debug(f"Could not load doc count for collection {col.name}: {e}")

            expander_title = f"**{col.name}** ({doc_count} documents)"
            with st.expander(expander_title):
                # Collection metadata
                st.write(f"**Created:** {col.created_at}")
                if col.description:
                    st.write(f"**Description:** {col.description}")
                
                # Show source folders (not the full document list - that's too heavy for UI)
                if col.source_folders:
                    st.write(f"**Source Folders:**")
                    for folder in col.source_folders:
                        st.code(folder, language=None)
                else:
                    st.caption("*No source folders configured*")
                
                if col.embedding_model:
                    st.write(f"**Embedding Model:** {col.embedding_model}")

                st.divider()

                # Action buttons
                c1, c2 = st.columns(2)
                with c1:
                    if st.button("Set Active", key=f"activate_{col.name}"):
                        collection_manager.set_active(col.name)
                        st.rerun()
                with c2:
                    if st.button("Delete", key=f"delete_{col.name}", type="secondary"):
                        if col.name == "umberto":
                            st.warning("The default 'umberto' collection cannot be deleted.")
                        else:
                            collection_manager.delete_collection(col.name)
                            _get_all_collections.clear()
                            _get_collections_list.clear()
                            st.session_state["_collection_flash"] = {
                                "message": f"Collection '{col.name}' deleted.",
                                "icon": "🗑️",
                            }
                            st.rerun()
    else:
        st.info("No collections found")

    st.divider()

    st.subheader("Create Collection")
    new_name = st.text_input("Collection name")
    new_desc = st.text_input("Description (optional)", placeholder="Leave empty to skip")

    if st.button("Create Collection"):
        if new_name:
            new_collection = Collection(
                name=new_name,
                description=new_desc or "",
            )
            collection_manager.add_collection(new_collection)
            st.success(f"Collection '{new_name}' created!")
            _get_all_collections.clear()
            _get_collections_list.clear()
            st.rerun()
        else:
            st.error("Please enter a collection name")

# Footer
st.divider()
st.caption("Umberto - GPU-Accelerated Semantic Search | Built with Streamlit")
