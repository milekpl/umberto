"""
Streamlit Web UI for Umberto

A simple web interface for document search and collection management.
Run with: streamlit run src/gui/streamlit_app.py
"""

import streamlit as st
import os
import sys
from pathlib import Path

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


@st.cache_data(show_spinner=False, max_entries=20)
def _extract_preview(file_path: str) -> str:
    """Extract text from a file. Cached so repeated opens are free."""
    from src.services.document_extractor import DocumentExtractor
    return DocumentExtractor().extract(file_path)


# Max number of distinct queries to keep in the search result cache
_SEARCH_CACHE_MAX = 20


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

# ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------

st.title(f" {selected_collection}")

tab_search, tab_documents, tab_collections = st.tabs(["Search", "Documents", "Collections"])

# ---------------------------------------------------------------------------
# Search Tab
# ---------------------------------------------------------------------------

with tab_search:
    col1, col2 = st.columns([3, 1])
    with col1:
        query = st.text_input("Search", placeholder="Enter your search query...", label_visibility="collapsed")
    with col2:
        top_k = st.number_input("Results", min_value=1, max_value=100, value=10)

    search_mode = st.radio(
        "Search Mode",
        ["Hybrid (Recommended)", "Semantic Only", "Full-text Only"],
        horizontal=True
    )

    # Simple bounded search cache stored in session state
    if "search_cache" not in st.session_state:
        st.session_state.search_cache = {}

    cache_key = (selected_collection, search_mode, query, top_k)
    results = st.session_state.search_cache.get(cache_key)

    if query and results is None:
        try:
            index_service = _get_index_service(selected_collection, use_docker=True)

            with st.spinner("Searching..."):
                if search_mode == "Hybrid (Recommended)":
                    results = index_service.search(query, top_k=top_k)

                elif search_mode == "Semantic Only":
                    if index_service.qdrant:
                        from src.services.index_service import SearchResult
                        qdrant_results = index_service.qdrant.search(
                            query_vector=index_service._generate_embedding([query])[0].tolist(),
                            limit=top_k,
                        )
                        results = [
                            SearchResult(
                                doc_id=str(r.id),
                                chunk_id="",
                                title=r.payload.get("title", "Unknown"),
                                file_path=r.payload.get("file_path", ""),
                                text=r.payload.get("text", ""),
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
                        whoosh_results = index_service.whoosh.search(query_str=query, limit=top_k)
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

            # Store in bounded cache (evict oldest when full)
            if len(st.session_state.search_cache) >= _SEARCH_CACHE_MAX:
                oldest = next(iter(st.session_state.search_cache))
                del st.session_state.search_cache[oldest]
            st.session_state.search_cache[cache_key] = results

        except Exception as e:
            st.error(f"Search error: {e}")
            results = []

    st.divider()

    if results:
        st.write(f"**{len(results)} results**")
        for i, result in enumerate(results, 1):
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
    elif query:
        st.info("No results found")

# ---------------------------------------------------------------------------
# Documents Tab
# ---------------------------------------------------------------------------

with tab_documents:
    st.subheader("Indexed Documents")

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

            for file_path, title, chunk_count, mtime in filtered_docs:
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

            st.write(f"Showing {len(filtered_docs)} of {len(docs)} documents")
        else:
            st.info("No documents indexed yet. Use the sidebar to index documents.")

    except Exception as e:
        st.error(f"Error loading documents: {e}")

# ---------------------------------------------------------------------------
# Collections Tab
# ---------------------------------------------------------------------------

with tab_collections:
    st.subheader("Manage Collections")

    cols = _get_all_collections()
    if cols:
        for col in cols:
            with st.expander(f"**{col.name}**"):
                st.write(f"Source Folders: {', '.join(col.source_folders) if col.source_folders else 'None'}")
                st.write(f"Created: {col.created_at}")
                st.write(f"Description: {col.description or 'None'}")
                st.write(f"Embedding Model: {col.embedding_model or 'Default'}")

                c1, c2 = st.columns(2)
                with c1:
                    if st.button("Set Active", key=f"activate_{col.name}"):
                        collection_manager.set_active(col.name)
                        st.rerun()
                with c2:
                    if st.button("Delete", key=f"delete_{col.name}", type="secondary"):
                        if col.name != "umberto":
                            collection_manager.delete_collection(col.name)
                            st.rerun()
    else:
        st.info("No collections found")

    st.divider()

    st.subheader("Create Collection")
    new_name = st.text_input("Collection name")
    new_path = st.text_input("Storage path (optional)", placeholder="Leave empty for default")

    if st.button("Create Collection"):
        if new_name:
            new_collection = Collection(
                name=new_name,
                qdrant_path=new_path or None,
                whoosh_path=None,
                created_at=None,
            )
            collection_manager.add_collection(new_collection)
            st.success(f"Collection '{new_name}' created!")
            st.rerun()
        else:
            st.error("Please enter a collection name")

# Footer
st.divider()
st.caption("Umberto - GPU-Accelerated Semantic Search | Built with Streamlit")
