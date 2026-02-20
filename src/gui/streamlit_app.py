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


def get_index_service(collection_name: str = "umberto", use_docker: bool = True):
    """Create index service for given collection."""
    config = IndexConfig()
    config.collection_name = collection_name
    config.qdrant_connection_mode = "docker" if use_docker else "local"
    config.skip_embedding = False
    return UnifiedIndexService(config)


def get_collection_manager():
    """Get collection manager instance."""
    return CollectionManager()


# Sidebar - Collection Management
st.sidebar.image(ICON_PATH, width=48)
st.sidebar.title("Umberto")

# Collection selector
collection_manager = get_collection_manager()
collections = collection_manager.get_collections_list()

if not collections:
    collections = ["umberto"]

selected_collection = st.sidebar.selectbox(
    "Collection",
    collections,
    index=collections.index(collection_manager.get_active_collection_name() or "umberto") if collection_manager.get_active_collection_name() in collections else 0
)

# Set active collection
if selected_collection != collection_manager.get_active_collection_name():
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

# Show stats
try:
    index_service = get_index_service(selected_collection)
    stats = index_service.get_stats()
    st.sidebar.divider()
    st.sidebar.subheader("Stats")
    st.sidebar.metric("Qdrant Points", f"{stats.qdrant_points:,}")
    st.sidebar.metric("Full-text Docs", f"{stats.unique_documents:,}")
    index_service.close()
except Exception as e:
    st.sidebar.error(f"Connection error: {e}")

# Main content
st.title(f" {selected_collection}")

# Tabs for different functions
tab_search, tab_documents, tab_collections = st.tabs(["Search", "Documents", "Collections"])

# Search Tab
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

    if query:
        try:
            index_service = get_index_service(selected_collection)

            with st.spinner("Searching..."):
                # UnifiedIndexService.search() is already hybrid (semantic + keyword)
                # For semantic-only or keyword-only, we need to check what's available
                if search_mode == "Hybrid (Recommended)":
                    results = index_service.search(query, top_k=top_k)
                elif search_mode == "Semantic Only":
                    # Semantic-only: use Qdrant directly
                    if index_service.qdrant:
                        qdrant_results = index_service.qdrant.search(
                            query_vector=index_service._generate_embedding([query])[0].tolist(),
                            limit=top_k
                        )
                        results = []
                        for r in qdrant_results:
                            from src.services.index_service import SearchResult
                            results.append(SearchResult(
                                id=r.id,
                                score=r.score,
                                title=r.payload.get("title", "Unknown"),
                                file_path=r.payload.get("file_path", ""),
                                text=r.payload.get("text", ""),
                                semantic_score=r.score,
                                keyword_score=0.0,
                                source="semantic"
                            ))
                    else:
                        st.warning("Qdrant not available")
                        results = []
                else:
                    # Full-text only: use Tantivy/Tantivy directly
                    if index_service.whoosh:
                        whoosh_results = index_service.whoosh.search(query_str=query, limit=top_k)
                        results = []
                        for r in whoosh_results:
                            from src.services.index_service import SearchResult
                            results.append(SearchResult(
                                id=r.doc_id,
                                score=r.score,
                                title=r.title,
                                file_path=r.file_path,
                                text=r.text,
                                semantic_score=0.0,
                                keyword_score=r.score,
                                source="keyword"
                            ))
                    else:
                        st.warning("Full-text index not available")
                        results = []

            st.divider()

            if results:
                st.write(f"**{len(results)} results**")
                for i, result in enumerate(results, 1):
                    with st.container():
                        col_result, col_score = st.columns([4, 1])
                        with col_result:
                            st.markdown(f"**{i}. {result.title}**")
                            # Make filepath clickable and show preview on click
                            file_path = result.file_path
                            st.code(file_path, language=None)
                            if os.path.exists(file_path):
                                with st.expander("Preview"):
                                    from src.services.document_extractor import DocumentExtractor
                                    extractor = DocumentExtractor()
                                    try:
                                        text = extractor.extract(file_path)
                                        st.text_area("Content", text, height=200, key=f"preview_{i}")
                                    except Exception as e:
                                        st.error(f"Preview error: {e}")
                            else:
                                st.caption("File not found")
                            if hasattr(result, 'text') and result.text:
                                st.write(result.text[:300] + "..." if len(result.text) > 300 else result.text)
                        with col_score:
                            st.metric("Score", f"{result.final_score:.3f}" if hasattr(result, 'final_score') else f"{result.score:.3f}")
                        st.divider()
            else:
                st.info("No results found")

            index_service.close()

        except Exception as e:
            st.error(f"Search error: {e}")

# Documents Tab
with tab_documents:
    st.subheader("Indexed Documents")

    try:
        index_service = get_index_service(selected_collection)

        # Load existing documents
        docs = index_service.list_indexed_documents()

        if docs:
            st.write(f"**{len(docs)} documents**")

            # Search/filter
            filter_text = st.text_input("Filter documents", placeholder="Search by name...")

            filtered_docs = docs
            if filter_text:
                filtered_docs = [d for d in docs if filter_text.lower() in d[0].lower() or filter_text.lower() in d[1].lower()]

            # Show documents
            for file_path, title, chunk_count, mtime in filtered_docs:
                with st.expander(f"**{title or os.path.basename(file_path)}** ({chunk_count} chunks)"):
                    st.code(file_path)
                    st.write(f"Chunks: {chunk_count}")
                    if mtime:
                        st.write(f"Modified: {mtime}")

                    # Actions
                    col1, col2 = st.columns(2)
                    with col1:
                        if st.button("Open", key=f"open_{file_path}"):
                            if os.path.exists(file_path):
                                os.startfile(file_path)
                            else:
                                st.error("File not found")
                    with col2:
                        if st.button("Remove", key=f"remove_{file_path}"):
                            # Delete from index
                            doc_id = os.path.splitext(os.path.basename(file_path))[0]
                            index_service.delete_document(doc_id)
                            st.success(f"Removed {title}")
                            st.rerun()

            st.write(f"Showing {len(filtered_docs)} of {len(docs)} documents")
        else:
            st.info("No documents indexed yet. Use the sidebar to index documents.")

        index_service.close()

    except Exception as e:
        st.error(f"Error loading documents: {e}")

# Collections Tab
with tab_collections:
    st.subheader("Manage Collections")

    # List collections
    cols = collection_manager.get_collections()
    if cols:
        for col in cols:
            with st.expander(f"**{col.name}**"):
                st.write(f"Source Folders: {', '.join(col.source_folders) if col.source_folders else 'None'}")
                st.write(f"Created: {col.created_at}")
                st.write(f"Description: {col.description or 'None'}")
                st.write(f"Embedding Model: {col.embedding_model or 'Default'}")

                c1, c2 = st.columns(2)
                with c1:
                    if st.button(f"Set Active", key=f"activate_{col.name}"):
                        collection_manager.set_active(col.name)
                        st.rerun()
                with c2:
                    if st.button(f"Delete", key=f"delete_{col.name}", type="secondary"):
                        if col.name != "umberto":
                            collection_manager.delete_collection(col.name)
                            st.rerun()
    else:
        st.info("No collections found")

    st.divider()

    # Create new collection
    st.subheader("Create Collection")
    new_name = st.text_input("Collection name")
    new_path = st.text_input("Storage path (optional)", placeholder="Leave empty for default")

    if st.button("Create Collection"):
        if new_name:
            new_collection = Collection(
                name=new_name,
                qdrant_path=new_path or None,
                whoosh_path=None,
                created_at=None
            )
            collection_manager.add_collection(new_collection)
            st.success(f"Collection '{new_name}' created!")
            st.rerun()
        else:
            st.error("Please enter a collection name")

# Footer
st.divider()
st.caption("Umberto - GPU-Accelerated Semantic Search | Built with Streamlit")
