"""WP5: pagination lookahead helper for the Streamlit search results page.

UnifiedIndexService.search() slices `deduped[offset:offset+top_k]`, so a
full page cannot distinguish "exactly this many results exist" from "more
exist". The GUI therefore requests `page_size + 1` rows and lets the extra
lookahead row decide `has_more`.
"""
from src.gui import streamlit_app


class TestPaginateSearchResults:
    def test_empty_results_no_more(self):
        page, has_more = streamlit_app._paginate_search_results([], 10)
        assert page == []
        assert has_more is False

    def test_lookahead_row_means_more(self):
        rows = list(range(11))  # page_size + 1 requested
        page, has_more = streamlit_app._paginate_search_results(rows, 10)
        assert page == rows[:10]
        assert has_more is True

    def test_short_page_means_end(self):
        rows = list(range(7))
        page, has_more = streamlit_app._paginate_search_results(rows, 10)
        assert page == rows
        assert has_more is False

    def test_exact_page_size_without_lookahead_means_end(self):
        rows = list(range(10))
        page, has_more = streamlit_app._paginate_search_results(rows, 10)
        assert len(page) == 10
        assert has_more is False

    def test_does_not_mutate_input(self):
        rows = list(range(12))
        page, _ = streamlit_app._paginate_search_results(rows, 10)
        assert rows == list(range(12))
        assert len(page) == 10

    def test_search_callsite_requests_page_size_plus_one(self):
        # Static guard: the GUI search call must pass _page_size + 1 so the
        # lookahead row is available (grep-level check of the source).
        import inspect
        src = inspect.getsource(streamlit_app)
        assert "_page_size + 1, offset" in src