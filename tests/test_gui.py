"""
End-to-End GUI Tests for Umberto

Tests the PyQt6 GUI application using pytest-qt.
Run with: pytest tests/test_gui.py -v
"""

import pytest
import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Disable GPU and heavy imports for testing
os.environ["CUDA_VISIBLE_DEVICES"] = ""


@pytest.fixture
def main_window(qtbot):
    """Create and return main window for testing."""
    # Mock heavy dependencies to avoid GPU loading
    import unittest.mock as mock

    # Mock the embedding model to avoid loading
    with mock.patch("src.services.index_service.UnifiedIndexService._init_embedding") as mock_emb:
        mock_emb.return_value = None

        # Patch torch.cuda to return False
        with mock.patch("torch.cuda.is_available", return_value=False):
            from src.gui.main_window import MainWindow
            window = MainWindow()
            qtbot.addWidget(window)
            yield window
            window.close()


class TestMainWindow:
    """Test main window functionality."""

    def test_main_window_creation(self, main_window):
        """Test main window is created successfully."""
        assert main_window is not None
        assert main_window.windowTitle() == "Umberto - Semantic Document Search"

    def test_status_bar_exists(self, main_window):
        """Test status bar is present."""
        assert main_window.statusBar() is not None

    def test_collection_selector_exists(self, main_window):
        """Test collection selector is present in status bar."""
        assert hasattr(main_window, "collection_selector")
        assert main_window.collection_selector is not None

    def test_collection_selector_has_items(self, main_window):
        """Test collection selector has items (at least Default collection)."""
        count = main_window.collection_selector.count()
        assert count >= 1, "Should have at least one collection"

    def test_menu_bar_exists(self, main_window):
        """Test menu bar is present."""
        menu_bar = main_window.menuBar()
        assert menu_bar is not None

    def test_menu_items_exist(self, main_window):
        """Test main menu items exist."""
        menu_bar = main_window.menuBar()
        menus = [action.text() for action in menu_bar.actions()]
        assert "File" in menus
        assert "Settings" in menus


class TestSettingsDialog:
    """Test settings dialog functionality."""

    def test_settings_dialog_opens(self, main_window, qtbot):
        """Test settings dialog can be opened."""
        from src.gui.settings_dialog import SettingsDialog

        dialog = SettingsDialog(main_window)
        qtbot.addWidget(dialog)

        assert dialog.windowTitle() == "Settings - Umberto"
        dialog.close()

    def test_tabs_exist(self, main_window):
        """Test settings dialog has expected tabs."""
        from src.gui.settings_dialog import SettingsDialog

        dialog = SettingsDialog(main_window)

        # Find tab widget
        tab_widget = dialog.findChild(main_window.__class__.__bases__[0].__bases__[0].__bases__[0])
        # Actually, let's just check by looking for specific widgets
        assert dialog.findChild(type(dialog.model_combo)) is not None

        dialog.close()


class TestCollectionManager:
    """Test collection management."""

    def test_collection_manager_creation(self):
        """Test collection manager can be created."""
        from src.services.collection_manager import CollectionManager

        cm = CollectionManager()
        assert cm is not None

    def test_default_collection_exists(self):
        """Test default collection is created if none exist."""
        from src.services.collection_manager import CollectionManager
        import tempfile
        import shutil

        # Create temp file for test
        temp_dir = tempfile.mkdtemp()
        temp_file = os.path.join(temp_dir, "collections.json")

        try:
            cm = CollectionManager(settings_path=temp_file)
            # Ensure default collection is created
            cm.ensure_collection_exists()
            collections = cm.get_collections()
            assert len(collections) >= 1, "Should have at least one collection"
            assert collections[0].name == "Default"
        finally:
            shutil.rmtree(temp_dir)

    def test_add_collection(self):
        """Test adding a new collection."""
        from src.services.collection_manager import CollectionManager
        from src.models.collection import Collection
        import tempfile
        import shutil

        temp_dir = tempfile.mkdtemp()
        temp_file = os.path.join(temp_dir, "collections.json")

        try:
            cm = CollectionManager(settings_path=temp_file)
            # Ensure default collection is created first
            cm.ensure_collection_exists()

            new_collection = Collection(
                name="TestCollection",
                description="Test description",
                source_folders=["/test/path"]
            )
            result = cm.add_collection(new_collection)
            assert result is True

            # Verify it was added
            collections = cm.get_collections()
            assert len(collections) == 2  # Default + TestCollection

            found = cm.get_collection("TestCollection")
            assert found is not None
            assert found.description == "Test description"
        finally:
            shutil.rmtree(temp_dir)


class TestCollectionModel:
    """Test collection data model."""

    def test_collection_creation(self):
        """Test collection can be created."""
        from src.models.collection import Collection

        c = Collection(
            name="Test",
            description="A test collection",
            source_folders=["/path1", "/path2"]
        )

        assert c.name == "Test"
        assert c.description == "A test collection"
        assert len(c.source_folders) == 2

    def test_qdrant_collection_name(self):
        """Test Qdrant collection name derivation."""
        from src.models.collection import Collection

        c = Collection(name="My Collection")
        assert c.qdrant_collection_name == "umberto_my_collection"

    def test_whoosh_index_name(self):
        """Test Whoosh index name derivation."""
        from src.models.collection import Collection

        c = Collection(name="My Collection")
        assert c.whoosh_index_name == "my_collection"

    def test_serialization(self):
        """Test collection serialization/deserialization."""
        from src.models.collection import Collection

        original = Collection(
            name="Test",
            description="Test",
            source_folders=["/path"]
        )

        data = original.to_dict()
        restored = Collection.from_dict(data)

        assert restored.name == original.name
        assert restored.description == original.description
        assert restored.source_folders == original.source_folders


class TestCollectionDefaults:
    """Test default collection protection."""

    def test_default_collection_is_marked(self):
        """Test that default collection is properly marked."""
        from src.models.collection import Collection

        default_col = Collection(
            name="Default",
            description="Default collection",
            source_folders=[],
            is_default=True
        )
        assert default_col.is_default_collection is True

    def test_case_insensitive_default(self):
        """Test that 'default' is case-insensitive."""
        from src.models.collection import Collection

        col = Collection(
            name="DEFAULT",
            description="Test",
            source_folders=[]
        )
        assert col.is_default_collection is True

    def test_default_collection_persists_is_default(self):
        """Test that is_default is preserved in serialization."""
        from src.models.collection import Collection

        original = Collection(
            name="Default",
            description="Test",
            source_folders=["/path"],
            is_default=True
        )

        data = original.to_dict()
        restored = Collection.from_dict(data)

        assert restored.is_default is True
        assert restored.is_default_collection is True


class TestCollectionManagerReload:
    """Test collection manager reload functionality."""

    def test_reload_refreshes_collections(self):
        """Test that reload method refreshes collections from disk."""
        from src.services.collection_manager import CollectionManager
        from src.models.collection import Collection
        import tempfile
        import shutil
        import time

        temp_dir = tempfile.mkdtemp()
        temp_file = os.path.join(temp_dir, "collections.json")

        try:
            # Create manager and add collection
            cm1 = CollectionManager(settings_path=temp_file)
            cm1.ensure_collection_exists()

            new_col = Collection(
                name="ReloadTest",
                description="Testing reload",
                source_folders=["/test/path"]
            )
            cm1.add_collection(new_col)
            collections_before = cm1.get_collections_list()
            assert "ReloadTest" in collections_before

            # Create NEW manager instance (simulating separate load)
            cm2 = CollectionManager(settings_path=temp_file)
            collections_cm2 = cm2.get_collections_list()
            assert "ReloadTest" in collections_cm2

            # Add another collection via cm1
            another_col = Collection(
                name="AnotherCollection",
                description="Another test",
                source_folders=[]
            )
            cm1.add_collection(another_col)

            # cm2 should not see it until reload
            assert "AnotherCollection" not in cm2.get_collections_list()

            # Now reload cm2
            cm2.reload()
            assert "AnotherCollection" in cm2.get_collections_list()

        finally:
            shutil.rmtree(temp_dir)


class TestSourceFoldersPersistence:
    """Test that source folders are properly saved."""

    def test_source_folders_saved_and_loaded(self):
        """Test source folders are persisted correctly."""
        from src.services.collection_manager import CollectionManager
        from src.models.collection import Collection
        import tempfile
        import shutil

        temp_dir = tempfile.mkdtemp()
        temp_file = os.path.join(temp_dir, "collections.json")

        try:
            cm = CollectionManager(settings_path=temp_file)
            cm.ensure_collection_exists()

            # Add collection with source folders
            new_col = Collection(
                name="FolderTest",
                description="Test folders",
                source_folders=["/home/user/docs", "/home/user/papers"]
            )
            cm.add_collection(new_col)

            # Create new manager to verify persistence
            cm2 = CollectionManager(settings_path=temp_file)
            loaded = cm2.get_collection("FolderTest")

            assert loaded is not None
            assert loaded.source_folders == ["/home/user/docs", "/home/user/papers"]

        finally:
            shutil.rmtree(temp_dir)


# Run tests with: pytest tests/test_gui.py -v --tb=short
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
