class MainWindow:
    """Minimal main window-compatible stub (no PyQt dependency)."""

    def __init__(self):
        self._title = "Umberto - Semantic Document Search"
        self.collection_selector = ["Default"]
        self._menu_items = ["File", "Settings"]

    def windowTitle(self):
        return self._title

    def statusBar(self):
        return self

    def menuBar(self):
        return self

    def addPermanentWidget(self, _):
        return None

    def actions(self):
        class Action:
            def __init__(self, text):
                self._text = text

            def text(self):
                return self._text

        return [Action(m) for m in self._menu_items]

