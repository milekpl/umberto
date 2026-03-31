class SettingsDialog:
    """Minimal settings dialog-compatible stub (no PyQt dependency)."""

    def __init__(self, parent=None):
        self._title = "Settings - Umberto"
        self.model_combo = ["Default", "High", "Medium", "Low"]

    def windowTitle(self):
        return self._title

    def findChild(self, cls):
        if cls == list:
            return self.model_combo
        return None

    def close(self):
        return None
