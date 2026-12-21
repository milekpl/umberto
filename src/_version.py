"""Single source of truth for the Umberto version.

``scripts/release.py`` bumps this value when cutting a release; the matching
git tag (``vX.Y.Z``) and GitHub release carry the same number. The CLI
(``umberto version``) and the Streamlit sidebar both read from here, so there
is exactly one place to change.
"""

__version__ = "1.0.0"