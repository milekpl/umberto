"""CLI module for Umberto."""

import importlib


def cli():
    """Lazy-loaded CLI entry point."""
    return importlib.import_module(".commands", __package__).cli()


__all__ = ["cli"]
