from importlib import import_module
import re

from .base import BaseRunner


def load_runner(plugin_id: str) -> type[BaseRunner]:
    if not re.fullmatch(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*", plugin_id) or plugin_id == "base":
        raise ValueError("Invalid plugin ID.")
    name = f"{__name__}.{plugin_id}"
    try:
        return import_module(name).Runner
    except ModuleNotFoundError as exc:
        if exc.name != name:
            raise
        raise ValueError("No runner is registered for this plugin.") from exc
