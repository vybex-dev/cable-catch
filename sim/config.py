"""Load the physics config. Standard library only, so it runs in Pyodide."""

import tomllib
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "configs" / "physics.toml"


def load_config(path: str | Path = DEFAULT_PATH) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)
