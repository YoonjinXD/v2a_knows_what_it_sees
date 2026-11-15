"""The fixed list of 309 VGGSound class names (the "questions on the test paper")."""
from pathlib import Path


def load_class_names(path: str | Path) -> list[str]:
    names = [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]
    if len(names) != 309:
        raise ValueError(f"expected 309 classes, got {len(names)} from {path}")
    return names
