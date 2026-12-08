"""Small markdown reports that several scripts share: one file, one `## <section>` per source, so re-running a
script replaces only its own section (data/reports/downloads.md, data/reports/embeddings.md)."""
from __future__ import annotations

from pathlib import Path


def write_section(path: str | Path, doc_title: str, section: str, lines: list[str]) -> None:
    """Write `lines` as the section `## <section>` of the report at `path`, keeping the other sections."""
    path = Path(path)
    sections: dict[str, list[str]] = {}
    if path.exists():
        current = None
        for line in path.read_text().splitlines():
            if line.startswith("## "):
                current = line[3:].strip()
                sections[current] = []
            elif current is not None:
                sections[current].append(line)
    sections[section] = ["", *lines, ""]
    out = [f"# {doc_title}", ""]
    for name, body in sections.items():
        while body and not body[-1].strip():
            body = body[:-1]
        while body and not body[0].strip():
            body = body[1:]
        out += [f"## {name}", "", *body, ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out))
