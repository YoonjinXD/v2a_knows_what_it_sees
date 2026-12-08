"""Shared reports: each script owns one section; re-running it replaces only that section."""
from v2a_offscreen.data.reports import write_section


def test_write_section_replaces_only_its_section(tmp_path):
    f = tmp_path / "r.md"
    write_section(f, "Downloads", "media", ["- 31 shards"])
    write_section(f, "Downloads", "pe-av-large", ["- 8 files"])
    write_section(f, "Downloads", "media", ["", "- 31 shards, again", ""])
    text = f.read_text()
    assert text.startswith("# Downloads\n")
    assert text.count("## media") == 1 and "again" in text and "- 8 files" in text
    assert text.index("## media") < text.index("## pe-av-large")  # the order of first writing is kept
