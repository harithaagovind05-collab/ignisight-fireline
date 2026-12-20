"""Offline-only checks for the dashboard app and helpers.

The player must not use the network: no web addresses, no HTTP client
libraries, no external font links. 127.0.0.1 may appear in README only.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN = re.compile(
    r"https?://|cdn|requests|urllib|fonts\.googleapis|fonts\.gstatic|"
    r"@import|typekit|use\.typekit|127\.0\.0\.1|localhost",
    re.IGNORECASE,
)
TEXT_SUFFIXES = {".py", ".css", ".html", ".js", ".json", ".txt", ".md"}


def _text_files():
    for base in (ROOT / "app", ROOT / "src"):
        for path in sorted(base.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if path.suffix.lower() in TEXT_SUFFIXES:
                yield path


def test_app_and_src_have_no_network_or_font_links():
    hits = []
    for path in _text_files():
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            match = FORBIDDEN.search(line)
            if match:
                hits.append(f"{path.relative_to(ROOT)}:{lineno}: {match.group(0)} | {line.strip()}")
    assert hits == [], "network or external asset reference found:\n" + "\n".join(hits)


def test_no_remote_assets_in_app_and_src():
    # Also check for any link tag or external src attribute in markup and code.
    pattern = re.compile(r"<link\b|<script\b[^>]*\bsrc=|\bsrc\s*=\s*['\"]//", re.IGNORECASE)
    hits = []
    for path in _text_files():
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if pattern.search(line):
                hits.append(f"{path.relative_to(ROOT)}:{lineno}: {line.strip()}")
    assert hits == [], "external link or script tag found:\n" + "\n".join(hits)


def test_localhost_mentioned_only_in_readme():
    readme = ROOT / "README.md"
    if readme.exists():
        assert "127.0.0.1" in readme.read_text(encoding="utf-8")
    for path in _text_files():
        text = path.read_text(encoding="utf-8").lower()
        assert "127.0.0.1" not in text, f"127.0.0.1 found in {path.relative_to(ROOT)}"
        assert "localhost" not in text, f"localhost found in {path.relative_to(ROOT)}"
