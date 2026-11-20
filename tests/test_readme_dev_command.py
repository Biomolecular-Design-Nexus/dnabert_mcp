"""README command contract for FastMCP inspector startup."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_readme_uses_current_fastmcp_dev_syntax():
    readme = (ROOT / "README.md").read_text()
    assert "fastmcp dev src/server.py" not in readme
    assert "fastmcp dev --server-spec src/server.py" in readme
