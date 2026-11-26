"""
Tests for the website builder (src/build_site.py): number formatting, the headline, and a full
build from the files in site_data/ and reports/tables/ (all pages written, no missing value shown).
"""

import pytest

from src import build_site as b


def test_rounding_is_half_up_with_true_minus_sign():
    assert b.plain(0.25) == "0.3"                 # Python's round() would give 0.2
    assert b.signed(-2.04) == "−2.0 bp"
    assert b.signed(0.04) == "0.0 bp"             # no "+0.0" / "-0.0"
    assert b.signed(1.5, "%") == "+1.5%"


def test_headline_describes_shape_and_forwards():
    z = lambda s, f: {"slope_bp": s, "forwards": {"implied_change_3m_bp": f}}
    h = b.headline({"zones": {"EUR": z(-20, -7.7), "US": z(-50, 2.8)}})
    assert h.startswith("Both 2s10s curves are inverted.")
    assert "euro 2s10s 7.7 bp flatter" in h and "U.S. 2s10s 2.8 bp steeper" in h


def test_full_build(tmp_path, monkeypatch):
    if not (b.SITE_DATA / "monitor.json").exists():
        pytest.skip("site_data/ not built")
    monkeypatch.setattr(b, "OUT", tmp_path / "_site")
    b.main()
    pages = {p.name: p.read_text() for p in (tmp_path / "_site").glob("*.html")}
    assert set(pages) == {"index.html", "dashboard.html", "why.html", "research.html", "track.html", "method.html", "data.html"}
    for name, text in pages.items():
        assert ">nan<" not in text.lower() and " nan " not in text.lower(), name
        assert "{{" not in text, name                 # no unrendered template field
