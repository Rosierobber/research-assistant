from research_assistant.config import load_config


def test_defaults_when_file_missing(tmp_path):
    cfg = load_config(tmp_path / "nope.yaml")
    assert cfg.pdf["max_chunk_chars"] == 3000
    assert cfg.database == tmp_path / "data" / "library.sqlite"


def test_override(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("database: x.sqlite\npdf:\n  max_chunk_chars: 500\n", encoding="utf-8")
    cfg = load_config(p)
    assert cfg.pdf["max_chunk_chars"] == 500
    assert cfg.pdf["header_footer_margin"] == 0.09  # untouched defaults stay
    assert cfg.database == tmp_path / "x.sqlite"


def test_repo_config_loads():
    from pathlib import Path
    cfg = load_config(Path(__file__).resolve().parent.parent / "config.yaml")
    assert cfg.database.name == "library.sqlite"
