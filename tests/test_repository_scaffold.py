from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]

def test_paths_config_is_valid_json():
    config = json.loads((ROOT / "configs" / "paths.json").read_text(encoding="utf-8-sig"))
    assert config["schema_version"] == 1
    assert "base_model" in config["windows"]

def test_source_package_exists():
    assert (ROOT / "src" / "llm_research" / "__init__.py").is_file()