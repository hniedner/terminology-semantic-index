import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_readme_development_commands_use_the_locked_environment_and_project_scripts():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    development = readme.split("## Develop\n", 1)[1].split("\n## ", 1)[0]
    (commands,) = re.findall(r"^```bash\n(.*?)\n```$", development, re.M | re.S)
    assert commands.splitlines() == [
        "pdm install --check",
        "pdm run pre-commit install",
        "pdm run lint",
        "pdm run test",
        "pdm run docs-build",
    ]
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert config["tool"]["coverage"]["run"]["branch"] is True
    assert config["tool"]["coverage"]["report"] == {"fail_under": 95, "precision": 2}


def test_pages_build_uses_the_same_address_as_the_distribution_and_a_real_overview():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    site = tomllib.loads((ROOT / "zensical.toml").read_text(encoding="utf-8"))["project"]

    assert site["site_url"] == config["project"]["urls"]["Documentation"]
    assert site["site_dir"] == "site"
    assert site["nav"] == [{"Overview": "index.md"}]
    assert (ROOT / site["docs_dir"] / "index.md").is_file()
