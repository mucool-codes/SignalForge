import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "src" / "signalforge" / "serve" / "web"


PAGES = [("index.html", "app.js"), ("health.html", "health.js")]


@pytest.mark.parametrize(("page", "script"), PAGES)
def test_every_file_the_page_loads_exists(page, script):
    names = re.findall(r'(?:src|href)="/web/([^"]+)"', (WEB / page).read_text())
    names += re.findall(r'from "\./([^"]+)"', (WEB / script).read_text())
    assert {script, "style.css", "dom.js"} <= set(names)
    assert all((WEB / n).is_file() for n in names)


@pytest.mark.parametrize(("page", "script"), PAGES)
def test_page_script_finds_its_elements(page, script):
    ids = set(re.findall(r'\bid="([^"]+)"', (WEB / page).read_text()))
    code = (WEB / script).read_text() + (WEB / "dom.js").read_text()
    used = set(re.findall(r'\$\("([^"]+)"\)', code)) - set(re.findall(r'id: "([^"]+)"', code))
    assert used <= ids


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_store_in_node():
    run = subprocess.run(
        ["node", "--test", str(ROOT / "tests" / "web" / "store.test.mjs")],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout + run.stderr
