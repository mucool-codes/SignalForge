import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "src" / "signalforge" / "serve" / "web"


def test_every_file_the_page_loads_exists():
    names = re.findall(r'(?:src|href)="/web/([^"]+)"', (WEB / "index.html").read_text())
    names += re.findall(r'from "\./([^"]+)"', (WEB / "app.js").read_text())
    assert {"app.js", "style.css", "store.js"} == set(names)
    assert all((WEB / n).is_file() for n in names)


def test_page_script_finds_its_elements():
    ids = set(re.findall(r'\bid="([^"]+)"', (WEB / "index.html").read_text()))
    script = (WEB / "app.js").read_text()
    used = set(re.findall(r'\$\("([^"]+)"\)', script)) - set(re.findall(r'id: "([^"]+)"', script))
    assert used <= ids


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_store_in_node():
    run = subprocess.run(
        ["node", "--test", str(ROOT / "tests" / "web" / "store.test.mjs")],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout + run.stderr
