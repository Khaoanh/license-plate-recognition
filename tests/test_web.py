"""Frontend interaction checks with a tiny DOM stub; no model or browser required."""
import subprocess
from pathlib import Path


def test_frontend_interactions():
    root = Path(__file__).resolve().parents[1]
    subprocess.run(['node', str(root / 'tests' / 'test_web_dom.js')], cwd=root, check=True)
