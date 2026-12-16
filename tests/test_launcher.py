import os
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(os.name != "nt", reason="Windows launcher")
def test_launcher_uses_project_directory_and_main_app(tmp_path):
    project = Path(__file__).resolve().parents[1]
    fake_python = tmp_path / "python.cmd"
    fake_python.write_text('@echo off\necho cwd=%%CD%%\necho args=%%*\n'.replace('%%', '%'))
    env = os.environ.copy()
    env['PATH'] = str(tmp_path) + os.pathsep + str(Path(os.environ['SystemRoot']) / 'System32')
    result = subprocess.run(
        ['cmd.exe', '/d', '/c', str(project / 'chay.cmd')],
        cwd=tmp_path, env=env, text=True, capture_output=True, check=True,
    )
    assert f'cwd={project}' in result.stdout
    assert 'args=-m uvicorn app.main:app --host 127.0.0.1 --port 8000' in result.stdout
