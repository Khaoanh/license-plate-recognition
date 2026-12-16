"""Frontend interaction checks with a tiny DOM stub; no model or browser required."""
import subprocess
from pathlib import Path
from html.parser import HTMLParser
import re


def test_frontend_interactions():
    root = Path(__file__).resolve().parents[1]
    subprocess.run(['node', str(root / 'tests' / 'test_web_dom.js')], cwd=root, check=True)


def test_markup_preserves_app_ids_and_accessible_file_control():
    root = Path(__file__).resolve().parents[1]
    html = (root / 'web' / 'index.html').read_text(encoding='utf-8')
    script = (root / 'web' / 'app.js').read_text(encoding='utf-8')

    class Elements(HTMLParser):
        def __init__(self):
            super().__init__()
            self.ids = {}

        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if 'id' in attrs:
                assert attrs['id'] not in self.ids
                self.ids[attrs['id']] = (tag, attrs)

    elements = Elements()
    elements.feed(html)
    assert set(re.findall(r"\$\('([^']+)'\)", script)) <= elements.ids.keys()
    tag, file_input = elements.ids['file-input']
    assert tag == 'input' and file_input['type'] == 'file'
    assert file_input['aria-describedby'] in elements.ids
    assert 'aria-label' in file_input
    assert elements.ids['result'][1]['aria-live'] == 'polite'
    assert elements.ids['result'][1]['tabindex'] == '0'
    assert elements.ids['result'][1]['role'] == 'region'
    assert elements.ids['result'][1]['aria-label']
    assert 'href="#recognition"' in html and 'href="#history-title"' in html
    assert 'recognition' in elements.ids and 'history-title' in elements.ids


def test_responsive_and_keyboard_styles_remain_present():
    css = (Path(__file__).resolve().parents[1] / 'web' / 'style.css').read_text(encoding='utf-8')
    assert '.drop-zone:focus-within' in css
    assert 'button:focus-visible' in css
    assert '@media (max-width: 700px)' in css
    assert 'prefers-reduced-motion: reduce' in css
    assert 'overflow-wrap: anywhere' in css
    assert '.workspace { display: grid; grid-template-columns: minmax(0, 1fr)' in css
    assert 'grid-template-columns: minmax(0, 1fr) minmax(0, 1fr)' in css
    assert '.sidebar { grid-row: 1 / 3; background: #fff;' in css
    assert '.history-panel { grid-column: 1 / -1;' in css
    assert 'overflow-y: auto' not in css
    assert ' height: 100vh' not in css
    assert 'width: auto; height: auto; max-width: 100%' in css
    assert 'align-items: start' in css
    assert '.result:focus-visible' in css
    mobile = css.split('@media (max-width: 700px)', 1)[1]
    assert 'grid-template-columns: minmax(0, 1fr)' in mobile


def test_unslop_keeps_brand_and_avoids_decorative_motion():
    root = Path(__file__).resolve().parents[1]
    html = (root / 'web' / 'index.html').read_text(encoding='utf-8')
    css = (root / 'web' / 'style.css').read_text(encoding='utf-8')
    assert 'PlateLens' in html
    assert 'class="brand-icon" aria-hidden="true"' in html
    assert 'class="upload-icon" aria-hidden="true"' in html
    assert 'animation: enter' not in css
    assert 'font-variant-numeric: tabular-nums' in css
