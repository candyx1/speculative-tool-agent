from packaging.version import Version
from packaging.specifiers import SpecifierSet
import json
from pathlib import Path
def evaluate():
    cfg = json.loads(Path('settings.json').read_text())
    versions = ['1.0', '1.0rc1', '1.0.post1', '1.0.dev1']
    ordered = sorted(versions, key=Version)
    allowed = [v for v in ['1.4.5', '1.4.7', '1.4.9', '1.5.0'] if v in SpecifierSet(cfg['constraint'])]
    return {'ordered': ordered, 'allowed': allowed}
