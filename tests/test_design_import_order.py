"""Every design module loads whichever is imported first (designs, design_gothic and design_church import each other;
a test file or tool that imports the Gothic or Church pieces on their own must not hit a half-loaded module), and the
library comes out the same each way: the main designs, then the Gothic pieces, then the Church ones."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MODULES = ("designs", "design_gothic", "design_church", "design_sarawak", "ui.designtools")
SHOW = ("import postterra_sketchmapper.{m}; from postterra_sketchmapper import designs as ds; "
        "print(len(ds.DESIGNS), ds.DESIGNS[-1].key, sorted(ds.ALSO))")


def _first(module: str) -> str:
    r = subprocess.run([sys.executable, "-c", SHOW.format(m=module)], cwd=ROOT, capture_output=True, text=True,
                       timeout=180)
    assert r.returncode == 0, f"importing {module} first failed:\n{r.stderr[-2000:]}"
    return r.stdout.strip()


@pytest.mark.parametrize("module", MODULES)
def test_each_design_module_loads_first(module):
    assert _first(module) == _first("designs")
