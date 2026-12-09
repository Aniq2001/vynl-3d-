"""tools/build_package.py: what goes into the package for PCs without Python (quick checks, nothing is built)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import build_package as bp  # noqa: E402


@pytest.mark.parametrize("rel, kept", [
    ("numpy/__init__.py", True),
    ("numpy/_core/_multiarray_umath.cp313-win_amd64.pyd", True),
    ("numpy/__pycache__/version.cpython-313.pyc", False),
    ("numpy/_core/tests/test_api.py", False),
    ("numpy/__init__.pyi", False),
    ("numpy/_core/lib/npymath.lib", False),
    ("../../Scripts/f2py.exe", False),
    ("pyproj/proj_dir/share/proj/proj.db", True),
    ("vtkmodules/vtkRenderingOpenGL2.pyd", True),
    ("PySide6/__init__.py", True),
    ("PySide6/QtWidgets.pyd", True),
    ("PySide6/QtMultimedia.pyd", True),
    ("PySide6/QtWebEngineWidgets.pyd", False),
    ("PySide6/Qt3DCore.pyd", False),
    ("PySide6/designer.exe", False),
    ("PySide6/opengl32sw.dll", False),
    ("PySide6/Qt6Core.dll", True),  # DLLs are thinned later by what the kept parts load
    ("PySide6/plugins/platforms/qwindows.dll", True),
    ("PySide6/plugins/imageformats/qjpeg.dll", True),
    ("PySide6/plugins/imageformats/qpdf.dll", False),
    ("PySide6/plugins/sqldrivers/qsqlite.dll", False),
    ("PySide6/qml/QtQuick/qmldir", False),
    ("PySide6/translations/qtbase_de.qm", False),
    ("PySide6/support/__init__.py", True),
    ("shiboken6/__init__.py", True),
])
def test_what_goes_into_the_package(rel, kept):
    assert bp.keep_library_file(rel) is kept


def test_the_libraries_are_what_the_app_imports_without_the_web_engine():
    keys = set(bp.distributions())
    for need in ("numpy", "scipy", "pyvista", "pyvistaqt", "vtk", "pyside6-essentials", "shapely", "pyproj",
                 "pyogrio", "laspy", "lazrs", "trimesh", "ezdxf", "pillow", "pycollada", "matplotlib"):
        assert need in keys, need
    assert not keys & {"pyside6-webengine", "pip", "setuptools"}


def test_import_tables_are_read_from_windows_binaries():
    dll = Path(sys.base_prefix) / f"python{sys.version_info.major}{sys.version_info.minor}.dll"
    if sys.platform != "win32" or not dll.is_file():
        pytest.skip("Windows only")
    imports, delayed = bp.pe_imports(dll)
    assert "KERNEL32.dll".lower() in {n.lower() for n in imports}
    assert bp.pe_imports(Path(__file__)) is None  # not a binary


def test_a_fresh_pc_lacks_the_cpp_runtime_but_has_windows():
    assert bp.NOT_ON_A_FRESH_PC.match("MSVCP140.dll") and bp.NOT_ON_A_FRESH_PC.match("vcruntime140_1.dll")
    assert bp.NOT_ON_A_FRESH_PC.match("OpenCL.dll")
    assert not bp.NOT_ON_A_FRESH_PC.match("opengl32.dll") and not bp.NOT_ON_A_FRESH_PC.match("KERNEL32.dll")


def test_the_clean_environment_has_only_windows_on_its_path(tmp_path):
    env = bp.clean_env(tmp_path)
    assert env["POSTTERRA_HOME"] == str(tmp_path)
    assert not any(k.upper().startswith("PYTHON") for k in env)
    assert all(p.lower().startswith(env.get("SystemRoot", r"C:\Windows").lower()) for p in env["PATH"].split(";"))


def test_the_launcher_asks_for_the_fast_graphics_chip_and_passes_python_flags():
    src = (ROOT / "tools" / "package" / "launcher.c").read_text(encoding="utf-8")
    assert "__declspec(dllexport) DWORD NvOptimusEnablement = 1;" in src
    assert "__declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;" in src
    assert 'L"--graphics=low"' in src and "python_flag(argv[1])" in src
    iss = (ROOT / "tools" / "package" / "setup.iss").read_text(encoding="utf-8")
    assert "PrivilegesRequired=lowest" in iss and "(safe graphics).exe" in iss
    assert "ChangesAssociations=yes" in iss and '"""{app}\\{#AppExe}"" ""%1"""' in iss  # .ptsm opens with a double-click
    assert iss.count("uninsdeletekeyifempty") == 2 and "PostTerra.SketchMapper.Project\"; ValueType: string; " \
        "ValueName: \"\"; ValueData: \"PostTerra SketchMapper project\"; Flags: uninsdeletekey" in iss
