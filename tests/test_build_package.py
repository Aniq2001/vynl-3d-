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


# ------------------------------------------------------------------ source-free package, build info, runtime id
import datetime  # noqa: E402
import subprocess  # noqa: E402


def _fake_package(root: Path) -> Path:
    pkg = root / "pkg"
    (pkg / "sub").mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "mod.py").write_text("VALUE = 41 + 1\n", encoding="utf-8")
    (pkg / "sub" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "sub" / "deep.py").write_text("NAME = 'deep'\n", encoding="utf-8")
    (pkg / "data.txt").write_text("keep me", encoding="utf-8")
    return pkg


def test_make_sourceless_leaves_no_py(tmp_path):
    pkg = _fake_package(tmp_path)
    n = bp.make_sourceless(tmp_path, Path(sys.executable))
    assert n == 4
    assert not list(tmp_path.rglob("*.py"))
    assert not list(tmp_path.rglob("__pycache__"))
    assert (pkg / "mod.pyc").is_file() and (pkg / "sub" / "deep.pyc").is_file()
    assert (pkg / "data.txt").read_text(encoding="utf-8") == "keep me"
    r = subprocess.run([sys.executable, "-c", "import pkg.mod, pkg.sub.deep as d; print(pkg.mod.VALUE, d.NAME)"],
                       cwd=tmp_path, capture_output=True, text=True)
    assert r.stdout.strip() == "42 deep", r.stderr


def test_make_sourceless_names_a_broken_file(tmp_path):
    pkg = _fake_package(tmp_path)
    (pkg / "broken.py").write_text("def (:\n", encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        bp.make_sourceless(tmp_path, Path(sys.executable))
    assert "broken.py" in str(e.value)


def _fake_runtime(root: Path, libs: dict) -> Path:
    site = root / "runtime" / "Lib" / "site-packages"
    site.mkdir(parents=True)
    for name, ver in libs.items():
        (site / f"{name}-{ver}.dist-info").mkdir()
    return root / "runtime"


def test_runtime_id_changes_with_a_library_version(tmp_path):
    a = bp.runtime_id(_fake_runtime(tmp_path / "a", {"numpy": "2.0.0", "scipy": "1.14.0"}))
    a2 = bp.runtime_id(_fake_runtime(tmp_path / "a2", {"scipy": "1.14.0", "numpy": "2.0.0"}))
    b = bp.runtime_id(_fake_runtime(tmp_path / "b", {"numpy": "2.0.1", "scipy": "1.14.0"}))
    assert a == a2 and a != b and len(a) == 64


def test_build_stamp_format():
    when = datetime.datetime(2026, 12, 10, 15, 5, 12, tzinfo=datetime.timezone.utc)
    assert bp.build_stamp("a1b2c3d4e5f6", when) == "2026-12-10T1505Z-a1b2c3d"
    assert bp.build_stamp("a1b2c3d4e5f6-dirty", when) == "2026-12-10T1505Z-a1b2c3d"


def test_write_build_info(tmp_path):
    bp.write_build_info(tmp_path, "2026-12-10T1505Z-a1b2c3d", "a1b2c3d4-dirty", "2026-12-10T15:05:12Z")
    lines = (tmp_path / "BUILD.txt").read_text(encoding="utf-8").splitlines()
    assert lines == ["build=2026-12-10T1505Z-a1b2c3d", "commit=a1b2c3d4-dirty", "built_at=2026-12-10T15:05:12Z"]


def test_build_app_takes_a_source_folder(tmp_path):
    src = _fake_package(tmp_path / "s")
    bp.build_app(tmp_path / "out", src)
    assert (tmp_path / "out" / "app" / "pkg" / "mod.py").is_file()
