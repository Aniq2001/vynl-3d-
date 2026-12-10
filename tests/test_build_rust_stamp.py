"""tools/build_rust.py: the stamp that says which source the Rust engine was built from."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import build_rust as br  # noqa: E402


def _crate(root: Path) -> Path:
    (root / "src").mkdir(parents=True)
    (root / "Cargo.toml").write_text("[package]\nname='x'\n", encoding="utf-8")
    (root / "Cargo.lock").write_text("lock", encoding="utf-8")
    (root / "src" / "lib.rs").write_text("fn a() {}\n", encoding="utf-8")
    (root / "target").mkdir()
    (root / "target" / "junk").write_text("1", encoding="utf-8")
    return root


def test_rust_hash_changes_with_a_source_byte(tmp_path):
    crate = _crate(tmp_path / "c")
    h1 = br.rust_source_hash(crate)
    assert h1 == br.rust_source_hash(crate) and len(h1) == 64
    (crate / "target" / "junk").write_text("2", encoding="utf-8")
    assert br.rust_source_hash(crate) == h1  # build output is not source
    (crate / "src" / "lib.rs").write_text("fn b() {}\n", encoding="utf-8")
    assert br.rust_source_hash(crate) != h1
