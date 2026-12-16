"""Text scans (.xyz, .pts): a line with the number of points, an intensity before or after the colours."""
import numpy as np
import pytest

from postterra_sketchmapper.loaders import load_file

ROWS = ["0 0 0 -1200 200 100 50", "1 0 0 -800 210 110 60", "0 2 1 35 190 95 40"]
COLOURS = [[200, 100, 50], [210, 110, 60], [190, 95, 40]]


def _load(tmp_path, text, name="a.pts", mode="w"):
    f = tmp_path / name
    f.write_bytes(text if isinstance(text, bytes) else text.encode())
    return load_file(f)


def test_a_pts_file_with_its_number_of_points_opens_with_its_colours(tmp_path):
    c = _load(tmp_path, "3\n" + "\n".join(ROWS) + "\n")
    assert np.allclose(c.points + c.offset, [[0, 0, 0], [1, 0, 0], [0, 2, 1]])
    assert c.colors.tolist() == COLOURS


def test_several_scans_in_one_pts_file(tmp_path):
    body = "\n".join(ROWS)
    c = _load(tmp_path, f"3\n{body}\n3\n{body}\n")
    assert len(c.points) == 6 and c.colors.tolist() == COLOURS * 2


def test_windows_lines_a_byte_order_mark_and_column_names(tmp_path):
    c = _load(tmp_path, b"\xef\xbb\xbf" + ("3\r\n" + "\r\n".join(ROWS)).encode())
    assert len(c.points) == 3
    c = _load(tmp_path, "X Y Z R G B\n" + "\n".join("1 2 3 10 20 30" for _ in range(4)), "n.xyz")
    assert len(c.points) == 4 and c.colors[0].tolist() == [10, 20, 30]
    c = _load(tmp_path, b"\xef\xbb\xbf1 2 3\n4 5 6\n", "bom.xyz")
    assert len(c.points) == 2


def test_an_intensity_from_0_to_255_is_not_taken_for_red(tmp_path):
    c = _load(tmp_path, "0 0 0 136 10 20 30\n1 0 0 90 12 22 31\n", "i.xyz")
    assert c.colors.tolist() == [[10, 20, 30], [12, 22, 31]]
    c = _load(tmp_path, "0 0 0 10 20 30 136\n1 0 0 12 22 31 90\n", "after.xyz")  # CloudCompare: a field at the end
    assert c.colors.tolist() == [[10, 20, 30], [12, 22, 31]]


def test_six_columns_that_are_not_colours(tmp_path):
    assert _load(tmp_path, "0 0 0 0.1 -0.9 0.2\n1 0 0 0 0 1\n", "normals.xyz").colors is None
    assert _load(tmp_path, "0 0 0 10 20 30\n1 0 0 11 21 31\n", "c.xyz").colors.tolist() == [[10, 20, 30], [11, 21, 31]]
    assert _load(tmp_path, "0 0 0 0.5\n1 0 0 0.7\n").colors is None  # .pts with an intensity only


def test_a_file_without_points_says_so(tmp_path):
    for text in ("", "0\n", "5 6\n7 8\n"):
        with pytest.raises(ValueError, match="no valid XYZ"):
            _load(tmp_path, text)
