"""Survey point list reader: sniffing, reading, duplicates, encodings and speed."""

import time

import numpy as np
import pytest

from postterra_sketchmapper.survey.points_io import (
    Guess,
    ReadResult,
    preview_rows,
    read_points,
    sniff,
)


def _write(tmp_path, text, name="points.txt", encoding="utf-8"):
    path = tmp_path / name
    path.write_bytes(text.encode(encoding))
    return path


def _lines(text):
    return text.splitlines()


def test_sniff_comma_no_header_roles_and_file_order():
    text = "P1,500000.5,4150000.25,12.5\nP2,500010.0,4150020.0,12.9\n"
    guess = sniff(_lines(text))
    assert isinstance(guess, Guess)
    assert guess.sep == ","
    assert guess.header is False
    assert guess.roles == {0: "id", 1: "e", 2: "n", 3: "z"}
    assert guess.order == "EN"


def test_sniff_semicolon_with_header():
    text = "ID;East;North;Height;Code\nP1;500000.5;4150000.25;12.5;fence\nP2;500010.0;4150020.0;12.9;tree\n"
    guess = sniff(_lines(text))
    assert guess.sep == ";"
    assert guess.header is True
    assert guess.roles[0] == "id"
    assert guess.roles[1] == "e"
    assert guess.roles[2] == "n"
    assert guess.roles[3] == "z"
    assert guess.roles[4] == "code"


def test_sniff_tab_separated():
    text = "P1\t500000.5\t4150000.25\t12.5\tkerb\nP2\t500010.0\t4150020.0\t12.9\tdrain\n"
    guess = sniff(_lines(text))
    assert guess.sep == "\t"
    assert guess.header is False
    assert guess.roles == {0: "id", 1: "e", 2: "n", 3: "z", 4: "code"}


def test_sniff_whitespace_separated_with_quoted_code():
    text = 'P1 500000.5 4150000.25 12.5 "road sign"\nP2 500010.0 4150020.0 12.9 "lamp post"\n'
    guess = sniff(_lines(text))
    assert guess.sep == "whitespace"
    assert guess.roles == {0: "id", 1: "e", 2: "n", 3: "z", 4: "code"}


def test_sniff_header_detection_needs_mostly_text_first_row():
    no_header = "P1,500000.5,4150000.25,12.5\n"
    with_header = "Name,East,North,Z\nP1,500000.5,4150000.25,12.5\n"
    assert sniff(_lines(no_header)).header is False
    assert sniff(_lines(with_header)).header is True


def test_sniff_detects_northing_first_with_utm_range_rule():
    # Column 2 holds eastings (100 000 to 900 000); column 1 holds northings.
    text = "P1,4150000.25,500000.5,12.5\nP2,4150020.0,500010.0,12.9\n"
    guess = sniff(_lines(text))
    assert guess.order == "NE"
    assert guess.roles[1] == "n"
    assert guess.roles[2] == "e"


def test_read_points_n_e_order_detected_with_epsg_32649(tmp_path):
    text = "P1,4150000.25,500000.5,12.5\nP2,4150020.0,500010.0,12.9\n"
    path = _write(tmp_path, text)
    result = read_points(path, sniff(_lines(text)), epsg=32649)
    assert isinstance(result, ReadResult)
    assert result.ids == ["P1", "P2"]
    assert result.xyz.shape == (2, 3)
    assert result.xyz[0, 0] == pytest.approx(500000.5)
    assert result.xyz[0, 1] == pytest.approx(4150000.25)
    assert result.xyz[0, 2] == pytest.approx(12.5)


def test_read_points_without_epsg_also_swaps_when_second_column_is_easting(tmp_path):
    text = "P1,4150000.25,500000.5,12.5\n"
    path = _write(tmp_path, text)
    result = read_points(path, sniff(_lines(text)))
    assert result.xyz[0, 0] == pytest.approx(500000.5)
    assert result.xyz[0, 1] == pytest.approx(4150000.25)


def test_read_points_keeps_file_order_when_both_or_neither_look_like_eastings(tmp_path):
    text = "P1,500000.5,600000.5,12.5\n"
    path = _write(tmp_path, text)
    guess = sniff(_lines(text))
    assert guess.order == "EN"
    result = read_points(path, guess, epsg=32649)
    assert result.xyz[0, 0] == pytest.approx(500000.5)
    assert result.xyz[0, 1] == pytest.approx(600000.5)


def test_read_points_non_utm_epsg_keeps_guess_order(tmp_path):
    # A non-UTM system (EPSG 4326 here) does not re-check the 100 000 to 900 000 rule:
    # the guess that was passed in is used as it stands.
    text = "P1,4150000.25,500000.5,12.5\n"
    path = _write(tmp_path, text)
    guess = Guess(sep=",", header=False, roles={0: "id", 1: "e", 2: "n", 3: "z"}, order="EN")
    result = read_points(path, guess, epsg=4326)
    assert result.xyz[0, 0] == pytest.approx(4150000.25)
    assert result.xyz[0, 1] == pytest.approx(500000.5)


def test_duplicates_are_reported_and_last_value_is_kept(tmp_path):
    text = "P1,500000.5,4150000.25,12.5\nP2,500010.0,4150020.0,12.9\nP1,500001.0,4150001.0,13.0\n"
    path = _write(tmp_path, text)
    result = read_points(path, sniff(_lines(text)), epsg=32649)
    assert result.ids == ["P1", "P2"]
    assert result.duplicates == ["P1"]
    assert result.xyz[0] == pytest.approx([500001.0, 4150001.0, 13.0])
    assert result.skipped_rows == 0


def test_bad_rows_are_skipped_and_counted(tmp_path):
    text = "P1,500000.5,4150000.25,12.5\nP3,abc,4150000.0,10.0\nP4,500002.0,4150002.0,\nP5,500003.0,4150003.0,11.0\n"
    path = _write(tmp_path, text)
    result = read_points(path, sniff(_lines(text)), epsg=32649)
    assert result.ids == ["P1", "P5"]
    assert result.skipped_rows == 2


def test_codes_with_spaces_in_quotes_comma(tmp_path):
    text = 'P1,500000.5,4150000.25,12.5,"road sign"\nP2,500010.0,4150020.0,12.9,tree\n'
    path = _write(tmp_path, text)
    result = read_points(path, sniff(_lines(text)), epsg=32649)
    assert result.codes == ["road sign", "tree"]


def test_codes_with_spaces_in_quotes_whitespace(tmp_path):
    text = 'P1 500000.5 4150000.25 12.5 "road sign"\n'
    path = _write(tmp_path, text, name="points.pnts")
    result = read_points(path, sniff(_lines(text)), epsg=32649)
    assert result.codes == ["road sign"]
    assert result.ids == ["P1"]


def test_no_id_column_uses_row_numbers(tmp_path):
    text = "500000.5,4150000.25,12.5\n500010.0,4150020.0,12.9\n"
    path = _write(tmp_path, text)
    guess = sniff(_lines(text))
    assert 0 not in [c for c, r in guess.roles.items() if r == "id"]
    result = read_points(path, guess, epsg=32649)
    assert result.ids == ["1", "2"]
    assert result.xyz[1, 0] == pytest.approx(500010.0)


def test_header_row_is_not_read_as_a_point(tmp_path):
    text = "ID,East,North,Z,Code\nP1,500000.5,4150000.25,12.5,fence\n"
    path = _write(tmp_path, text)
    result = read_points(path, sniff(_lines(text)), epsg=32649)
    assert result.ids == ["P1"]
    assert result.codes == ["fence"]
    assert result.skipped_rows == 0


def test_cp1252_fallback_reads_accented_codes(tmp_path):
    text = "P1,500000.5,4150000.25,12.5,Café\n"
    path = _write(tmp_path, text, encoding="cp1252")
    result = read_points(path, sniff(_lines(text)), epsg=32649)
    assert result.codes == ["Café"]


def test_utf8_bom_is_stripped_before_header_check(tmp_path):
    text = "ID,East,North,Z\nP1,500000.5,4150000.25,12.5\n"
    path = tmp_path / "bom.txt"
    path.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))
    result = read_points(path, sniff(_lines(text)), epsg=32649)
    assert result.ids == ["P1"]


def test_preview_rows_returns_first_rows_split(tmp_path):
    text = "P1;500000.5;4150000.25;12.5;fence\nP2;500010.0;4150020.0;12.9;tree\nP3;500020.0;4150040.0;13.0;wall\n"
    path = _write(tmp_path, text)
    rows = preview_rows(path, n=2)
    assert rows == [
        ["P1", "500000.5", "4150000.25", "12.5", "fence"],
        ["P2", "500010.0", "4150020.0", "12.9", "tree"],
    ]


def test_5000_points_read_under_two_seconds(tmp_path):
    lines = [f"P{i},{500000 + i * 0.5},{4150000 + i * 0.25},{10 + i % 7},code {i % 5}" for i in range(5000)]
    text = "\n".join(lines) + "\n"
    path = _write(tmp_path, text)
    guess = sniff(_lines(text))
    started = time.perf_counter()
    result = read_points(path, guess, epsg=32649)
    elapsed = time.perf_counter() - started
    assert len(result.ids) == 5000
    assert isinstance(result.xyz, np.ndarray)
    assert elapsed < 2.0
