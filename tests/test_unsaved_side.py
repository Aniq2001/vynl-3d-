"""Scenes, fog and guides count as unsaved work, and guide points come back from the file."""
import numpy as np

from postterra_sketchmapper.project import Project

CAM = {"position": [1, 2, 3], "focal": [0, 0, 0]}


def test_every_scene_change_counts_until_it_is_saved(tmp_path):
    prj = Project()
    prj.new_scene()
    assert not prj.has_unsaved_changes

    def changed():
        was = prj.has_unsaved_changes
        prj.save(tmp_path / "a.ptsm")
        assert not prj.has_unsaved_changes
        return was

    prj.add_scene(CAM)
    assert changed()
    prj.add_scene(dict(CAM, position=[9, 9, 9]))
    assert changed()
    prj.scenes[0]["name"] = "Front"
    assert changed()
    prj.scenes[0]["camera"] = dict(CAM, position=[4, 4, 4])
    assert changed()
    prj.scenes.reverse()
    assert changed()
    del prj.scenes[0]
    assert changed()
    prj.fog = {"enabled": True, "start": 5.0}
    assert changed()
    again = Project.open(tmp_path / "a.ptsm")
    assert not again.has_unsaved_changes and [s["name"] for s in again.scenes] == ["Front"]
    again.new_scene()
    assert not again.has_unsaved_changes


def test_guides_and_guide_points_are_saved(tmp_path):
    prj = Project()
    prj.new_scene()
    prj.add_guide_point((1, 2, 3))
    prj.add_guide((0, 0), (1, 0), 0.0)
    assert prj.has_unsaved_changes
    prj.save(tmp_path / "g.ptsm")
    for again in (Project.open(tmp_path / "g.ptsm"), Project.from_dict(prj.to_dict())):
        assert len(again.guides) == 1 and np.allclose(again.guide_points, [[1, 2, 3]])
        assert "guide_points" not in again.extra_doc
    prj.clear_guides()
    assert prj.has_unsaved_changes and "guide_points" not in prj.to_dict()


def test_a_damaged_guide_point_is_left_out():
    doc = Project().to_dict()
    doc["guide_points"] = [[1, 2], "x", [1, 2, None], [4, 5, 6]]
    assert np.allclose(Project.from_dict(doc).guide_points, [[4, 5, 6]])


def test_the_file_before_is_kept_as_the_backup(tmp_path):
    prj, f, b = Project(), tmp_path / "h.ptsm", tmp_path / "h (backup).ptsm"
    prj.new_scene()
    prj.title = "one"
    prj.save(f, backup=b)
    assert not b.exists()
    prj.title = "two"
    prj.save(f, backup=b)
    assert Project.open(f).title == "two" and Project.open(b).title == "one"
    prj.title = "three"
    prj.save(f, backup=tmp_path / "no such folder" / "b.ptsm")  # no backup there: the save still happens
    assert Project.open(f).title == "three"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["h (backup).ptsm", "h.ptsm"]
