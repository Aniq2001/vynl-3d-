"""The later groups of functions (ui/more_tools.py): every command is there once, runs, and is found by its name."""
import numpy as np
import pytest
from PySide6 import QtGui
from shapely.geometry import box

from postterra_sketchmapper import cad
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.ui import more_tools


@pytest.fixture(scope="module")
def win(qapp, tmp_path_factory):
    import os

    os.environ["POSTTERRA_HOME"] = str(tmp_path_factory.mktemp("home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda *a: True
    w.close()


def test_each_group_started_and_its_commands_are_new(win):
    taken = {n for c in cad.COMMANDS for n in (c.name, *c.aliases)}
    words = [n for s in win._more_specs for n in (s[0], *s[1].split())]
    assert len(words) == len(set(words)), "a name is used twice"
    assert not taken & set(words) and not {k.lower() for k in win.plugin_manager.all_commands()} & set(words)
    assert set(words) == set(win._more_runners)
    groups = {run.__self__.__class__ for _, run in win._more_runners.values() if hasattr(run, "__self__")}
    assert groups <= {win.__class__}
    for name in more_tools.ENTRY_POINTS:
        assert callable(getattr(win, name))


def test_no_group_takes_a_word_the_command_line_answers_itself(win):
    """ARCCENTER stopped starting the Arc tool when "Find the Middle of an Arc" claimed it too (2026-12-17)."""
    from postterra_sketchmapper.ui.script_parts import WHOLE

    assert not WHOLE & set(win._more_runners)
    assert win._more_runners["findcenter"][0] == "arccentre"  # the American spelling still finds an arc's middle


def test_no_key_is_on_two_commands(win):
    keys = {}
    for a in (a for a in win.findChildren(QtGui.QAction) if a.isEnabled()):
        for k in a.shortcuts():
            keys.setdefault(k.toString(), set()).add(a)
    twice = {k: [a.text() for a in v] for k, v in keys.items() if len(v) > 1}
    assert not twice, twice


def test_the_names_complete_and_are_in_help(win):
    model = win.cmd_bar.edit.completer().model()
    offered = {model.data(model.index(i, 0)) for i in range(model.rowCount())}
    assert set(win._more_runners) <= offered
    said = []
    win.cmd_bar.log, old = said.append, win.cmd_bar.log
    try:
        win._cmd_help()
    finally:
        win.cmd_bar.log = old
    text = "\n".join(said)
    assert all(f"  {s[0].upper()}" in text for s in win._more_specs)


def test_a_typed_command_reaches_its_function_with_what_was_typed(win):
    got = []
    win._more_runners["zztest"] = ("zztest", got.append)
    try:
        assert win.run_command("ZZTEST 3, 4 ") and got == ["3, 4"] and win._last_cmd == "zztest"
    finally:
        del win._more_runners["zztest"]


def test_element_types_are_saved_undone_copied_and_go_with_the_building(tmp_path):
    prj = Project()
    a, b = prj.add_building(box(0, 0, 4, 4), 3.0), prj.add_building(box(9, 0, 12, 4), 3.0)
    prj.checkpoint()
    prj.ifc_types["building", a.id] = "IfcWall"
    prj.ifc_seed = "0d9f7f4e-5d0c-4c58-a0f5-3f6a3f1a2b11"
    prj.undo()
    assert prj.ifc_types == {}
    prj.redo()
    assert prj.ifc_types == {("building", a.id): "IfcWall"}
    prj.save(tmp_path / "d.ptsm")
    back = Project.open(tmp_path / "d.ptsm")
    assert back.ifc_types == prj.ifc_types and back.ifc_seed == prj.ifc_seed
    assert Project.from_dict(prj.to_dict()).ifc_types == prj.ifc_types
    prj.remove_items([a.id], [])
    assert prj.ifc_types == {} and b.id in {x.id for x in prj.buildings}


def test_prices_typed_in_the_report_are_saved_and_count_as_a_change(tmp_path):
    prj = Project()
    prj.add_building(box(0, 0, 4, 4), 3.0)
    prj.mark_saved()
    prj.report_prices["material", "Brick"] = 12.5
    assert prj.has_unsaved_changes
    prj.save(tmp_path / "p.ptsm")
    assert Project.open(tmp_path / "p.ptsm").report_prices == {("material", "Brick"): 12.5}
    doc = dict(prj.to_dict(), report_prices=[["x"], 3, ["a", True], ["b", 2]])  # a damaged file still opens
    assert Project.from_dict(doc).report_prices == {"b": 2.0}


def test_the_scan_and_import_settings_open_from_the_file_menu(win):
    """They were on the Workflow panel, which is gone."""
    files = next(a.menu() for a in win.main_menu.actions() if a.menu() and a.menu().title().replace("&", "") == "File")
    act = next(a for a in files.actions() if a.text() == "Scan and import settings…")
    act.trigger()
    dlg = win._scan_settings
    for box_ in (win.up_axis, win.import_units, win.bin_layout, win.color_mode, win.point_size, win.p_cell, win.m_method):
        assert dlg.isAncestorOf(box_) and box_.isVisibleTo(dlg), box_
    dlg.close()
    assert win.run_command("scansettings") and win._scan_settings is dlg and dlg.isVisible()
    dlg.close()


def test_outlines_and_blocks_of_a_scan_are_in_the_tools_menu(win):
    """The hints name them; their buttons were on the Workflow panel, which is gone."""
    tools = next(a.menu() for a in win.main_menu.actions() if a.menu() and a.menu().title().replace("&", "") == "Tools")
    for act in (win.find_outlines_act, win.build_blocks_act, win.remove_blocks_act):
        assert act in tools.actions() and not act.isEnabled()  # nothing open yet


def test_every_workflow_entry_opens_something(win, monkeypatch):
    said = []
    monkeypatch.setattr(win, "open_project", lambda *a: said.append("open"))
    monkeypatch.setattr(win, "export_dialog", lambda *a: said.append("export"))
    win.step_actions[0].trigger()
    win.step_actions[3].trigger()
    assert said == ["open", "export"]
    win.step_actions[2].trigger()
    assert win.right_panel.active_page() == "stickers"
    win.step_actions[1].trigger()
    assert win.right_panel.active_page() == "scene"


def test_free_lines_leave_the_exports_the_board_list_and_the_print_check_alone(tmp_path):
    from postterra_sketchmapper import cut_list, fbx_export, ifc_export, lines3d, model_report, print_check
    from postterra_sketchmapper import web_export
    from postterra_sketchmapper.project import Project

    def sizes(prj, tag):
        for name, fn in (("a.ifc", ifc_export.export_ifc), ("a.fbx", fbx_export.export_fbx),
                         ("a.html", web_export.export_html)):
            fn(prj, tmp_path / (tag + name))
        prj.export_3d(tmp_path / f"{tag}a.glb")
        return (len(list(prj.model_objects())), (tmp_path / f"{tag}a.ifc").read_text().count("\n"),
                (tmp_path / f"{tag}a.fbx").stat().st_size, (tmp_path / f"{tag}a.glb").stat().st_size)

    prj = Project()
    b = prj.add_building(box(0, 0, 6, 4), 3.0)
    before = sizes(prj, "1")
    m = lines3d.add_lines(prj, [(np.array([[0, 0, 3.0], [6, 0, 5.0], [6, 4, 7.0]]), False)])
    m = m[0] if isinstance(m, (list, tuple)) else m
    mid = getattr(m, "id", m)
    assert sizes(prj, "2") == before
    for fn in (cut_list.parts_of, print_check.bodies_of):
        assert len(fn(prj, {b.id}, {mid})) == len(fn(prj, {b.id}, set()))
    assert len(model_report.measure_items(prj, {b.id}, {mid})) == 1


def test_glass_stays_with_copies_goes_with_deleted_things_and_into_files(tmp_path):
    import trimesh

    from postterra_sketchmapper import see_through

    prj = Project()
    b = prj.add_building(box(0, 0, 6, 4), 3.0)
    see_through.set_opacity(prj, [f"building:{b.id}"], 40)
    (nb,), _m = prj.copy_items([b.id], [], 10.0, 0.0)
    assert see_through.opacity_of(prj, f"building:{nb}") == 40
    prj.export_3d(tmp_path / "a.glb")
    alphas = {m.visual.material.baseColorFactor[3] for m in trimesh.load(tmp_path / "a.glb").geometry.values()}
    assert alphas == {102}
    prj.remove_items([nb], [])
    assert not any(k.startswith(f"building:{nb}") for k in prj.pbr_overrides)
    prj.undo()
    assert see_through.opacity_of(prj, f"building:{nb}") == 40


def test_a_saved_look_keeps_the_line_style(win):
    win.set_edge_look(sketchy=3)
    look = win.look_now()
    win.set_edge_look(sketchy=0)
    win.put_look(look)
    assert win.edge_look()["sketchy"] == 3
    win.set_edge_look(sketchy=0)
