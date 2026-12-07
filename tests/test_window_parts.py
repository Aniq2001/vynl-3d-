"""The main window is built from many parts (mixins). A method defined in two of them is a silent clash: the first
one in the window's class line wins and the other part breaks (e.g. two different _camera_state methods once broke
saved scenes). Give such methods different names."""


def test_no_method_is_defined_by_two_window_parts():
    from postterra_sketchmapper import gui

    owners = {}
    for cls in gui.MainWindow.__mro__:
        if not cls.__module__.startswith("postterra_sketchmapper"):
            continue
        for name, value in cls.__dict__.items():
            if not name.startswith("__") and callable(value):
                owners.setdefault(name, []).append(f"{cls.__module__}.{cls.__name__}")
    assert {n: o for n, o in owners.items() if len(o) > 1} == {}
