"""The main window is built from many parts (mixins). A method defined in two of them is a silent clash: the first
one in the window's class line wins and the other part breaks (e.g. two different _camera_state methods once broke
saved scenes). Give such methods different names.

A part may take a method over on purpose by handing on to the next part with super().<name>(...) (ui/su_keys.py
does this for SketchUp's keys): the other part still runs, so that is not a clash."""
import inspect


def _hands_on(cls, name) -> bool:
    """*cls*'s own *name* calls the next part's with super(): taken over on purpose, not a clash."""
    try:
        return f"super().{name}(" in inspect.getsource(cls.__dict__[name])
    except (OSError, TypeError):
        return False


def _clashes(window_class) -> dict:
    """Method name -> the parts that define it, for each method a part hides from another without handing on."""
    owners = {}
    for cls in window_class.__mro__:
        if not cls.__module__.startswith("postterra_sketchmapper"):
            continue
        for name, value in cls.__dict__.items():
            if not name.startswith("__") and callable(value):
                owners.setdefault(name, []).append(cls)
    return {n: [f"{c.__module__}.{c.__name__}" for c in parts] for n, parts in owners.items()
            if len(parts) > 1 and not all(_hands_on(c, n) for c in parts[:-1])}


def test_no_method_is_defined_by_two_window_parts():
    from postterra_sketchmapper import gui

    assert _clashes(gui.MainWindow) == {}


class _Later:  # fake window parts, as if they were app modules
    __module__ = "postterra_sketchmapper.ui.fake"

    def tool(self):
        return "later"

    def same(self):
        return "later"


class _TakesOver:
    __module__ = "postterra_sketchmapper.ui.fake"

    def tool(self):
        return "first, then " + super().tool()


class _Unaware:
    __module__ = "postterra_sketchmapper.ui.fake"

    def same(self):
        return "first"


def test_a_part_that_hands_on_with_super_is_allowed_but_one_that_does_not_is_a_clash():
    class Window(_TakesOver, _Unaware, _Later):
        __module__ = "postterra_sketchmapper.gui"

    assert Window().tool() == "first, then later"
    assert _clashes(Window) == {"same": ["postterra_sketchmapper.ui.fake._Unaware", "postterra_sketchmapper.ui.fake._Later"]}
