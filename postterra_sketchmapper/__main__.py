"""Start PostTerra SketchMapper with:  python -m postterra_sketchmapper  [model.obj | project.ptsm | --open]

The launcher page: python -m postterra_sketchmapper.launcher"""
import sys

from .handoff import hand_over
from .qt_env import configure_qt_env, set_windows_app_id

# a file dropped on PostTerra's icon while PostTerra is open: the open one takes it (on the mouse, in its design) and
# this start ends here, in about a tenth of a second, before the start card or the 3D engine loads
if hand_over(sys.argv):
    raise SystemExit(0)

configure_qt_env()
set_windows_app_id()

from .ui.splash import show_start_card, wants_card  # noqa: E402

# the start-up card first: it needs only Qt, so it is up while the 3D engine below loads. The heavy libraries load on a
# helper thread while the logo draws itself, so the drawing stays smooth and the import below is then quick.
card = show_start_card() if wants_card(sys.argv) else None
if card is not None:
    card.preload()

from .gui import main  # noqa: E402

raise SystemExit(main(start_card=card))
