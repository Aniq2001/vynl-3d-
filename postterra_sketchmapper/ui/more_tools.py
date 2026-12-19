"""One place where later groups of functions join the window: their menu entries, and their typed commands.

Each group is a window part with one entry point, _install_<group>(self), that adds its actions to the menus that are
already there and returns (specs, runners): specs a list of (name, "aliases", help, title) and runners {name: f(text)}.
(MoreLooks, MoreEditing, MoreDrawing and FaceEditing stand before MoreTools in the window itself: they have to see clicks and
commands first.)
MoreTools calls the entry points once the window is built, and gives the names to the command line, its completion
and HELP. A group that fails to start is left out with a line in the log: the rest of the window still opens."""
from __future__ import annotations

import logging

from .. import cad
from .batch5_part import Batch5Part
from .fillet_part import FilletPart
from .geopath_part import GeoPathPart
from .guide_point_part import GuidePointPart
from .map_piece_tool import MapPiecePart
from .scale_manager_part import ScaleManagerPart
from .terrain_platform_part import TerrainPlatformPart
from .file_extras import FileExtras
from .measure_make import MeasureMakeTools
from .more_files import MoreFiles
from .more_materials import MoreMaterials
from .panel_extras import PanelExtras
from .more_realism import MoreRealism
from .more_sheets import MoreSheets
from .scan_tools import ScanTools
from .scan_settings import ScanSettings
from .section_box_part import SectionBoxPart
from .simple_tools import SimpleTools
from .inge_tools import IngeTools
from .inge_paint import IngePaint
from .paint_textures import PaintTexturesPart
from .map_axes_part import MapAxesPart
from .inge_line import IngeLine
from .line_pins import LinePins
from .line_refs import LineRefs
from .inge_rect import IngeRect
from .inge_round import IngeRound
from .inge_move import IngeMove
from .inge_tape import IngeTape
from .inge_eraser import IngeEraser
from .inge_select import IngeSelect
from .inge_offset import IngeOffset
from .inge_followme import IngeFollowMe
from .inge_protractor import IngeProtractor
from .inge_annotate import IngeAnnotate
from .inge_section import IngeSection
from .inge_angledim import IngeAngleDim
from .inge_text3d import IngeText3D
from .inge_solid import IngeSolid
from .inge_live import IngeLive
from .photo_layers import PhotoLayers

log = logging.getLogger(__name__)

PARTS: tuple = (MapAxesPart, TerrainPlatformPart, IngeTools, IngeLine, LinePins, LineRefs, IngeRect, IngeRound, IngeMove, IngeTape, IngeEraser, IngeSelect, IngeOffset, IngeFollowMe, IngeProtractor, IngeAnnotate, IngeSection, IngeAngleDim, IngeText3D, IngeLive, IngeSolid, IngePaint, PaintTexturesPart, PhotoLayers, SectionBoxPart, GuidePointPart, MapPiecePart, GeoPathPart, FilletPart, Batch5Part,
                ScaleManagerPart, SimpleTools, MoreFiles, ScanSettings, MeasureMakeTools, MoreMaterials, ScanTools, MoreSheets,
                MoreRealism, FileExtras, PanelExtras)  # the window parts with an entry point, in menu order
ENTRY_POINTS: tuple = (
    "_install_more_files", "_install_scan_settings", "_install_more_measuring", "_install_more_editing", "_install_more_drawing",
    "_install_more_materials",
    "_install_more_scan", "_install_more_sheets", "_install_more_realism", "_install_file_extras", "_install_sketch_controls",
    "_install_face_editing", "_install_panel_extras", "_install_section_box", "_install_guide_point", "_install_map_piece",
    "_install_geopath", "_install_fillet", "_install_batch5", "_install_scale_manager",
    "_install_simple_tools", "_install_inge_tools", "_install_inge_line", "_install_inge_rect", "_install_inge_round", "_install_inge_move", "_install_inge_tape", "_install_inge_eraser", "_install_inge_select", "_install_inge_offset", "_install_inge_followme", "_install_inge_protractor", "_install_inge_annotate", "_install_inge_section", "_install_inge_angledim", "_install_inge_text3d", "_install_inge_solid", "_install_inge_live", "_install_inge_paint", "_install_paint_textures", "_install_map_axes", "_install_photo_layers", "_install_terrain_platform", "_install_guide_look",
    "_install_more_looks")  # looks last: Shortcut keys lists every menu entry


class MoreTools(*PARTS):
    def _init_more_tools(self):
        self._more_specs: list[tuple] = []
        self._more_runners: dict = {}
        for name in ENTRY_POINTS:
            try:
                specs, runners = getattr(self, name)()
            except Exception:  # noqa: BLE001 - one group must not keep the window from opening
                log.exception("%s could not start", name)
                continue
            for spec in specs:
                if isinstance(spec, cad.CommandSpec):
                    spec = (spec.name, " ".join(spec.aliases), spec.help, spec.title)
                self._add_more_command(spec, runners[spec[0]])
        self._em_refresh_completer()
        tools = self._menu_named("Tools")  # the command line's two entries stay last
        last = [a for a in tools.actions() if a.text().startswith(("Command line", "List the commands"))]
        if last and tools.actions()[-1] not in last:
            for a in last:
                tools.removeAction(a)
            tools.addSeparator()
            tools.addActions(last)

    def _add_more_command(self, spec, run):
        name, aliases, *_ = spec
        taken = {n for c in cad.COMMANDS for n in (c.name, *c.aliases)} | set(self._more_runners)
        for word in (name, *aliases.split()):
            if word in taken:
                log.warning("the command %s is there already", word)
                continue
            self._more_runners[word.lower()] = (name, run)
        cad.add_command(*spec)
        self._more_specs.append(tuple(spec))

    def _em_refresh_completer(self) -> None:
        super()._em_refresh_completer()
        edit = getattr(getattr(self, "cmd_bar", None), "edit", None)
        if edit is None or not getattr(self, "_more_runners", None):
            return
        mgr = getattr(self, "plugin_manager", None)
        edit.set_extra_commands([*(mgr.all_commands() if mgr is not None else ()), *self._more_runners])

    def run_command(self, text) -> bool:
        head, _, rest = str(text).strip().partition(" ")
        runners = getattr(self, "_more_runners", {})
        found = runners.get(head.lower())
        edit = getattr(getattr(self, "cmd_bar", None), "edit", None)
        own = head.lower() in getattr(edit, "_base_commands", ())  # a whole word the window knows (PIE, not PIECES)
        if found is None and not own:  # the start of a name: MEASURESEL
            spec = cad.resolve_command(text) or cad.resolve_command(head)
            found = runners.get(spec.name) if spec is not None and spec.name in cad.EXTRA_COMMANDS else None
        if found is None:
            return super().run_command(text)
        if self.is_presenting:
            return False
        name, run = found
        self.cancel_command(quiet=True)
        self._last_cmd = name
        self.cmd_bar.log(f"Command: {name.upper()}" + (f" {rest.strip()}" if rest.strip() else ""))
        run(rest.strip())
        self._cmd_finished()
        return True

    def _cmd_help(self):
        super()._cmd_help()
        for name, aliases, text, *_ in getattr(self, "_more_specs", ()):
            short = f" ({', '.join(aliases.split())})" if aliases else ""
            self.cmd_bar.log(f"  {name.upper()}{short} - {text}")
