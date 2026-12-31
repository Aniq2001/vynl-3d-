"""The short ☰ menu: the tools people use every day first, in the order of a small modelling program, and everything
else under "More". Nothing is taken away: the sections below only say where each command of the window's menus shows,
and the search box finds them all."""
from __future__ import annotations

import re

# section -> its icon and its lines: "text" (of a command), "text=shown name", "Group/text" when two have one text,
# "> name" a heading, "" a gap
LAYOUT = (
    ("File", "file", (
        "New model", "New from template", "New window", "Open project", "Save project", "Save as",
        "Save as template", "Earlier versions",
        "> Import", "Import 3D model", "Import SKP with its groups and tags", "Import DXF / DWG drawing",
        "Import building model", "Import Image on Face", "Open a scan",
        "> Export", "Export", "Export 3D model", "Export other formats/IFC", "Export other formats/3D DXF with faces",
        "Export other formats/SKP with groups and tags", "Save the selection as a design",
        "Save the view as a picture", "Export walkthrough animation", "Drawing sheets", "", "Quit")),
    ("Edit", "pencil", (
        "Undo", "Redo", "Repeat", "", "Cut", "Copy", "Paste", "Paste in Place", "Delete", "",
        "Select All", "Select None", "Select/Invert selection", "",
        "Make Group", "Make Component", "Edit Group / Component", "Close Group / Component", "Explode", "Make Unique",
        "Split into Pieces", "Edit 3D Text", "", "Hide", "Unhide/Selected=Unhide Selected", "Unhide Last", "Unhide All",
        "Lock", "Delete Guides", "", "Faces and Edges/Make Editable", "Faces and Edges/Select Faces and Edges",
        "Lines, Faces and Curves/Lines Where Surfaces Cross=Intersect Faces", "Lines, Faces and Curves/Simplify",
        "Lines, Faces and Curves/Soft Edges", "Lines, Faces and Curves/Join Lines into a Curve=Join Lines", "Reverse Faces", "Orient Faces",
        "Position Texture")),
    ("Camera", "camera", (
        "Orbit", "Pan", "Zoom", "Zoom Window", "Zoom Extents", "Zoom Selection", "Camera/Previous=Previous view", "",
        "> Standard views", "Top", "Bottom", "Front", "Back", "Left", "Right", "Iso=Isometric", "",
        "Parallel Projection", "Perspective", "Two-Point Perspective", "Field of View", "Match a photo",
        "> Oblique projection", "Cavalier 45°", "Cabinet 30°", "Cabinet 45°", "Cabinet 60°", "Military 45°",
        "Military 30°/60°",
        "> Walk", "Position Camera", "Walk", "Look Around")),
    ("Draw", "line", (
        "Line", "Freehand", "", "Rectangle", "Rotated Rectangle", "Circle",
        "Equal-sided Polygon=Polygon", "", "2 Point Arc", "3 Point Arc", "Arc=Center Arc", "Pie", "",
        "3D Line", "Make Face from Lines", "", "Roof", "Room",
        "> Ground", "Sandbox/From Scratch", "Sandbox/From Contours", "Sandbox/Smoove", "Sandbox/Stamp",
        "Sandbox/Drape", "Sandbox/Add Detail", "Sandbox/Flip Edge", "Survey/Profiles=Terrain Profiles")),
    ("Tools", "tool", (
        "Select", "Lasso", "Eraser", "Paint", "Tag", "", "Move", "Rotate", "Scale", "Flip with Planes=Flip", "",
        "Push/Pull", "Follow Me/Your own shape and path=Follow Me", "Offset", "Round One Corner", "",
        "Measure=Tape Measure", "Protractor", "Axes (3D)=Axes", "North", "Dimension", "Angle Dimension", "Text", "3D Text", "",
        "Section=Section Plane", "Section Box",
        "> Solid tools", "Outer Shell", "Solid Tools/Union", "Solid Tools/Subtract", "Solid Tools/Trim",
        "Solid Tools/Intersect", "Solid Tools/Split", "Split with Plane", "Split at the Section Plane",
        "Check solid", "Fix solid")),
    ("View", "eye", (
        "> Face style", "Shaded with textures", "Shaded", "Monochrome", "Hidden line", "Wireframe", "X-ray",
        "> Show", "Axes", "Ground and grid", "Toggle edges=Edges", "Back Edges", "Hidden Objects", "Hide Rest of Model",
        "Hide Similar Components", "Dimensions", "Sun study",
        "> Guide thickness", "Guide thickness/Thin", "Guide thickness/Medium", "Guide thickness/Thick",
        "> Sections", "Show the cut", "Show the section plane", "Show Section Fill", "Cut with the section box",
        "Remove the section box",
        "> Scenes", "Add a scene", "Scenes/Previous scene", "Scenes/Next scene",
        "", "Split view/One view", "Split view/Two views side by side", "Present to a customer")),
    ("Map and scan", "map", (
        "Location on Earth", "Find location on the map", "Map under the design", "Toggle Terrain",
        "Put an aerial photo or GeoTIFF map under the design", "",
        "Import Google Earth", "Import File Geodatabase", "Import ArcGIS scene layer package", "Import Skyline 3DML",
        "> Export for maps", "Google Earth, KMZ", "File Geodatabase, GDB", "Scene Layer Package, SLPK", "Skyline 3DML",
        "> From a scan", "Open a scan", "Find outlines in the scan", "Build 3D blocks", "Auto 3D model from the scan")),
    ("Ready-made", "building-warehouse", (
        "Designs", "3D Warehouse", "SketchUp 3D Warehouse", "Place sticker", "Facade from photos",
        "Floor plan from a picture")),
    ("Window", "layout-sidebar-right", (
        "> Panels", "Panel tray/Entity Info", "Panel tray/Outliner", "Panel tray/Materials", "Panel tray/Components",
        "Panel tray/Tags", "Panel tray/Styles", "Panel tray/Scenes", "Panel tray/Shadows",
        "Panel tray/Soften / Smooth", "Panel tray/Model Info",
        "> Tool bar", "Short menu and tool bar", "Customize icons & size", "Tool names on the rail",
        "> Look", "Theme studio", "Light", "Dark", "High contrast", "", "Shortcut keys",
        "Extension Manager", "Python Console")),
    ("Help", "help-circle", (
        "Search commands", "User Manual & Shortcuts", "Keyboard Shortcuts", "Welcome tour", "Send feedback",
        "Check for updates", "Get updates automatically", "About SketchMapper")),
)
MORE = (  # what isn't named above: the window's own sections, each command under its group
    ("More tools", "tool", ("Edit", "Tools", "Extensions", "3D Warehouse", "Community")),
    ("More files", "file", ("File", "Map")),
    ("More views", "eye", ("View", "Window", "Workflow", "Help")),
)


def key(text: str) -> str:
    """A command's text without its "(…)" and "…", small letters."""
    return re.sub(r"\s*\(.*$", "", str(text)).replace("…", "").strip().lower()


def arrange(sections: list, missing: list | None = None) -> list:
    """The window's menu sections (menupanel.read_menu) as the short menu. *missing* collects named commands that the
    menus don't have (a test keeps that list empty)."""
    from .menupanel import Item, Section

    by_text: dict = {}
    for s in sections:
        for it in s.items:
            k = key(it.text)
            by_text.setdefault(k, it)
            for group in [s.title, *it.group.split(" › ")]:
                by_text.setdefault(f"{group.strip().lower()}/{k}", it)
    out, used = [], set()
    for title, icon, lines in LAYOUT:
        entries = []
        for line in lines:
            if not line or line.startswith("> "):
                if entries and entries[-1] == ("gap", ""):
                    entries.pop()
                entries.append(("header", line[2:]) if line else ("gap", ""))
                continue
            text, _, shown = line.partition("=")
            it = by_text.get(key(text) if "/" not in text else text.strip().lower()) or by_text.get(key(text))
            if it is None:  # "Repeat" says what it repeats
                it = next((i for k, i in by_text.items() if "/" not in k and k.startswith(key(text) + " ")), None)
            if it is None:
                if missing is not None:
                    missing.append(f"{title}: {text}")
                continue
            used.add(id(it.action))
            name = shown or it.text
            entries.append(("item", Item(it.action, name, title, "")))
        if any(e[0] == "item" for e in entries):
            out.append(Section(title, icon, _tidy(entries)))
    for title, icon, names in MORE:
        entries = []
        for s in sections:
            if s.title not in names and not (title == "More tools" and all(s.title not in m[2] for m in MORE)):
                continue
            last = None
            for it in s.items:
                if id(it.action) in used:
                    continue
                used.add(id(it.action))
                head = " › ".join(p for p in (s.title, it.group) if p)
                if head != last:
                    entries.append(("header", head))
                    last = head
                entries.append(("item", it))
        if entries:
            out.append(Section(title, icon, entries))
    return out


def _tidy(entries: list) -> list:
    """No heading without a command under it, no gap at either end."""
    out = []
    for i, e in enumerate(entries):
        following = entries[i + 1][0] if i + 1 < len(entries) else None
        if e[0] == "header" and following != "item":
            continue
        if e[0] == "gap" and (not out or following in (None, "header", "gap")):
            continue
        out.append(e)
    return out
