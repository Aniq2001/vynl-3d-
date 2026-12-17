"""Reading IFC files: hand-written ones, our own export read back, and damaged ones."""
import time
import zipfile

import numpy as np
import pytest
from shapely import Polygon

from postterra_sketchmapper import ifc_import as ii
from postterra_sketchmapper import polygon_mesh as pm
from postterra_sketchmapper import step_text
from postterra_sketchmapper.csg import mesh_volume
from postterra_sketchmapper.project import Project


class Ifc:
    """Writes a small IFC file: add() a record, get its #number back."""

    def __init__(self, schema="IFC4", unit="IFCSIUNIT(*,.LENGTHUNIT.,.MILLI.,.METRE.)"):
        self.rows, self.schema = [], schema
        u = self.add(unit)
        a = self.add("IFCSIUNIT(*,.PLANEANGLEUNIT.,$,.RADIAN.)")
        units = self.add(f"IFCUNITASSIGNMENT(({u},{a}))")
        self.origin = self.place()
        self.ctx = self.add(f"IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-5,{self.origin},$)")
        self.project = self.add(f"IFCPROJECT('p',$,'House A','',$,$,$,({self.ctx}),{units})")
        self.at = self.add(f"IFCLOCALPLACEMENT($,{self.origin})")
        self.ground = self.storey("Ground floor", 0)
        self.first = self.storey("First floor", 3000)

    def add(self, text):
        self.rows.append(text)
        return f"#{len(self.rows)}"

    def point(self, *c):
        return self.add(f"IFCCARTESIANPOINT(({','.join(repr(float(x)) for x in c)}))")

    def direction(self, *c):
        return self.add(f"IFCDIRECTION(({','.join(repr(float(x)) for x in c)}))")

    def place(self, o=(0, 0, 0), z=None, x=None):
        z = self.direction(*z) if z else "$"
        x = self.direction(*x) if x else "$"
        return self.add(f"IFCAXIS2PLACEMENT3D({self.point(*o)},{z},{x})")

    def storey(self, name, z):
        return self.add(f"IFCBUILDINGSTOREY('s',$,'{name}',$,$,{self.at},$,$,.ELEMENT.,{float(z)})")

    def rect(self, x, y):
        p = self.add(f"IFCAXIS2PLACEMENT2D({self.point(0, 0)},$)")
        return self.add(f"IFCRECTANGLEPROFILEDEF(.AREA.,$,{p},{float(x)},{float(y)})")

    def extrude(self, profile, h, o=(0, 0, 0), d=(0, 0, 1)):
        return self.add(f"IFCEXTRUDEDAREASOLID({profile},{self.place(o)},{self.direction(*d)},{float(h)})")

    def shape(self, *items, kind="SweptSolid"):
        rep = self.add(f"IFCSHAPEREPRESENTATION({self.ctx},'Body','{kind}',({','.join(items)}))")
        return self.add(f"IFCPRODUCTDEFINITIONSHAPE($,$,({rep}))")

    def element(self, cls, name, shape, o=(0, 0, 0), storey=None, x=None, rest=",$", z=None):
        lp = self.add(f"IFCLOCALPLACEMENT({self.at},{self.place(o, z or ((0, 0, 1) if x else None), x)})")
        e = self.add(f"{cls}('g',$,'{name}',$,$,{lp},{shape},$" + rest + ")")
        if storey:
            self.add(f"IFCRELCONTAINEDINSPATIALSTRUCTURE('r',$,$,$,({e}),{storey})")
        return e

    def style(self, item, r, g, b, old=False):
        c = self.add(f"IFCCOLOURRGB($,{r},{g},{b})")
        rend = self.add(f"IFCSURFACESTYLERENDERING({c},0.,$,$,$,$,$,$,.FLAT.)")
        st = self.add(f"IFCSURFACESTYLE('s',.BOTH.,({rend}))")
        st = self.add(f"IFCPRESENTATIONSTYLEASSIGNMENT(({st}))") if old else st
        return self.add(f"IFCSTYLEDITEM({item},({st}),$)")

    def text(self):
        rows = "\n".join(f"#{k}={t};" for k, t in enumerate(self.rows, 1))
        return (f"ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION((''),'2;1');\nFILE_NAME('a;b.ifc','',(''),(''),'','','');\n"
                f"FILE_SCHEMA(('{self.schema}'));\nENDSEC;\nDATA;\n{rows}\nENDSEC;\nEND-ISO-10303-21;\n")

    def save(self, path):
        path.write_text(self.text(), encoding="utf-8")
        return path


def volume(e):
    return sum(mesh_volume(p.vertices, p.faces) for p in e.parts)


def box(e):
    return [np.round(v, 4).tolist() for v in ii.bounds([e])]


# =========================================================================== small things
def test_polygons_are_cut_with_their_holes_and_the_right_way_round():
    star = np.array([(np.cos(a) * r, np.sin(a) * r, 2.0) for a, r in
                     zip(np.arange(10) * np.pi / 5, [3, 1] * 5)])
    for P in (star, star[::-1]):
        F = pm.cut(P)
        assert len(F) == 8
        n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
        assert np.allclose(n.sum(axis=0), pm.newell(P))
        assert len({tuple(np.sign(np.round(r, 9))) for r in n}) == 1
    ring = [(0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0), (1, 1, 0), (1, 2, 0), (2, 2, 0), (2, 1, 0)]
    F = pm.cut(ring, [4, 4])
    P = np.array(ring, float)
    assert np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1).sum() / 2 == pytest.approx(15)
    V = np.vstack([star, ring[:4]])
    T, own = pm.cut_many(V, [10, 11, 12, 13, *range(10), 0, 1, 2], [4, 10, 3])
    assert own.tolist() == [0] * 2 + [1] * 8 + [2]


def test_step_arguments_and_coded_text():
    a = step_text.parse_arguments("('it''s; (a)',$,*,.T.,#12,(1,-2.5E-1,(3.)),IFCLABEL('x'),IFCLINEINDEX((1,2)))")
    assert a[0] == "it's; (a)" and a[1] is None and a[3] == "T" and a[4] == 12 and a[5] == [1, -0.25, [3.0]]
    assert a[6].name == "IFCLABEL" and a[6].value == "x" and a[7].value == [1, 2]
    back = chr(92)
    s = "T" + back + "X2" + back + "00FC" + back + "X0" + back + "r" + back + "X" + back + "E9" + back + "S" + back + "D"
    assert step_text.plain_text(s) == "TüréÄ"
    with pytest.raises(ValueError):
        step_text.parse_arguments("(" * 200)


# =========================================================================== shapes
def test_a_wall_with_a_window_hole_in_millimetres(tmp_path):
    f = Ifc()
    solid = f.extrude(f.rect(4000, 200), 3000)
    f.style(solid, 0.5, 0.25, 1.0)
    wall = f.element("IFCWALLSTANDARDCASE", "W; 1", f.shape(solid), (10000, 5000, 0), f.ground, x=(0, 1, 0))
    hole = f.element("IFCOPENINGELEMENT", "hole", f.shape(f.extrude(f.rect(1000, 600), 1000, (0, 0, 1000))),
                     (10000, 5000, 0), x=(0, 1, 0))
    f.add(f"IFCRELVOIDSELEMENT('v',$,$,$,{wall},{hole})")
    win = f.element("IFCWINDOW", "Glass", f.shape(f.extrude(f.rect(1000, 50), 1000)), (10000, 5000, 1000), x=(0, 1, 0),
                    rest=",1000.,1000.")
    f.add(f"IFCRELFILLSELEMENT('f',$,$,$,{hole},{win})")
    m = ii.read_ifc(f.save(tmp_path / "a.ifc"))
    assert m.name == "House A" and m.schema == "IFC4"
    w, g = m.elements
    assert (w.type, g.type, w.name) == ("IfcWall", "IfcWindow", "W; 1")
    assert volume(w) == pytest.approx(4 * 0.2 * 3 - 0.2, rel=1e-6)
    assert box(w) == [[9.9, 3, 0], [10.1, 7, 3]]
    assert w.parts[0].color == (128, 64, 255)
    assert g.storey == w.storey == "Ground floor"  # the window is where its wall is
    assert m.note() == ""


def test_clipping_by_half_spaces_and_a_polygon_bounded_one(tmp_path):
    f = Ifc(unit="IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.)")
    wall = f.extrude(f.rect(4, 0.2), 4)
    s = 2 ** -0.5  # a 45 degree roof falling to +x, 3 m high in the middle: what is above it goes
    plane = f.add(f"IFCPLANE({f.place((0, 0, 3), (s, 0, s), (0, 1, 0))})")
    cut = f.add(f"IFCBOOLEANCLIPPINGRESULT(.DIFFERENCE.,{wall},{f.add(f'IFCHALFSPACESOLID({plane},.F.)')})")
    f.element("IFCWALL", "cut", f.shape(cut, kind="Clipping"))
    level = f.add(f"IFCPLANE({f.place((0, 0, 2))})")
    pts = [f.point(*p) for p in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]
    edge = f.add(f"IFCPOLYLINE(({','.join(pts)}))")
    half = f.add(f"IFCPOLYGONALBOUNDEDHALFSPACE({level},.F.,{f.place()},{edge})")
    notch = f.add(f"IFCBOOLEANRESULT(.DIFFERENCE.,{f.extrude(f.rect(4, 0.2), 4)},{half})")
    f.element("IFCWALL", "notched", f.shape(notch, kind="CSG"), (0, 10, 0))
    a, b = ii.read_ifc(f.save(tmp_path / "c.ifc")).elements
    # under z = 3 - x, but not over 4: 4 wide x 3 on average less the corner over 4 m (x < -1)
    assert volume(a) == pytest.approx((4 * 3 - 0.5) * 0.2, rel=1e-6)
    assert volume(b) == pytest.approx((16 - 2 * 2) * 0.2, rel=1e-6)
    assert box(b) == [[-2, 9.9, 0], [2, 10.1, 4]]


@pytest.mark.parametrize("record, area", [
    ("IFCRECTANGLEHOLLOWPROFILEDEF(.AREA.,$,$,0.2,0.1,0.01,$,$)", 0.02 - 0.18 * 0.08),
    ("IFCISHAPEPROFILEDEF(.AREA.,$,$,0.2,0.4,0.01,0.02,$)", 2 * 0.2 * 0.02 + 0.36 * 0.01),
    ("IFCLSHAPEPROFILEDEF(.AREA.,$,$,0.2,0.1,0.01,$,$,$)", 0.2 * 0.01 + 0.09 * 0.01),
    ("IFCUSHAPEPROFILEDEF(.AREA.,$,$,0.2,0.1,0.01,0.02,$,$,$)", 0.2 * 0.01 + 2 * 0.09 * 0.02),
    ("IFCTSHAPEPROFILEDEF(.AREA.,$,$,0.2,0.1,0.01,0.02,$,$,$,$,$)", 0.1 * 0.02 + 0.18 * 0.01),
    ("IFCCSHAPEPROFILEDEF(.AREA.,$,$,0.2,0.1,0.01,0.03,$)", 0.2 * 0.01 + 2 * 0.09 * 0.01 + 2 * 0.02 * 0.01),
    ("IFCZSHAPEPROFILEDEF(.AREA.,$,$,0.2,0.1,0.01,0.02,$,$)", 0.2 * 0.01 + 2 * 0.09 * 0.02),
    ("IFCTRAPEZIUMPROFILEDEF(.AREA.,$,$,0.4,0.2,0.1,0.05)", 0.03),
    ("IFCCIRCLEPROFILEDEF(.AREA.,$,$,0.1)", 12 * np.sin(np.pi / 12) * 0.01),
    ("IFCCIRCLEHOLLOWPROFILEDEF(.AREA.,$,$,0.1,0.02)", 12 * np.sin(np.pi / 12) * (0.01 - 0.0064)),
    ("IFCELLIPSEPROFILEDEF(.AREA.,$,$,0.1,0.05)", 12 * np.sin(np.pi / 12) * 0.005),
])
def test_profiles(tmp_path, record, area):
    f = Ifc(unit="IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.)")
    f.element("IFCBEAM", "b", f.shape(f.extrude(f.add(record), 2.0)))
    e, = ii.read_ifc(f.save(tmp_path / "p.ifc")).elements
    assert volume(e) == pytest.approx(2 * area, rel=1e-6) and e.type == "IfcBeam"


def test_breps_tessellations_maps_and_colour_maps(tmp_path):
    f = Ifc("IFC2X3", "IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.)")
    c = [f.point(x, y, z) for z in (0, 1) for x, y in ((0, 0), (2, 0), (2, 1), (0, 1))]
    faces = []
    for loop in ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
        p = f.add(f"IFCPOLYLOOP(({','.join(c[k] for k in loop)}))")
        faces.append(f.add(f"IFCFACE(({f.add(f'IFCFACEOUTERBOUND({p},.T.)')}))"))
    brep = f.add(f"IFCFACETEDBREP({f.add(f'IFCCLOSEDSHELL(({chr(44).join(faces)}))')})")
    f.style(brep, 1.0, 0.0, 0.0, old=True)
    rep = f.add(f"IFCSHAPEREPRESENTATION({f.ctx},'Body','Brep',({brep}))")
    source = f.add(f"IFCREPRESENTATIONMAP({f.origin},{rep})")
    o = f.point(0, 0, 0)
    for k in range(3):
        op = f.add(f"IFCCARTESIANTRANSFORMATIONOPERATOR3D($,$,{o},1.,$)")
        item = f.add(f"IFCMAPPEDITEM({source},{op})")
        f.element("IFCFURNISHINGELEMENT", "Table", f.shape(item, kind="MappedRepresentation"), (5 * k, 0, 0),
                  f.first if k else f.ground, rest="")
    big = f.add(f"IFCCARTESIANTRANSFORMATIONOPERATOR3DNONUNIFORM($,$,{o},1.,$,2.,-3.)")
    f.element("IFCFURNISHINGELEMENT", "Tall", f.shape(f.add(f"IFCMAPPEDITEM({source},{big})")), (0, 9, 0), rest="")
    pts = f.add("IFCCARTESIANPOINTLIST3D(((0.,0.,0.),(1.,0.,0.),(0.,1.,0.),(0.,0.,1.)),$)")
    tri = f.add(f"IFCTRIANGULATEDFACESET({pts},$,.T.,((1,3,2),(1,2,4),(2,3,4),(3,1,4)),$)")
    cols = f.add("IFCCOLOURRGBLIST(((0.,1.,0.),(0.,0.,1.)))")
    f.add(f"IFCINDEXEDCOLOURMAP({tri},$,{cols},(1,2,2,2))")
    f.element("IFCBUILDINGELEMENTPROXY", "tet", f.shape(tri), (20, 0, 0))
    polys = [f.add("IFCINDEXEDPOLYGONALFACE((1,3,2))"), f.add("IFCINDEXEDPOLYGONALFACE((1,2,4))"),
             f.add("IFCINDEXEDPOLYGONALFACE((2,3,4))"), f.add("IFCINDEXEDPOLYGONALFACE((3,1,4))")]
    f.element("IFCSLAB", "poly", f.shape(f.add(f"IFCPOLYGONALFACESET({pts},.T.,({','.join(polys)}),$)")), (30, 0, 0))
    m = ii.read_ifc(f.save(tmp_path / "b.ifc"))
    t1, t2, t3, tall, tet, poly = m.elements
    assert t1.parts is t2.parts is t3.parts and t1.type == "IfcFurniture"
    assert volume(t1) == pytest.approx(2) and t1.parts[0].color == (255, 0, 0)
    assert box(t3) == [[10, 0, 0], [12, 1, 1]] and [t1.storey, t3.storey] == ["Ground floor", "First floor"]
    assert volume(tall) == pytest.approx(12) and box(tall) == [[0, 9, -3], [2, 11, 0]]
    assert volume(tet) == pytest.approx(1 / 6) and sorted(p.color for p in tet.parts) == [(0, 0, 255), (0, 255, 0)]
    assert volume(poly) == pytest.approx(1 / 6)


def test_curves_revolved_shapes_and_bars(tmp_path):
    f = Ifc(unit="IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.)")
    # a 2 x 1 slab with a half circle on its right end, as an indexed curve and as a composite one
    pts = f.add("IFCCARTESIANPOINTLIST2D(((0.,0.),(2.,0.),(2.5,0.5),(2.,1.),(0.,1.)))")
    curve = f.add(f"IFCINDEXEDPOLYCURVE({pts},(IFCLINEINDEX((1,2)),IFCARCINDEX((2,3,4)),IFCLINEINDEX((4,5,1))),.F.)")
    f.element("IFCSLAB", "a", f.shape(f.extrude(f.add(f"IFCARBITRARYCLOSEDPROFILEDEF(.AREA.,$,{curve})"), 1)))
    centre = f.add(f"IFCAXIS2PLACEMENT2D({f.point(2, 0.5)},$)")
    arc = f.add(f"IFCTRIMMEDCURVE({f.add(f'IFCCIRCLE({centre},0.5)')},(IFCPARAMETERVALUE(-1.5707963267948966)),"
                "(IFCPARAMETERVALUE(1.5707963267948966)),.T.,.PARAMETER.)")
    p = [f.point(*c) for c in ((0, 0), (2, 0), (2, 1), (0, 1), (0, 0))]
    one, two = f.add(f"IFCPOLYLINE(({p[0]},{p[1]}))"), f.add(f"IFCPOLYLINE(({p[2]},{p[3]},{p[4]}))")
    segs = [f.add(f"IFCCOMPOSITECURVESEGMENT(.CONTINUOUS.,.T.,{c})") for c in (one, arc, two)]
    whole = f.add(f"IFCCOMPOSITECURVE(({','.join(segs)}),.F.)")
    f.element("IFCSLAB", "b", f.shape(f.extrude(f.add(f"IFCARBITRARYCLOSEDPROFILEDEF(.AREA.,$,{whole})"), 1)))
    axis = f.add(f"IFCAXIS1PLACEMENT({f.point(2, 0, 0)},{f.direction(0, 1, 0)})")
    f.element("IFCMEMBER", "ring", f.shape(
        f.add(f"IFCREVOLVEDAREASOLID({f.rect(1, 1)},{f.origin},{axis},6.283185307179586)"),
        f.add(f"IFCREVOLVEDAREASOLID({f.rect(1, 1)},{f.place((0, 0, 9))},{axis},1.5707963267948966)")))
    path = f.add(f"IFCPOLYLINE(({f.point(0, 0, 0)},{f.point(0, 0, 2)},{f.point(3, 0, 2)}))")
    f.element("IFCRAILING", "bar", f.shape(f.add(f"IFCSWEPTDISKSOLID({path},0.05,$,0.,1.)")))
    a, b, ring, bar = ii.read_ifc(f.save(tmp_path / "v.ifc")).elements
    want = 2 + np.pi * 0.125
    assert volume(a) == pytest.approx(want, rel=5e-3) and volume(b) == pytest.approx(volume(a), rel=1e-6)
    assert volume(ring) == pytest.approx(2 * np.pi * 2 * 1.25, rel=5e-3)
    assert volume(bar) == pytest.approx(5 * np.pi * 0.0025, rel=0.06)


def test_what_is_left_out_is_said(tmp_path):
    f = Ifc()
    f.element("IFCWALL", "ok", f.shape(f.extrude(f.rect(1000, 100), 1000)))
    f.element("IFCWALL", "odd", f.shape(f.add("IFCSURFACECURVESWEPTAREASOLID($,$,$,0.,1.,$)")))
    f.element("IFCWALL", "gone", f.shape("#99999"))
    f.element("IFCSPACE", "Room", f.shape(f.extrude(f.rect(1000, 100), 1000)), rest=",.ELEMENT.,$,$")
    m = ii.read_ifc(f.save(tmp_path / "l.ifc"))
    assert [e.name for e in m.elements] == ["ok"]
    note = m.note()
    assert "2 things without a readable shape" in note and "1 room" in note and "1 shape of a rare kind" in note


# =========================================================================== into a design, and back
def test_into_the_design_with_storeys_types_and_one_undo_step(tmp_path):
    f = Ifc()
    for k in range(2):
        f.element("IFCWALL", "Wall", f.shape(f.extrude(f.rect(4000, 200), 3000)), (0, 1000 * k, 0), f.ground)
    f.element("IFCROOF", "Roof", f.shape(f.extrude(f.rect(5000, 4000), 200)), (0, 0, 3000), f.first)
    m = ii.read_ifc(f.save(tmp_path / "d.ifc"))
    assert ii.summary(m).startswith("3 things on 2 storeys: 2 × Wall")
    prj = Project()
    prj.add_building(Polygon([(0, 0), (5, 0), (5, 5), (0, 5)]), 3.0)
    new = ii.add_to_project(prj, m, "d.ifc")
    assert [x.name for x in new] == ["Wall", "Wall 2", "Roof"]
    assert [prj.ifc_types["model", x.id] for x in new] == ["IfcWall", "IfcWall", "IfcRoof"]
    top = next(g for g in prj.groups if g.parent is None)
    kids = [g for g in prj.groups if g.parent == top.id]
    assert top.name == "House A" and [g.name for g in kids] == ["Ground floor", "First floor"]
    lo, hi = np.min([x.bounds()[0] for x in new], axis=0), np.max([x.bounds()[1] for x in new], axis=0)
    assert lo[0] > 5 and lo[2] == pytest.approx(0) and hi[2] == pytest.approx(3.2)
    prj.save(tmp_path / "d.ptsm")
    again = Project.open(tmp_path / "d.ptsm")
    assert len(again.models) == 3 and again.ifc_types["model", again.models[2].id] == "IfcRoof"
    prj.undo()
    assert not prj.models and not prj.groups and not prj.ifc_types


def test_our_own_export_comes_back_the_same_size(tmp_path):
    from postterra_sketchmapper.ifc_export import export_ifc

    prj = Project()
    prj.add_building(Polygon([(0, 0), (8, 0), (8, 6), (4, 6), (4, 3), (0, 3)]), 5.0)
    prj.add_building(Polygon([(20, 0), (28, 0), (28, 6), (20, 6)]), 4.0)
    export_ifc(prj, tmp_path / "own.ifc")
    m = ii.read_ifc(tmp_path / "own.ifc")
    lo, hi = ii.bounds(m.elements)
    want = prj.scene_bounds()
    assert np.allclose(hi - lo, np.asarray(want[1]) - np.asarray(want[0]), atol=1e-3)
    assert sum(volume(e) for e in m.elements) > 8 * 3 * 5 - 1
    with zipfile.ZipFile(tmp_path / "own.ifczip", "w") as z:
        z.write(tmp_path / "own.ifc", "own.ifc")
    assert len(ii.read_ifc(tmp_path / "own.ifczip").elements) == len(m.elements)


def test_damaged_and_hostile_files_are_refused_plainly(tmp_path):
    p = tmp_path / "x.ifc"
    for text in ("", "hello", "ISO-10303-21;\nDATA;\nENDSEC;", "ISO-10303-21;HEADER;ENDSEC;DATA;#1=IFCWALL('never closed"):
        p.write_text(text)
        with pytest.raises(ValueError) as e:
            ii.read_ifc(p)
        assert "x.ifc" in str(e.value)
    with zipfile.ZipFile(tmp_path / "e.ifczip", "w") as z:
        z.writestr("readme.txt", "no")
    with pytest.raises(ValueError, match="no .ifc"):
        ii.read_ifc(tmp_path / "e.ifczip")
    # shapes and placements that hold themselves, and a deep chain of cuts
    f = Ifc()
    f.element("IFCWALL", "ok", f.shape(f.extrude(f.rect(1000, 100), 1000)))
    n = len(f.rows) + 1
    f.add(f"IFCBOOLEANRESULT(.DIFFERENCE.,#{n},#{n})")
    f.element("IFCWALL", "self", f.shape(f"#{n}"))
    k = len(f.rows) + 1
    f.add(f"IFCLOCALPLACEMENT(#{k},{f.origin})")
    f.add(f"IFCWALL('g',$,'loop',$,$,#{k},{f.shape(f.extrude(f.rect(1000, 100), 1000))},$,$)")
    solid = f.extrude(f.rect(1000, 100), 1000)
    half = f.add(f"IFCHALFSPACESOLID({f.add(f'IFCPLANE({f.place((0, 0, 900))})')},.F.)")
    for _ in range(300):
        solid = f.add(f"IFCBOOLEANCLIPPINGRESULT(.DIFFERENCE.,{solid},{half})")
    f.element("IFCWALL", "many cuts", f.shape(solid))
    t = time.monotonic()
    m = ii.read_ifc(f.save(p))
    assert time.monotonic() - t < 20
    by = {e.name: e for e in m.elements}
    assert set(by) == {"ok", "loop", "many cuts"} and volume(by["many cuts"]) == pytest.approx(0.09)


def test_random_damage_never_crashes_or_hangs(tmp_path):
    f = Ifc()
    solid = f.extrude(f.rect(4000, 200), 3000)
    f.style(solid, 0.5, 0.25, 1.0)
    plane = f.add(f"IFCPLANE({f.place((0, 0, 2000), (1, 0, 1), (0, 1, 0))})")
    cut = f.add(f"IFCBOOLEANCLIPPINGRESULT(.DIFFERENCE.,{solid},{f.add(f'IFCHALFSPACESOLID({plane},.F.)')})")
    f.element("IFCWALL", "a", f.shape(cut), storey=f.ground)
    f.element("IFCBEAM", "b", f.shape(f.extrude(f.add("IFCISHAPEPROFILEDEF(.AREA.,$,$,200.,400.,10.,20.,$)"), 2000.0)))
    text = f.text()
    rng = np.random.default_rng(5)
    p = tmp_path / "r.ifc"
    for _ in range(250):
        s = list(text)
        for _ in range(int(rng.integers(1, 12))):
            k = int(rng.integers(150, len(s)))
            s[k:k + int(rng.integers(0, 3))] = rng.choice(list("#(),.$*'0123456789;E-"))
        p.write_text("".join(s), encoding="utf-8")
        try:
            ii.read_ifc(p)
        except ValueError:
            pass


def test_very_many_elements_are_joined_by_storey_and_type(tmp_path, monkeypatch):
    monkeypatch.setattr(ii, "MANY", 5)
    f = Ifc()
    for k in range(8):
        f.element("IFCWALL", f"w{k}", f.shape(f.extrude(f.rect(1000, 100), 1000)), (0, 1000 * k, 0),
                  f.ground if k < 4 else f.first)
    prj = Project()
    new = ii.add_to_project(prj, ii.read_ifc(f.save(tmp_path / "m.ifc")))
    assert [m.name for m in new] == ["Wall (4)", "Wall (4) 2"] and len(prj.groups) == 3


# =========================================================================== in the window
def test_the_window_opens_an_ifc_file_and_says_what_was_left_out(qapp, tmp_path):
    from postterra_sketchmapper import gui

    f = Ifc()
    for k in range(3):
        f.element("IFCWALL", "Wall", f.shape(f.extrude(f.rect(4000, 200), 3000)), (0, 1000 * k, 0), f.ground)
    f.element("IFCSPACE", "Room", f.shape(f.extrude(f.rect(1000, 100), 1000)), rest=",.ELEMENT.,$,$")
    path = f.save(tmp_path / "w.ifc")
    win = gui.MainWindow()
    win.synchronous = True
    win._may_close = lambda *a: True
    try:
        assert "*.ifc" in gui.OPEN_FILTER
        win.open_data(str(path))
        assert len(win.project.models) == 3 and len(win.selected_models) == 3
        assert "3 × Wall" in win.statusBar().currentMessage() and "1 room" in win.statusBar().currentMessage()
        win.project.undo()
        assert not win.project.models
        (tmp_path / "bad.ifc").write_text("nothing")
        with pytest.raises(RuntimeError, match="ISO-10303-21"):
            win.open_data(str(tmp_path / "bad.ifc"))
        assert not win._importing
        m = win.project.import_model(path)  # as one model, for the places that want one
        assert "1 room" in m.import_note and m.triangles == 36
    finally:
        win.close()
