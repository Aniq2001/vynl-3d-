import sys, numpy as np, pyvista as pv, pytest
sys.path.insert(0, "tests")
from test_shared_wall_paint import scene, win, WALL, at, orange  # noqa
from postterra_sketchmapper import depth_order as d
def shots(actors, pts, cams, clip):
    pl = pv.Plotter(off_screen=True, window_size=(900, 700)); pl.set_background("black")
    for a in actors: pl.renderer.AddActor(a)
    out=[]
    for cam, look, near in cams:
        pl.camera_position=[cam, look, (0,0,1)]; pl.camera.clipping_range=(near, 600.0); pl.render()
        im=pl.screenshot(return_img=True).astype(int)
        for p in pts:
            pl.renderer.SetWorldPoint(*p,1.0); pl.renderer.WorldToDisplay(); x,y,_=pl.renderer.GetDisplayPoint()
            if 0<=x<899 and 0<=y<699: out.append(im[699-int(y), int(x)])
    ren=pl.ren_win.ReportCapabilities().splitlines()[1]
    for a in actors: pl.renderer.RemoveActor(a)
    pl.close(); return np.array(out), ren
def test_sweep(scene):
    win, house, block = scene
    acts = win.model_actors; backs=[round(d.offset(a)[1]/d.UNITS) for a in acts]
    print("backs", backs)
    rng=np.random.default_rng(1)
    import itertools
    one=[acts[backs.index(0)]] if 0 in backs else []
    for F,U in ((.25,2.5),(.05,.02),(.05,.01),(.1,.01)):
        for a,b in zip(acts,backs): a.GetMapper().SetRelativeCoincidentTopologyPolygonOffsetParameters(F*b,U*b)
        # truth: plain far behind the paint can't be known, so count speckle: the same view with the order at 0.05/0.5 near
        rows=[]
        for dist,near in itertools.product((14,40,80),(.02,.1,.5)):
            cams2=[(at(9,-dist*.75,4+dist*.66),at(9,-1,4),near)]
            pts2=[at(x,-0.12,4.0) for x in np.linspace(6.5,11.5,20)]
            c2,ren=shots(acts,pts2,cams2,None)
            cams=[(at(9+dist*np.sin(t),-dist*np.cos(t),1.8),at(9,0,1.5),near) for t in (-.35,-.13,.07,.21,.33)]
            c,_=shots(acts,[p for p in WALL if 7.5<0 or True],cams,None)
            rows.append(f"d{dist} n{near}: paint {orange(c).mean()*100:.1f} thru {orange(c2).mean()*100:.0f}")
        print(f"F {F} U {U} |", " | ".join(rows))
    print(ren)
