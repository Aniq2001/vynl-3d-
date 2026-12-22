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
    # flicker: the shared wall seen from outside, near and far, small and normal near distances
    rng=np.random.default_rng(1); cams=[]
    for dist in (8,14,30,70):
        for near in (.01,.05,.5,2):
            for k in range(5):
                a=rng.uniform(-.5,.5); cams.append((at(9+dist*np.sin(a), -dist*np.cos(a), rng.uniform(1.2,3.2)), at(9,0,1.5), near))
    # see-through: the unpainted roof of a block beside, its far painted wall 0.12 m behind
    pts2=[at(x, -0.12, 4.0) for x in np.linspace(6.5,11.5,20)]
    cams2=[(at(9, -dist*.75, 4+dist*.66), at(9,-1,4), near) for dist in (15,40,80,150) for near in (.05,.2,.5)]
    for F,U in ((.25,2.5),(0,0),(.25,.02),(.1,.02),(.05,.02),(.05,.05),(.02,.02),(.05,.01),(0,.02),(.05,0)):
        for a,b in zip(acts,backs): a.GetMapper().SetRelativeCoincidentTopologyPolygonOffsetParameters(F*b,U*b)
        c,ren=shots(acts,WALL,cams,None); seen=orange(c).mean()
        # house roof is painted, so look at the block's plain roof: orange there = the wall behind shows through
        c2,_=shots(acts,pts2,cams2,None)
        print(f"F {F} U {U}: painted wall seen {seen*100:.2f}% | wall through plain roof {orange(c2).mean()*100:.1f}%")
    print(ren)
