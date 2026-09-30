"""trexml_GOLD22_7500kg_pd.xml -> trexml_GOLD22_7500kg_pd_straight.xml
Same body and control, but the target footprints are the straight trackway (the four fossil tracks
continued in a straight line), read from stl/straight_trackway/. Those meshes are the ones in git
commit fe2ec82, the last commit before the trackway was curved. Rerun after rebuilding the PD body.

Run from the hips_dont_lie folder:  uv run python model_building/build_straight_trackway.py
Train on it with:  TREX_XML=trexml_GOLD22_7500kg_pd_straight.xml uv run python test_trex_SAC.py
"""
import re
import mujoco

SRC, DST = "trexml_GOLD22_7500kg_pd.xml", "trexml_GOLD22_7500kg_pd_straight.xml"
x = open(SRC).read()
x, n = re.subn(r'(<mesh name="footprint\d+"[^>]*file=")(footprint\d+\.stl")', r"\1straight_trackway/\2", x)
assert n == 18, f"expected 18 footprint meshes, found {n}"
x = x.replace("<mujoco", "<!-- Straight-trackway variant of trexml_GOLD22_7500kg_pd.xml, written by "
                          "model_building/build_straight_trackway.py -->\n<mujoco", 1)
open(DST, "w").write(x)
mujoco.MjModel.from_xml_path(DST)
print(f"wrote {DST}")
