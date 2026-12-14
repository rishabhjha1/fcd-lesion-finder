import numpy as np

from fcdfinder import anatomy, fusion

AFF = np.eye(4)


def ball(shape, c, r):
    g = np.indices(shape)
    return ((g[0] - c[0]) ** 2 + (g[1] - c[1]) ** 2 + (g[2] - c[2]) ** 2) <= r * r


def test_clusters_drop_small_and_renumber():
    m = np.zeros((30, 30, 30), bool)
    m |= ball(m.shape, (8, 8, 8), 3)          # 123 voxels
    m[25, 25, 25] = True                      # 1 voxel speck
    lab = fusion.clusters_of(m, 20)
    assert lab.max() == 1 and lab[25, 25, 25] == 0 and lab[8, 8, 8] == 1


def test_confirm_keeps_only_clusters_touching_surface():
    shape = (40, 40, 40)
    base = ball(shape, (10, 10, 10), 3) | ball(shape, (30, 30, 30), 3)
    surf = ball(shape, (12, 10, 10), 2)
    kept = fusion.confirm(base, surf, 20)
    assert kept[10, 10, 10] and not kept[30, 30, 30]


def test_tiers_and_order():
    shape = (60, 60, 60)
    p3, p2 = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    s = np.zeros(shape, np.uint8)
    a, b, c = ball(shape, (15, 15, 15), 4), ball(shape, (45, 45, 45), 4), ball(shape, (15, 45, 30), 3)
    p3[a], p2[a], s[a] = 0.9, 0.8, 2          # all three agree        -> tier 1
    p3[b] = 0.95                              # main model only        -> tier 2
    s[c] = 1                                  # surface detector only  -> tier 3
    r = fusion.build(p3, p2, s, AFF)
    assert [f.tier for f in r.findings] == [1, 2, 3]
    assert [f.id for f in r.findings] == [1, 2, 3]
    assert r.label_map[15, 15, 15] == 1 and r.label_map[45, 45, 45] == 2 and r.label_map[15, 45, 30] == 3
    assert r.findings[0].confirmed and r.findings[0].surface_rank == 2
    assert r.findings[2].outline_from == "surface detector" and not r.findings[2].e3_outline
    assert r.union[15, 45, 30] and r.confirmed_e2[15, 15, 15] and not r.confirmed_e2[45, 45, 45]
    assert abs(r.findings[0].volume_ml - a.sum() / 1000) < 0.01


def test_no_findings():
    shape = (20, 20, 20)
    r = fusion.build(np.zeros(shape, np.float32), np.zeros(shape, np.float32), np.zeros(shape, np.uint8), AFF)
    assert r.findings == [] and r.label_map.max() == 0
    assert fusion.summary(r.findings)["n_findings"] == 0


def test_anatomy_uses_cortex_label_and_falls_back_to_side():
    shape = (20, 20, 20)
    parc = np.zeros(shape, np.int16)
    parc[5:15, 5:15, 5:15] = 2028                # right superior frontal
    cl = ball(shape, (10, 10, 10), 2)
    assert anatomy.locate(cl, parc, -30.0) == ("right", "superior frontal gyrus", "frontal")
    assert anatomy.locate(cl, None, -30.0) == ("left", "", "")
    wm = np.full(shape, 2, np.int16)
    assert anatomy.locate(cl, wm, 30.0)[:2] == ("left", "cerebral white matter")
