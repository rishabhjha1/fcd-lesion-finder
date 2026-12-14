import json

import nibabel as nib
import numpy as np
import pytest

from fcdfinder import bundle, jobs, pipeline
from fcdfinder.demo import demo


def test_demo_report_and_outputs(tmp_path):
    job = demo(tmp_path)
    d = job.read()
    assert d["status"] == "done" and d["summary"]["n_findings"] == 4
    res = job.results
    for f in ("report.html", "results.zip", "findings.csv", "findings.json",
              "conformed/lesion_outline.nii.gz", "conformed/findings_labels.nii.gz", "figures/00_overview.png"):
        assert (res / f).exists(), f
    html = (res / "report.html").read_text()
    assert "Research use only" in html and "DEMONSTRATION" in html and html.count("<img") == 6
    rows = json.loads((res / "findings.json").read_text())
    assert [r["tier"] for r in rows] == [1, 2, 3, 3]
    assert rows[0]["hemisphere"] == "left" and rows[0]["lobe"] == "frontal"
    assert [j.id for j in jobs.list_jobs(tmp_path)] == [job.id]
    done, total, _ = job.progress()
    assert done == total


def test_nnunet_probability_orientation(tmp_path):
    p = np.zeros((4, 5, 6), np.float32)
    p[1, 2, 3] = 0.9
    seg = (p >= 0.5).astype(np.uint8)
    nib.save(nib.Nifti1Image(seg, np.eye(4)), str(tmp_path / "s.nii.gz"))
    np.savez(tmp_path / "s.npz", probabilities=np.stack([1 - p.T, p.T]))     # reversed axes, like SimpleITK
    out = pipeline.load_nnunet_probability(tmp_path / "s.npz", tmp_path / "s.nii.gz")
    assert out.shape == (4, 5, 6) and out[1, 2, 3] == pytest.approx(0.9)


def test_bundle_load_reports_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        bundle.load(tmp_path)
    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="incomplete"):
        bundle.load(tmp_path)


def test_bundle_complete_and_checksums(tmp_path):
    (tmp_path / "meld").mkdir()
    (tmp_path / "meld" / "classifier.pt").write_bytes(b"a")
    (tmp_path / "meld" / "normative_controls.npz").write_bytes(b"b")
    for key, rel in bundle.MODELS.items():
        for k in range(5):
            f = tmp_path / rel / f"fold_{k}" / "checkpoint_final.pth"
            f.parent.mkdir(parents=True)
            f.write_bytes(b"c")
    files = {str(p.relative_to(tmp_path)): bundle._sha256(p) for p in tmp_path.rglob("*") if p.is_file()}
    (tmp_path / "manifest.json").write_text(json.dumps({"files": files}))
    b = bundle.load(tmp_path, verify=True)
    assert b.folds("E3") == [0, 1, 2, 3, 4] and b.setting("threshold") == 0.5
    (tmp_path / "meld" / "classifier.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        bundle.load(tmp_path, verify=True)


class FakeCore:
    HEMIS = ("lh", "rh")

    def __init__(self, root):
        self.root = root

    def _template(self, fsavg):
        return {"cortex": np.array([0, 2, 3])}

    def z_by_controls_measures(self):
        return ["thickness_z_on_lh.sm10"]

    def load_overlay(self, path):
        sub = path.parts[-4]
        return np.full(5, {"c1": 1.0, "c2": 3.0}[sub])


def test_normative_stats_match_script7(tmp_path):
    st = bundle.normative_stats(FakeCore(tmp_path), tmp_path, ["c1", "c2"], tmp_path)
    assert np.allclose(st["thickness_z_on_lh.sm10|lh|mean"], 2.0)
    assert np.allclose(st["thickness_z_on_lh.sm10|lh|sd"], np.std([1, 3], ddof=1))
    assert list(st["cortex"]) == [0, 2, 3]


class SurfaceCore:
    """Stands in for fcdfinder.surface and records what the pipeline writes and calls."""
    HEMIS = ("lh", "rh")

    def __init__(self):
        self.saved, self.calls = {}, []

    def _template(self, fsavg):
        return {"cortex": np.array([0, 1, 2])}

    def z_by_controls_measures(self):
        return ["thickness_z_on_lh.sm10"]

    def load_overlay(self, path):
        return np.array([2.0, 4.0, 6.0, 9.0])

    def save_overlay(self, path, values):
        self.saved[path.name] = np.asarray(values)

    def Config(self, **kw):
        return kw

    def load_model(self, path, device):
        return "net"

    def predict_subjects(self, cfg, net, subs):
        self.calls.append("predict")

    def script9_cluster(self, cfg, subs):
        self.calls.append("cluster")

    def script10_rank_clusters(self, cfg, subs, top_k):
        self.calls.append(f"rank{top_k}")


def test_surface_step_zscores_against_stored_controls(tmp_path):
    from fcdfinder.settings import Settings
    norm = tmp_path / "norm.npz"
    np.savez(norm, cortex=np.array([0, 1, 2]),
             **{"thickness_z_on_lh.sm10|lh|mean": np.array([1.0, 2.0, 3.0]),
                "thickness_z_on_lh.sm10|lh|sd": np.array([1.0, 2.0, 0.0]),
                "thickness_z_on_lh.sm10|rh|mean": np.zeros(3), "thickness_z_on_lh.sm10|rh|sd": np.ones(3)})
    job = jobs.new_job(tmp_path / "jobs")
    p = pipeline.Pipeline(Settings(), job)
    p._core = SurfaceCore()
    p._bundle = type("B", (), {"normative": norm, "classifier": "x.pt", "setting": lambda self, k: 5})()
    p.step_surface()
    z = p._core.saved["lh.Z_by_controls.thickness_z_on_lh.sm10.mgh"]
    assert z[0] == 1.0 and z[1] == 1.0 and np.isinf(z[2]) and z[3] == 0.0      # outside cortex stays 0
    assert p._core.calls == ["predict", "cluster", "rank5"]


def test_download_from_local_archive(tmp_path):
    import tarfile
    src = tmp_path / "fcdfinder_models"
    (src / "meld").mkdir(parents=True)
    (src / "meld" / "classifier.pt").write_bytes(b"a")
    (src / "meld" / "normative_controls.npz").write_bytes(b"b")
    for rel in bundle.MODELS.values():
        f = src / rel / "fold_0" / "checkpoint_final.pth"
        f.parent.mkdir(parents=True)
        f.write_bytes(b"c")
    files = {str(p.relative_to(src)): bundle._sha256(p) for p in src.rglob("*") if p.is_file()}
    (src / "manifest.json").write_text(json.dumps({"files": files}))
    tar = tmp_path / "fcdfinder_models.tar"
    with tarfile.open(tar, "w") as t:
        t.add(src, arcname="fcdfinder_models")
    b = bundle.download(str(tar), tmp_path / "installed")
    assert b.folds("E2") == [0] and (tmp_path / "installed" / "manifest.json").exists()


def test_bundled_modules_import():
    from fcdfinder import projection, surface
    assert len(surface.z_by_controls_measures()) == 20
    assert surface.Config(subjects_dir="/x").top_fraction == 0.05
    ranks = projection.rank_normalise({"lh": np.array([0.1, 0.5, 0.9]), "rh": np.array([0.2, 0.3, 0.4])},
                                      np.array([0, 1, 2]))
    assert ranks["lh"][2] == 1.0
