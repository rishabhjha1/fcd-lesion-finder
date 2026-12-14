import zipfile

import nibabel as nib
import numpy as np
import pytest

from fcdfinder import inputs


def nifti(path, shape=(96, 96, 96), zooms=(1.0, 1.0, 1.0)):
    img = nib.Nifti1Image(np.random.default_rng(0).random(shape).astype(np.float32) + 1, np.diag([*zooms, 1]))
    img.header.set_zooms(zooms[: len(shape)] if len(shape) == 3 else (*zooms, 1.0))
    nib.save(img, str(path))
    return path


def test_prepare_renames_and_checks(tmp_path):
    t1 = nifti(tmp_path / "Smith_John_T1.nii.gz")
    fl = nifti(tmp_path / "Smith_John_FLAIR.nii", zooms=(1.0, 1.0, 1.5))
    checks = inputs.prepare(t1, fl, tmp_path / "job")
    assert sorted(p.name for p in (tmp_path / "job").iterdir()) == ["FLAIR.nii.gz", "T1.nii.gz"]
    assert checks[1].warnings and "1.5" in checks[1].warnings[0]


def test_rejects_2d_and_4d(tmp_path):
    with pytest.raises(inputs.InputError):
        inputs.check_scan(nifti(tmp_path / "loc.nii.gz", shape=(256, 256, 20)), "T1")
    with pytest.raises(inputs.InputError):
        inputs.check_scan(nifti(tmp_path / "dwi.nii.gz", shape=(96, 96, 96, 3)), "T1")


def test_zip_with_nifti_and_unsafe_zip(tmp_path):
    p = nifti(tmp_path / "t1.nii.gz")
    z = tmp_path / "t1.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.write(p, "inner/t1.nii.gz")
    inputs.import_scan(z, tmp_path / "out.nii.gz")
    assert (tmp_path / "out.nii.gz").exists()
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as f:
        f.writestr("../evil.txt", "x")
    with pytest.raises(inputs.InputError):
        inputs.import_scan(bad, tmp_path / "x.nii.gz")


def test_wrong_type(tmp_path):
    (tmp_path / "scan.jpg").write_bytes(b"x")
    with pytest.raises(inputs.InputError):
        inputs.import_scan(tmp_path / "scan.jpg", tmp_path / "o.nii.gz")
