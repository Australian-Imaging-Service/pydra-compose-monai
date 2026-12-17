"""End-to-end and network-gated tests for pydra.compose.monai.

These are slow / require torch / require network — gated behind pytest markers.
"""
import os
import pytest
import numpy as np
import nibabel as nib
from pathlib import Path
from pydra.compose import monai
from pydra.utils import get_fields


@pytest.fixture
def t1w_patch(tmp_path: Path, nifti_sample_dir: Path) -> Path:
    """A small (16^3) NIfTI patch cropped from the T1w sample.

    Keeps the synthetic bundle's CPU runtime well under a second.
    Copies the source JSON sidecar so that NiftiGzX validation passes.
    """
    import shutil

    src = nifti_sample_dir / "anat" / "T1w.nii.gz"
    img = nib.load(str(src))
    data = np.asarray(img.dataobj)
    # Crop centre 16x16x16
    cx, cy, cz = [s // 2 for s in data.shape[:3]]
    patch = data[cx - 8:cx + 8, cy - 8:cy + 8, cz - 8:cz + 8]
    patch_path = tmp_path / "T1w_patch.nii.gz"
    nib.save(nib.Nifti1Image(patch.astype(np.float32), img.affine), str(patch_path))
    # Copy JSON sidecar so NiftiGzX (fileformats) validation passes
    src_json = nifti_sample_dir / "anat" / "T1w.json"
    if src_json.is_file():
        shutil.copy(str(src_json), str(tmp_path / "T1w_patch.json"))
    return patch_path


@pytest.mark.integration
def test_synthetic_bundle_end_to_end(synthetic_bundle_dir, t1w_patch, tmp_path):
    """Build a task from the synthetic bundle, call _run directly, verify
    the postprocessing-driven output path resolution works end-to-end."""
    from pydra.compose.monai.tests.conftest import FakeJob

    output_dir = tmp_path / "out"
    output_dir.mkdir()

    TaskCls = monai.define(synthetic_bundle_dir)
    task = TaskCls(bundle=str(synthetic_bundle_dir), image=str(t1w_patch))
    job = FakeJob(task, output_dir)

    task._run(job)

    # MONAI's SaveImaged writes <stem>_<postfix><ext> by default
    expected = output_dir / f"{t1w_patch.stem.replace('.nii', '')}_seg.nii.gz"
    assert expected.is_file(), f"Expected output at {expected}, found: {list(output_dir.iterdir())}"

    outputs = TaskCls.Outputs._from_job(job)
    assert Path(str(outputs.pred)) == expected


@pytest.mark.integration
def test_synthetic_bundle_via_pydra_submitter(synthetic_bundle_dir, t1w_patch, tmp_path):
    """Run the synthetic bundle through pydra's Submitter, verifying that
    field metadata and outputs round-trip through the engine."""
    from pydra.engine.submitter import Submitter

    TaskCls = monai.define(synthetic_bundle_dir)
    task = TaskCls(bundle=str(synthetic_bundle_dir), image=str(t1w_patch))

    with Submitter(worker="cf", cache_root=str(tmp_path / "cache")) as sub:
        result = sub(task)

    # Result should have an .outputs attribute with our parsed-out `pred`
    assert result.outputs is not None
    pred = getattr(result.outputs, "pred", None)
    assert pred is not None, f"pred output not set; outputs={result.outputs!r}"
    assert Path(str(pred)).is_file()


@pytest.mark.integration
@pytest.mark.network
def test_real_bundle_define_smoke(tmp_path):
    """Smoke test: monai.bundle.download + define() against a published bundle.
    Catches drift in MONAI's bundle layout or network_data_format schema."""
    from pydra.compose.monai.spec_parser import _import_monai_bundle

    bundle_mod = _import_monai_bundle()
    # monai.bundle.load returns a model object, not a path; use download() instead
    # which downloads the zip and extracts it to bundle_dir/spleen_ct_segmentation
    bundle_mod.download(
        "spleen_ct_segmentation", bundle_dir=str(tmp_path), source="monaihosting"
    )
    bundle_dir = tmp_path / "spleen_ct_segmentation"

    TaskCls = monai.define(bundle_dir)

    assert TaskCls.__name__
    assert TaskCls.__name__.isidentifier()

    field_names = {f.name for f in get_fields(TaskCls)}
    assert "bundle" in field_names
    assert "image" in field_names, f"expected 'image' in input fields; got {field_names}"

    output_names = {f.name for f in get_fields(TaskCls.Outputs)}
    assert "pred" in output_names, f"expected 'pred' in output fields; got {output_names}"


def _dice(pred: np.ndarray, ref: np.ndarray, labels: tuple) -> float:
    p, r = np.isin(pred, labels), np.isin(ref, labels)
    return 2 * (p & r).sum() / (p.sum() + r.sum())


@pytest.mark.integration
@pytest.mark.skipif(
    not (os.environ.get("BRATS_BUNDLE_DIR") and os.environ.get("FETS_CASE_DIR")),
    reason="needs BRATS_BUNDLE_DIR (brats_mri_segmentation 0.5.5) and FETS_CASE_DIR",
)
def test_brats_split_channels_on_fets_case(tmp_path):
    """brats_mri_segmentation run through split channel fields on a FeTS2022 case.

    Reference (the bundle run by hand on FeTS2022_00100, CPU, 2026-12-17):
    Dice TC 0.954, WT 0.971, ET 0.927.
    """
    from pydra.compose.monai.tests.conftest import FakeJob

    bundle = Path(os.environ["BRATS_BUNDLE_DIR"])
    case = Path(os.environ["FETS_CASE_DIR"])
    prefix = case / case.name
    files = {
        "T1c": f"{prefix}_t1ce.nii.gz",
        "T1": f"{prefix}_t1.nii.gz",
        "T2": f"{prefix}_t2.nii.gz",
        "FLAIR": f"{prefix}_flair.nii.gz",
    }
    TaskCls = monai.define(bundle, split_channels=True)
    task = TaskCls(bundle=str(bundle), **files)
    job = FakeJob(task, tmp_path / "out")

    task._run(job)
    outputs = TaskCls.Outputs._from_job(job)

    pred_img = nib.load(str(outputs.pred))
    pred = np.asarray(pred_img.dataobj)
    ref = np.asarray(nib.load(f"{prefix}_seg.nii.gz").dataobj)
    assert set(np.unique(pred)) <= {0, 1, 2, 4}
    assert np.allclose(pred_img.affine, nib.load(files["T1c"]).affine)
    assert _dice(pred, ref, (1, 4)) >= 0.95  # tumour core
    assert _dice(pred, ref, (1, 2, 4)) >= 0.97  # whole tumour
    assert _dice(pred, ref, (4,)) >= 0.92  # enhancing tumour
