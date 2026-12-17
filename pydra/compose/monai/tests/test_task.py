"""Tests for MonaiTask._run, _resolve_bundle_dir, and MonaiOutputs._from_job."""
import json
import pytest
from pathlib import Path
from pydra.compose import monai
from pydra.compose.monai.task import MonaiTask
from fileformats.generic import File
from fileformats.medimage import NiftiGz, NiftiGzX
from pydra.utils import get_fields


# ---------------------------------------------------------------------------
# _resolve_bundle_dir
# ---------------------------------------------------------------------------


def test_resolve_bundle_dir_accepts_dir_with_configs(
    synthetic_bundle_dir: Path, tmp_path: Path
):
    # Build a TaskCls with no image input so we can instantiate it without a
    # real NiftiGzX file (this test is about _resolve_bundle_dir, not inputs).
    no_inputs_meta = tmp_path / "meta.json"
    no_inputs_meta.write_text(
        json.dumps({"name": "synthetic_bundle_dir", "network_data_format": {"inputs": {}, "outputs": {}}})
    )
    TaskCls = monai.define(no_inputs_meta)
    task = TaskCls(bundle=str(synthetic_bundle_dir))
    # _resolve_bundle_dir takes a job-like object with a .task attribute
    from pydra.compose.monai.tests.conftest import FakeJob

    job = FakeJob(task, Path("/tmp/unused"))
    assert task._resolve_bundle_dir(job) == synthetic_bundle_dir


def test_resolve_bundle_dir_rejects_dir_without_configs(tmp_path: Path):
    """R3: a directory without configs/metadata.json must raise ValueError."""
    bare = tmp_path / "bare"
    bare.mkdir()
    from pydra.compose.monai.tests.conftest import FakeJob

    # Use the synthetic bundle's TaskCls so we can construct a task instance
    # even though bundle points at the bare dir.
    bundle_meta = tmp_path / "tmpconfig" / "metadata.json"
    bundle_meta.parent.mkdir(parents=True)
    bundle_meta.write_text('{"name": "x", "network_data_format": {"inputs": {}, "outputs": {}}}')
    TaskCls = monai.define(bundle_meta)
    task = TaskCls(bundle=str(bare))
    job = FakeJob(task, tmp_path / "out")

    with pytest.raises(ValueError, match="configs/metadata.json"):
        task._resolve_bundle_dir(job)


def test_resolve_bundle_dir_treats_simple_name_as_repo_id(monkeypatch, tmp_path: Path):
    """R4: a string with no path sep / no extension is a Model Zoo bundle name."""
    from unittest.mock import MagicMock
    import monai.bundle as monai_bundle

    fake_dir = tmp_path / "downloaded"
    fake_dir.mkdir()
    (fake_dir / "configs").mkdir()
    (fake_dir / "configs" / "metadata.json").write_text("{}")

    fake_load = MagicMock(return_value=str(fake_dir))
    monkeypatch.setattr(monai_bundle, "load", fake_load)

    bundle_meta = tmp_path / "tmpconfig" / "metadata.json"
    bundle_meta.parent.mkdir(parents=True)
    bundle_meta.write_text('{"name": "x", "network_data_format": {"inputs": {}, "outputs": {}}}')
    TaskCls = monai.define(bundle_meta)

    task = TaskCls(bundle="spleen_ct_segmentation")
    from pydra.compose.monai.tests.conftest import FakeJob

    job = FakeJob(task, tmp_path / "out")
    result = task._resolve_bundle_dir(job)
    assert result == Path(fake_dir)
    fake_load.assert_called_once()


def test_resolve_bundle_dir_rejects_path_like_string(tmp_path: Path):
    """R4: strings with path separators must raise rather than hit the network."""
    bundle_meta = tmp_path / "tmpconfig" / "metadata.json"
    bundle_meta.parent.mkdir(parents=True)
    bundle_meta.write_text('{"name": "x", "network_data_format": {"inputs": {}, "outputs": {}}}')
    TaskCls = monai.define(bundle_meta)

    task = TaskCls(bundle="/tmp/nonexistent/bundle.pt")
    from pydra.compose.monai.tests.conftest import FakeJob

    job = FakeJob(task, tmp_path / "out")

    with pytest.raises(ValueError, match="not a valid MONAI bundle"):
        task._resolve_bundle_dir(job)


def test_resolve_bundle_dir_rejects_string_with_extension(tmp_path: Path):
    """R4: strings with a known file extension must raise rather than hit the network."""
    bundle_meta = tmp_path / "tmpconfig" / "metadata.json"
    bundle_meta.parent.mkdir(parents=True)
    bundle_meta.write_text('{"name": "x", "network_data_format": {"inputs": {}, "outputs": {}}}')
    TaskCls = monai.define(bundle_meta)

    task = TaskCls(bundle="my_model.pt")
    from pydra.compose.monai.tests.conftest import FakeJob

    job = FakeJob(task, tmp_path / "out")

    with pytest.raises(ValueError, match="not a valid MONAI bundle"):
        task._resolve_bundle_dir(job)


# ---------------------------------------------------------------------------
# _from_job — base output field handling
# ---------------------------------------------------------------------------


def test_from_job_does_not_overwrite_base_output_fields(tmp_path, monkeypatch):
    """R2: fields explicitly listed in BASE_OUTPUT_ATTRS must not be overwritten
    by stray files in the output dir, even if a bundle declares an output with the
    same name (e.g. 'stdout') and a matching file exists in the output dir."""
    from pydra.compose.monai.tests.conftest import FakeJob

    output_dir = tmp_path / "out"
    output_dir.mkdir()
    # Drop files whose names exactly match base output field names
    (output_dir / "stdout.log").write_text("noise")
    (output_dir / "stderr.txt").write_text("noise")

    # Build a bundle with an output field literally named 'stdout' so that the
    # glob f"{field.name}.*" == "stdout.*" would match stdout.log on unpatched code.
    bundle_meta = tmp_path / "configs" / "metadata.json"
    bundle_meta.parent.mkdir(parents=True)
    bundle_meta.write_text(
        json.dumps({
            "name": "stdout_test_bundle",
            "network_data_format": {
                "inputs": {},
                "outputs": {
                    "stdout": {"type": "image"},
                },
            },
        })
    )
    TaskCls = monai.define(bundle_meta)
    task = TaskCls(bundle=str(tmp_path))
    job = FakeJob(task, output_dir)

    OutputsCls = TaskCls.Outputs

    # On unpatched code the field 'stdout' is an attrs field and the glob
    # 'stdout.*' matches stdout.log — so _from_job would set outputs.stdout to
    # a Path object pointing at the noise file.
    # After the fix (BASE_OUTPUT_ATTRS skip), the field must be left at its
    # default value (attrs.NOTHING or None), not overwritten by the stray file.
    outputs = OutputsCls._from_job(job)

    import attrs as _attrs
    stdout_field_names = {f.name for f in _attrs.fields(OutputsCls)} & {"stdout", "stderr", "return_code"}
    for name in stdout_field_names:
        val = getattr(outputs, name, None)
        # Must NOT be a Path (i.e. must not have been set from the stray log file)
        assert not isinstance(val, Path), (
            f"_from_job overwrote {name!r} with {val!r} from a stray file"
        )


# ---------------------------------------------------------------------------
# _from_job — R1 postprocessing-driven path resolution
# ---------------------------------------------------------------------------


def test_from_job_resolves_output_from_save_transform(
    make_synthetic_bundle, tmp_path
):
    """R1: output path is constructed from SaveImaged postfix/ext and the input
    image filename, not from a loose glob match.

    Adaptation: image field is typed as ty.Any via metadata_overrides so that
    task construction accepts a plain string path without fileformats validation.
    """
    from pydra.compose.monai.tests.conftest import FakeJob

    # Use metadata_overrides to give the image field type ty.Any, avoiding
    # NiftiGzX file-existence/format validation during task construction.
    # We must clear "modality" as well (set to ""), because _map_type maps
    # modality="MRI" to NiftiGzX regardless of "type"; deep-merge preserves it.
    bundle = make_synthetic_bundle(
        metadata_overrides={
            "network_data_format": {
                "inputs": {"image": {"type": "generic", "modality": ""}},
            }
        }
    )
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    # Simulate what MONAI's SaveImaged would write: T1w_seg.nii.gz
    # (DEFAULT_INFERENCE has SaveImaged with output_postfix="seg", no output_ext -> .nii.gz)
    # Sampled as NiftiGz, matching the pred field type: SaveImaged writes the
    # image alone, so a NiftiGzX sample would add a .json side-car that no
    # bundle produces and the comparison below would fail on the extra file.
    expected = NiftiGz.sample(stem="T1w_seg", dest_dir=output_dir)

    TaskCls = monai.define(bundle)
    task = TaskCls(bundle=str(bundle), image=NiftiGz.sample(dest_dir=tmp_path, stem="T1w"))
    job = FakeJob(task, output_dir)

    outputs = TaskCls.Outputs._from_job(job)
    assert outputs.pred == expected


def test_from_job_handles_scalar_keys_and_separate_folder(
    make_synthetic_bundle, tmp_path
):
    """Real Model Zoo bundles write ``"keys": "pred"`` as a bare string and set
    ``separate_folder: true``, so the output lands one directory deeper.

    Iterating a bare string yields 'p','r','e','d', which never matches the
    field name, and a flat-directory lookup misses the nested file. Both shapes
    are taken from spleen_ct_segmentation v0.6.1.
    """
    from pydra.compose.monai.tests.conftest import FakeJob

    bundle = make_synthetic_bundle(
        metadata_overrides={
            "network_data_format": {
                "inputs": {"image": {"type": "generic", "modality": ""}},
            }
        },
        inference_overrides={
            "postprocessing": {
                "transforms": [
                    {
                        "_target_": "SaveImaged",
                        "keys": "pred",  # bare string, not a list
                        "output_dir": "@output_dir",
                        "output_postfix": "seg",
                        "separate_folder": True,  # nests output one level deep
                    }
                ]
            }
        },
    )
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    # separate_folder=True => out/T1w/T1w_seg.nii.gz
    nested = output_dir / "T1w"
    nested.mkdir()
    expected = NiftiGz.sample(stem="T1w_seg", dest_dir=nested)

    TaskCls = monai.define(bundle)
    task = TaskCls(bundle=str(bundle), image=NiftiGz.sample(dest_dir=tmp_path, stem="T1w"))
    job = FakeJob(task, output_dir)

    outputs = TaskCls.Outputs._from_job(job)
    assert outputs.pred == expected


def test_from_job_resolves_at_references_in_save_transform(
    make_synthetic_bundle, tmp_path
):
    """Real bundles express SaveImaged args as ``@``-references
    (``"output_postfix": "@output_postfix"``). Reading raw JSON yields the
    literal string "@output_postfix" instead of its value, so the filename is
    built wrong. The resolved config must be consulted instead.
    """
    from pydra.compose.monai.tests.conftest import FakeJob

    bundle = make_synthetic_bundle(
        metadata_overrides={
            "network_data_format": {
                "inputs": {"image": {"type": "generic", "modality": ""}},
            }
        },
        inference_overrides={
            "output_postfix": "trans",
            "output_ext": ".nii.gz",
            "separate_folder": False,
            "postprocessing": {
                "transforms": [
                    {
                        "_target_": "SaveImaged",
                        "keys": ["pred"],
                        "output_dir": "@output_dir",
                        "output_postfix": "@output_postfix",
                        "output_ext": "@output_ext",
                        "separate_folder": "@separate_folder",
                    }
                ]
            },
        },
    )
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    expected = NiftiGz.sample(stem="T1w_trans", dest_dir=output_dir)

    TaskCls = monai.define(bundle)
    task = TaskCls(bundle=str(bundle), image=NiftiGz.sample(dest_dir=tmp_path, stem="T1w"))
    job = FakeJob(task, output_dir)

    outputs = TaskCls.Outputs._from_job(job)
    assert outputs.pred == expected


def test_from_job_does_not_match_unrelated_files(
    make_synthetic_bundle, tmp_path
):
    """R1: a file whose name *contains* the field name but doesn't match the
    SaveImaged postfix must NOT be picked up.

    Adaptation: image field is typed as ty.Any via metadata_overrides.
    """
    from pydra.compose.monai.tests.conftest import FakeJob

    bundle = make_synthetic_bundle(
        metadata_overrides={
            "network_data_format": {
                "inputs": {"image": {"type": "generic", "modality": ""}},
            }
        }
    )
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    # Drop a misleading file: contains "pred" but is not the SaveImaged output
    (output_dir / "unrelated_pred_data.csv").write_text("noise")

    TaskCls = monai.define(bundle)
    task = TaskCls(bundle=str(bundle), image=NiftiGz.sample(dest_dir=tmp_path, stem="T1w"))
    job = FakeJob(task, output_dir)

    outputs = TaskCls.Outputs._from_job(job)
    val = getattr(outputs, "pred", None)
    import attrs as _attrs
    assert val is None or val is _attrs.NOTHING, (
        f"pred should be unset when no SaveImaged output file exists in output_dir; got {val!r}"
    )


def test_from_job_leaves_field_unset_when_save_transform_missing(
    make_synthetic_bundle, tmp_path
):
    """R1: if a bundle's postprocessing doesn't write a given output, the field
    is left unset (no glob fallback).

    Adaptation: image field is typed as ty.Any via metadata_overrides.
    """
    from pydra.compose.monai.tests.conftest import FakeJob

    # Bundle whose postprocessing writes no images at all; image is ty.Any
    bundle = make_synthetic_bundle(
        metadata_overrides={
            "network_data_format": {
                "inputs": {"image": {"type": "generic", "modality": ""}},
            }
        },
        inference_overrides={"postprocessing": {"_target_": "Compose", "transforms": []}},
    )
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    NiftiGz.sample(dest_dir=output_dir, stem="pred")

    TaskCls = monai.define(bundle)
    task = TaskCls(bundle=str(bundle), image=NiftiGz.sample(dest_dir=tmp_path, stem="T1w"))
    job = FakeJob(task, output_dir)

    outputs = TaskCls.Outputs._from_job(job)
    val = getattr(outputs, "pred", None)
    import attrs as _attrs
    assert val is None or val is _attrs.NOTHING, (
        f"pred should be unset when no SaveImaged transform writes it; got {val!r}"
    )


# ---------------------------------------------------------------------------
# _run orchestration (mocked evaluator)
# ---------------------------------------------------------------------------


GENERIC_INPUT = {
    "network_data_format": {"inputs": {"image": {"type": "generic", "modality": ""}}}
}


@pytest.fixture
def generic_bundle(make_synthetic_bundle):
    """Bundle whose image input is untyped, so tests can pass plain path strings."""
    return make_synthetic_bundle(metadata_overrides=GENERIC_INPUT)


def test_build_workflow_reads_bundle_configs(generic_bundle, tmp_path):
    """The workflow is pointed at the bundle's own inference.json / metadata.json."""
    TaskCls = monai.define(generic_bundle)
    task = TaskCls(bundle=str(generic_bundle), image="dummy.nii.gz")

    workflow = task._build_workflow(generic_bundle, tmp_path / "out", task)

    assert workflow.config_root_path == generic_bundle / "configs"
    assert str(workflow.meta_file) == str(generic_bundle / "configs" / "metadata.json")


def test_build_workflow_sets_dataset_data_from_inputs(generic_bundle, tmp_path):
    TaskCls = monai.define(generic_bundle)
    task = TaskCls(bundle=str(generic_bundle), image="/data/T1w.nii.gz")

    workflow = task._build_workflow(generic_bundle, tmp_path / "out", task)

    data = workflow.parser["dataset#data"]
    assert isinstance(data, list)
    assert len(data) == 1
    assert data[0]["image"] == "/data/T1w.nii.gz"


def test_build_workflow_sets_output_dir_and_bundle_root(generic_bundle, tmp_path):
    """bundle_root must point at the bundle, not the CWD, or the checkpoint path
    "$@bundle_root + '/models/model.pt'" resolves against the wrong directory."""
    TaskCls = monai.define(generic_bundle)
    task = TaskCls(bundle=str(generic_bundle), image="dummy.nii.gz")
    output_dir = tmp_path / "out"

    workflow = task._build_workflow(generic_bundle, output_dir, task)

    assert workflow.parser["output_dir"] == str(output_dir)
    assert workflow.parser["bundle_root"] == str(generic_bundle)


def test_run_drives_the_bundle_lifecycle(generic_bundle, tmp_path, monkeypatch):
    """_run must go through initialize -> run -> finalize.

    initialize is what loads the checkpoint; skipping it leaves the network
    randomly initialised while still producing well-formed output.
    """
    from unittest.mock import MagicMock

    TaskCls = monai.define(generic_bundle)
    task = TaskCls(bundle=str(generic_bundle), image="dummy.nii.gz")
    output_dir = tmp_path / "out"

    workflow = MagicMock(name="ConfigWorkflow_instance")
    workflow.parser.__contains__.return_value = True
    monkeypatch.setattr(type(task), "_build_workflow", lambda self, b, o, t: workflow)

    from pydra.compose.monai.tests.conftest import FakeJob

    task._run(FakeJob(task, output_dir))

    workflow.initialize.assert_called_once()
    workflow.run.assert_called_once()
    workflow.finalize.assert_called_once()
    assert output_dir.exists()


def test_build_workflow_excludes_base_attrs_from_dataset_data(generic_bundle, tmp_path):
    """bundle must not appear as a key in dataset#data."""
    TaskCls = monai.define(generic_bundle)
    task = TaskCls(bundle=str(generic_bundle), image="dummy.nii.gz")

    workflow = task._build_workflow(generic_bundle, tmp_path / "out", task)

    assert "bundle" not in workflow.parser["dataset#data"][0]


def test_build_workflow_binds_input_to_bundle_image_key(
    make_synthetic_bundle, tmp_path
):
    """A task field named differently from the bundle's image_key must still
    reach preprocessing, which reads the bundle's own key."""
    bundle = make_synthetic_bundle(
        metadata_overrides={
            "network_data_format": {
                "inputs": {"scan": {"type": "generic", "modality": ""}},
            }
        },
        inference_overrides={"image_key": "image"},
    )
    TaskCls = monai.define(bundle)
    task = TaskCls(bundle=str(bundle), scan="/data/T1w.nii.gz")

    workflow = task._build_workflow(bundle, tmp_path / "out", task)

    entry = workflow.parser["dataset#data"][0]
    assert entry == {"image": "/data/T1w.nii.gz"}, (
        "input should be bound to the bundle's image_key, not the field name"
    )


# ---------------------------------------------------------------------------
# _resolve_bundle_dir — weights-file and missing-input branches
# ---------------------------------------------------------------------------


def test_resolve_bundle_dir_walks_up_from_weights_file(
    make_synthetic_bundle, tmp_path
):
    """A .pt file inside a bundle tree: walk-up must return the bundle root.

    Adaptation: the default bundle metadata maps image to NiftiGzX (modality=MRI).
    We use metadata_overrides to make image type=generic/modality="" so the task
    can be constructed with a plain string path without fileformats validation.
    """
    from pydra.compose.monai.tests.conftest import FakeJob

    bundle = make_synthetic_bundle(
        metadata_overrides={
            "network_data_format": {
                "inputs": {"image": {"type": "generic", "modality": ""}},
            }
        },
        subdir="bundle_with_weights",
    )
    # Create a weights file inside the bundle tree (bundle/models/model.pt)
    models = bundle / "models"
    models.mkdir()
    weights = models / "model.pt"
    weights.write_bytes(b"")

    bundle_root = weights.parent.parent  # models/model.pt -> bundle root

    TaskCls = monai.define(bundle)
    task = TaskCls(bundle=str(weights), image="dummy.nii.gz")

    job = FakeJob(task, tmp_path / "out")
    assert task._resolve_bundle_dir(job) == bundle_root


def test_resolve_bundle_dir_raises_for_orphan_weights_file(tmp_path):
    """A .pt file with no configs/metadata.json in any ancestor must raise."""
    orphan = tmp_path / "orphan.pt"
    orphan.write_bytes(b"")

    bundle_meta = tmp_path / "tmpconfig" / "metadata.json"
    bundle_meta.parent.mkdir(parents=True)
    bundle_meta.write_text('{"name": "x", "network_data_format": {"inputs": {}, "outputs": {}}}')
    TaskCls = monai.define(bundle_meta)
    task = TaskCls(bundle=str(orphan))

    from pydra.compose.monai.tests.conftest import FakeJob

    job = FakeJob(task, tmp_path / "out")
    with pytest.raises(ValueError, match="Cannot locate bundle root"):
        task._resolve_bundle_dir(job)


def test_resolve_bundle_dir_raises_when_bundle_missing(tmp_path):
    """bundle=None must raise with an actionable message."""
    bundle_meta = tmp_path / "tmpconfig" / "metadata.json"
    bundle_meta.parent.mkdir(parents=True)
    bundle_meta.write_text('{"name": "x", "network_data_format": {"inputs": {}, "outputs": {}}}')
    TaskCls = monai.define(bundle_meta)
    task = TaskCls(bundle=None)

    from pydra.compose.monai.tests.conftest import FakeJob

    job = FakeJob(task, tmp_path / "out")
    with pytest.raises(ValueError, match="bundle must be set"):
        task._resolve_bundle_dir(job)


# ---------------------------------------------------------------------------
# Known limitations (see spec)
# ---------------------------------------------------------------------------


@pytest.mark.skip(reason="L1: runtime DICOM input through _run not yet supported")
def test_run_with_dicom_input():
    """When implemented: a task whose `image` field is a DicomSeries should
    flow through _run end-to-end, with appropriate transform handling."""
    raise NotImplementedError


@pytest.mark.skip(reason="L3: bundles without top-level output_dir key not yet handled")
def test_run_handles_bundle_without_output_dir_key():
    """When implemented: if inference.json doesn't expose @output_dir, _run
    should detect this and warn rather than silently ignoring the override."""
    raise NotImplementedError


# ---------------------------------------------------------------------------
# _first_input_stem — fileformats-driven extension stripping
# ---------------------------------------------------------------------------


def test_first_input_stem_uses_fileformats_extensions(tmp_path):
    """_first_input_stem strips the NiftiGzX extension from the input path.

    The field type is NiftiGzX (MRI modality), so _extensions_for returns
    ['.nii.gz'] and the compound extension is stripped correctly — not via
    Path.stem (which would give 'T1w.nii') but via the type-driven lookup.

    We verify this by confirming that Path.stem alone would give the *wrong*
    answer ('T1w.nii') while the type-driven code gives the correct one ('T1w').
    """
    from pydra.compose.monai.task import _first_input_stem
    from pathlib import Path as _Path

    # Confirm Path.stem alone is insufficient for compound extensions.
    assert _Path("T1w.nii.gz").stem == "T1w.nii"

    # Build a TaskCls whose image field is typed NiftiGzX (the default for MRI)
    bundle_meta = tmp_path / "configs" / "metadata.json"
    bundle_meta.parent.mkdir(parents=True)
    bundle_meta.write_text(
        json.dumps({
            "name": "nifti_stem_test",
            "network_data_format": {
                "inputs": {"image": {"type": "image", "modality": "MRI"}},
                "outputs": {},
            },
        })
    )
    TaskCls = monai.define(bundle_meta)

    # Verify the field is NiftiGz-typed and carries the right extension.
    image_field = next(f for f in get_fields(TaskCls) if f.name == "image")
    assert image_field.type is NiftiGz

    # Sampled as NiftiGzX (which writes both the image and a .json side-car) to
    # confirm side-car data is still accepted now the field type is the broader
    # NiftiGz -- NiftiGzX is a subclass, so it must remain valid input.
    input_file = NiftiGzX.sample(dest_dir=tmp_path, stem="T1w")
    task = TaskCls(bundle=str(tmp_path), image=str(input_file))

    # _extensions_for drives the lookup, so the compound extension is stripped correctly.
    assert _first_input_stem(task) == "T1w"


@pytest.mark.xfail(reason="not converted to fileformats native style yet")
def test_first_input_stem_fallback_for_unknown_extension(tmp_path):
    """_first_input_stem falls back to Path.stem for fields typed ty.Any."""
    from pydra.compose.monai.task import _first_input_stem

    # Build a TaskCls with a generic (ty.Any) image field
    bundle_meta = tmp_path / "configs" / "metadata.json"
    bundle_meta.parent.mkdir(parents=True)
    bundle_meta.write_text(
        json.dumps({
            "name": "generic_stem_test",
            "network_data_format": {
                "inputs": {"image": {"type": "generic", "modality": ""}},
                "outputs": {},
            },
        })
    )
    TaskCls = monai.define(bundle_meta)
    task = TaskCls(bundle=str(tmp_path), image=File.sample(dest_dir=tmp_path, stem="T1w.unknown"))

    # Path.stem of "T1w.unknown" is "T1w"
    assert _first_input_stem(task) == "T1w"


# ---------------------------------------------------------------------------
# _from_job — output extension resolved from field type
# ---------------------------------------------------------------------------


def test_from_job_uses_field_type_for_output_ext(make_synthetic_bundle, tmp_path):
    """When inference.json omits output_ext, _from_job derives it from NiftiGz.

    The SaveImaged transform in DEFAULT_INFERENCE has no explicit output_ext,
    so the default must come from the pred field's NiftiGz type, not a
    hardcoded string.  We verify the mechanism by checking _default_ext_for
    returns the same extension that was used to locate the output file.
    """
    from pydra.compose.monai.tests.conftest import FakeJob

    # Default synthetic bundle: pred output is NiftiGz (format=segmentation)
    bundle = make_synthetic_bundle()
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    # The SaveImaged postfix is "seg" and there's no output_ext in DEFAULT_INFERENCE.
    # Sampled as NiftiGz to match the pred field type (SaveImaged writes no side-car).
    expected = NiftiGz.sample(dest_dir=output_dir, stem="T1w_seg")

    TaskCls = monai.define(bundle)

    # Confirm that the pred output field is NiftiGz-typed
    pred_field = next(f for f in get_fields(TaskCls.Outputs) if f.name == "pred")
    assert pred_field.type is NiftiGz

    task = TaskCls(bundle=str(bundle), image=NiftiGzX.sample(dest_dir=tmp_path, stem="T1w"))
    job = FakeJob(task, output_dir)

    outputs = TaskCls.Outputs._from_job(job)
    assert outputs.pred == expected


# ---------------------------------------------------------------------------
# split_channels: channel fields reach the bundle as one ordered list
# ---------------------------------------------------------------------------

SPLIT_INPUT = {
    "network_data_format": {
        "inputs": {
            "image": {
                "type": "generic",
                "modality": "",
                "num_channels": 4,
                "channel_def": {"0": "T1c", "1": "T1", "2": "T2", "3": "FLAIR"},
            }
        }
    }
}
CHANNEL_FILES = {"T1c": "/d/c_t1ce.nii.gz", "T1": "/d/c_t1.nii.gz",
                 "T2": "/d/c_t2.nii.gz", "FLAIR": "/d/c_flair.nii.gz"}


def _split_task_class(bundle, order=None):
    """Build a split-channel task class, optionally declaring fields in `order`."""
    if order is None:
        return monai.define(bundle, split_channels=True)
    from pydra.compose.base import build_task_class, ensure_field_objects
    from pydra.compose.monai.fields import arg, out
    from pydra.compose.monai.spec_parser import parse_monai_spec
    from pydra.compose.monai.task import BUNDLE_HELP, MonaiOutputs

    parsed_inputs, parsed_outputs = parse_monai_spec(bundle, split_channels=True)
    inputs = {name: parsed_inputs[name] for name in order}
    inputs["bundle"] = arg(name="bundle", type=object, help=BUNDLE_HELP, default=str(bundle))
    inputs, outputs = ensure_field_objects(
        arg_type=arg, out_type=out, inputs=inputs, outputs=parsed_outputs,
        input_helps={}, output_helps={},
    )
    return build_task_class(MonaiTask, MonaiOutputs, inputs, outputs, name="Reordered")


def test_data_entry_lists_split_channels_under_bundle_key(make_synthetic_bundle):
    bundle = make_synthetic_bundle(metadata_overrides=SPLIT_INPUT)
    task = _split_task_class(bundle)(bundle=str(bundle), **CHANNEL_FILES)
    entry = MonaiTask._build_data_entry(bundle, task)
    assert entry == {"image": ["/d/c_t1ce.nii.gz", "/d/c_t1.nii.gz",
                               "/d/c_t2.nii.gz", "/d/c_flair.nii.gz"]}


def test_data_entry_orders_by_channel_not_declaration(make_synthetic_bundle):
    bundle = make_synthetic_bundle(metadata_overrides=SPLIT_INPUT)
    TaskCls = _split_task_class(bundle, order=["FLAIR", "T1", "T2", "T1c"])
    assert [f.name for f in get_fields(TaskCls)][:4] == ["FLAIR", "T1", "T2", "T1c"]
    task = TaskCls(bundle=str(bundle), **CHANNEL_FILES)
    entry = MonaiTask._build_data_entry(bundle, task)
    assert entry["image"] == ["/d/c_t1ce.nii.gz", "/d/c_t1.nii.gz",
                              "/d/c_t2.nii.gz", "/d/c_flair.nii.gz"]


def test_data_entry_raises_naming_missing_channel(make_synthetic_bundle):
    bundle = make_synthetic_bundle(metadata_overrides=SPLIT_INPUT)
    files = {k: v for k, v in CHANNEL_FILES.items() if k != "T2"}
    task = _split_task_class(bundle)(bundle=str(bundle), **files)
    with pytest.raises(ValueError, match=r"'image'.*'T2'"):
        MonaiTask._build_data_entry(bundle, task)


def test_first_input_stem_with_split_channels_uses_channel_zero(
    make_synthetic_bundle, tmp_path
):
    import nibabel as nib
    import numpy as np
    from pydra.compose.monai.task import _first_input_stem

    files = {}
    for name, stem in {"T1c": "c_t1ce", "T1": "c_t1", "T2": "c_t2", "FLAIR": "c_flair"}.items():
        path = tmp_path / f"{stem}.nii.gz"
        nib.save(nib.Nifti1Image(np.zeros((2, 2, 2), np.float32), np.eye(4)), path)
        files[name] = str(path)
    # NiftiGz-typed, as brats_mri_segmentation declares (type: image, modality: MR)
    typed = {"network_data_format": {"inputs": {"image": {
        **SPLIT_INPUT["network_data_format"]["inputs"]["image"],
        "type": "image", "modality": "MR"}}}}
    bundle = make_synthetic_bundle(metadata_overrides=typed)
    TaskCls = _split_task_class(bundle, order=["FLAIR", "T1", "T2", "T1c"])
    task = TaskCls(bundle=str(bundle), **files)
    assert _first_input_stem(task) == "c_t1ce"


# ---------------------------------------------------------------------------
# _check_channel_geometry: channels must share a grid
# ---------------------------------------------------------------------------


def _nifti(path: Path, shape=(8, 8, 8), affine=None) -> str:
    import nibabel as nib
    import numpy as np

    affine = np.eye(4) if affine is None else affine
    nib.save(nib.Nifti1Image(np.zeros(shape, np.float32), affine), path)
    return str(path)


def _four(tmp_path, ext=".nii.gz", overrides=None):
    """Four channel files on one grid; `overrides` maps index -> (shape, affine)."""
    overrides = overrides or {}
    files = []
    for i in range(4):
        shape, affine = overrides.get(i, ((8, 8, 8), None))
        e = ext[i] if isinstance(ext, list) else ext
        files.append(_nifti(tmp_path / f"ch{i}{e}", shape, affine))
    return files


def test_geometry_check_accepts_matching_grids(tmp_path):
    from pydra.compose.monai.task import _check_channel_geometry

    _check_channel_geometry({"image": _four(tmp_path)})


def test_geometry_check_rejects_shape_mismatch(tmp_path):
    from pydra.compose.monai.task import _check_channel_geometry

    files = _four(tmp_path, overrides={2: ((8, 8, 7), None)})
    with pytest.raises(ValueError, match="shape") as exc:
        _check_channel_geometry({"image": files})
    assert "ch2.nii.gz" in str(exc.value) and "ch0.nii.gz" in str(exc.value)


def test_geometry_check_rejects_affine_mismatch(tmp_path):
    import numpy as np
    from pydra.compose.monai.task import _check_channel_geometry

    files = _four(tmp_path, overrides={1: ((8, 8, 8), np.diag([-1.0, 1, 1, 1]))})
    with pytest.raises(ValueError, match="affine"):
        _check_channel_geometry({"image": files})


def test_geometry_check_tolerates_float_noise(tmp_path):
    import numpy as np
    from pydra.compose.monai.task import _check_channel_geometry

    noisy = np.eye(4)
    noisy[:3, 3] += 1e-5
    _check_channel_geometry({"image": _four(tmp_path, overrides={3: ((8, 8, 8), noisy)})})


def test_geometry_check_accepts_mixed_nii_and_niigz(tmp_path):
    from pydra.compose.monai.task import _check_channel_geometry

    files = _four(tmp_path, ext=[".nii", ".nii.gz", ".nii", ".nii.gz"])
    _check_channel_geometry({"image": files})


def test_geometry_check_skips_unreadable_files(tmp_path, caplog):
    from pydra.compose.monai.task import _check_channel_geometry

    files = _four(tmp_path)
    bogus = tmp_path / "ch1.mha"
    bogus.write_text("not an image nibabel can read")
    files[1] = str(bogus)
    _check_channel_geometry({"image": files})
    assert "geometry" in caplog.text.lower()


def test_run_checks_geometry_before_building_workflow(
    make_synthetic_bundle, tmp_path, monkeypatch
):
    from pydra.compose.monai.tests.conftest import FakeJob

    bundle = make_synthetic_bundle(metadata_overrides=SPLIT_INPUT)
    t1c, t1, t2, flair = _four(tmp_path, overrides={2: ((8, 8, 7), None)})
    task = _split_task_class(bundle)(bundle=str(bundle), T1c=t1c, T1=t1, T2=t2, FLAIR=flair)

    def must_not_build(*args, **kwargs):
        raise AssertionError("workflow built before the geometry check")

    monkeypatch.setattr(type(task), "_build_workflow", must_not_build)
    with pytest.raises(ValueError, match="shape"):
        task._run(FakeJob(task, tmp_path / "out"))


def test_geometry_check_needs_no_nibabel_for_single_inputs(monkeypatch):
    import sys
    from pydra.compose.monai.task import _check_channel_geometry

    monkeypatch.setitem(sys.modules, "nibabel", None)  # import nibabel -> ImportError
    _check_channel_geometry({"image": "/d/ct.nii.gz"})


def test_geometry_check_without_nibabel_warns_and_skips(tmp_path, monkeypatch, caplog):
    import sys
    from pydra.compose.monai.task import _check_channel_geometry

    files = _four(tmp_path, overrides={2: ((8, 8, 7), None)})
    monkeypatch.setitem(sys.modules, "nibabel", None)
    _check_channel_geometry({"image": files})
    assert "nibabel" in caplog.text
