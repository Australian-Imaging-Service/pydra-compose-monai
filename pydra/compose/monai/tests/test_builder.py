"""Tests for the pydra.compose.monai define() builder."""
import json
import pytest
from pathlib import Path
from fileformats.medimage import NiftiGz, NiftiGzX
from pydra.compose import monai
from pydra.utils import get_fields


MINIMAL_METADATA = {
    "name": "Whole Brain Seg UNEST",
    "network_data_format": {
        "inputs": {
            "image": {
                "type": "image",
                "format": "hounsfield",
                "modality": "MRI",
                "num_channels": 1,
                "spatial_shape": [96, 96, 96],
            }
        },
        "outputs": {
            "pred": {
                "type": "image",
                "format": "segmentation",
                "num_channels": 133,
                "spatial_shape": [96, 96, 96],
            }
        },
    },
}


@pytest.fixture
def metadata_json(tmp_path: Path) -> Path:
    p = tmp_path / "metadata.json"
    p.write_text(json.dumps(MINIMAL_METADATA))
    return p


def test_define_from_metadata_json_creates_task_class(metadata_json: Path):
    TaskCls = monai.define(metadata_json)
    assert TaskCls is not None
    field_names = [f.name for f in get_fields(TaskCls)]
    assert "image" in field_names
    assert "bundle" in field_names


def test_define_from_metadata_json_outputs_have_pred(metadata_json: Path):
    TaskCls = monai.define(metadata_json)
    output_field_names = [f.name for f in get_fields(TaskCls.Outputs)]
    assert "pred" in output_field_names


def test_define_preserves_path_on_arg(metadata_json: Path):
    TaskCls = monai.define(metadata_json)
    image_field = next(f for f in get_fields(TaskCls) if f.name == "image")
    assert image_field.path == "network_data_format/inputs/image"


def test_define_preserves_path_on_out(metadata_json: Path):
    TaskCls = monai.define(metadata_json)
    pred_field = next(
        f for f in get_fields(TaskCls.Outputs) if f.name == "pred"
    )
    assert pred_field.path == "network_data_format/outputs/pred"


def test_define_class_name_from_metadata(metadata_json: Path):
    TaskCls = monai.define(metadata_json)
    assert TaskCls.__name__ == "WholeBrainSegUnest"


def test_define_explicit_name_overrides_metadata(metadata_json: Path):
    TaskCls = monai.define(metadata_json, name="MyCustomTask")
    assert TaskCls.__name__ == "MyCustomTask"


@pytest.fixture
def bundle_dir(tmp_path: Path) -> Path:
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "metadata.json").write_text(json.dumps(MINIMAL_METADATA))
    return tmp_path


def test_define_accepts_path_object(metadata_json: Path):
    TaskCls = monai.define(Path(metadata_json))
    assert TaskCls is not None


def test_define_accepts_str_path(metadata_json: Path):
    TaskCls = monai.define(str(metadata_json))
    assert TaskCls is not None


def test_define_from_bundle_dir(bundle_dir: Path):
    TaskCls = monai.define(bundle_dir)
    field_names = [f.name for f in get_fields(TaskCls)]
    assert "image" in field_names


def test_define_includes_base_attrs(metadata_json: Path):
    TaskCls = monai.define(metadata_json)
    field_names = {f.name for f in get_fields(TaskCls)}
    assert "bundle" in field_names


def test_define_rejects_non_path_non_class():
    with pytest.raises(ValueError, match="must be a class or a str"):
        monai.define(42)


def test_define_image_input_has_nifti_type(metadata_json: Path):
    TaskCls = monai.define(metadata_json)
    image_field = next(f for f in get_fields(TaskCls) if f.name == "image")
    assert image_field.type is NiftiGz


def test_define_does_not_include_arch_field(metadata_json: Path):
    """R5: `arch` is YAGNI and was removed."""
    TaskCls = monai.define(metadata_json)
    field_names = {f.name for f in get_fields(TaskCls)}
    assert "arch" not in field_names


def test_define_sets_bundle_default_to_spec_path(metadata_json: Path):
    """Option A from PR review: define() with a path sets that path as the
    default on the `bundle` field."""
    TaskCls = monai.define(metadata_json)
    bundle_field = next(f for f in get_fields(TaskCls) if f.name == "bundle")
    # spec_path is the metadata.json; bundle root is its parent.parent
    expected_default = str(metadata_json.parent.parent)
    assert bundle_field.default == expected_default


def test_define_sets_bundle_default_to_bundle_dir(bundle_dir: Path):
    """When define() is given a bundle dir directly, the default IS that dir."""
    TaskCls = monai.define(bundle_dir)
    bundle_field = next(f for f in get_fields(TaskCls) if f.name == "bundle")
    assert bundle_field.default == str(bundle_dir)


def test_task_constructible_without_explicit_bundle(bundle_dir: Path):
    """A defaulted bundle field makes the task usable with no kwargs."""
    TaskCls = monai.define(bundle_dir)
    task = TaskCls()  # no bundle= passed
    assert getattr(task, "bundle") == str(bundle_dir)


def test_task_bundle_kwarg_overrides_default(bundle_dir: Path, tmp_path: Path):
    """Explicit `bundle=` overrides the define-time default."""
    other_bundle = tmp_path / "other"
    (other_bundle / "configs").mkdir(parents=True)
    (other_bundle / "configs" / "metadata.json").write_text(
        '{"name": "x", "network_data_format": {"inputs": {}, "outputs": {}}}'
    )
    TaskCls = monai.define(bundle_dir)
    task = TaskCls(bundle=str(other_bundle))
    assert task.bundle == str(other_bundle)


def test_define_split_channels_task_has_channel_fields(make_synthetic_bundle):
    bundle = make_synthetic_bundle(
        metadata_overrides={
            "network_data_format": {
                "inputs": {
                    "image": {
                        "num_channels": 4,
                        "channel_def": {"0": "T1c", "1": "T1", "2": "T2", "3": "FLAIR"},
                    }
                }
            }
        }
    )
    TaskCls = monai.define(bundle, split_channels=True)
    fields = {f.name: f for f in get_fields(TaskCls)}
    assert "image" not in fields
    assert fields["T1c"].channel == 0
    assert fields["FLAIR"].channel == 3


BRATS_LIKE = {
    "network_data_format": {
        "inputs": {
            "image": {
                "num_channels": 4,
                "channel_def": {"0": "T1c", "1": "T1", "2": "T2", "3": "FLAIR"},
            }
        }
    }
}


def test_split_channels_survives_unstructure_structure(make_synthetic_bundle):
    from pydra.utils import structure, unstructure

    bundle = make_synthetic_bundle(metadata_overrides=BRATS_LIKE)
    cls2 = structure(unstructure(monai.define(bundle, split_channels=True)))
    fields = {f.name: f for f in get_fields(cls2) if f.name != "bundle"}
    assert list(fields) == ["T1c", "T1", "T2", "FLAIR"]
    assert [f.channel for f in fields.values()] == [0, 1, 2, 3]
    assert {f.path for f in fields.values()} == {"network_data_format/inputs/image"}


def test_inline_task_dict_with_split_channels_structures(make_synthetic_bundle):
    from pydra.utils import structure

    bundle = make_synthetic_bundle(metadata_overrides=BRATS_LIKE)
    cls = structure({"type": "monai", "bundle": str(bundle), "split_channels": True})
    assert {f.name: f.channel for f in get_fields(cls)}["T1c"] == 0
