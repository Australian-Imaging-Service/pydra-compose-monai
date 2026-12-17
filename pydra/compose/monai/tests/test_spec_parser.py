"""Tests for parsing MONAI bundle metadata into Pydra field definitions."""
import json
import typing as ty
import pytest
from pathlib import Path
from fileformats.medimage import NiftiGz, NiftiGzX
from pydra.compose.monai.spec_parser import parse_monai_spec, name_from_spec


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


@pytest.fixture
def bundle_dir(tmp_path: Path) -> Path:
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "metadata.json").write_text(json.dumps(MINIMAL_METADATA))
    return tmp_path


# ---------------------------------------------------------------------------
# parse_monai_spec
# ---------------------------------------------------------------------------


def test_parse_inputs_from_metadata_json(metadata_json: Path):
    parsed_inputs, _ = parse_monai_spec(metadata_json)
    assert "image" in parsed_inputs
    field = parsed_inputs["image"]
    assert field.name == "image"
    assert field.type is NiftiGz
    assert field.path == "network_data_format/inputs/image"


def test_parse_outputs_from_metadata_json(metadata_json: Path):
    _, parsed_outputs = parse_monai_spec(metadata_json)
    assert "pred" in parsed_outputs
    field = parsed_outputs["pred"]
    assert field.name == "pred"
    assert field.type is NiftiGz
    assert field.path == "network_data_format/outputs/pred"


def test_parse_from_bundle_dir(bundle_dir: Path):
    parsed_inputs, parsed_outputs = parse_monai_spec(bundle_dir)
    assert "image" in parsed_inputs
    assert "pred" in parsed_outputs


def test_parse_unknown_type_falls_back_to_any(tmp_path: Path):
    metadata = {
        "network_data_format": {
            "inputs": {"feat": {"type": "tensor", "format": "embedding"}},
            "outputs": {},
        }
    }
    p = tmp_path / "metadata.json"
    p.write_text(json.dumps(metadata))
    parsed_inputs, _ = parse_monai_spec(p)
    assert parsed_inputs["feat"].type is ty.Any


def test_input_help_contains_modality(metadata_json: Path):
    parsed_inputs, _ = parse_monai_spec(metadata_json)
    assert "MRI" in parsed_inputs["image"].help


def test_output_help_contains_format(metadata_json: Path):
    _, parsed_outputs = parse_monai_spec(metadata_json)
    assert "segmentation" in parsed_outputs["pred"].help


def test_parse_missing_bundle_raises_file_not_found(tmp_path: Path):
    """A bundle that doesn't exist (e.g. one only present within the image being
    built) is reported as such, with its path, rather than as an invalid file type"""
    missing = tmp_path / "not-a-bundle"
    with pytest.raises(FileNotFoundError) as excinfo:
        parse_monai_spec(missing)
    assert excinfo.value.filename == str(missing)


# ---------------------------------------------------------------------------
# name_from_spec
# ---------------------------------------------------------------------------


def test_name_from_spec_uses_metadata_name(metadata_json: Path):
    assert name_from_spec(metadata_json) == "WholeBrainSegUnest"


def test_name_from_spec_uses_dir_name(tmp_path: Path):
    name = name_from_spec(tmp_path)
    assert name
    assert name.isidentifier()


import sys


# ---------------------------------------------------------------------------
# _map_type — additional rules
# ---------------------------------------------------------------------------


def test_map_type_dicom_format(tmp_path: Path):
    from fileformats.medimage import DicomSeries

    metadata = {
        "network_data_format": {
            "inputs": {"image": {"format": "dicom"}},
            "outputs": {},
        }
    }
    p = tmp_path / "metadata.json"
    p.write_text(json.dumps(metadata))
    parsed_inputs, _ = parse_monai_spec(p)
    assert parsed_inputs["image"].type is DicomSeries


def test_map_type_dicom_series_type(tmp_path: Path):
    from fileformats.medimage import DicomSeries

    metadata = {
        "network_data_format": {
            "inputs": {"image": {"type": "dicom_series"}},
            "outputs": {},
        }
    }
    p = tmp_path / "metadata.json"
    p.write_text(json.dumps(metadata))
    parsed_inputs, _ = parse_monai_spec(p)
    assert parsed_inputs["image"].type is DicomSeries


def test_map_type_ct_modality(tmp_path: Path):
    metadata = {
        "network_data_format": {
            "inputs": {"image": {"type": "image", "modality": "CT"}},
            "outputs": {},
        }
    }
    p = tmp_path / "metadata.json"
    p.write_text(json.dumps(metadata))
    parsed_inputs, _ = parse_monai_spec(p)
    assert parsed_inputs["image"].type is NiftiGz


def test_map_type_accepts_plain_nifti_without_sidecar(tmp_path: Path):
    """A bundle input must accept plain ``.nii.gz`` with no JSON side-car.

    MONAI bundles consume plain NIfTI — the Model Zoo's own sample data and
    the Medical Segmentation Decathlon sets ship bare ``.nii.gz`` files.
    Declaring ``NiftiGzX`` (which requires a BIDS-style JSON side-car) makes
    a generated spec reject exactly the data the model was trained on.
    """
    nifti = tmp_path / "spleen_1.nii.gz"
    # gzip magic bytes; contents are irrelevant to format identification
    nifti.write_bytes(b"\x1f\x8b\x08\x00" + b"\x00" * 32)

    metadata = {
        "network_data_format": {
            "inputs": {"image": {"type": "image", "modality": "CT"}},
            "outputs": {},
        }
    }
    p = tmp_path / "metadata.json"
    p.write_text(json.dumps(metadata))
    parsed_inputs, _ = parse_monai_spec(p)

    # the declared type must admit a side-car-less file
    parsed_inputs["image"].type(nifti)


def test_map_type_still_accepts_nifti_with_sidecar(tmp_path: Path):
    """Widening must not lose support for side-car data (e.g. dcm2niix output)."""
    nifti = tmp_path / "img.nii.gz"
    nifti.write_bytes(b"\x1f\x8b\x08\x00" + b"\x00" * 32)
    (tmp_path / "img.json").write_text("{}")

    metadata = {
        "network_data_format": {
            "inputs": {"image": {"type": "image", "modality": "CT"}},
            "outputs": {},
        }
    }
    p = tmp_path / "metadata.json"
    p.write_text(json.dumps(metadata))
    parsed_inputs, _ = parse_monai_spec(p)

    parsed_inputs["image"].type(nifti)


def test_map_type_segmentation_output(tmp_path: Path):
    metadata = {
        "network_data_format": {
            "inputs": {},
            "outputs": {"pred": {"type": "image", "format": "segmentation"}},
        }
    }
    p = tmp_path / "metadata.json"
    p.write_text(json.dumps(metadata))
    _, parsed_outputs = parse_monai_spec(p)
    assert parsed_outputs["pred"].type is NiftiGz


# ---------------------------------------------------------------------------
# name_from_spec — edge cases
# ---------------------------------------------------------------------------


def test_name_from_spec_sanitises_punctuation(tmp_path: Path):
    metadata = {"name": "foo-bar.baz_qux v2"}
    p = tmp_path / "metadata.json"
    p.write_text(json.dumps(metadata))
    name = name_from_spec(p)
    assert name == "FooBarBazQuxV2"
    assert name.isidentifier()


def test_name_from_spec_handles_missing_metadata_name(tmp_path: Path):
    # Metadata without "name" field
    metadata = {"network_data_format": {"inputs": {}, "outputs": {}}}
    p = tmp_path / "metadata.json"
    p.write_text(json.dumps(metadata))
    name = name_from_spec(p)
    # Falls back to file stem
    assert name.isidentifier()


def test_name_from_spec_missing_name_in_bundle_uses_bundle_dir(tmp_path: Path):
    """Given the metadata.json of a bundle without a name, the bundle directory is
    used, rather than the stem of the metadata file (which would always be
    'Metadata')"""
    configs = tmp_path / "spleen_ct_segmentation" / "configs"
    configs.mkdir(parents=True)
    (configs / "metadata.json").write_text(json.dumps({"version": "0.1"}))
    assert name_from_spec(configs / "metadata.json") == "SpleenCtSegmentation"
    assert name_from_spec(configs.parent) == "SpleenCtSegmentation"


def test_name_from_spec_malformed_metadata_raises(tmp_path: Path):
    """A metadata file that can't be parsed is reported, rather than the name
    silently falling back to the directory name"""
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "metadata.json").write_text("{not json")
    with pytest.raises(json.JSONDecodeError):
        name_from_spec(tmp_path)


@pytest.mark.parametrize(
    "spec_path,expected",
    [
        # a bundle that only exists within the image being built
        ("/monai-bundles/spleen_ct_segmentation", "SpleenCtSegmentation"),
        (
            "/monai-bundles/spleen_ct_segmentation/configs/metadata.json",
            "SpleenCtSegmentation",
        ),
    ],
)
def test_name_from_spec_missing_bundle_uses_path(spec_path: str, expected: str):
    assert name_from_spec(spec_path) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("3d_unet", "Bundle3dUnet"),  # can't start with a digit
        ("---", "Bundle"),  # nothing left once punctuation is removed
        ("whole brain seg", "WholeBrainSeg"),
    ],
)
def test_to_class_name_is_always_an_identifier(raw: str, expected: str):
    from pydra.compose.monai.spec_parser import _to_class_name

    assert _to_class_name(raw) == expected
    assert expected.isidentifier()


# ---------------------------------------------------------------------------
# _import_monai_bundle — sys.path shadow guard
# ---------------------------------------------------------------------------


def test_import_monai_bundle_resolves_pypi_under_shadow():
    """Even if pydra/compose is on sys.path, monai.bundle must resolve to the
    PyPI package, not to pydra.compose.monai."""
    from pydra.compose.monai.spec_parser import _import_monai_bundle

    shadow = str(Path(__file__).parent.parent.parent)  # pydra/compose
    sys.path.insert(0, shadow)
    try:
        mod = _import_monai_bundle()
        # The PyPI monai package's bundle module has ConfigParser
        assert hasattr(mod, "ConfigParser")
        # And its __file__ is NOT inside pydra/compose/monai
        assert "pydra/compose/monai" not in (mod.__file__ or "")
    finally:
        if shadow in sys.path:
            sys.path.remove(shadow)


def test_synthetic_bundle_fixture_creates_valid_bundle(synthetic_bundle_dir: Path):
    """Smoke test: the fixture writes a parseable metadata.json."""
    assert (synthetic_bundle_dir / "configs" / "metadata.json").exists()
    assert (synthetic_bundle_dir / "configs" / "inference.json").exists()
    parsed_inputs, parsed_outputs = parse_monai_spec(synthetic_bundle_dir)
    assert "image" in parsed_inputs
    assert "pred" in parsed_outputs


# ---------------------------------------------------------------------------
# spec_fragment
# ---------------------------------------------------------------------------


def test_spec_fragment_has_sources_and_sinks(metadata_json: Path):
    from pydra.compose.monai.spec_parser import spec_fragment

    frag = spec_fragment(metadata_json)
    assert set(frag) == {"sources", "sinks", "parameters"}
    assert "image" in frag["sources"]
    assert "pred" in frag["sinks"]


def test_spec_fragment_source_fields(metadata_json: Path):
    from pydra.compose.monai.spec_parser import spec_fragment

    frag = spec_fragment(metadata_json)
    image = frag["sources"]["image"]
    assert image["datatype"] == "medimage/nifti-gz"
    assert image["path"] == "network_data_format/inputs/image"
    assert "MRI" in image["help"]


def test_spec_fragment_sink_fields(metadata_json: Path):
    from pydra.compose.monai.spec_parser import spec_fragment

    frag = spec_fragment(metadata_json)
    pred = frag["sinks"]["pred"]
    assert pred["datatype"] == "medimage/nifti-gz"
    assert pred["path"] == "network_data_format/outputs/pred"


def test_spec_fragment_any_type_maps_to_generic(tmp_path: Path):
    from pydra.compose.monai.spec_parser import spec_fragment

    metadata = {
        "network_data_format": {
            "inputs": {"feat": {"type": "tensor", "format": "embedding"}},
            "outputs": {},
        }
    }
    p = tmp_path / "metadata.json"
    p.write_text(json.dumps(metadata))
    frag = spec_fragment(p)
    assert frag["sources"]["feat"]["datatype"] == "field/generic"


# ---------------------------------------------------------------------------
# Known limitations (see spec)
# ---------------------------------------------------------------------------


@pytest.mark.skip(reason="L2: scalar/classification outputs not yet supported")
def test_parse_scalar_output_type():
    """When implemented: a `network_data_format.outputs` entry of type
    'scalar' or 'classification' should map to a sensible Python type
    (float/int/list), not fall through to ty.Any."""
    raise NotImplementedError


# ---------------------------------------------------------------------------
# split_channels: one field per channel_def entry
# ---------------------------------------------------------------------------

BRATS_CHANNELS = {"0": "T1c", "1": "T1", "2": "T2", "3": "FLAIR"}


def _multichannel_bundle(make_synthetic_bundle, channel_def: dict) -> Path:
    return make_synthetic_bundle(
        metadata_overrides={
            "network_data_format": {
                "inputs": {
                    "image": {"num_channels": len(channel_def), "channel_def": channel_def}
                }
            }
        }
    )


def test_split_channels_creates_one_field_per_channel(make_synthetic_bundle):
    bundle = _multichannel_bundle(make_synthetic_bundle, BRATS_CHANNELS)
    inputs, _ = parse_monai_spec(bundle, split_channels=True)
    assert list(inputs) == ["T1c", "T1", "T2", "FLAIR"]
    assert [f.channel for f in inputs.values()] == [0, 1, 2, 3]
    assert all(f.path == "network_data_format/inputs/image" for f in inputs.values())


def test_split_channels_off_keeps_single_image_field(make_synthetic_bundle):
    bundle = _multichannel_bundle(make_synthetic_bundle, BRATS_CHANNELS)
    inputs, _ = parse_monai_spec(bundle)
    assert list(inputs) == ["image"]
    assert inputs["image"].channel is None


def test_split_channels_orders_by_index_not_json_order(make_synthetic_bundle):
    bundle = _multichannel_bundle(
        make_synthetic_bundle, {"2": "T2", "0": "T1c", "3": "FLAIR", "1": "T1"}
    )
    inputs, _ = parse_monai_spec(bundle, split_channels=True)
    assert list(inputs) == ["T1c", "T1", "T2", "FLAIR"]
    assert [f.channel for f in inputs.values()] == [0, 1, 2, 3]


def test_split_channels_sanitises_names(make_synthetic_bundle):
    bundle = _multichannel_bundle(
        make_synthetic_bundle, {"0": "Tumor core", "1": "Whole tumor"}
    )
    inputs, _ = parse_monai_spec(bundle, split_channels=True)
    assert list(inputs) == ["Tumor_core", "Whole_tumor"]


def test_split_channels_rejects_colliding_names(make_synthetic_bundle):
    bundle = _multichannel_bundle(make_synthetic_bundle, {"0": "T1 c", "1": "T1-c"})
    with pytest.raises(ValueError, match="T1_c"):
        parse_monai_spec(bundle, split_channels=True)


def test_split_channels_without_multichannel_input_raises(synthetic_bundle_dir):
    with pytest.raises(ValueError, match="no multi-channel input"):
        parse_monai_spec(synthetic_bundle_dir, split_channels=True)


def test_spec_fragment_split_channels_lists_channel_sources(make_synthetic_bundle):
    from pydra.compose.monai.spec_parser import spec_fragment

    bundle = _multichannel_bundle(make_synthetic_bundle, BRATS_CHANNELS)
    fragment = spec_fragment(bundle, split_channels=True)
    assert list(fragment["sources"]) == ["T1c", "T1", "T2", "FLAIR"]


def test_split_channels_rejects_channel_def_not_covering_num_channels(make_synthetic_bundle):
    bundle = make_synthetic_bundle(metadata_overrides={"network_data_format": {
        "inputs": {"image": {"num_channels": 4,
                             "channel_def": {"0": "T1c", "1": "T1"}}}}})
    with pytest.raises(ValueError, match="num_channels"):
        parse_monai_spec(bundle, split_channels=True)


def test_split_channels_rejects_gaps_in_channel_indices(make_synthetic_bundle):
    bundle = make_synthetic_bundle(metadata_overrides={"network_data_format": {
        "inputs": {"image": {"num_channels": 3,
                             "channel_def": {"0": "A", "1": "B", "3": "C"}}}}})
    with pytest.raises(ValueError, match="0, 1, 2"):
        parse_monai_spec(bundle, split_channels=True)
