"""Parse MONAI bundle metadata.json into Pydra arg/out field definitions."""

import errno
import importlib
import re
import sys
import types
import typing as ty
from pathlib import Path

from .fields import arg, out


def _import_monai_bundle() -> types.ModuleType:
    """Import the PyPI ``monai.bundle`` module.

    Guards against the local ``pydra.compose.monai`` subpackage shadowing the
    top-level ``monai`` name when pytest adds ``pydra/compose/`` to sys.path.
    Temporarily removes any ``pydra/compose`` entries from sys.path so that
    ``monai`` resolves to the site-packages installation.
    """
    # Find path entries that would cause pydra/compose/monai to shadow 'monai'
    _this_pkg = str(Path(__file__).parent.parent)  # .../pydra/compose
    shadow_entries = [
        p for p in sys.path if Path(p).resolve() == Path(_this_pkg).resolve()
    ]

    for p in shadow_entries:
        sys.path.remove(p)

    # Also clear any stale sys.modules entries from a previous shadow import
    stale = [
        k
        for k in list(sys.modules)
        if (k == "monai" or k.startswith("monai."))
        and getattr(sys.modules[k], "__file__", "").startswith(_this_pkg)
    ]
    for k in stale:
        del sys.modules[k]

    try:
        return importlib.import_module("monai.bundle")
    finally:
        sys.path.extend(shadow_entries)


def parse_monai_spec(
    spec_path: Path | str,
    split_channels: bool = False,
) -> tuple[dict[str, arg], dict[str, out]]:
    """Parse a MONAI bundle metadata.json and return input/output field dicts.

    Parameters
    ----------
    spec_path : Path | str
        Path to a MONAI bundle ``metadata.json`` file, or to the bundle root
        directory (in which case ``configs/metadata.json`` is loaded).
    split_channels : bool
        Replace each input with ``num_channels > 1`` and a ``channel_def`` by
        one field per channel, named after its ``channel_def`` entry and
        declared in channel order. For bundles that load a multi-channel input
        from a list of single-channel files. Raises ``ValueError`` if no input
        qualifies.

    Returns
    -------
    parsed_inputs : dict[str, arg]
        Mapping of field name → ``arg`` for each entry in
        ``network_data_format.inputs``.
    parsed_outputs : dict[str, out]
        Mapping of field name → ``out`` for each entry in
        ``network_data_format.outputs``.
    """
    ConfigParser = _import_monai_bundle().ConfigParser

    spec_path = Path(spec_path)
    if not spec_path.exists():
        raise FileNotFoundError(errno.ENOENT, "MONAI bundle not found", str(spec_path))

    parser = ConfigParser()
    parser.read_meta(str(_metadata_path(Path(spec_path))))

    raw_inputs = parser.get_parsed_content(
        "_meta_#network_data_format#inputs", instantiate=False
    )
    raw_outputs = parser.get_parsed_content(
        "_meta_#network_data_format#outputs", instantiate=False
    )

    parsed_inputs: dict[str, arg] = {}
    split_any = False
    for key, spec in raw_inputs.items():
        path = f"network_data_format/inputs/{key}"
        if split_channels and _is_splittable(spec):
            split_any = True
            for name, field in _channel_fields(key, spec, path).items():
                if name in parsed_inputs:
                    raise ValueError(
                        f"Channel field name {name!r} (from input {key!r}) "
                        "collides with another input field"
                    )
                parsed_inputs[name] = field
            continue
        if key in parsed_inputs:
            raise ValueError(f"Input {key!r} collides with a channel field name")
        parsed_inputs[key] = arg(
            name=key,
            type=_map_type(spec),
            help=_input_help(spec),
            path=path,
        )
    if split_channels and not split_any:
        raise ValueError(
            f"split_channels was requested but {spec_path} has no multi-channel "
            "input with a channel_def"
        )

    parsed_outputs: dict[str, out] = {}
    for key, spec in raw_outputs.items():
        parsed_outputs[key] = out(
            name=key,
            type=_map_type(spec),
            help=_output_help(spec),
            path=f"network_data_format/outputs/{key}",
        )

    return parsed_inputs, parsed_outputs


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _is_splittable(spec: dict) -> bool:
    """Whether a ``network_data_format`` input can be split into channel fields."""
    return int(spec.get("num_channels") or 1) > 1 and bool(spec.get("channel_def"))


def _channel_field_name(label: str) -> str:
    """Turn a ``channel_def`` label into a valid Python identifier."""
    name = re.sub(r"\W+", "_", str(label)).strip("_")
    if not name or name[0].isdigit():
        name = f"ch_{name}"
    return name


def _channel_fields(key: str, spec: dict, path: str) -> dict[str, arg]:
    """One mandatory field per ``channel_def`` entry, in channel order."""
    channels = sorted((int(i), label) for i, label in spec["channel_def"].items())
    # The list handed to the bundle must have exactly one file per network
    # input channel; a short or gappy channel_def would build a task that
    # passes too few channels and fails deep inside torch, or not at all.
    expected = list(range(int(spec["num_channels"])))
    if [index for index, _ in channels] != expected:
        raise ValueError(
            f"channel_def of input {key!r} must name channels "
            f"{', '.join(map(str, expected))} to match num_channels="
            f"{spec['num_channels']}, but names "
            f"{', '.join(str(i) for i, _ in channels)}"
        )
    field_type = _map_type(spec)
    base_help = _input_help(spec)
    fields: dict[str, arg] = {}
    for index, label in channels:
        name = _channel_field_name(label)
        if name in fields:
            raise ValueError(
                f"channel_def of input {key!r} gives two channels the field name "
                f"{name!r}"
            )
        fields[name] = arg(
            name=name,
            type=field_type,
            help=f"{label}: channel {index} of '{key}'. {base_help}",
            path=path,
            channel=index,
        )
    return fields


def _map_type(spec: dict) -> type:
    """Map a network_data_format entry to a fileformats type.

    Mirrors reader-selection in monai.data image readers:
    - DICOM → fileformats.medimage.DicomSeries
    - NIfTI images / segmentations / MRI / CT → fileformats.medimage.NiftiGz
    - Unknown → ty.Any

    NIfTI maps to ``NiftiGz`` rather than ``NiftiGzX``: bundles consume plain
    ``.nii.gz`` (the Model Zoo samples and the Medical Segmentation Decathlon
    sets ship bare files), and ``NiftiGzX`` additionally *requires* a
    BIDS-style JSON side-car, so declaring it makes a generated spec reject
    exactly the data these models were trained on. ``NiftiGzX`` is a subclass
    of ``NiftiGz``, so side-car data (e.g. dcm2niix output) is still accepted.
    """
    fmt = (spec.get("format") or "").lower()
    data_type = (spec.get("type") or "").lower()
    modality = (spec.get("modality") or "").lower()

    if fmt == "dicom" or data_type == "dicom_series":
        try:
            from fileformats.medimage import DicomSeries

            return DicomSeries
        except ImportError:
            pass

    if (
        data_type == "image"
        or fmt in ("hounsfield", "segmentation", "magnitude", "mri")
        or modality in ("ct", "mri", "mr", "pt", "nm")
    ):
        try:
            from fileformats.medimage import NiftiGz

            return NiftiGz
        except ImportError:
            pass

    return ty.Any  # type: ignore[return-value]


def _input_help(spec: dict) -> str:
    parts = []
    if modality := spec.get("modality"):
        parts.append(f"{modality} image")
    if fmt := spec.get("format"):
        parts.append(f"format: {fmt}")
    if ch := spec.get("num_channels"):
        parts.append(f"{ch} channel(s)")
    if shape := spec.get("spatial_shape"):
        parts.append(f"patch size: {shape}")
    return ", ".join(parts) if parts else "Input image"


def _output_help(spec: dict) -> str:
    parts = []
    if fmt := spec.get("format"):
        parts.append(f"format: {fmt}")
    if ch := spec.get("num_channels"):
        parts.append(f"{ch} channel(s)")
    if shape := spec.get("spatial_shape"):
        parts.append(f"patch size: {shape}")
    return ", ".join(parts) if parts else "Output image"


def _metadata_path(spec_path: Path) -> Path:
    """The metadata.json of a bundle, given either it or the bundle root directory"""
    return spec_path / "configs" / "metadata.json" if spec_path.is_dir() else spec_path


def name_from_spec(spec_path: Path | str) -> str:
    """Derive a valid Python class name from a MONAI bundle path or metadata.

    The ``name`` field of the bundle's metadata is used if present, otherwise the
    name of the bundle directory (or of the metadata file, if it isn't within a
    bundle's ``configs`` directory). The latter is also used if the bundle doesn't
    exist on this host, e.g. because it only exists within an image being built.

    Parameters
    ----------
    spec_path : Path | str
        Path to the metadata.json or bundle root directory.

    Raises
    ------
    Exception
        if the metadata exists but can't be parsed, rather than silently falling
        back to a different name
    """
    spec_path = Path(spec_path)
    metadata_path = _metadata_path(spec_path)
    if metadata_path.is_file():
        parser = _import_monai_bundle().ConfigParser()
        parser.read_meta(str(metadata_path))
        raw_name = parser.get_parsed_content(
            "_meta_#name", instantiate=False, default=None
        )
        if raw_name:
            return _to_class_name(str(raw_name))
    if spec_path.suffix.lower() not in (".json", ".yaml", ".yml"):
        return _to_class_name(spec_path.name)  # the bundle root directory
    if spec_path.parent.name == "configs":
        # <bundle_root>/configs/metadata.json
        return _to_class_name(spec_path.parent.parent.name)
    return _to_class_name(spec_path.stem)


def _to_class_name(s: str) -> str:
    """Convert an arbitrary string to a valid CamelCase Python identifier."""
    words = re.split(r"[^a-zA-Z0-9]+", s)
    name = "".join(w.capitalize() for w in words if w)
    if not name.isidentifier():
        # e.g. starts with a digit ('3d_unet') or had no alphanumerics at all
        name = "Bundle" + name
    return name


def spec_fragment(
    spec_path: Path | str, split_channels: bool = False
) -> dict[str, dict[str, dict]]:
    """Serialize a MONAI bundle into a pipeline2app command fragment.

    Parses the bundle via :func:`parse_monai_spec` and emits a dict with
    ``sources`` (inputs), ``sinks`` (outputs) and ``parameters`` sections
    suitable for embedding in a pipeline2app / frametree image spec.

    Parameters
    ----------
    spec_path : Path | str
        Path to a MONAI bundle ``metadata.json`` or bundle root directory.
    split_channels : bool
        Passed to :func:`parse_monai_spec`, so ``sources`` lists one entry per
        channel of each multi-channel input.

    Returns
    -------
    dict[str, dict[str, dict]]
        ``{"sources": {name: {"datatype", "help", "path"}},
           "sinks":   {name: {"datatype", "help", "path"}},
           "parameters": {}}``
    """
    parsed_inputs, parsed_outputs = parse_monai_spec(
        spec_path, split_channels=split_channels
    )

    sources = {
        name: {
            "datatype": _datatype_str(field.type),
            "help": field.help,
            "path": field.path,
        }
        for name, field in parsed_inputs.items()
    }
    sinks = {
        name: {
            "datatype": _datatype_str(field.type),
            "help": field.help,
            "path": field.path,
        }
        for name, field in parsed_outputs.items()
    }
    return {"sources": sources, "sinks": sinks, "parameters": {}}


def _datatype_str(field_type: type) -> str:
    """Return the fileformats MIME-like string for a field type.

    Falls back to ``"field/generic"`` when the type is ``ty.Any`` (or any
    type without a ``mime_like`` attribute).
    """
    return getattr(field_type, "mime_like", "field/generic")
