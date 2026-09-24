from __future__ import annotations

import keyword
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import ants
import h5py
import numpy as np
import yaml


def ants_affine2d_to_dict(
    transform: ants.core.ants_transform.ANTsTransform,
) -> dict[str, list[float]]:
    """
    Convert a 2D ANTs AffineTransform to a minimal dictionary.

    Parameters
    ----------
    transform : ants.core.ants_transform.ANTsTransform
        2D affine ANTs transform.

    Returns
    -------
    dict[str, list[float]]
        Minimal dictionary containing only:
        - "parameters": 6 floats
        - "fixed_parameters": 2 floats

    Notes
    -----
    For a 2D affine transform:
    - parameters = [a00, a01, a10, a11, tx, ty]
    - fixed_parameters = [cx, cy]
    """
    params = np.asarray(transform.parameters, dtype=float).ravel()
    fixed = np.asarray(transform.fixed_parameters, dtype=float).ravel()

    if params.size != 6:
        raise ValueError(
            f"Expected 6 affine parameters for a 2D AffineTransform, got {params.size}."
        )
    if fixed.size != 2:
        raise ValueError(
            f"Expected 2 fixed parameters for a 2D AffineTransform, got {fixed.size}."
        )

    return {
        "parameters": params.tolist(),
        "fixed_parameters": fixed.tolist(),
    }


def ants_affine2d_from_dict(
    data: dict[str, Any],
    precision: str = "float",
) -> ants.core.ants_transform.ANTsTransform:
    """
    Reconstruct a 2D ANTs AffineTransform from a minimal dictionary.

    Parameters
    ----------
    data : dict
        Dictionary containing:
        - "parameters": 6 values
        - "fixed_parameters": 2 values
    precision : str, default="float"
        ANTs transform precision passed to `ants.new_ants_transform`.

    Returns
    -------
    ants.core.ants_transform.ANTsTransform
        Reconstructed 2D affine transform.
    """
    if "parameters" not in data:
        raise KeyError("Missing key: 'parameters'")
    if "fixed_parameters" not in data:
        raise KeyError("Missing key: 'fixed_parameters'")

    params = np.asarray(data["parameters"], dtype=float).ravel()
    fixed = np.asarray(data["fixed_parameters"], dtype=float).ravel()

    if params.size != 6:
        raise ValueError(
            f"Expected 6 affine parameters for a 2D AffineTransform, got {params.size}."
        )
    if fixed.size != 2:
        raise ValueError(
            f"Expected 2 fixed parameters for a 2D AffineTransform, got {fixed.size}."
        )

    return ants.new_ants_transform(
        precision=precision,
        dimension=2,
        transform_type="AffineTransform",
        parameters=params,
        fixed_parameters=fixed,
    )


def dump_experiment_to_yaml(
    yaml_path: str | Path,
    name: str,
    run_info: dict[str, Any],
    imaging_params: dict[str, Any],
    overwrite: bool = False,
) -> None:
    """
    Add one experiment entry to a YAML file.

    The YAML file is organized as a dictionary of experiments, where each
    top-level key is the experiment name.

    Parameters
    ----------
    yaml_path : str or Path
        Path to the YAML file.
    name : str
        Name of the experiment/run. This becomes the top-level YAML key.
    run_info : dict
        Dictionary containing run metadata.
    imaging_params : dict
        Dictionary containing imaging parameters.
    overwrite : bool, default=False
        If False, raises an error when `name` already exists in the file.
        If True, replaces the existing entry.

    Raises
    ------
    FileExistsError
        If the YAML file already contains `name` and `overwrite=False`.
    ValueError
        If the existing YAML file does not contain a dictionary at the top level.
    """
    yaml_path = Path(yaml_path)
    yaml_path.parent.mkdir(parents=True, exist_ok=True)

    # Load existing YAML content if the file already exists.
    if yaml_path.exists():
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise ValueError(
                f"Expected top-level YAML content to be a dictionary, got {type(data)}."
            )
    else:
        data = {}

    if name in data and not overwrite:
        raise FileExistsError(
            f"An entry named '{name}' already exists in {yaml_path}. "
            "Use overwrite=True to replace it."
        )

    data[name] = {
        "run_info": run_info,
        "imaging_params": imaging_params,
    }

    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(
            data,
            f,
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
        )


def dump_dict_to_hdf5_path(
    h5file: str | Path | h5py.File | h5py.Group,
    data: dict[str, Any],
    internal_path: str,
    overwrite: bool = False,
) -> None:
    """
    Dump a dictionary into an HDF5 file under a given internal path.

    Nested dictionaries are written as subgroups. Leaf values are written as
    datasets.

    Parameters
    ----------
    h5file : str or Path or h5py.File or h5py.Group
        HDF5 file, group, or path to an HDF5 file.
    data : dict[str, Any]
        Dictionary to dump.
    internal_path : str
        Internal HDF5 path where the dictionary should be written.
        Example: ``"/run_info"`` or ``"/metadata/imaging_params"``.
    overwrite : bool, default=False
        If False, raises an error when a dataset/group already exists at a
        destination key.
        If True, existing datasets/groups at conflicting keys are deleted and
        replaced.

    Raises
    ------
    TypeError
        If `data` is not a dictionary.
    FileExistsError
        If an entry already exists and `overwrite=False`.
    """
    if not isinstance(data, dict):
        raise TypeError(f"`data` must be a dictionary, got {type(data)}.")

    internal_path = _normalize_hdf5_path(internal_path)

    if isinstance(h5file, (str, Path)):
        h5file = Path(h5file)
        h5file.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(h5file, "a") as f:
            group = _require_group_path(f, internal_path)
            _write_dict_to_group(group, data, overwrite=overwrite)
    elif isinstance(h5file, (h5py.File, h5py.Group)):
        group = _require_group_path(h5file, internal_path)
        _write_dict_to_group(group, data, overwrite=overwrite)
    else:
        raise TypeError("`h5file` must be a path, an h5py.File, or an h5py.Group.")


def dump_experiment_to_hdf5(
    outdir: str | Path,
    name: str,
    overwrite: bool = False,
    **named_dicts: dict[str, Any],
) -> Path:
    """
    Create an HDF5 file for one experiment and dump dictionaries into it.

    The file is named ``<name>.h5`` and is created if it does not already
    exist. Each provided dictionary is written as a top-level group whose name
    is the keyword used in `named_dicts`.

    Parameters
    ----------
    outdir : str or Path
        Output directory where the HDF5 file should be stored.
    name : str
        Experiment name. The output filename will be ``<name>.h5``.
    overwrite : bool, default=False
        If False, raises an error when a destination group/dataset already
        exists.
        If True, conflicting entries are deleted and replaced.
    **named_dicts : dict
        Dictionaries to store in the file. Each keyword becomes a top-level
        group name.

    Returns
    -------
    Path
        Path to the created or updated HDF5 file.

    Examples
    --------
    ``dump_experiment_to_hdf5(outdir, "Run06", run_info=run_info,
    imaging_params=imaging_params)`` creates or updates:

    - ``Run06.h5``
    - ``/run_info/...``
    - ``/imaging_params/...``
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    h5_path = outdir / f"{name}.h5"

    with h5py.File(h5_path, "a"):
        pass

    for group_name, d in named_dicts.items():
        if not isinstance(d, dict):
            raise TypeError(
                f"Argument '{group_name}' must be a dictionary, got {type(d)}."
            )
        dump_dict_to_hdf5_path(
            h5_path,
            d,
            internal_path=f"/{group_name}",
            overwrite=overwrite,
        )

    return h5_path


def _write_dict_to_group(
    group: h5py.Group,
    data: dict[str, Any],
    overwrite: bool = False,
) -> None:
    """
    Recursively write a dictionary into an HDF5 group.
    """
    for key, value in data.items():
        key = str(key)

        if isinstance(value, dict):
            if key in group:
                if isinstance(group[key], h5py.Group):
                    subgroup = group[key]
                else:
                    if not overwrite:
                        raise FileExistsError(
                            f"Dataset already exists at '{group[key].name}'. "
                            "Use overwrite=True to replace it."
                        )
                    del group[key]
                    subgroup = group.create_group(key)
            else:
                subgroup = group.create_group(key)

            _write_dict_to_group(subgroup, value, overwrite=overwrite)
            continue

        _write_leaf_to_group(group, key, value, overwrite=overwrite)


def _write_leaf_to_group(
    group: h5py.Group,
    key: str,
    value: Any,
    overwrite: bool = False,
) -> None:
    """
    Write a non-dictionary value as an HDF5 dataset.
    """
    if key in group:
        if not overwrite:
            raise FileExistsError(
                f"Entry already exists at '{group[key].name}'. "
                "Use overwrite=True to replace it."
            )
        del group[key]

    if value is None:
        group.create_dataset(key, data=h5py.Empty("f"))
        group[key].attrs["python_type"] = "NoneType"
        return

    if isinstance(value, Path):
        value = str(value)

    if isinstance(value, str):
        dt = h5py.string_dtype(encoding="utf-8")
        group.create_dataset(key, data=value, dtype=dt)
        return

    if isinstance(value, (bool, int, float, np.number)):
        group.create_dataset(key, data=value)
        return

    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            group.create_dataset(key, data=np.array([], dtype=np.float64))
            return

        if all(isinstance(v, str) for v in value):
            dt = h5py.string_dtype(encoding="utf-8")
            arr = np.asarray(value, dtype=object)
            group.create_dataset(key, data=arr, dtype=dt)
            return

        arr = np.asarray(value)
        if arr.dtype == object:
            raise TypeError(
                f"Cannot store heterogeneous list/tuple at '{group.name}/{key}'."
            )
        group.create_dataset(key, data=arr)
        return

    if isinstance(value, np.ndarray):
        # if value.dtype.kind in {"U", "O"}:
        #     if value.dtype.kind == "U":
        #     dt = h5py.string_dtype(encoding="utf-8")
        #     group.create_dataset(key, data=value.astype(object), dtype=dt)
        #     return
        # raise TypeError(f"Cannot store object array at '{group.name}/{key}'.")
        group.create_dataset(key, data=value)
        return

    raise TypeError(
        f"Unsupported value type for key '{group.name}/{key}': {type(value)}"
    )


def _require_group_path(
    root: h5py.File | h5py.Group,
    internal_path: str,
) -> h5py.Group:
    """
    Ensure that an internal HDF5 group path exists and return it.
    """
    internal_path = _normalize_hdf5_path(internal_path)
    if internal_path == "/":
        return root

    current = root
    for part in internal_path.strip("/").split("/"):
        if part in current:
            if not isinstance(current[part], h5py.Group):
                raise TypeError(
                    f"Path component '{current[part].name}' exists but is not a group."
                )
            current = current[part]
        else:
            current = current.create_group(part)
    return current


def _normalize_hdf5_path(path: str) -> str:
    """
    Normalize an HDF5 internal path.
    """
    if not path:
        return "/"
    if not path.startswith("/"):
        path = "/" + path
    return path


def read_hdf5_dataset(
    h5_path: str | Path,
    internal_path: str,
    decode_strings: bool = True,
) -> Any:
    """
    Read a dataset from an existing HDF5 file.

    Parameters
    ----------
    h5_path : str or Path
        Path to the `.h5` file.
    internal_path : str
        Internal HDF5 path to the dataset.
        Example: ``"/run_info/fish"``.
    decode_strings : bool, default=True
        If True, decode HDF5 string datasets to Python strings.

    Returns
    -------
    Any
        The dataset contents:
        - scalar numeric datasets return Python scalars (`int`, `float`, `bool`)
        - array datasets return a numpy array
        - string datasets return Python `str` or arrays of `str` when possible

    Raises
    ------
    FileNotFoundError
        If the HDF5 file does not exist.
    KeyError
        If the internal path does not exist.
    TypeError
        If the internal path points to a group instead of a dataset.
    """
    h5_path = Path(h5_path)
    if not h5_path.exists():
        raise FileNotFoundError(f"HDF5 file not found: {h5_path}")

    with h5py.File(h5_path, "r") as f:
        if internal_path not in f:
            raise KeyError(f"Path '{internal_path}' not found in {h5_path}")

        obj = f[internal_path]
        if not isinstance(obj, h5py.Dataset):
            raise TypeError(f"Path '{internal_path}' is not a dataset.")

        if decode_strings:
            try:
                value = obj.asstr()[()]
            except TypeError:
                value = obj[()]
        else:
            value = obj[()]

    if decode_strings and isinstance(value, bytes):
        return value.decode("utf-8")

    if isinstance(value, np.generic):
        return value.item()

    return value


def read_hdf5_group(
    h5_path: str | Path,
    internal_path: str = "/",
    decode_strings: bool = True,
) -> dict[str, Any]:
    """
    Read an HDF5 group as a nested Python dictionary.

    Parameters
    ----------
    h5_path : str or Path
        Path to the `.h5` file.
    internal_path : str, default="/"
        Internal HDF5 path to the group.
        Examples: ``"/"``, ``"/run_info"``, ``"/imaging_params/CAM1"``.
    decode_strings : bool, default=True
        If True, decode HDF5 string datasets to Python strings when possible.

    Returns
    -------
    dict[str, Any]
        Nested dictionary representation of the HDF5 group.

    Raises
    ------
    FileNotFoundError
        If the HDF5 file does not exist.
    KeyError
        If the internal path does not exist.
    TypeError
        If the internal path points to a dataset instead of a group.
    """
    h5_path = Path(h5_path)
    if not h5_path.exists():
        raise FileNotFoundError(f"HDF5 file not found: {h5_path}")

    with h5py.File(h5_path, "r") as f:
        if internal_path not in f:
            raise KeyError(f"Path '{internal_path}' not found in {h5_path}")

        obj = f[internal_path]
        if not isinstance(obj, h5py.Group):
            raise TypeError(f"Path '{internal_path}' is not a group.")

        return _read_hdf5_group_recursive(obj, decode_strings=decode_strings)


def _read_hdf5_group_recursive(
    group: h5py.Group,
    decode_strings: bool = True,
) -> dict[str, Any]:
    """
    Recursively read an HDF5 group into a nested dictionary.
    """
    out: dict[str, Any] = {}

    for key, obj in group.items():
        if isinstance(obj, h5py.Group):
            out[key] = _read_hdf5_group_recursive(obj, decode_strings=decode_strings)
        elif isinstance(obj, h5py.Dataset):
            out[key] = _read_hdf5_dataset_object(obj, decode_strings=decode_strings)
        else:
            raise TypeError(f"Unsupported HDF5 object at '{obj.name}': {type(obj)}")

    return out


def _read_hdf5_dataset_object(
    dataset: h5py.Dataset,
    decode_strings: bool = True,
) -> Any:
    """
    Read a single HDF5 dataset and convert it to a Python object.
    """
    if dataset.attrs.get("python_type") == "NoneType":
        return None

    if decode_strings:
        try:
            value = dataset.asstr()[()]
        except TypeError:
            value = dataset[()]
    else:
        value = dataset[()]

    if decode_strings and isinstance(value, bytes):
        return value.decode("utf-8")

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, h5py.Empty):
        return None

    return value


def dict_to_namespace(d):
    def sanitize_key(key):
        # Replace characters that aren't letters, numbers, or "_" with "_"
        key = re.sub(r"[^a-zA-Z0-9_]", "_", str(key))

        # Attribute names cannot start with a number
        if key and key[0].isdigit():
            key = "_" + key

        # Avoid Python keywords such as "class", "return", etc.
        if keyword.iskeyword(key):
            key += "_"

        return key

    return SimpleNamespace(
        **{
            sanitize_key(key): dict_to_namespace(value)
            if isinstance(value, dict)
            else value
            for key, value in d.items()
        }
    )
