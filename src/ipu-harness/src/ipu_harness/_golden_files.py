"""The files of a golden archive's build (:mod:`ipu_harness.goldens`): zips of
one JSON member and ``.npy`` arrays, written byte for byte the same from the
same content, so Bazel's cache sees an unchanged request as unchanged.

On the standard library and NumPy alone, like :mod:`ipu_harness._reference_call`:
the golden actions' tool (:mod:`ipu_harness.golden_evaluate`) carries only these.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = ["ARCHIVE", "REQUEST", "VERSION", "golden_key", "read_zip", "write_zip"]

#: The layout's version: a reader refuses another.
VERSION = 1
#: The JSON member of a request and of an archive.
REQUEST = "request.json"
ARCHIVE = "goldens.json"
#: Every member's timestamp, so the same content makes the same bytes.
_EPOCH = (1980, 1, 1, 0, 0, 0)
#: Deflate at a fixed level: zlib makes the same bytes from the same data at
#: the same level, and the hermetic interpreter pins zlib. A nightly request
#: holds hundreds of MB of inputs as stored members.
_LEVEL = 6


def golden_key(inputs: Mapping[str, npt.NDArray[Any]], params: Mapping[str, Any]) -> str:
    """The digest of what a reference is given: each input's name, dtype,
    shape and bytes, and the parameters (JSON, keys sorted).

    Args:
        inputs: Each input as XMEM holds it.
        params: The case's parameters (``CasePlan.params``).

    Returns:
        A SHA-256 hex digest.
    """
    digest = hashlib.sha256()
    digest.update(json.dumps(dict(params), sort_keys=True).encode())
    for name in sorted(inputs):
        a = np.ascontiguousarray(inputs[name])
        digest.update(f"\0{name}\0{a.dtype.str}\0{a.shape}\0".encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def write_zip(
    path: Path, meta_name: str, meta: Mapping[str, Any], arrays: Mapping[str, npt.NDArray[Any]]
) -> None:
    """Write ``meta`` as JSON and each array as ``<name>.npy``, in name order,
    deflated, with fixed timestamps and modes: the same content makes the same
    bytes."""
    members = {meta_name: json.dumps(meta, indent=1, sort_keys=True).encode()}
    for name, a in arrays.items():
        out = io.BytesIO()
        np.save(out, np.ascontiguousarray(a), allow_pickle=False)
        members[f"{name}.npy"] = out.getvalue()
    with zipfile.ZipFile(path, "w") as archive:
        for name in sorted(members):
            info = zipfile.ZipInfo(name, date_time=_EPOCH)
            info.external_attr = 0o644 << 16
            info.create_system = 3  # Unix, on every host
            archive.writestr(info, members[name], zipfile.ZIP_DEFLATED, _LEVEL)


def read_zip(path: Path, meta_name: str) -> tuple[dict[str, Any], dict[str, npt.NDArray[Any]]]:
    """The JSON member ``meta_name`` and the arrays, by name, of a file :func:`write_zip` wrote.

    Raises:
        ValueError: It has no such member, or another layout version.
        OSError: It cannot be read.
    """
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if meta_name not in names:
            raise ValueError(f"{path}: no {meta_name} (not a golden request or archive)")
        meta = json.loads(archive.read(meta_name))
        arrays = {
            n.removesuffix(".npy"): np.load(io.BytesIO(archive.read(n)), allow_pickle=False)
            for n in names
            if n.endswith(".npy")
        }
    if meta.get("version") != VERSION:
        raise ValueError(f"{path}: layout version {meta.get('version')}, not {VERSION}")
    return meta, arrays
