"""Validation for the ``.npz`` descriptor and feature files attached to a dataset.

Chemprop reads two different shapes out of an npz, and getting them the wrong way round fails
deep inside featurization with an opaque error. Checking the file at upload time — against the
dataset it is being attached to — keeps that failure in the upload dialog where it belongs.

Per-datapoint descriptors (``--descriptors-path``)
    one key, ``arr_0``, holding a 2D array of ``(n_datapoints, n_descriptors)``.

Atom/bond features and descriptors (``--atom-features-path`` and friends)
    one key per datapoint, ``arr_0 … arr_{n-1}``, each a 2D array of
    ``(n_atoms_or_bonds, n_features)`` for that molecule.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

PER_DATAPOINT_KINDS = frozenset({"descriptors"})
PER_MOLECULE_KINDS = frozenset(
    {"atom_features", "atom_descriptors", "bond_features", "bond_descriptors"}
)

KIND_LABELS = {
    "descriptors": "datapoint descriptors",
    "atom_features": "atom features",
    "atom_descriptors": "atom descriptors",
    "bond_features": "bond features",
    "bond_descriptors": "bond descriptors",
}


class AttachmentError(ValueError):
    """Raised when an uploaded npz does not match the dataset or the expected layout."""


@dataclass(frozen=True)
class NpzInfo:
    n_rows: int
    n_features: int | None


def inspect_npz(path: Path, kind: str, expected_rows: int) -> NpzInfo:
    """Check an uploaded npz, returning what it covers. Raises ``AttachmentError`` if unusable."""
    if kind not in PER_DATAPOINT_KINDS and kind not in PER_MOLECULE_KINDS:
        raise AttachmentError(f"Unknown attachment kind '{kind}'")

    try:
        # allow_pickle stays off: these files come from outside, and arrays are all we want.
        with np.load(path, allow_pickle=False) as data:
            keys = list(data.files)
            if kind in PER_DATAPOINT_KINDS:
                info = _inspect_per_datapoint(data, keys)
            else:
                info = _inspect_per_molecule(data, keys)
    except AttachmentError:
        raise
    except Exception as e:  # malformed zip, pickled objects, truncated upload
        raise AttachmentError(f"The file could not be read as a .npz archive ({e})") from e

    if info.n_rows != expected_rows:
        if kind in PER_DATAPOINT_KINDS:
            raise AttachmentError(
                f"The file covers {info.n_rows} datapoints but the dataset has "
                f"{expected_rows} rows"
            )
        hint = (
            " A single array is the layout for datapoint descriptors, so this may be the wrong"
            " kind."
            if info.n_rows == 1
            else ""
        )
        raise AttachmentError(
            f"The file holds {info.n_rows} array(s), one per datapoint, but the dataset has "
            f"{expected_rows} rows.{hint}"
        )
    return info


def _inspect_per_datapoint(data, keys: list[str]) -> NpzInfo:
    if "arr_0" not in keys:
        raise AttachmentError(
            "Datapoint descriptors must be saved as a single array, so the archive needs an "
            f"'arr_0' key — this one has {_describe_keys(keys)}. Use "
            "np.savez('descriptors.npz', X_d) with one row per datapoint."
        )
    if len(keys) > 1:
        raise AttachmentError(
            "Datapoint descriptors must be a single 2D array, but the archive holds "
            f"{len(keys)} arrays. Atom or bond files have that shape — pick the matching kind."
        )
    arr = data["arr_0"]
    if arr.ndim != 2:
        raise AttachmentError(f"'arr_0' must be a 2D array, but it has {arr.ndim} dimension(s)")
    if not np.issubdtype(arr.dtype, np.number):
        raise AttachmentError(f"'arr_0' must hold numbers, but its type is {arr.dtype}")
    return NpzInfo(n_rows=int(arr.shape[0]), n_features=int(arr.shape[1]))


def _inspect_per_molecule(data, keys: list[str]) -> NpzInfo:
    n = len(keys)
    if n == 0:
        raise AttachmentError("The archive is empty")
    expected = {f"arr_{i}" for i in range(n)}
    if set(keys) != expected:
        raise AttachmentError(
            "Atom and bond files need one array per datapoint, keyed 'arr_0' to "
            f"'arr_{n - 1}' — this one has {_describe_keys(keys)}. Use "
            "np.savez('features.npz', *arrays)."
        )

    widths: set[int] = set()
    for i in range(n):
        arr = data[f"arr_{i}"]
        if arr.ndim != 2:
            raise AttachmentError(
                f"Every array must be 2D (rows × features); 'arr_{i}' has {arr.ndim} dimension(s)"
            )
        if not np.issubdtype(arr.dtype, np.number):
            raise AttachmentError(f"Every array must hold numbers; 'arr_{i}' is {arr.dtype}")
        widths.add(int(arr.shape[1]))

    if len(widths) > 1:
        raise AttachmentError(
            "Every datapoint must have the same number of features, but the arrays are "
            f"{sorted(widths)} wide"
        )
    return NpzInfo(n_rows=n, n_features=widths.pop())


def _describe_keys(keys: list[str]) -> str:
    shown = ", ".join(repr(k) for k in keys[:4])
    return f"{shown}, …" if len(keys) > 4 else shown or "no arrays"
