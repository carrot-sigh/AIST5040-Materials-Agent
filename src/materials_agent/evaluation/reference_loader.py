"""Read the pinned trusted TRI2024 archive with local serialization compatibility.

No global aliases, upstream patches, package changes, or energy transformations.
"""
from __future__ import annotations

import gzip
import hashlib
import io
from pathlib import Path
import pickle
import shutil
import tempfile
import weakref

import lmdb
from monty.json import MontyDecoder
from mattergen.evaluation.reference.reference_dataset import ReferenceDataset
from mattergen.evaluation.reference.reference_dataset_serializer import LMDBBackedReferenceDatasetImpl

TRI2024_SHA256 = 'ab1b4426901ff7b0f8af6ee9c3cc0dd2fbe4b65c758ef2a95683071492d1c51d'
HISTORICAL_CLASSES = frozenset({'ComputedStructureEntry', 'EnergyAdjustment'})


class _DataUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # The verified archive stores primitive Python MSON dictionaries.
        raise pickle.UnpicklingError(f'pickle global forbidden: {module}.{name}')


def _get(txn, key):
    raw = txn.get(key.encode('ascii'))
    if raw is None:
        raise ValueError(f'missing reference key: {key}')
    return _DataUnpickler(io.BytesIO(raw)).load()


def _translate_mson(value):
    if isinstance(value, dict):
        result = {key: _translate_mson(item) for key, item in value.items()}
        if result.get('@module') == 'pymatgen.core.entries':
            if result.get('@class') not in HISTORICAL_CLASSES:
                raise ValueError(f"unverified historical entry class: {result.get('@class')}")
            result['@module'] = 'pymatgen.entries.computed_entries'
        return result
    if isinstance(value, list):
        return [_translate_mson(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_translate_mson(item) for item in value)
    return value


def _dispose(env, directory):
    try:
        env.close()
    finally:
        directory.cleanup()


class _CompatibleReferenceImpl(LMDBBackedReferenceDatasetImpl):
    def __init__(self, path, directory):
        # Read-only data, normal LMDB locking, one environment for all transactions.
        self.env = lmdb.open(str(path), subdir=False, readonly=True, lock=True,
                             readahead=False, meminit=False)
        self._finalizer = weakref.finalize(self, _dispose, self.env, directory)
        try:
            with self.env.begin() as txn:
                self.reference_name = _get(txn, 'name')
                index = {}
                for system in _get(txn, 'chemical_systems'):
                    index[system] = {
                        formula: _get(txn, f'{system}.{formula}.length')
                        for formula in _get(txn, f'{system}.reduced_formulas')
                    }
                if any(type(n) is not int or n < 0 for values in index.values() for n in values.values()):
                    raise ValueError('invalid reference index count')
                self.num_entries_by_chemsys_reduced_formulas = index
            self.total_num_entries = sum(sum(values.values()) for values in index.values())
        except BaseException:
            self.cleanup()
            raise

    def get_entries_by_chemsys_reduced_formula(self, chemsys, reduced_formula):
        count = self.num_entries_by_chemsys_reduced_formulas[chemsys][reduced_formula]
        for i in range(count):
            with self.env.begin() as txn:
                raw = _get(txn, f'{chemsys}.{reduced_formula}.{i}')
            yield MontyDecoder().process_decoded(_translate_mson(raw))

    def cleanup(self, cleanup_dir=True):
        self._finalizer()


def _read_verified_archive(path, *, temp_parent=None):
    """Internal reader; caller must establish trust before any pickle decoding."""
    directory = tempfile.TemporaryDirectory(prefix='materials-tri2024-', dir=temp_parent)
    try:
        target = Path(directory.name) / 'reference.lmdb'
        with gzip.open(path, 'rb') as source, target.open('xb') as destination:
            shutil.copyfileobj(source, destination, length=1024*1024)
        impl = _CompatibleReferenceImpl(target, directory)
        return ReferenceDataset(impl.reference_name, impl)
    except BaseException:
        directory.cleanup()
        raise


def load_reference(path: Path) -> ReferenceDataset:
    """Only accept the pinned, hash-verified trusted official TRI2024 artifact."""
    path = Path(path)
    # Open once for verification and decompression to avoid a path replacement race.
    with path.open('rb') as handle:
        if handle.read(2) != b'\x1f\x8b':
            raise ValueError('reference must be a real gzip LMDB, not a Git LFS pointer')
        handle.seek(0)
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024*1024), b''):
            digest.update(chunk)
        if digest.hexdigest() != TRI2024_SHA256:
            raise ValueError('untrusted reference: expected pinned official TRI2024 SHA256')
        handle.seek(0)
        return _read_verified_archive(handle)
