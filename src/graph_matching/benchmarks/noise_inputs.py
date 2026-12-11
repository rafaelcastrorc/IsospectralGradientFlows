"""Inputs of the noise and starting-matrix benchmarks: the larger pairs, the extra starting
matrices of each pair and the spectral radius of each noisy graph.

A random orthogonal matrix comes from a QR factorization and a spectral radius from an
eigenvalue solver. The last bits of both depend on the processor and on the number of BLAS
threads, so two computers can generate different pairs from the same seeds.
`GeneratedNoiseInputs` computes the inputs on this computer. The repository's `noise_pairs`
folder holds them as computed once by `write_noise_inputs`, and `FrozenNoiseInputs` reads
them, so the benchmarks of the frozen datasets evaluate the same pairs on every computer.

The pairs of a benchmark come in case sets: the frozen pairs of a dataset's split, and the
larger pairs of a split and size. The folder holds, for each case set:

- `pairs/<split>_<n>.pkl.gz`: the larger pairs of one split and size, as a pair set.
- `radii/<case set>.npz`: the spectral radius of every noisy graph of the case set, keyed by
  `graph_key`. A dataset's frozen pairs are the case set `<dataset>_<split>`, with the
  dataset's 24-character identifier.
- `starts/<case set>/start_<k>.npz`: starting matrix number k of every validation pair of
  the case set, keyed by its `case_id`. Start 0 is the pair's T0.

`noise_pairs.json` records the settings the inputs were computed for, the fingerprint of
every pair set and the SHA-256 of every file. A benchmark's inputs identity covers the
files that benchmark reads and the code that reads them, so a file it does not read can
change without marking its stored results out of date.
"""
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np

from ..data.datasets import read_pair_set, write_pair_set
from ..data.graphs import build_graph_pools
from ..data.pairs import haar_orthogonal, make_evaluation_cases
from ..identity import _fingerprint
from ..training.checkpoints import sha256_file
from .noise_benchmark import make_noisy_cases

MANIFEST = "noise_pairs.json"
SPLITS = ("validation", "test")


@dataclass(frozen=True)
class NoiseSettings:
    """Settings of the noisy copies and larger pairs of the noise benchmarks.

    Attributes:
        noise_levels: Noise levels, as accepted by `edge_swap_count`.
        draws: Noisy copies of each pair per noisy level.
        seed: Base seed of the edge swaps.
        larger_sizes: Vertex counts of the larger pairs.
        larger_per_family: Graphs per family of each larger size, keyed by "validation" and
            "test".
    """

    noise_levels: tuple
    draws: int
    seed: int
    larger_sizes: tuple
    larger_per_family: dict

    def record(self):
        """The settings as stored in JSON."""
        return json.loads(json.dumps(asdict(self)))

    @classmethod
    def from_record(cls, record):
        """Settings stored by `record`.

        Args:
            record: The JSON record.
        """
        return cls(**{**record, "noise_levels": tuple(record["noise_levels"]),
                      "larger_sizes": tuple(record["larger_sizes"])})


class NoiseCaseSet:
    """Pairs of a noise benchmark that share their spectral radii and starting matrices.

    Attributes:
        label: "frozen pairs", or "<n> vertices" for larger pairs.
        cases: The clean pairs, each with a "starts" `StartMatrices`.
        spectral_radius: Function from a noisy binary adjacency matrix of these pairs to its
            spectral radius, for `make_noisy_cases`.
    """

    def __init__(self, label, cases, spectral_radius):
        self.label = label
        self.cases = cases
        self.spectral_radius = spectral_radius


class StartMatrices:
    """Starting matrices of one pair after its T0, each made when it is used, so a benchmark
    holds the matrices of one start at a time."""

    def __init__(self, count, matrix_of):
        """Args:
            count: Number of starting matrices after T0.
            matrix_of: Function from the number of a start, from 1, to its matrix.
        """
        self._count = count
        self._matrix_of = matrix_of

    def __len__(self):
        return self._count

    def __getitem__(self, index):
        if not 0 <= index < self._count:
            raise IndexError(index)
        return self._matrix_of(index + 1)


def spectral_radius(raw):
    """Largest absolute eigenvalue of a graph's adjacency matrix, computed as
    `normalize_adjacency` computes it.

    `normalize_adjacency` keeps its own copy of this computation, because its code is part of
    the identity of most stored benchmark results.

    Args:
        raw: Binary adjacency matrix.
    """
    return float(np.max(np.abs(np.linalg.eigvalsh(np.asarray(raw, dtype=np.float64)))))


def graph_key(raw):
    """Key of a graph's adjacency matrix in a table of spectral radii: the SHA-256 of its
    size and its entries.

    Args:
        raw: Binary adjacency matrix.
    """
    entries = np.ascontiguousarray(np.asarray(raw) != 0, dtype=np.uint8)
    return hashlib.sha256(f"{entries.shape}".encode() + entries.tobytes()).hexdigest()


def extra_start(case_id, n, start):
    """Starting matrix number `start` of a pair after its T0: a Haar orthogonal matrix seeded by
    the pair's identifier and the start's number.

    Args:
        case_id: Identifier of the frozen pair.
        n: Number of vertices.
        start: Number of the start, from 1.
    """
    digest = hashlib.sha256(f"{case_id}|start {start}".encode()).digest()
    return haar_orthogonal(n, np.random.default_rng(int.from_bytes(digest[:8], "little")))


def _case_set_name(split, n, dataset_id):
    """Name of a case set's files: `<dataset>_<split>` for frozen pairs, `<split>_<n>` for
    larger pairs."""
    return f"{dataset_id[:24]}_{split}" if n is None else f"{split}_{n}"


class NoiseInputs(ABC):
    """The case sets of the noise benchmarks, with their starting matrices and spectral radii."""

    @abstractmethod
    def identity(self, split, starts):
        """Fingerprint of the inputs a benchmark reads and the code that reads them.

        Args:
            split: "validation" or "test".
            starts: Starting matrices per pair the benchmark runs, T0 included.
        """

    def check_starts(self, starts):
        """Raise an error if the inputs cannot give this many starting matrices per pair.

        Args:
            starts: Starting matrices per pair, T0 included.
        """

    @abstractmethod
    def larger_cases(self, split, n):
        """Frozen larger pairs of one split with n vertices.

        Args:
            split: "validation" or "test".
            n: Number of vertices.
        """

    @abstractmethod
    def _start_reader(self, split, n, starts):
        """Function from (pair, number of a start from 1) to its starting matrix.

        Args:
            split: "validation" or "test".
            n: Vertex count of the larger pairs, or None for the frozen pairs.
            starts: Starting matrices per pair, T0 included.
        """

    @abstractmethod
    def _radius_reader(self, split, n):
        """Function from a noisy graph of the case set to its spectral radius.

        Args:
            split: "validation" or "test".
            n: Vertex count of the larger pairs, or None for the frozen pairs.
        """

    def case_sets(self, split, frozen_cases, larger_sizes, starts):
        """Yield the split's frozen pairs, then the larger pairs of each size, as `NoiseCaseSet`s.

        Each case set is made when it is needed, so memory holds one graph size at a time.

        Args:
            split: "validation" or "test".
            frozen_cases: The split's frozen pairs.
            larger_sizes: Vertex counts of the larger pairs.
            starts: Starting matrices per pair, T0 included.
        """
        if not isinstance(starts, int) or starts < 1:
            raise ValueError("The number of starts must be a positive integer.")
        for n in (None, *larger_sizes):
            cases = frozen_cases if n is None else self.larger_cases(split, n)
            start_of = self._start_reader(split, n, starts)
            yield NoiseCaseSet(
                "frozen pairs" if n is None else f"{n} vertices",
                [dict(case, starts=StartMatrices(starts - 1, partial(start_of, case)))
                 for case in cases],
                self._radius_reader(split, n))


@dataclass(frozen=True)
class GeneratedNoiseInputs(NoiseInputs):
    """Inputs of the noise benchmarks computed on this computer from seeds.

    Attributes:
        per_family: Graphs per family of each larger size, keyed by "validation" and "test".
        pool_seed: Seed of `build_graph_pools`.
        include_structured: Whether the larger pools include the structured graphs.
        samplers: Random graph samplers of `build_graph_pools`, keyed by family.
        case_seeds: Seed of `make_evaluation_cases` for each split.
    """

    per_family: dict
    pool_seed: int
    include_structured: bool
    samplers: dict
    case_seeds: dict

    def identity(self, split, starts):
        """Fingerprint of the code and settings that compute the inputs; they compute every
        split and start the same way.

        Args:
            split: "validation" or "test".
            starts: Starting matrices per pair the benchmark runs, T0 included.
        """
        cls = GeneratedNoiseInputs
        return _fingerprint(cls.case_sets, cls.larger_cases, cls._start_reader,
                            cls._radius_reader, vars(self), portable=True,
                            public_library_paths=True)

    @property
    def provenance(self):
        """How the larger pairs are generated, as recorded with them."""
        return dict(graphs_per_family=dict(self.per_family), pool_seed=self.pool_seed,
                    include_structured=self.include_structured,
                    samplers=sorted(self.samplers), case_seeds=dict(self.case_seeds))

    def larger_cases(self, split, n):
        """Frozen larger pairs of one split with n vertices, generated from the seeds.

        Each pair is isomorphic, so the graph of B is that of A (`other_graph_id`).

        Args:
            split: "validation" or "test".
            n: Number of vertices.
        """
        pools = build_graph_pools(
            train_sizes=(n,), test_sizes=(n,), train_per_family=0,
            val_per_family=self.per_family["validation"], test_per_family=self.per_family["test"],
            seed=self.pool_seed, include_structured=self.include_structured,
            samplers=self.samplers)
        cases = make_evaluation_cases(pools["val" if split == "validation" else "test"],
                                      seed=self.case_seeds[split])
        return [dict(case, other_graph_id=case["graph_id"]) for case in cases]

    def _start_reader(self, split, n, starts):
        return lambda case, start: extra_start(case["case_id"], case["n"], start)

    def _radius_reader(self, split, n):
        return spectral_radius


def write_noise_inputs(folder, inputs, frozen_cases, *, dataset_ids, settings, starts):
    """Compute every input of the noise and starting-matrix benchmarks and save it in a new folder.

    Args:
        folder: Folder to create.
        inputs: `GeneratedNoiseInputs` that compute the inputs.
        frozen_cases: For each dataset in `dataset_ids`, its frozen pairs keyed by split.
        dataset_ids: Identifiers of the frozen datasets the folder serves.
        settings: `NoiseSettings` of the benchmarks.
        starts: Starting matrices per validation pair, T0 included.

    Returns:
        The path of the folder's manifest.
    """
    folder = Path(folder)
    if len(frozen_cases) != len(dataset_ids):
        raise ValueError("Give the frozen pairs of every dataset in dataset_ids.")
    folder.mkdir(parents=True)
    pair_sets = {}

    def save(name, cases, split, n):
        radii, radius_of = {}, inputs._radius_reader(split, n)

        def recorded_radius(raw):
            return radii.setdefault(graph_key(raw), radius_of(raw))

        for level in settings.noise_levels:
            for draw in range(1 if level == "clean" else settings.draws):
                make_noisy_cases(cases, level, draw, settings.seed, recorded_radius)
        keys = sorted(radii)
        (folder / "radii").mkdir(exist_ok=True)
        np.savez(folder / "radii" / f"{name}.npz", keys=np.array(keys),
                 radii=np.array([radii[key] for key in keys], dtype=np.float64))
        if split == "validation":
            start_of = inputs._start_reader(split, n, starts)
            (folder / "starts" / name).mkdir(parents=True)
            for start in range(1, starts):
                np.savez(folder / "starts" / name / f"start_{start}.npz",
                         **{case["case_id"]: start_of(case, start) for case in cases})

    for split in SPLITS:
        for dataset_id, cases in zip(dataset_ids, frozen_cases, strict=True):
            save(_case_set_name(split, None, dataset_id), cases[split], split, None)
        for n in settings.larger_sizes:
            name = _case_set_name(split, n, "")
            larger = inputs.larger_cases(split, n)
            pair_sets[name] = write_pair_set(
                folder / "pairs" / f"{name}.pkl.gz", name, larger,
                dict(inputs.provenance, split=split, vertices=n)).fingerprint
            save(name, larger, split, n)
    files = {path.relative_to(folder).as_posix(): sha256_file(path)
             for path in sorted(folder.rglob("*")) if path.is_file()}
    manifest = dict(datasets=sorted(dataset_id[:24] for dataset_id in dataset_ids),
                    settings=settings.record(), starts=starts, pair_sets=pair_sets, files=files)
    (folder / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return folder / MANIFEST


class FrozenNoiseInputs(NoiseInputs):
    """Inputs of the noise benchmarks read from a folder written by `write_noise_inputs`.

    Each file is verified against the manifest when it is read.

    Attributes:
        folder: The folder.
        dataset_id: Identifier of the frozen dataset whose benchmarks read the inputs.
        settings: The `NoiseSettings` the inputs were computed for.
        starts: Starting matrices per validation pair in the folder, T0 included.
    """

    def __init__(self, folder, dataset_id):
        """Read the manifest.

        Args:
            folder: Folder written by `write_noise_inputs`.
            dataset_id: Identifier of the frozen dataset whose benchmarks read the inputs.
        """
        self.folder = Path(folder)
        self.dataset_id = str(dataset_id)[:24]
        manifest_path = self.folder / MANIFEST
        if not manifest_path.is_file():
            raise FileNotFoundError(f"No {MANIFEST} in {self.folder}. Provide the repository's "
                                    "noise_pairs folder.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.dataset_id not in manifest["datasets"]:
            raise ValueError(f"{self.folder} holds no inputs for dataset {self.dataset_id}.")
        self.settings = NoiseSettings.from_record(manifest["settings"])
        self.starts = manifest["starts"]
        self._pair_sets = manifest["pair_sets"]
        self._files = manifest["files"]

    def check_settings(self, settings):
        """Raise an error naming every setting that differs from those of the inputs.

        Args:
            settings: `NoiseSettings` of the benchmark.
        """
        wanted, held = settings.record(), self.settings.record()
        differ = [key for key in wanted if wanted[key] != held[key]]
        if differ:
            held_text = ", ".join(f"{key}={held[key]!r}" for key in differ)
            wanted_text = ", ".join(f"{key}={wanted[key]!r}" for key in differ)
            raise ValueError(f"{self.folder} holds the inputs of {held_text}; the benchmark "
                             f"asks for {wanted_text}.")

    def _read_files(self, split, starts):
        """Names of the files a benchmark of the split reads with this many starts."""
        names = []
        for n in (None, *self.settings.larger_sizes):
            name = _case_set_name(split, n, self.dataset_id)
            names.append(f"radii/{name}.npz")
            names += [f"starts/{name}/start_{start}.npz" for start in range(1, starts)]
        return names

    def identity(self, split, starts):
        """Fingerprint of the pair sets and files a benchmark reads and of the code that reads
        them.

        Args:
            split: "validation" or "test".
            starts: Starting matrices per pair the benchmark runs, T0 included.
        """
        if starts > 1 and split != "validation":
            raise ValueError("Only the validation pairs have extra starting matrices.")
        pair_sets = {name: self._pair_sets[name] for name in
                     (_case_set_name(split, n, "") for n in self.settings.larger_sizes)}
        files = {name: self._files.get(name) for name in self._read_files(split, starts)}
        # The fingerprint of each pair set pins the pairs `larger_cases` returns, so only the
        # code that turns the other files into starting matrices and radii is identified.
        cls = FrozenNoiseInputs
        code = _fingerprint(cls.case_sets, cls._start_reader, cls._radius_reader,
                            portable=True, public_library_paths=True)
        record = json.dumps(dict(code=code, pair_sets=pair_sets, files=files), sort_keys=True)
        return hashlib.sha256(record.encode()).hexdigest()

    def _verified(self, name):
        """Path of a file of the folder, after checking it against the manifest."""
        path = self.folder / name
        digest = self._files.get(name)
        if digest is None:
            raise ValueError(f"{self.folder} holds no {name}; it holds the inputs of "
                             f"{self.settings.record()} with {self.starts} starts.")
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"{path} is missing or differs from the file recorded in "
                             f"{self.folder / MANIFEST}.")
        return path

    def larger_cases(self, split, n):
        """Frozen larger pairs of one split with n vertices, verified against the manifest.

        Args:
            split: "validation" or "test".
            n: Number of vertices.
        """
        name = _case_set_name(split, n, "")
        if name not in self._pair_sets:
            raise ValueError(f"{self.folder} holds no {split} pairs with {n} vertices.")
        pair_set = read_pair_set(self._verified(f"pairs/{name}.pkl.gz"), name)
        if pair_set.fingerprint != self._pair_sets[name]:
            raise ValueError(f"The pairs of {name} differ from those recorded in "
                             f"{self.folder / MANIFEST}.")
        return pair_set.cases

    def check_starts(self, starts):
        """Raise an error if the folder holds fewer starting matrices per pair.

        Args:
            starts: Starting matrices per pair, T0 included.
        """
        if starts > self.starts:
            raise ValueError(f"{self.folder} holds {self.starts} starts per pair, not {starts}.")

    def _start_reader(self, split, n, starts):
        self.check_starts(starts)
        name = _case_set_name(split, n, self.dataset_id)
        tables = [np.load(self._verified(f"starts/{name}/start_{start}.npz"))
                  for start in range(1, starts)]

        def start_of(case, start):
            if case["case_id"] not in tables[start - 1]:
                raise ValueError(f"{self.folder} holds no starting matrices for pair "
                                 f"{case['case_id']}.")
            return tables[start - 1][case["case_id"]]

        return start_of

    def _radius_reader(self, split, n):
        name = _case_set_name(split, n, self.dataset_id)
        with np.load(self._verified(f"radii/{name}.npz")) as table:
            radii = dict(zip(table["keys"].tolist(), table["radii"].tolist()))

        def radius_of(raw):
            radius = radii.get(graph_key(raw))
            if radius is None:
                raise ValueError(f"{self.folder} holds no spectral radius for this noisy graph "
                                 f"of {name}; it holds those of {self.settings.record()}.")
            return radius

        return radius_of
