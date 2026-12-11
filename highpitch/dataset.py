"""JSONL manifest utilities and multi-slice PyTorch datasets for Stages A, B, C, and volume inference."""
from __future__ import annotations

from collections import Counter, OrderedDict
import json
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.utils.data import Dataset

SINO_VOLUME_INPUT_FIELDS = (
    "reprojected_sinogram_zmajor_npy",
    "reprojected_sinogram_npy",
    "input_reprojected_sinogram_npy",
)

SINO_VOLUME_TARGET_FIELDS = (
    "gt06_sinogram_zmajor_npy",
    "gt06_sinogram",
    "target_sinogram_npy",
)

SINO_INPUT_FIELDS = ("ms5_reprojected_sinogram_npy",) + SINO_VOLUME_INPUT_FIELDS
SINO_TARGET_FIELDS = ("ms5_gt06_sinogram_npy",) + SINO_VOLUME_TARGET_FIELDS

IMAGE_INPUT_FIELDS = ("input_hu_npy", "input_fbp_hu_npy")
IMAGE_TARGET_FIELDS = ("target_hu_npy", "target_fbp_hu_npy")


class PathMapper:
    """Top-level picklable path prefix mapper safe for multi-worker DataLoaders (Windows spawn)."""

    def __init__(self, rules: list[str] | None = None) -> None:
        self.pairs: list[tuple[str, str]] = []
        for rule in rules or []:
            if "=" not in rule:
                raise ValueError(f"path_map entry must be FROM=TO, got {rule!r}")
            src, dst = rule.split("=", 1)
            if not src:
                raise ValueError(f"path_map source is empty: {rule!r}")
            self.pairs.append((src, dst))

    def __call__(self, path: str | Path) -> Path:
        s = str(path)
        for src, dst in self.pairs:
            if s.startswith(src):
                s = dst + s[len(src) :]
                break
        return Path(s)


def make_path_mapper(rules: list[str] | None = None) -> PathMapper:
    return PathMapper(rules)


def read_jsonl(path: str | Path) -> list[dict]:
    records: list[dict] = []
    with Path(path).open("r", encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def field_path(
    record: dict,
    fields: tuple[str, ...],
    mapper: Callable[[str | Path], Path] = Path,
) -> tuple[str, Path]:
    for field in fields:
        value = record.get(field)
        if value:
            return field, mapper(value)
    raise KeyError(f"None of {fields} exists in record case={record.get('case')}")


def open_array(path: str | Path) -> np.ndarray:
    path = Path(path)
    if path.suffix.lower() != ".npy":
        raise ValueError(f"Expected .npy array path, got: {path}")
    return np.load(path, mmap_mode="r")


def _normalize_pitch_token(raw: str | float | int) -> float:
    return float(str(raw).strip().lower().removeprefix("p").replace("p", ".").replace("_", "."))


def record_pitch(record: dict, default: float | str | None = None) -> str:
    values = [record[k] for k in ("pitch", "pitch_key", "pkey") if record.get(k) is not None]
    if not values:
        if default is None:
            raise ValueError(f"Missing pitch metadata for case={record.get('case')}")
        values = [default]
    numeric = [_normalize_pitch_token(v) for v in values]
    if not all(np.isfinite(v) and v > 0 and abs(v - numeric[0]) < 1e-6 for v in numeric):
        raise ValueError(f"Conflicting or invalid pitch metadata: {values}")
    return format(numeric[0], ".12g")


def pair_key(record: dict, default_pitch: float | str | None = None) -> tuple[str, str]:
    return str(record["case"]), record_pitch(record, default=default_pitch)


def filter_records(
    records: list[dict],
    *,
    domain: str = "ALL",
    splits: set[str] | None = None,
) -> list[dict]:
    out = []
    for record in records:
        if record.get("ready") is False:
            continue
        if splits is not None and str(record.get("split", "")) not in splits:
            continue
        if domain.upper() not in {"MIX", "ALL"} and str(record.get("domain")) != domain:
            continue
        out.append(record)
    return out


def pair_sino_image_records(
    sino_records: list[dict],
    image_records: list[dict],
    *,
    default_pitch: float | str | None = None,
) -> list[dict]:
    for records in (sino_records, image_records):
        duplicates = [
            key
            for key, n in Counter(pair_key(r, default_pitch) for r in records).items()
            if n > 1
        ]
        if duplicates:
            raise ValueError(f"Duplicate case/pitch records: {duplicates[:8]}")
    images = {pair_key(r, default_pitch): r for r in image_records}
    if set(images) != {pair_key(r, default_pitch) for r in sino_records}:
        raise ValueError("Mismatched sinogram and image case/pitch keys")
    pairs = [
        {
            "pair_id": f"{pair_key(r, default_pitch)[0]}::{pair_key(r, default_pitch)[1]}",
            "case": pair_key(r, default_pitch)[0],
            "pitch": pair_key(r, default_pitch)[1],
            "sino": r,
            "image": images[pair_key(r, default_pitch)],
        }
        for r in sino_records
    ]
    if not pairs:
        raise ValueError("No paired records found")
    return pairs


def valid_bounds(record: dict, nz: int, use_valid_range: bool) -> tuple[int, int]:
    start, stop = 0, nz
    valid_range = record.get("valid_range") if use_valid_range else None
    if isinstance(valid_range, dict):
        if valid_range.get("start_inclusive") is not None:
            start = max(0, min(int(valid_range["start_inclusive"]), nz))
        if valid_range.get("stop_exclusive") is not None:
            stop = max(start, min(int(valid_range["stop_exclusive"]), nz))
    return start, stop


def is_zmajor_field(field: str, arr: np.ndarray, record: dict | None = None) -> bool:
    """Unified sinogram axis layout check across Stage A, Stage C, and volume inference."""
    if record is not None and record.get("sino_layout") is not None:
        if record["sino_layout"] not in {"zmajor", "view_u_z"}:
            raise ValueError("sino_layout must be 'zmajor' or 'view_u_z'")
        return record["sino_layout"] == "zmajor"
    if "zmajor" in field:
        return True
    if field in {"reprojected_sinogram_npy", "gt06_sinogram"}:
        return False
    if record is not None and record.get("sino_layout") is None:
        raise ValueError("Alias sinogram fields require explicit sino_layout")
    return False


def is_ms5_field(field: str, arr: np.ndarray, k: int) -> bool:
    return field.startswith("ms5_") or (arr.ndim == 4 and int(arr.shape[1]) == int(k))


def choose_limited(items: list[int], limit: int | None) -> list[int]:
    if limit is None or len(items) <= int(limit):
        return items
    ids = np.linspace(0, len(items) - 1, int(limit)).round().astype(np.int64).tolist()
    return [items[int(i)] for i in ids]


class SinoPair5SliceDataset(Dataset):
    """Stage A sinogram dataset returning k adjacent slices in line-integral units."""

    def __init__(
        self,
        records: list[dict],
        *,
        mapper: Callable[[str | Path], Path] = Path,
        k: int = 5,
        max_slices_per_case: int | None = None,
        use_valid_range: bool = True,
        array_cache_size: int = 4,
    ) -> None:
        if k < 1 or k % 2 == 0:
            raise ValueError(f"multi_slice_k must be a positive odd integer, got {k}")
        self.cases: list[str] = []
        self.x_paths: list[Path] = []
        self.y_paths: list[Path] = []
        self.k = int(k)
        self.half = self.k // 2
        self.array_cache_size = max(0, int(array_cache_size))
        self.input_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self.target_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self.zmajor: dict[int, bool] = {}
        self.bounds: dict[int, tuple[int, int]] = {}
        self.index: list[tuple[int, int]] = []

        for idx, record in enumerate(records):
            x_field, x_path = field_path(record, SINO_VOLUME_INPUT_FIELDS, mapper)
            y_field, y_path = field_path(record, SINO_VOLUME_TARGET_FIELDS, mapper)
            x = open_array(x_path)
            y = open_array(y_path)
            if x.ndim != 3 or x.shape != y.shape:
                raise ValueError(f"3D sinogram shape mismatch for {record['case']}: {x.shape} vs {y.shape}")
            zmajor = is_zmajor_field(x_field, x, record)
            if zmajor != is_zmajor_field(y_field, y, record):
                raise ValueError(f"Input/target sinogram axis layout mismatch for {record['case']}")
            self.cases.append(str(record["case"]))
            self.x_paths.append(x_path)
            self.y_paths.append(y_path)
            self.zmajor[idx] = zmajor
            nz = int(x.shape[0] if zmajor else x.shape[2])
            start, stop = valid_bounds(record, nz, use_valid_range)
            self.bounds[idx] = (start, stop)
            zs = choose_limited(list(range(start, stop)), max_slices_per_case)
            self.index.extend((idx, int(z)) for z in zs)
        if not self.index:
            raise ValueError("No sinogram slices selected")

    def __len__(self) -> int:
        return len(self.index)

    def _cached(self, cache: OrderedDict[int, np.ndarray], idx: int, path: Path) -> np.ndarray:
        if idx in cache:
            cache.move_to_end(idx)
            return cache[idx]
        arr = open_array(path)
        if self.array_cache_size == 0:
            return arr
        cache[idx] = arr
        while len(cache) > self.array_cache_size:
            cache.popitem(last=False)
        return arr

    def _stack(self, arr: np.ndarray, idx: int, z: int) -> np.ndarray:
        start, stop = self.bounds[idx]
        hi = max(start, stop - 1)
        zs = [min(max(z + off, start), hi) for off in range(-self.half, self.half + 1)]
        if self.zmajor[idx]:
            slices = [np.asarray(arr[zz], dtype=np.float32) for zz in zs]
        else:
            slices = [np.asarray(arr[:, :, zz], dtype=np.float32) for zz in zs]
        return np.ascontiguousarray(np.stack(slices, axis=0))

    def __getitem__(self, item: int) -> dict:
        idx, z = self.index[item]
        x = self._stack(self._cached(self.input_cache, idx, self.x_paths[idx]), idx, z)
        y = self._stack(self._cached(self.target_cache, idx, self.y_paths[idx]), idx, z)
        return {
            "input": torch.from_numpy(x),
            "target": torch.from_numpy(y),
            "case": self.cases[idx],
            "z": z,
        }


class ImagePairDataset(Dataset):
    """Stage B image dataset returning k adjacent slices normalized by hu_scale (1000 HU)."""

    def __init__(
        self,
        records: list[dict],
        *,
        mapper: Callable[[str | Path], Path] = Path,
        max_slices_per_case: int | None = None,
        use_valid_range: bool = True,
        hu_scale: float = 1000.0,
        multi_slice_k: int = 5,
        array_cache_size: int = 4,
    ) -> None:
        if multi_slice_k < 1 or multi_slice_k % 2 != 1:
            raise ValueError("multi_slice_k must be a positive odd integer")
        self.cases: list[str] = []
        self.x_paths: list[Path] = []
        self.y_paths: list[Path] = []
        self.hu_scale = float(hu_scale)
        self.multi_slice_k = int(multi_slice_k)
        self.array_cache_size = max(0, int(array_cache_size))
        self.input_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self.target_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self.index: list[tuple[int, int]] = []

        for idx, record in enumerate(records):
            _, x_path = field_path(record, IMAGE_INPUT_FIELDS, mapper)
            _, y_path = field_path(record, IMAGE_TARGET_FIELDS, mapper)
            x = open_array(x_path)
            y = open_array(y_path)
            if x.ndim != 3 or x.shape != y.shape:
                raise ValueError(f"3D image shape mismatch for {record['case']}: {x.shape} vs {y.shape}")
            self.cases.append(str(record["case"]))
            self.x_paths.append(x_path)
            self.y_paths.append(y_path)
            nz = int(x.shape[0])
            start, stop = valid_bounds(record, nz, use_valid_range)
            zs = choose_limited(list(range(start, stop)), max_slices_per_case)
            self.index.extend((idx, int(z)) for z in zs)
        if not self.index:
            raise ValueError("No image slices selected")

    def __len__(self) -> int:
        return len(self.index)

    def _vol(self, cache: OrderedDict[int, np.ndarray], idx: int, path: Path) -> np.ndarray:
        if idx in cache:
            cache.move_to_end(idx)
            return cache[idx]
        arr = open_array(path)
        if self.array_cache_size == 0:
            return arr
        cache[idx] = arr
        while len(cache) > self.array_cache_size:
            cache.popitem(last=False)
        return arr

    def __getitem__(self, item: int) -> dict:
        idx, z = self.index[item]
        radius = self.multi_slice_k // 2
        x_vol = self._vol(self.input_cache, idx, self.x_paths[idx])
        y_vol = self._vol(self.target_cache, idx, self.y_paths[idx])
        nz = int(x_vol.shape[0])
        zs = [min(max(z + off, 0), nz - 1) for off in range(-radius, radius + 1)]
        x = np.stack([np.asarray(x_vol[zz], dtype=np.float32) for zz in zs], axis=0) / self.hu_scale
        y = np.stack([np.asarray(y_vol[zz], dtype=np.float32) for zz in zs], axis=0) / self.hu_scale
        return {
            "input": torch.from_numpy(np.ascontiguousarray(x)),
            "target": torch.from_numpy(np.ascontiguousarray(y)),
            "case": self.cases[idx],
            "z": z,
        }


class JointJsonl5SliceDataset(Dataset):
    """Stage C paired sinogram + image multi-slice dataset."""

    def __init__(
        self,
        pairs: list[dict],
        *,
        mapper: Callable[[str | Path], Path] = Path,
        multi_slice_k: int = 5,
        hu_scale: float = 1000.0,
        max_slices_per_case: int | None = None,
        use_valid_range: bool = True,
        array_cache_size: int = 4,
    ) -> None:
        if multi_slice_k < 1 or multi_slice_k % 2 == 0:
            raise ValueError(f"multi_slice_k must be a positive odd integer, got {multi_slice_k}")
        self.pairs = [
            {"case": p["case"], "pitch": p["pitch"], "pair_id": p["pair_id"]} for p in pairs
        ]
        self.k = int(multi_slice_k)
        self.half = self.k // 2
        self.hu_scale = float(hu_scale)
        self.array_cache_size = max(0, int(array_cache_size))
        self.array_cache: OrderedDict[tuple[int, str], np.ndarray] = OrderedDict()
        self.meta: dict[int, dict] = {}
        self.index: list[tuple[int, int, int]] = []

        for pair_idx, pair in enumerate(pairs):
            sino, image = pair["sino"], pair["image"]
            sino_x_field, sino_x_path = field_path(sino, SINO_INPUT_FIELDS, mapper)
            sino_y_field, sino_y_path = field_path(sino, SINO_TARGET_FIELDS, mapper)
            _, img_x_path = field_path(image, IMAGE_INPUT_FIELDS, mapper)
            _, img_y_path = field_path(image, IMAGE_TARGET_FIELDS, mapper)
            sx, sy = open_array(sino_x_path), open_array(sino_y_path)
            ix, iy = open_array(img_x_path), open_array(img_y_path)
            if sx.shape != sy.shape:
                raise ValueError(f"Sinogram shape mismatch {pair['pair_id']}: {sx.shape} vs {sy.shape}")
            if ix.shape != iy.shape or ix.ndim != 3:
                raise ValueError(f"Image shape mismatch {pair['pair_id']}: {ix.shape} vs {iy.shape}")

            ms5 = is_ms5_field(sino_x_field, sx, self.k)
            zmajor = False if ms5 else is_zmajor_field(sino_x_field, sx, sino)
            if not ms5 and zmajor != is_zmajor_field(sino_y_field, sy, sino):
                raise ValueError(f"Input/target sinogram axis layout mismatch for {pair['pair_id']}")

            if ms5:
                if sx.ndim != 4 or int(sx.shape[1]) != self.k:
                    raise ValueError(f"Expected ms5 cache [n, {self.k}, h, w], got {sx.shape}")
                z_path = sino.get("ms5_z_indices_npy") or sino.get("z_indices_npy")
                if z_path:
                    z_arr = np.load(mapper(z_path), mmap_mode="r")
                    if len(z_arr) != int(sx.shape[0]):
                        raise ValueError(f"z index length mismatch for {sino.get('case')}")
                    centers = [int(z) for z in z_arr]
                else:
                    centers = list(range(int(sx.shape[0])))
                sino_nz = max(centers) + 1 if centers else int(ix.shape[0])
            elif zmajor:
                sino_nz = int(sx.shape[0])
                centers = list(range(sino_nz))
            else:
                sino_nz = int(sx.shape[2])
                centers = list(range(sino_nz))

            img_nz = int(ix.shape[0])
            sino_start, sino_stop = valid_bounds(sino, sino_nz, use_valid_range)
            img_start, img_stop = valid_bounds(image, img_nz, use_valid_range)
            start, stop = max(sino_start, img_start), min(sino_stop, img_stop)
            if stop <= start:
                raise ValueError(f"Empty valid z intersection for {pair['pair_id']}")

            if ms5:
                selected = [(i, int(z)) for i, z in enumerate(centers) if start <= int(z) < stop]
            else:
                selected = [(int(z), int(z)) for z in centers if start <= int(z) < stop]
            selected_ids = choose_limited(list(range(len(selected))), max_slices_per_case)
            self.meta[pair_idx] = {
                "sino_x_path": sino_x_path,
                "sino_y_path": sino_y_path,
                "img_x_path": img_x_path,
                "img_y_path": img_y_path,
                "ms5": ms5,
                "zmajor": zmajor,
                "image_bounds": (img_start, img_stop),
                "joint_bounds": (start, stop),
            }
            for sel_idx in selected_ids:
                sample_or_z, z = selected[int(sel_idx)]
                self.index.append((pair_idx, int(sample_or_z), int(z)))
        if not self.index:
            raise ValueError("No paired slices selected")

    def __len__(self) -> int:
        return len(self.index)

    def _array(self, pair_idx: int, name: str, path: Path) -> np.ndarray:
        key = (pair_idx, name)
        if key in self.array_cache:
            self.array_cache.move_to_end(key)
            return self.array_cache[key]
        arr = open_array(path)
        if self.array_cache_size == 0:
            return arr
        self.array_cache[key] = arr
        while len(self.array_cache) > self.array_cache_size:
            self.array_cache.popitem(last=False)
        return arr

    def _sino_stack(self, arr: np.ndarray, pair_idx: int, sample_or_z: int, z: int) -> np.ndarray:
        meta = self.meta[pair_idx]
        if meta["ms5"]:
            return np.ascontiguousarray(np.asarray(arr[sample_or_z], dtype=np.float32))
        start, stop = meta["joint_bounds"]
        hi = max(start, stop - 1)
        zs = [min(max(z + off, start), hi) for off in range(-self.half, self.half + 1)]
        if meta["zmajor"]:
            slices = [np.asarray(arr[zz], dtype=np.float32) for zz in zs]
        else:
            slices = [np.asarray(arr[:, :, zz], dtype=np.float32) for zz in zs]
        return np.ascontiguousarray(np.stack(slices, axis=0))

    def _image_stack(self, arr: np.ndarray, pair_idx: int, z: int) -> np.ndarray:
        start, stop = self.meta[pair_idx]["image_bounds"]
        hi = max(start, stop - 1)
        zs = [min(max(z + off, start), hi) for off in range(-self.half, self.half + 1)]
        return np.ascontiguousarray(np.asarray(arr[zs], dtype=np.float32)) / self.hu_scale

    def __getitem__(self, item: int) -> dict:
        pair_idx, sample_or_z, z = self.index[item]
        pair = self.pairs[pair_idx]
        meta = self.meta[pair_idx]
        sx = self._array(pair_idx, "sino_x", meta["sino_x_path"])
        sy = self._array(pair_idx, "sino_y", meta["sino_y_path"])
        ix = self._array(pair_idx, "img_x", meta["img_x_path"])
        iy = self._array(pair_idx, "img_y", meta["img_y_path"])
        return {
            "sino_input": torch.from_numpy(self._sino_stack(sx, pair_idx, sample_or_z, z)),
            "sino_target": torch.from_numpy(self._sino_stack(sy, pair_idx, sample_or_z, z)),
            "image_input": torch.from_numpy(self._image_stack(ix, pair_idx, z)),
            "image_target": torch.from_numpy(self._image_stack(iy, pair_idx, z)),
            "case": pair["case"],
            "pitch": pair["pitch"],
            "pair_id": pair["pair_id"],
            "z": z,
        }


class VolumeInputDataset(Dataset):
    """Target-free volume dataset for slice-wise reconstruction inference."""

    def __init__(self, record: dict, cfg, *, mapper: Callable[[str | Path], Path] = Path, cache_size: int = 2):
        self.case = str(record["case"])
        self.stage = cfg.stage
        self.multi_slice_k = int(cfg.multi_slice_k)
        self.hu_scale = float(cfg.hu_scale)
        self.cache_size = max(0, int(cache_size))
        self.cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.paths: dict[str, Path] = {}
        self.shapes: dict[str, list[int]] = {}
        self.sino_zmajor = True

        use_valid_range = not getattr(cfg, "ignore_valid_range", False)
        acq = record.get("acquisition")
        cfg_acq = getattr(cfg, "acquisition", None)
        if acq is not None and cfg_acq is not None and acq != cfg_acq:
            raise ValueError(f"Record acquisition ({acq}) differs from checkpoint acquisition ({cfg_acq})")

        cfg_pitch = getattr(cfg, "pitch", None)
        self.pitch = record_pitch(record, default=cfg_pitch)
        if cfg_pitch is not None and abs(float(self.pitch) - float(cfg_pitch)) >= 1e-6:
            raise ValueError(f"Record pitch ({self.pitch}) differs from checkpoint pitch ({cfg_pitch})")

        sino_nz = img_nz = None
        if self.stage in {"A", "C"}:
            sino_field, sino_path = field_path(record, SINO_VOLUME_INPUT_FIELDS, mapper)
            sino_arr = open_array(sino_path)
            if sino_arr.ndim != 3:
                raise ValueError(f"Expected 3D sinogram array, got shape {sino_arr.shape}")
            self.paths["sino"] = sino_path
            self.shapes["sino"] = list(sino_arr.shape)
            self.sino_zmajor = is_zmajor_field(sino_field, sino_arr, record)
            sino_nz = int(sino_arr.shape[0] if self.sino_zmajor else sino_arr.shape[2])
            self.sino_bounds = valid_bounds(record, sino_nz, use_valid_range)

        if self.stage in {"B", "C"}:
            _, img_path = field_path(record, IMAGE_INPUT_FIELDS, mapper)
            img_arr = open_array(img_path)
            if img_arr.ndim != 3:
                raise ValueError(f"Expected 3D image array [z, y, x], got shape {img_arr.shape}")
            self.paths["image"] = img_path
            self.shapes["image"] = list(img_arr.shape)
            img_nz = int(img_arr.shape[0])
            self.image_bounds = valid_bounds(record, img_nz, use_valid_range)

        if self.stage == "C":
            self.nz = img_nz
            self.start = max(self.sino_bounds[0], self.image_bounds[0])
            self.stop = min(self.sino_bounds[1], self.image_bounds[1])
        elif self.stage == "A":
            self.nz = sino_nz
            self.start, self.stop = self.sino_bounds
        else:
            self.nz = img_nz
            self.start, self.stop = self.image_bounds

        if self.stop <= self.start:
            raise ValueError(f"Empty valid slice range ({self.start}, {self.stop}) for case={self.case}")

        self.z_positions_mm = None
        if record.get("z_positions_mm_npy"):
            z_arr = np.asarray(open_array(mapper(record["z_positions_mm_npy"])))
            if z_arr.shape != (self.nz,):
                raise ValueError(f"z_positions_mm_npy shape {z_arr.shape} != ({self.nz},)")
            self.z_positions_mm = z_arr.copy()

    def __len__(self) -> int:
        return self.stop - self.start

    def _array(self, name: str) -> np.ndarray:
        if name in self.cache:
            self.cache.move_to_end(name)
            return self.cache[name]
        arr = open_array(self.paths[name])
        if self.cache_size:
            self.cache[name] = arr
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return arr

    def __getitem__(self, index: int) -> dict:
        z = self.start + index
        radius = self.multi_slice_k // 2
        result = {"case": self.case, "z": z, "pair_id": f"{self.case}::{self.pitch}"}
        for name in self.paths:
            arr = self._array(name)
            if name == "image" and self.stage == "B":
                lo, hi = 0, self.nz
            elif name == "image" and self.stage == "C":
                lo, hi = self.image_bounds
            else:
                lo, hi = self.start, self.stop
            zs = [min(max(z + off, lo), hi - 1) for off in range(-radius, radius + 1)]
            if name == "sino" and not self.sino_zmajor:
                stack = np.stack([np.asarray(arr[:, :, zz], dtype=np.float32) for zz in zs])
            else:
                stack = np.stack([np.asarray(arr[zz], dtype=np.float32) for zz in zs])
            if name == "image":
                stack = stack / self.hu_scale
            result[f"{name}_input" if self.stage == "C" else "input"] = torch.from_numpy(
                np.ascontiguousarray(stack)
            )
        return result
