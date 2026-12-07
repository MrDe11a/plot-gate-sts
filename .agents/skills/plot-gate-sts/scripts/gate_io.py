"""Read one gate sweep on its measured bias grid. All internal SI units."""
from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Panel:
    bias_v: np.ndarray
    gate_v: np.ndarray
    signal: np.ndarray
    unit: str
    current_a: np.ndarray | None
    vset_v: np.ndarray | None
    iset_a: np.ndarray | None
    provenance: dict
    reference_conductance_s: np.ndarray | None = None


_PREFIX = {"": 1.0, "m": 1e-3, "u": 1e-6, "n": 1e-9, "p": 1e-12, "f": 1e-15}
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"


def _unit(text):
    text = str(text).strip().replace("μ", "u").replace("µ", "u").replace(" ", "")
    if text in {"a.u.", "au", "arb."}:
        return "a.u.", 1.0
    match = re.fullmatch(r"([munpf]?)(S|A/V|A|V)", text)
    if not match:
        raise ValueError(f"Unknown unit {text!r}. Use a stated SI unit or a.u.")
    prefix, base = match.groups()
    return ("S" if base == "A/V" else base), _PREFIX[prefix]


def _header_unit(key):
    for token in reversed(re.findall(r"\(([^()]*)\)|\[([^\[\]]*)\]", key)):
        try:
            return _unit("".join(token))
        except ValueError:
            pass
    return None


def _column_unit(column, override=None):
    found = _header_unit(column)
    if override is None:
        if found is None:
            raise ValueError(f"Missing unit in signal column {column!r}; specify signal_unit.")
        return found
    desired = _unit(override)
    if found is not None and desired != found:
        raise ValueError(f"signal_unit conflicts with the recorded column {column!r}.")
    return desired


def _header_value(headers, key, expected):
    if key not in headers:
        raise ValueError(f"Missing header key {key!r}.")
    match = re.fullmatch(rf"\s*({_NUMBER})\s*(.*?)\s*", headers[key])
    if match is None:
        raise ValueError(f"Cannot read {key!r} as a number: {headers[key]!r}.")
    number, suffix = match.groups()
    unit, factor = _unit(suffix) if suffix else (_header_unit(key) or (expected, 1.0))
    if unit != expected:
        raise ValueError(f"Expected {expected} in {key!r}, found {unit}.")
    return float(number) * factor


def _read_dat(path, encoding):
    if encoding:
        contents = path.read_text(encoding=encoding)
    else:
        data = path.read_bytes()
        try:
            contents = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            contents = data.decode("latin-1")
    lines = contents.splitlines()
    markers = [i for i, line in enumerate(lines) if line.strip() == "[DATA]"]
    if len(markers) != 1 or markers[0] + 2 >= len(lines):
        raise ValueError("Expected one Nanonis [DATA] block with a column header and data.")
    data_start = markers[0]
    headers = {}
    for line in lines[:data_start]:
        key, sep, value = line.partition("\t")
        if sep:
            key, value = key.strip(), value.strip()
            if key in headers and headers[key] != value:
                raise ValueError(f"Conflicting duplicate header {key!r}.")
            headers[key] = value
    columns = [name.strip() for name in lines[data_start + 1].split("\t")]
    values = np.genfromtxt(io.StringIO("\n".join(lines[data_start + 2:])), delimiter="\t",
                            comments=None, ndmin=2, loose=False)
    if values.shape[1] != len(columns) or len(values) < 2:
        raise ValueError("Spectroscopy block has inconsistent width or fewer than two bias samples.")
    return headers, columns, values


def _series(columns, values, name):
    if columns.count(name) != 1:
        raise ValueError(f"Expected one column named {name!r}; available: {columns}.")
    return values[:, columns.index(name)]


def _direction(values, name, minimum):
    if values.ndim != 1 or values.size < minimum or not np.isfinite(values).all():
        raise ValueError(f"{name} must be a finite 1-D array with at least {minimum} point(s).")
    diff = np.diff(values)
    if np.all(diff > 0):
        return slice(None)
    if np.all(diff < 0):
        return slice(None, None, -1)
    raise ValueError(f"{name} repeats or changes direction. Select one sweep/branch per panel.")


def _natural_key(path):
    return [int(piece) if piece.isdigit() else piece.casefold()
            for piece in re.split(r"(\d+)", str(path))]


def _manifest(path, folder):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"file", "gate_v"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path} requires CSV columns file,gate_v.")
        rows = list(reader)
    if not rows or any(not row["file"] for row in rows):
        raise ValueError(f"Empty manifest or missing filename in {path}.")
    files = [(folder / row["file"]).resolve() for row in rows]
    if len(files) != len(set(files)):
        raise ValueError(f"Duplicate spectra in {path}.")
    return files, [float(row["gate_v"]) for row in rows]


def _gate_source(spec, folder, base):
    choices = [key for key in ("gate_key", "manifest", "gate_range_v") if key in spec]
    if len(choices) != 1:
        raise ValueError("Specify exactly one of gate_key, manifest, or gate_range_v.")
    source = choices[0]
    if source == "manifest":
        files, gates = _manifest(base / spec["manifest"], folder)
        return source, files, gates
    files = sorted((p for p in folder.glob(spec.get("glob", "*.dat")) if p.is_file()),
                   key=_natural_key)
    if not files:
        raise ValueError(f"No matching spectroscopy files in {folder}.")
    if source == "gate_key":
        return source, files, []
    if spec.get("file_order") != "natural" or spec.get("expected_count") != len(files):
        raise ValueError("Linear gate assignment requires file_order='natural' and a matching "
                         "expected_count from the acquisition record.")
    start, end = spec["gate_range_v"]
    if len(files) == 1 and start != end:
        raise ValueError("One spectrum cannot span two different gate endpoints.")
    return source, files, np.linspace(start, end, len(files)).tolist()


def _per_gate(value, n, name):
    if value is None:
        return None
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        arr = np.full(n, arr.item())
    if arr.shape != (n,) or not np.isfinite(arr).all():
        raise ValueError(f"{name} requires a finite scalar or one value per acquisition row.")
    return arr


def _setpoint(spec, key, stored, n):
    if key in spec and stored is not None:
        raise ValueError(f"{key} already supplied by the file/header. Use only one source.")
    return _per_gate(spec.get(key, stored), n, key)


def _dat_panel(spec, folder, base, *, single_file=None):
    if single_file is None:
        source, files, gates = _gate_source(spec, folder, base)
    else:
        files = [single_file]
        source, gates = ("gate_key", []) if "gate_key" in spec else ("unspecified", [np.nan])
    bias_column = spec.get("bias_column", "Bias calc (V)")
    signal_column = spec.get("signal_column", "LI Demod 1 X (A)")
    current_column = spec.get("current_column", "Current (A)")
    bunit, bf = _column_unit(bias_column)
    if bunit != "V":
        raise ValueError("Bias column must carry units of voltage.")
    unit, sf = _column_unit(signal_column, spec.get("signal_unit"))
    divider = float(spec.get("bias_divider", 1.0))
    if not np.isfinite(divider) or divider <= 0:
        raise ValueError("bias_divider must be finite and positive.")
    values, currents, vset, iset, acquisition = [], [], [], [], []
    first_bias = None
    for path in files:
        try:
            headers, columns, block = _read_dat(path, spec.get("encoding"))
            bias = _series(columns, block, bias_column) * (bf / divider)
            order = _direction(bias, "bias_v", 2)
            bias = bias[order]
            if first_bias is None:
                first_bias = bias
            if (bias.shape != first_bias.shape
                    or not np.allclose(bias, first_bias, rtol=1e-9, atol=1e-12)):
                raise ValueError("Bias grid differs between spectra; split sweeps or explicitly "
                                 "resample their common measured overlap before loading.")
            values.append(_series(columns, block, signal_column)[order] * sf)
            if current_column is not None and (current_column in columns or "current_column" in spec):
                cunit, cf = _column_unit(current_column)
                if cunit != "A":
                    raise ValueError("The DC current column must have current units.")
                if current_column == signal_column:
                    raise ValueError("DC current and lock-in signal must be distinct columns.")
                currents.append(_series(columns, block, current_column)[order] * cf)
            if source == "gate_key":
                gates.append(_header_value(headers, spec["gate_key"], "V"))
            if "vset_key" in spec:
                vset.append(_header_value(headers, spec["vset_key"], "V") / divider)
            if "iset_key" in spec:
                iset.append(_header_value(headers, spec["iset_key"], "A"))
            retained = {k: v for k, v in headers.items()
                        if any(s in k.lower() for s in ("lock-in", "lock in", "lockin", "setpoint",
                                                         "sweep start", "sweep end", "bias>bias"))}
            acquisition.append({"file": str(path), "bias_descending": order.step == -1,
                                "recorded_headers": retained})
        except (ValueError, OSError) as error:
            raise ValueError(f"{path}: {error}") from error
    if currents and len(currents) != len(files):
        raise ValueError("DC current exists for only part of the sweep. Set current_column to null "
                         "to intentionally load raw signals only.")
    return Panel(first_bias, np.array(gates), np.array(values), unit,
                 np.array(currents) if currents else None,
                 _setpoint(spec, "vset_v", vset or None, len(files)),
                 _setpoint(spec, "iset_a", iset or None, len(files)),
                 {"gate_source": source, "bias_column": bias_column, "signal_column": signal_column,
                  "current_column": current_column if currents else None, "bias_divider": divider,
                  "acquisition_order": acquisition})


def _select_npz_point(signal, current, pixel):
    """Return a single row from a point export or a (y, x, bias) spectral grid."""
    if pixel is None:
        if signal.ndim == 3:
            raise ValueError("For a spectral grid, select a pixel with zero-based pixel_yx: [y, x].")
    else:
        if (not isinstance(pixel, (list, tuple)) or len(pixel) != 2
                or any(type(i) is not int or i < 0 for i in pixel)):
            raise ValueError("pixel_yx must be two nonnegative integer indices, [y, x].")
        y, x = pixel
        if signal.ndim != 3 or y >= signal.shape[0] or x >= signal.shape[1]:
            raise ValueError(f"Pixel {pixel} outside spectral grid with shape {signal.shape}; expected (y, x, bias).")
        if current is not None and current.ndim == 3:
            if current.shape != signal.shape:
                raise ValueError("current_a spectral grid shape must match the signal grid.")
            current = current[y, x]
        signal = signal[y, x]
    signal = np.atleast_2d(signal)
    if signal.ndim != 2 or signal.shape[0] != 1:
        raise ValueError("Expected a one-dimensional point spectrum, one signal row, or a selected grid pixel.")
    return signal, None if current is None else np.atleast_2d(current)


def _npz_panel(spec, path, *, single_spectrum=False):
    text_keys = {"gate_key", "manifest", "gate_range_v", "file_order", "expected_count", "glob",
                 "bias_column", "signal_column", "signal_unit", "current_column",
                 "vset_key", "iset_key", "encoding", "bias_divider"}
    if text_keys.intersection(spec):
        raise ValueError(f"Options for text files in NPZ panel: {sorted(text_keys.intersection(spec))}.")
    with np.load(path, allow_pickle=False) as archive:
        if "bias_v" not in archive or (not single_spectrum and "gate_v" not in archive):
            raise ValueError("NPZ requires bias_v and gate_v axes in V.")
        bias = np.asarray(archive["bias_v"], dtype=float)
        gates = np.asarray(archive.get("gate_v", [np.nan]), dtype=float)
        source = {"gate_source": "NPZ gate_v" if "gate_v" in archive else "unspecified"}
        source_keys = {"didv_s", "signal"}.intersection(archive.files)
        if len(source_keys) != 1:
            raise ValueError("NPZ needs exactly one of didv_s or signal (with scalar text unit).")
        if "didv_s" in source_keys:
            unit, factor = "S", 1.0
            if "unit" in archive and _unit(archive["unit"].item()) != ("S", 1.0):
                raise ValueError("NPZ unit contradicts didv_s.")
            signal = archive["didv_s"]
        else:
            if "unit" not in archive:
                raise ValueError("Missing scalar text unit for NPZ signal.")
            unit, factor = _unit(archive["unit"].item())
            signal = archive["signal"]
        current = archive.get("current_a")
        stored_setpoints = {key: archive.get(key) for key in ("vset_v", "iset_a")}
        if single_spectrum:
            gates = np.atleast_1d(gates)
            if gates.shape != (1,):
                raise ValueError("A point spectrum or a spectral grid must have at most one acquisition gate.")
            pixel = spec.get("pixel_yx")
            source.update(signal_shape_in_file=list(signal.shape), pixel_yx=pixel)
            signal, current = _select_npz_point(signal, current, pixel)
            for key, value in stored_setpoints.items():
                if pixel is not None and value is not None and value.ndim == 2:
                    if list(value.shape) != source["signal_shape_in_file"][:2]:
                        raise ValueError(f"{key} map dimensions must match the spectral grid.")
                    stored_setpoints[key] = value[tuple(pixel)]
        vset = _setpoint(spec, "vset_v", stored_setpoints["vset_v"], gates.size)
        iset = _setpoint(spec, "iset_a", stored_setpoints["iset_a"], gates.size)
        # Cast and convert only the selected point when the archive holds a spectral grid.
        signal = np.asarray(signal, dtype=float)
        if factor != 1:
            signal = signal * factor
        if current is not None:
            current = np.asarray(current, dtype=float)
    source["signal_key"] = next(iter(source_keys))
    return Panel(bias, gates, signal, unit, current, vset, iset,
                 source)


def load_panel(spec, base_dir=Path("."), *, single_spectrum=False):
    """Read one panel spec. Setpoints in config/NPZ are at the junction, in SI."""
    valid_keys = {
        "path", "glob", "encoding", "bias_column", "signal_column", "current_column",
        "signal_unit", "bias_divider", "gate_key", "manifest", "gate_range_v",
        "file_order", "expected_count", "vset_v", "iset_a", "vset_key", "iset_key",
        "gain_s_per_signal_unit", "calibration_note", "acquisition",
        "reference_conductance_s", "reference_note",
    }
    if single_spectrum:
        valid_keys.update({"gate_v", "pixel_yx"})
    unknown_keys = set(spec).difference(valid_keys)
    if unknown_keys:
        raise ValueError(f"Unrecognized input settings: {sorted(unknown_keys)}. "
                         "Store descriptive metadata under acquisition.")
    if "acquisition" in spec and not isinstance(spec["acquisition"], dict):
        raise ValueError("acquisition must be an object of descriptive metadata.")
    base = Path(base_dir)
    path = (base / spec["path"]).resolve()
    if single_spectrum and {"gate_range_v", "expected_count", "file_order", "manifest", "glob"}.intersection(spec):
        raise ValueError("Select a point spectrum by its file path; a gate series is not required.")
    if single_spectrum and path.is_file() and path.suffix.lower() == ".dat":
        if "pixel_yx" in spec:
            raise ValueError("pixel_yx selects a pixel in a three-dimensional NPZ spectral grid.")
        panel = _dat_panel(spec, path.parent, base, single_file=path)
    elif path.is_dir() and not single_spectrum:
        panel = _dat_panel(spec, path, base)
    elif path.is_file() and path.suffix.lower() == ".npz":
        panel = _npz_panel(spec, path, single_spectrum=single_spectrum)
    else:
        if single_spectrum:
            raise ValueError(f"Expected an exported .dat spectrum, point NPZ, or spectral grid NPZ, got {path}.")
        raise ValueError(f"Expected a Nanonis directory or .npz file, got {path}.")
    bx = _direction(panel.bias_v, "bias_v", 2)
    if single_spectrum and "gate_v" in spec:
        named_gate = float(spec["gate_v"])
        if not np.isfinite(named_gate):
            raise ValueError("Explicit reference gate_v must be finite.")
        if np.isnan(panel.gate_v[0]):
            panel.gate_v = np.array([named_gate])
            panel.provenance["gate_source"] = "reference settings"
        elif not np.isclose(panel.gate_v[0], named_gate, rtol=0, atol=1e-6):
            raise ValueError("Explicit reference gate_v conflicts with the acquisition gate in its own file.")
    unknown_gate = single_spectrum and panel.gate_v.shape == (1,) and np.isnan(panel.gate_v[0])
    gy = slice(None) if unknown_gate else _direction(panel.gate_v, "gate_v", 1)
    shape = (panel.gate_v.size, panel.bias_v.size)
    if panel.signal.shape != shape or (panel.current_a is not None and panel.current_a.shape != shape):
        raise ValueError(f"Signal and DC current must have shape (gate, bias) = {shape}.")
    # An empty reference pixel can be reported and skipped if other points are usable.
    if not single_spectrum and not np.isfinite(panel.signal).any():
        raise ValueError(f"No finite signal in {path}.")
    panel.provenance.update({"path": str(path), "acquired_gate_v": [None] if unknown_gate else panel.gate_v.tolist(),
                             "acquired_unit_si": panel.unit, "gate_rows_reversed": gy.step == -1,
                             "bias_axis_reversed_after_load": bx.step == -1})
    panel.bias_v, panel.gate_v = panel.bias_v[bx], panel.gate_v[gy]
    panel.signal = panel.signal[gy, bx].copy()
    panel.signal[~np.isfinite(panel.signal)] = np.nan
    if panel.current_a is not None:
        panel.current_a = panel.current_a[gy, bx].copy()
        panel.current_a[~np.isfinite(panel.current_a)] = np.nan
    if panel.vset_v is not None:
        panel.vset_v = panel.vset_v[gy]
    if panel.iset_a is not None:
        panel.iset_a = panel.iset_a[gy]
    if "gain_s_per_signal_unit" in spec:
        if panel.unit == "S":
            raise ValueError("Signal is already in S. Applying a second conductance gain is invalid.")
        gain = _per_gate(spec["gain_s_per_signal_unit"], panel.gate_v.size, "gain_s_per_signal_unit")
        note = spec.get("calibration_note")
        if gain is None or np.any(gain == 0) or not isinstance(note, str) or not note.strip():
            raise ValueError("Gain must be finite and nonzero. Supply calibration_note documenting "
                             "the AC amplitude, phase/sign and instrument scaling.")
        panel.signal = panel.signal * gain[gy, None]
        panel.unit = "S"
        panel.provenance.update({"gain_s_per_signal_unit_acquisition_order": gain.tolist(),
                                 "calibration_note": note})
    if "reference_conductance_s" in spec or "reference_note" in spec:
        key = "reference_conductance_s"
        reference = _per_gate(spec.get(key), panel.gate_v.size, key)
        note = spec.get("reference_note")
        if reference is None or np.any(reference <= 0):
            raise ValueError("reference_conductance_s needs a positive measured conductance in "
                             "siemens for each gate, or one shared value.")
        if not isinstance(note, str) or not note.strip():
            raise ValueError("reference_note must describe the independent reference acquisition "
                             "and how its comparability was checked.")
        panel.reference_conductance_s = reference[gy]
        panel.provenance["reference"] = {"gate_v": [None] if unknown_gate else panel.gate_v.tolist(),
                                         key: panel.reference_conductance_s.tolist(),
                                         "reference_note": note.strip()}
    panel.provenance["output_unit"] = panel.unit
    panel.provenance["iset_a"] = panel.iset_a.tolist() if panel.iset_a is not None else None
    panel.provenance["vset_v"] = panel.vset_v.tolist() if panel.vset_v is not None else None
    return panel


def get_quantity(panel, mode, *, zero_guard_v=None, current_floor_a=None):
    """Return a fresh gate-by-bias array, plus '1' for ratios or the raw SI unit."""
    if mode == "raw":
        return panel.signal.copy(), panel.unit
    if mode not in {"setpoint", "feenstra", "reference"}:
        raise ValueError(f"Unknown quantity {mode!r}; choose raw, setpoint, feenstra, or reference.")
    if panel.unit != "S":
        raise ValueError(f"{mode} needs calibrated dI/dV in S; the signal is {panel.unit}.")
    if mode == "reference":
        if panel.reference_conductance_s is None:
            raise ValueError("Reference normalization requires reference_conductance_s and "
                             "reference_note in each panel's settings.")
        return panel.signal / panel.reference_conductance_s[:, None], "1"
    if mode == "setpoint":
        if panel.vset_v is None or panel.iset_a is None:
            raise ValueError("Setpoint normalization requires the actual vset_v and iset_a.")
        if np.any(panel.vset_v == 0) or np.any(panel.iset_a == 0):
            raise ValueError("Setpoint current and bias must both be nonzero.")
        return panel.signal * np.abs(panel.vset_v / panel.iset_a)[:, None], "1"
    if panel.current_a is None or not panel.bias_v[0] <= 0 <= panel.bias_v[-1]:
        raise ValueError("Feenstra normalization requires measured DC current and bias spanning zero.")
    if current_floor_a is None or not np.isfinite(current_floor_a) or current_floor_a <= 0:
        raise ValueError("Provide a positive current_floor_a (experimental noise threshold, in A).")
    bias = panel.bias_v
    guard = float(np.median(np.diff(bias))) if zero_guard_v is None else float(zero_guard_v)
    if not np.isfinite(guard) or guard < 0:
        raise ValueError("zero_guard_v must be finite and nonnegative.")
    hi = int(np.searchsorted(bias, 0.0))
    if bias[hi] == 0.0:
        i0 = panel.current_a[:, hi]
        zero_policy = "sample at zero"
    else:
        lo = hi - 1
        if bias[hi] - bias[lo] > 2.5 * np.median(np.diff(bias)):
            raise ValueError("Bias gap around zero exceeds 2.5 median sample spacings. "
                             "A near-zero I0 cannot be inferred reliably.")
        weight = -bias[lo] / (bias[hi] - bias[lo])
        i0 = (1 - weight) * panel.current_a[:, lo] + weight * panel.current_a[:, hi]
        zero_policy = "linear interpolation between adjacent samples straddling zero"
    corrected = panel.current_a - i0[:, None]
    valid = ((np.abs(bias) > guard) & np.isfinite(corrected)
             & (np.abs(corrected) > current_floor_a) & np.isfinite(panel.signal))
    normalized = np.full_like(panel.signal, np.nan)
    np.divide(panel.signal * bias, corrected, out=normalized, where=valid)
    if not np.isfinite(normalized).any():
        raise ValueError("No valid points survive Feenstra normalization; check current and guards.")
    panel.provenance["feenstra"] = {
        "zero_guard_v": guard, "current_floor_a": float(current_floor_a), "i0_method": zero_policy,
        "rows_missing_i0": np.flatnonzero(~np.isfinite(i0)).tolist(),
        "valid_fraction": float(np.isfinite(normalized).mean()),
    }
    return normalized, "1"
