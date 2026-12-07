"""Scale a gate map using matched spectra or user-assigned reference features."""
from dataclasses import dataclass
from glob import escape
from pathlib import Path

import numpy as np

from gate_io import load_panel


@dataclass
class AnchorTrace:
    gate_v: float
    map_gate_v: float
    ref_bias_mv: np.ndarray
    ref_signal: np.ndarray
    map_bias_mv: np.ndarray
    map_signal: np.ndarray
    residual_bias_mv: np.ndarray
    residual_signal: np.ndarray


@dataclass
class AnchorFit:
    factor: float
    unit: str
    diagnostics: dict
    traces: list


def _windows(value, name):
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list of [low, high] intervals in mV.")
    out = []
    for pair in value:
        pair = np.asarray(pair, dtype=float)
        if pair.shape != (2,) or not np.isfinite(pair).all() or pair[0] >= pair[1]:
            raise ValueError(f"Invalid interval in {name}; supply finite low < high in mV.")
        out.append(pair.tolist())
    return out


def _measured_files(panel):
    names = [panel.provenance["path"]]
    names.extend(row["file"] for row in panel.provenance.get("acquisition_order", []))
    return {Path(name).resolve() for name in names}


def _single_spectrum(settings, base, tol):
    if not isinstance(settings, dict) or not isinstance(settings.get("path"), str):
        raise ValueError("Each anchor in spectra requires the path of one .dat or one-row NPZ.")
    settings = dict(settings)
    path = (base / settings["path"]).resolve()
    if not path.is_file() or path.suffix.lower() not in {".dat", ".npz"}:
        raise ValueError(f"Anchor path must identify an existing .dat or one-row NPZ: {path}.")
    named_gate = settings.pop("gate_v", None)
    if named_gate is not None:
        named_gate = float(named_gate)
        if not np.isfinite(named_gate):
            raise ValueError(f"{path}: gate_v must be finite.")
    if {"manifest", "glob", "gate_range_v", "file_order", "expected_count"}.intersection(settings):
        raise ValueError(f"{path}: select one file for each anchor and specify its measured gate.")
    if path.suffix.lower() == ".dat":
        settings.update(path=str(path.parent), glob=escape(path.name))
        if "gate_key" not in settings:
            if named_gate is None:
                raise ValueError(f"{path}: provide the anchor gate_v or its gate_key header.")
            settings.update(gate_range_v=[named_gate, named_gate], file_order="natural", expected_count=1)
    spectrum = load_panel(settings, base)
    if len(spectrum.gate_v) != 1:
        raise ValueError(f"{path}: expected one anchor spectrum, found {len(spectrum.gate_v)} gates.")
    if named_gate is not None and abs(named_gate - spectrum.gate_v[0]) > tol:
        raise ValueError(f"{path}: explicit gate_v conflicts with the gate measured in the spectrum.")
    return path, spectrum


def _gate_index(gates, target, tol):
    distances = np.abs(gates - target)
    row = int(np.argmin(distances))
    if distances[row] > tol:
        raise ValueError(f"Anchor gate {target:g} V does not match a measured map gate "
                         f"within {tol:g} V. Nearest is {gates[row]:g} V.")
    ties = np.isclose(distances, distances[row], rtol=1e-12, atol=1e-12)
    if np.count_nonzero(ties) != 1:
        raise ValueError(f"Ambiguous nearest map gate for anchor {target:g} V.")
    return row


def _interpolated(points, axis, y, gap):
    # Preserve exact measured values and only interpolate between adjacent finite samples.
    right = np.searchsorted(axis, points)
    lo = np.clip(right - 1, 0, len(axis) - 1)
    hi = np.clip(right, 0, len(axis) - 1)
    close_left = np.isclose(points, axis[lo], rtol=1e-12, atol=1e-10)
    close_right = np.isclose(points, axis[hi], rtol=1e-12, atol=1e-10)
    exact = close_left | close_right
    idx = np.where(close_right, hi, lo)
    low = np.where(exact, axis[idx], axis[lo])
    high = np.where(exact, axis[idx], axis[hi])
    allowed = (~exact & (right > 0) & (right < len(axis))
               & (high - low <= gap) & np.isfinite(y[lo]) & np.isfinite(y[hi]))
    result = np.full(points.shape, np.nan)
    result[exact] = y[idx[exact]]
    delta = (points[allowed] - low[allowed]) / (high[allowed] - low[allowed])
    result[allowed] = y[lo[allowed]] + delta * (y[hi[allowed]] - y[lo[allowed]])
    return result, low, high


def _matched(map_x, map_y, ref_x, ref_y, max_gap):
    map_coarser = np.median(np.diff(map_x)) >= np.median(np.diff(ref_x))
    native, other = (map_x, ref_x) if map_coarser else (ref_x, map_x)
    gap = float(max_gap if max_gap is not None else 3 * np.median(np.diff(other)))
    target = ref_y if map_coarser else map_y
    interp, low, high = _interpolated(native, other, target, gap)
    map_values, ref_values = (map_y, interp) if map_coarser else (interp, ref_y)
    return dict(x=native, m=map_values, s=ref_values, low=low, high=high,
                finite=np.isfinite(map_values) & np.isfinite(ref_values),
                grid="map" if map_coarser else "reference", max_gap=gap)


def _in_window(pair, window):
    # Keep both interpolation supports inside the window, including at hold-out boundaries.
    low, high = window
    return (pair["finite"] & (pair["x"] >= low - 1e-10) & (pair["x"] <= high + 1e-10)
            & (pair["low"] >= low - 1e-10) & (pair["high"] <= high + 1e-10))


def _moments(m, s):
    cross = float(np.mean(m * s))
    power = float(np.mean(m * m))
    if not np.isfinite(cross) or not np.isfinite(power) or min(power, cross) <= 0:
        raise ValueError("Fit data do not support a positive multiplicative scale; "
                         "check signal strength, offsets, lock-in phase and overlap.")
    return cross, power


def _window_summary(pair, mask, interval, factor):
    x, m, s = (pair[k][mask] for k in ("x", "m", "s"))
    residual = factor * m - s
    rmse = float(np.sqrt(np.mean(residual**2)))
    rms_ref = float(np.sqrt(np.mean(s*s)))
    im, ir = int(np.argmax(factor*m)), int(np.argmax(s))
    return {"window_mv": interval, "n": int(len(x)), "measured_range_mv": [float(x[0]), float(x[-1])],
            "rmse_in_reference_units": rmse, "relative_rmse": rmse/rms_ref if rms_ref else None,
            "mean_residual_in_reference_units": float(np.mean(residual)),
            "reference_max": float(s[ir]), "reference_max_bias_mv": float(x[ir]),
            "scaled_map_max": float(factor*m[im]), "scaled_map_max_bias_mv": float(x[im]),
            "scaled_to_reference_max_ratio": float(factor*m[im]/s[ir]) if s[ir] > 0 else None}


def fit_anchor_scale(panel, spec, base_dir=Path(".")):
    """Fit one positive multiplier to one panel using its own independent spectra."""
    keys = {"spectra", "fit_windows_mv", "check_windows_mv", "conditions_note",
            "gate_tolerance_v", "max_interp_gap_mv"}
    if not isinstance(spec, dict) or set(spec).difference(keys):
        raise ValueError(f"anchor_calibration must be an object with supported keys: {sorted(keys)}.")
    settings_list = spec.get("spectra")
    note = spec.get("conditions_note")
    if not isinstance(settings_list, list) or not settings_list:
        raise ValueError("anchor_calibration.spectra must identify at least one independent spectrum.")
    if not isinstance(note, str) or not note.strip():
        raise ValueError("conditions_note must document the common acquisition conditions of the anchors.")
    fits = _windows(spec.get("fit_windows_mv"), "fit_windows_mv")
    checks = _windows(spec.get("check_windows_mv", []), "check_windows_mv")
    if not fits:
        raise ValueError("Select one or more fit_windows_mv for the paired spectra.")
    ordered = sorted(fits + checks)
    if any(low <= previous[1] for previous, (low, _) in zip(ordered, ordered[1:])):
        raise ValueError("Fit and held-out windows must be disjoint including their endpoints.")
    tol = float(spec.get("gate_tolerance_v", 1e-6))
    max_gap = spec.get("max_interp_gap_mv")
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("gate_tolerance_v must be finite and nonnegative.")
    if max_gap is not None:
        max_gap = float(max_gap)
        if not np.isfinite(max_gap) or max_gap <= 0:
            raise ValueError("max_interp_gap_mv must be finite and positive.")
    seen = _measured_files(panel)
    map_x = panel.bias_v * 1000
    traces, comparisons, summaries, moments = [], [], [], []
    unit = None
    for settings in settings_list:
        path, anchor = _single_spectrum(settings, Path(base_dir), tol)
        if path in seen:
            raise ValueError(f"{path}: use an independent spectrum, not a map input or duplicate anchor.")
        seen.add(path)
        if unit is not None and anchor.unit != unit:
            raise ValueError("All anchors for one panel must share the same reference unit.")
        unit = anchor.unit
        gate = float(anchor.gate_v[0])
        row = _gate_index(panel.gate_v, gate, tol)
        ref_x, ref_y, map_y = anchor.bias_v * 1000, anchor.signal[0], panel.signal[row]
        pair = _matched(map_x, map_y, ref_x, ref_y, max_gap)
        masks = [_in_window(pair, w) for w in fits+checks]
        for interval, mask in zip(fits+checks, masks):
            if mask.sum() < 2:
                raise ValueError(f"{path}: window {interval} mV has fewer than two independent "
                                 "paired bias samples supported within the measured overlap.")
        used = np.logical_or.reduce(masks[:len(fits)])
        cross, power = _moments(pair["m"][used], pair["s"][used])
        moments.append((cross, power))
        comparisons.append((pair, masks))
        traces.append(AnchorTrace(gate, float(panel.gate_v[row]), ref_x, ref_y, map_x, map_y,
                                  pair["x"], np.full_like(pair["x"], np.nan)))
        summaries.append({"reference_path": str(path), "reference_source": anchor.provenance,
                          "reference_settings": settings, "reference_gate_v": gate,
                          "map_gate_v": float(panel.gate_v[row]), "gate_offset_v": float(panel.gate_v[row]-gate),
                          "map_row": row, "per_anchor_factor": cross / power, "fit_sample_count": int(used.sum()),
                          "comparison_grid": pair["grid"], "max_interpolated_gap_mv": pair["max_gap"]})
    cross, power = np.sum(moments, axis=0)
    factor = float(cross / power)
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("A finite positive panel multiplier could not be estimated.")
    for summary, trace, (pair, masks) in zip(summaries, traces, comparisons):
        trace.residual_signal[:] = factor*pair["m"] - pair["s"]
        window_stats = [_window_summary(pair, mask, interval, factor)
                        for mask, interval in zip(masks, fits+checks)]
        summary.update(fit_windows=window_stats[:len(fits)], check_windows=window_stats[len(fits):],
                       factor_relative_to_global=summary["per_anchor_factor"]/factor,
                       residual_bias_mv=pair["x"].tolist(),
                       residual_in_reference_units=[float(x) if np.isfinite(x) else None
                                                    for x in trace.residual_signal])
    map_gates = sorted({trace.map_gate_v for trace in traces})
    diagnostics = {"factor": factor, "map_unit": panel.unit, "reference_unit": unit,
                   "factor_unit": "1" if unit == panel.unit else f"{unit} per {panel.unit}",
                   "conditions_note": note.strip(), "fit_windows_mv": fits, "check_windows_mv": checks,
                   "gate_tolerance_v": tol, "anchored_map_gates_v": map_gates,
                   "n_anchored_gates": len(map_gates), "n_map_gates": int(panel.gate_v.size),
                   "unanchored_map_gates_v": [float(g) for g in panel.gate_v if g not in map_gates],
                   "one_factor_across_all_map_gates": True, "anchors": summaries,
                   "model": "reference = factor * map; zero intercept, mean squared error per anchor, "
                            "unweighted bias samples on the coarser native grid; no extrapolation",
                   "residual_definition": "factor * map - reference",
                   "peak_definition": "largest paired-grid sample within each interval; no baseline subtraction",
                   "validation": "Inspect residuals, held-out windows and per-anchor factors; "
                                 "agreement at measured gates does not verify other gates."}
    return AnchorFit(factor, unit, diagnostics, traces)


class _UndefinedFeature(ValueError):
    """No measurable positive amplitude for this particular reference assignment."""


def _native_samples(axis, window):
    if window is None:
        return np.ones(axis.size, dtype=bool)
    lo, hi = window
    tolerance = 8 * np.finfo(float).eps * max(1.0, abs(lo), abs(hi))
    return (axis >= lo - tolerance) & (axis <= hi + tolerance)


def _feature_window(window, key):
    if window is None:
        return None
    return _windows([window], key)[0]


def _peak_feature(axis, values, window, background_window):
    window = [float(axis[0]), float(axis[-1])] if window is None else window
    finite = np.isfinite(values)
    sample = np.flatnonzero(finite & _native_samples(axis, window))
    if not sample.size:
        raise _UndefinedFeature(f"Peak window {window} mV contains no finite measured samples.")
    baseline, background_range, count = 0.0, None, 0
    if background_window is not None:
        background_rows = np.flatnonzero(finite & _native_samples(axis, background_window))
        if not background_rows.size:
            raise _UndefinedFeature(f"Background window {background_window} mV contains no finite measured samples.")
        baseline = float(np.median(values[background_rows]))
        background_range = axis[background_rows[[0, -1]]].tolist()
        count = int(background_rows.size)
    peak = sample[int(np.argmax(values[sample]))]
    height = float(values[peak] - baseline)
    if not np.isfinite(height) or height <= 0:
        raise _UndefinedFeature(f"Peak height in {window} mV must be positive for multiplicative display scaling "
                                f"(maximum {values[peak]:g}, background {baseline:g}).")
    return {"height": height, "peak_value": float(values[peak]), "peak_bias_mv": float(axis[peak]),
            "window_mv": window, "sampled_range_mv": axis[sample[[0, -1]]].tolist(), "n": int(sample.size),
            "background": baseline, "background_window_mv": background_window,
            "background_sampled_range_mv": background_range, "background_n": count}


def _contrast_map_row(gates, requested_gate, ref_gate, visible_range):
    if requested_gate is not None:
        target = float(requested_gate)
        if not np.isfinite(target):
            raise ValueError("map_gate_v must be finite.")
        rows = np.arange(gates.size)
        policy = "nearest to explicitly requested map gate"
    else:
        rows = np.flatnonzero(_native_samples(gates, visible_range))
        if not rows.size:
            raise ValueError("No measured map gate in the displayed gate range.")
        low, high = gates[rows[[0, -1]]]
        if ref_gate is not None and low <= ref_gate <= high:
            target, policy = ref_gate, "nearest visible gate to reference acquisition gate"
        else:
            target, policy = (low + high) / 2, "nearest to midpoint of visible measured gate range"
    distance = np.abs(gates[rows] - target)
    tolerance = 8 * np.finfo(float).eps * max(1.0, abs(target), float(np.min(distance)))
    # Gate coordinates were sorted by the loader; ties go to the lower gate.
    nearest = np.flatnonzero(distance <= distance.min() + tolerance)[0]
    return int(rows[nearest]), float(target), policy


def fit_contrast_scale(panel, spec, base_dir=Path("."), *, bias_range_mv=None, gate_range_v=None):
    """Choose a display multiplier from native peak heights in unrelated spectra."""
    allowed = {"spectra", "note"}
    if not isinstance(spec, dict) or set(spec).difference(allowed):
        raise ValueError("display_contrast must contain spectra and optionally a note.")
    assignments = spec.get("spectra")
    if not isinstance(assignments, list) or not assignments:
        raise ValueError("display_contrast.spectra must name at least one reference.")
    note = spec.get("note", "")
    if not isinstance(note, str):
        raise ValueError("display_contrast.note must be text.")
    keys = {"map_gate_v", "map_window_mv", "reference_window_mv",
            "map_background_window_mv", "reference_background_window_mv"}
    map_bias = panel.bias_v * 1000
    unit = None
    used, unused = [], []
    for assignment in assignments:
        if not isinstance(assignment, dict) or not isinstance(assignment.get("path"), str):
            raise ValueError("Each display reference needs a file path.")
        loader = {k: v for k, v in assignment.items() if k not in keys}
        ref = load_panel(loader, base_dir, single_spectrum=True)
        if unit is not None and ref.unit != unit:
            raise ValueError("Display references for one panel must share a comparable signal unit.")
        unit = ref.unit
        ref_gate = None if np.isnan(ref.gate_v[0]) else float(ref.gate_v[0])
        row, target, policy = _contrast_map_row(panel.gate_v, assignment.get("map_gate_v"),
                                                ref_gate, gate_range_v)
        windows = {k: _feature_window(assignment.get(k), k) for k in keys if k.endswith("_mv")}
        map_window = windows["map_window_mv"] or (list(bias_range_mv) if bias_range_mv is not None else None)
        record = {"reference_path": ref.provenance["path"], "pixel_yx": loader.get("pixel_yx"),
                  "reference_settings": assignment, "reference_source": ref.provenance,
                  "reference_gate_v": ref_gate, "map_row": row, "map_gate_v": float(panel.gate_v[row]),
                  "map_gate_target_v": target, "map_gate_selection": policy,
                  "reference_window_selection": "explicit" if windows["reference_window_mv"] else "native bias range",
                  "map_window_selection": "explicit" if windows["map_window_mv"] else "displayed bias range"}
        try:
            map_feature = _peak_feature(map_bias, panel.signal[row], map_window,
                                        windows["map_background_window_mv"])
            ref_feature = _peak_feature(ref.bias_v * 1000, ref.signal[0], windows["reference_window_mv"],
                                        windows["reference_background_window_mv"])
            ratio = ref_feature["height"] / map_feature["height"]
            if not np.isfinite(ratio) or ratio <= 0:
                raise _UndefinedFeature("The reference-to-map feature ratio must be finite and positive.")
        except _UndefinedFeature as error:
            record["reason"] = str(error)
            unused.append(record)
            continue
        record.update(reference_feature=ref_feature, map_feature=map_feature, per_reference_factor=ratio)
        used.append(record)
    if not used:
        reasons = "; ".join(f"{r['reference_path']}: {r['reason']}" for r in unused)
        raise ValueError(f"No positive reference/map feature pair defines a display multiplier. {reasons}")
    factor = float(np.median([r["per_reference_factor"] for r in used]))
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("The median reference-to-map multiplier must be finite and positive.")
    for record in used:
        scaled = factor * record["map_feature"]["height"]
        record["scaled_map_height_in_reference_units"] = scaled
        record["scaled_height_over_reference_height"] = scaled / record["reference_feature"]["height"]
    diagnostics = {"factor": factor, "reference_unit": unit, "map_unit": panel.unit,
                   "factor_unit": "1" if unit == panel.unit else f"{unit} per {panel.unit}",
                   "n_references": len(used), "n_requested": len(assignments), "references": used,
                   "unused_references": unused, "note": note.strip(),
                   "method": "median of positive reference-to-map native peak height ratios",
                   "background_method": "optional per-window median, used only to measure the feature height",
                   "scope": "one display multiplier for the whole panel; user-assigned reference contrast"}
    return AnchorFit(factor, unit, diagnostics, [])
