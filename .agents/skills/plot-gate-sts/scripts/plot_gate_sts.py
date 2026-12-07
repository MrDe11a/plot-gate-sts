#!/usr/bin/env python3
"""Render one gate-STS map or a registered pair. Run with --help for the CLI."""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import Normalize

from gate_io import get_quantity, load_panel


DISPLAY = {"S": (1e9, "nS"), "A": (1e12, "pA"), "V": (1e3, "mV"),
           "a.u.": (1.0, "a.u."), "1": (1.0, "1")}
COLORS = ["#205676", "#ae552d"]


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("inputs", metavar="INPUT", nargs="+", help="One or two NPZ files or .dat directories")
    p.add_argument("--output", required=True, type=Path, help="Output directory")
    p.add_argument("--settings-a", type=Path, help="Panel A loader options, JSON object")
    p.add_argument("--settings-b", type=Path, help="Panel B loader options, JSON object")
    p.add_argument("--label", action="append", help="Panel title; repeat in input order")
    p.add_argument("--quantity", choices=["raw", "setpoint", "feenstra", "reference", "anchored", "contrast"], default="raw",
                   help="reference divides by a reference conductance; anchored fits independent common-condition spectra; contrast uses external feature heights in display_contrast to set a relative display scale.")
    p.add_argument("--scale", choices=["shared", "shared-signal", "independent"],
                   help="Pair: shared for calibrated conductance/ratios; shared-signal for equivalent detector readouts; independent otherwise.")
    p.add_argument("--limits", type=float, nargs=2, metavar=("LOW", "HIGH"),
                   help="Color limits in displayed units; use with shared or single maps")
    p.add_argument("--vmin", type=float, help="Override only the lower percentile limit, in displayed units")
    p.add_argument("--vmax", type=float, help="Override only the upper percentile limit, in displayed units")
    p.add_argument("--percentiles", type=float, nargs=2, default=[0., 100.], metavar=("LOW", "HIGH"),
                   help="Limits from finite displayed pixels, pooled for a shared scale")
    p.add_argument("--bias-range", type=float, nargs=2, metavar=("MIN_MV", "MAX_MV"))
    p.add_argument("--gate-range", type=float, nargs=2, metavar=("MIN_V", "MAX_V"))
    p.add_argument("--map-step", type=int, default=1, help="Show every Nth gate row within the selected range")
    p.add_argument("--map-start", type=int, default=0, help="First map row within the selected range, zero indexed")
    p.add_argument("--sigma-bias", type=float, default=0., help="Gaussian sigma in bias samples, maps/cuts/waterfalls")
    p.add_argument("--sigma-gate", type=float, default=0., help="Gaussian sigma in gate samples, maps/cuts only")
    p.add_argument("--zero-guard-mv", type=float, help="Feenstra guard around zero bias; default one median bias spacing")
    p.add_argument("--current-floor-pa", type=float, help="Feenstra floor on |I−I0| in pA, based on current noise")
    p.add_argument("--cut-mv", type=float, nargs="+", help="Gate traces at nearest measured bias, in mV")
    p.add_argument("--cut-gate-v", type=float, nargs="+", help="Unshifted spectra at nearest measured gate; overlay for shared scale")
    p.add_argument("--waterfall", action="store_true", help="Also plot offset raw spectra")
    p.add_argument("--waterfall-step", type=int, default=1)
    p.add_argument("--waterfall-gate-range", type=float, nargs=2, metavar=("MIN_V", "MAX_V"),
                   help="Override map gate range for waterfall")
    p.add_argument("--shift", type=float, help="Vertical offset in displayed RAW units per selected waterfall trace")
    p.add_argument("--highlight", type=float, nargs=2, metavar=("MIN_V", "MAX_V"), help="Waterfall gate interval")
    p.add_argument("--font", default="Arial")
    p.add_argument("--strict-font", action="store_true", help="Stop if the requested font family is unavailable")
    p.add_argument("--cmap", default="RdYlBu_r")
    p.add_argument("--formats", nargs="+", choices=["svg", "pdf", "png"], default=["pdf", "svg", "png"])
    p.add_argument("--dpi", type=int, default=600, help="Raster resolution for PNG and embedded heatmap meshes")
    return p


def validate(args):
    if len(args.inputs) not in (1, 2):
        raise ValueError("Supply one or two datasets.")
    if args.settings_b and len(args.inputs) < 2:
        raise ValueError("--settings-b requires the second input.")
    if args.label and len(args.label) != len(args.inputs):
        raise ValueError("Supply exactly one --label per input or omit labels.")
    if args.quantity in ("anchored", "contrast"):
        if len(args.inputs) != 2 or args.scale not in (None, "shared"):
            raise ValueError(f"{args.quantity} requires two maps and a shared scale; omit --scale or use --scale shared.")
        args.scale = "shared"
    if args.limits and (args.vmin is not None or args.vmax is not None):
        raise ValueError("Use --limits or --vmin/--vmax, not both.")
    if any(v is not None and not np.isfinite(v) for v in (args.vmin, args.vmax)):
        raise ValueError("Explicit color limits must be finite.")
    if args.vmin is not None and args.vmax is not None and not args.vmin < args.vmax:
        raise ValueError("--vmin must be smaller than --vmax.")
    if args.scale == "shared-signal" and (len(args.inputs) != 2 or args.quantity != "raw"):
        raise ValueError("--scale shared-signal applies only to two raw, uncalibrated detector readouts.")
    if len(args.inputs) == 2 and args.scale not in ("shared", "shared-signal") and (args.limits or (args.vmin is not None and args.vmax is not None)):
        raise ValueError("For a pair with common fixed limits, select an appropriate shared scale.")
    for key in ("bias_range", "gate_range", "waterfall_gate_range", "limits", "percentiles", "highlight"):
        pair = getattr(args, key)
        if pair is not None and (not np.all(np.isfinite(pair)) or pair[0] >= pair[1]):
            raise ValueError(f"--{key.replace('_', '-')} needs a finite increasing interval.")
    if not 0 <= args.percentiles[0] < args.percentiles[1] <= 100:
        raise ValueError("Percentiles must lie between 0 and 100.")
    for key in ("sigma_bias", "sigma_gate", "zero_guard_mv", "current_floor_pa", "shift"):
        value = getattr(args, key)
        if value is not None and (not np.isfinite(value) or value < 0):
            raise ValueError(f"--{key.replace('_', '-')} must be finite and nonnegative.")
    if min(args.map_step, args.waterfall_step, args.dpi) < 1 or args.map_start < 0:
        raise ValueError("DPI and steps must be positive; map-start must be nonnegative.")
    if not np.all(np.isfinite((args.cut_mv or []) + (args.cut_gate_v or []))):
        raise ValueError("Cut coordinates must be finite.")
    if args.cmap not in matplotlib.colormaps:
        raise ValueError(f"Unknown colormap {args.cmap!r}.")


def publication_style(requested, strict):
    for family in dict.fromkeys([requested, "Liberation Sans", "DejaVu Sans"]):
        try:
            font = font_manager.findfont(font_manager.FontProperties(family=[family]), fallback_to_default=False)
        except ValueError:
            if strict and family == requested:
                raise ValueError(f"Requested font {requested!r} is unavailable.")
            continue
        actual = font_manager.FontProperties(fname=font).get_name()
        break
    else:
        raise ValueError("No publication font available.")
    plt.rcParams.update({"font.family": [actual], "font.size": 8., "axes.labelsize": 8.,
                         "axes.titlesize": 9., "xtick.labelsize": 7., "ytick.labelsize": 7.,
                         "legend.fontsize": 7., "axes.linewidth": .7, "lines.linewidth": 1.,
                         "xtick.direction": "in", "ytick.direction": "in", "xtick.major.width": .65,
                         "ytick.major.width": .65, "xtick.major.size": 3., "ytick.major.size": 3.,
                         "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42,
                         "savefig.facecolor": "white"})
    return actual


def load_spec(path, config, mode, bias_range_mv=None, gate_range_v=None):
    spec = json.loads(config.read_text(encoding="utf-8-sig")) if config else {}
    if not isinstance(spec, dict):
        raise ValueError("Settings must contain one JSON object.")
    spec["path"] = str(Path(path).resolve())
    base = config.resolve().parent if config else Path.cwd()
    panel = load_panel({k: v for k, v in spec.items() if k not in {"anchor_calibration", "display_contrast"}}, base_dir=base)
    anchor = None
    if mode == "anchored":
        from anchor_fit import fit_anchor_scale
        if not isinstance(spec.get("anchor_calibration"), dict):
            raise ValueError(f"{path}: anchored requires an anchor_calibration object in the panel settings.")
        anchor = fit_anchor_scale(panel, spec["anchor_calibration"], base_dir=base)
    elif mode == "contrast":
        from anchor_fit import fit_contrast_scale
        if not isinstance(spec.get("display_contrast"), dict):
            raise ValueError(f"{path}: contrast requires a display_contrast object in each panel's settings.")
        anchor = fit_contrast_scale(panel, spec["display_contrast"], base_dir=base,
                                    bias_range_mv=bias_range_mv, gate_range_v=gate_range_v)
    return panel, spec, anchor


def shown_quantity(panel, mode, args):
    values, unit = get_quantity(panel, mode, zero_guard_v=None if args.zero_guard_mv is None else args.zero_guard_mv / 1000,
                                current_floor_a=None if args.current_floor_pa is None else args.current_floor_pa * 1e-12)
    factor, display_unit = DISPLAY[unit]
    label = {"setpoint": "(dI/dV) / |Iset / Vset|", "feenstra": "(dI/dV) / [(I − I₀) / V]",
             "reference": "(dI/dV) / Gref"}
    if mode == "raw":
        name = "dI/dV" if unit == "S" else "Lock-in signal"
        label_text = f"{name} ({display_unit})"
    else:
        label_text = label[mode] + " (dimensionless)"
    return np.asarray(values, dtype=float) * factor, label_text, display_unit


def smooth(values, coords, axis, sigma):
    if sigma == 0:
        return values
    steps = np.diff(coords)
    if steps.size == 0 or not np.allclose(steps, np.median(steps), rtol=1e-3, atol=1e-12):
        raise ValueError("Sample-based smoothing requires a uniform axis. Set its sigma to 0 or resample explicitly.")
    from scipy.ndimage import gaussian_filter1d

    def each_run(line):
        # Mirror at the boundary of each measured segment. A masked gap stays masked.
        finite = np.isfinite(line)
        changes = np.diff(np.r_[False, finite, False].astype(int))
        result = np.full_like(line, np.nan)
        for start, end in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
            result[start:end] = gaussian_filter1d(line[start:end], sigma, mode="reflect")
        return result

    return np.apply_along_axis(each_run, axis, values)


def select(coords, interval, name):
    keep = np.ones(coords.size, dtype=bool) if interval is None else (coords >= interval[0]) & (coords <= interval[1])
    indices = np.flatnonzero(keep)
    if indices.size == 0:
        raise ValueError(f"No {name} samples in selected range.")
    return indices


def edges(centers):
    if centers.size < 2:
        raise ValueError("A 2D map needs at least two measured coordinates on each axis.")
    mid = (centers[:-1] + centers[1:]) / 2
    return np.r_[centers[0] - (mid[0] - centers[0]), mid, centers[-1] + (centers[-1] - mid[-1])]


def chosen_edges(coords, indices):
    # A crop to one bin can use the actual neighbors on the full acquired axis.
    if len(indices) == 1:
        all_edges = edges(coords)
        return all_edges[indices[0]:indices[0]+2]
    all_edges = edges(coords)
    cropped = edges(coords[indices])
    return np.clip(cropped, all_edges[0], all_edges[-1])


def contrast_summary(loaded):
    fits = [fit for _, _, fit in loaded]
    if fits[0].unit != fits[1].unit:
        raise ValueError("For relative contrast, express both panels' reference spectra on one common readout scale.")
    references = [fit.diagnostics["references"] for fit in fits]
    medians = [float(np.median([ref["reference_feature"]["height"] for ref in refs])) for refs in references]
    base = medians[0]
    mapped_heights = []
    for fit, refs in zip(fits, references):
        # A single denominator keeps the requested relative strength between panels.
        gain = fit.factor / base
        if not np.isfinite(gain) or gain <= 0:
            raise ValueError("Reference and map feature heights do not yield a finite positive display gain.")
        fit.diagnostics["display_gain_per_map_unit"] = gain
        for ref in refs:
            ref["target_reference_feature_au"] = ref["reference_feature"]["height"] / base
            ref["displayed_map_feature_au"] = ref["map_feature"]["height"] * gain
        mapped_heights.append(float(np.median([r["displayed_map_feature_au"] for r in refs])))
    paths = [{ref["reference_path"] for ref in refs} for refs in references]
    spectra = [{(ref["reference_path"], tuple(ref.get("pixel_yx") or ())) for ref in refs}
               for refs in references]
    return {
        "normalization": "One common denominator for both panels: median selected reference feature height in panel A.",
        "reference_denominator": base, "reference_unit": fits[0].unit,
        "colorbar_quantity": "Relative intensity for display, normalized by the reference denominator.",
        "feature_measurement": "On unsmoothed input samples; optional feature backgrounds affect only the scale estimate.",
        "map_transformation": "Multiply every map pixel by its panel display gain once; zero maps to zero.",
        "target_reference_median_B_over_A": medians[1] / base,
        "displayed_map_feature_median_B_over_A": mapped_heights[1] / mapped_heights[0],
        "reference_paths_assigned_to_both_panels": sorted(paths[0] & paths[1]),
        "same_spectra_assigned_to_both_panels": [
            {"path": path, "pixel_yx": list(pixel) if pixel else None}
            for path, pixel in sorted(spectra[0] & spectra[1])
        ],
    }


def prepare(panel, spec, anchor, title, args):
    x = np.asarray(panel.bias_v) * 1000
    y = np.asarray(panel.gate_v)
    display_gain = None
    if args.quantity == "contrast":
        display_gain = anchor.diagnostics["display_gain_per_map_unit"]
        values = panel.signal * display_gain
        cbar_label, unit = "Reference-scaled intensity (a.u.)", "a.u."
    elif anchor is None:
        values, cbar_label, unit = shown_quantity(panel, args.quantity, args)
    else:
        display_factor, unit = DISPLAY[anchor.unit]
        display_gain = anchor.factor * display_factor
        values = panel.signal * anchor.factor * display_factor
        name = "dI/dV" if anchor.unit == "S" else "readout"
        cbar_label = f"Reference-condition {name} ({unit})"
    field = smooth(smooth(values, x, 1, args.sigma_bias), y, 0, args.sigma_gate)
    xi = select(x, args.bias_range, "bias")
    yi = select(y, args.gate_range, "gate")
    mi = yi[args.map_start::args.map_step]
    if mi.size == 0:
        raise ValueError("No rows remain after map decimation.")
    z = field[np.ix_(mi, xi)]
    finite = z[np.isfinite(z)]
    if not finite.size:
        raise ValueError(f"{title}: no finite values in the selected map.")
    info = {"label": title, "settings": spec, "source": panel.provenance, "raw_unit": panel.unit,
            "display_unit": unit, "colorbar_label": cbar_label, "shape_displayed": list(z.shape),
            "map_gate_v": y[mi].tolist(), "map_bias_mv": x[xi].tolist(), "fixed_bias_cuts": [], "fixed_gate_spectra": [],
            "missing_fraction": float(1 - finite.size / z.size)}
    if args.quantity == "feenstra":
        info["feenstra"] = {"zero_guard_mv": args.zero_guard_mv if args.zero_guard_mv is not None else float(np.median(np.diff(x))),
                            "current_floor_pa": args.current_floor_pa}
    if args.quantity == "contrast":
        info["display_contrast"] = anchor.diagnostics
    elif anchor is not None:
        info["anchor_calibration"] = anchor.diagnostics
    return dict(panel=panel, anchor=anchor, title=title, x=x, y=y, xi=xi, yi=yi, mi=mi, z=z, field=field,
                finite=finite, label=cbar_label, unit=unit, info=info, display_gain=display_gain)


def color_norm(values, args):
    low, high = args.limits if args.limits else np.percentile(values, args.percentiles)
    if args.vmin is not None:
        low = args.vmin
    if args.vmax is not None:
        high = args.vmax
    if low > high:
        raise ValueError("Color bounds cross. Check explicit limits and percentiles in the displayed units.")
    if low == high:
        # Expand only the automatic end(s) when the displayed intensity range collapses.
        padding = max(abs(low) * 1e-6, 1e-12)
        if args.vmin is None:
            low -= padding
        if args.vmax is None:
            high += padding
    return Normalize(float(low), float(high), clip=False)


def clipped(values, norm):
    # SI/display-unit conversion can round a value just past an exact endpoint.
    lower = norm.vmin - 8 * abs(np.spacing(norm.vmin))
    upper = norm.vmax + 8 * abs(np.spacing(norm.vmax))
    return {"below": float(np.mean(values < lower)), "above": float(np.mean(values > upper))}


def extend(stats):
    low = any(x["below"] > 0 for x in stats)
    high = any(x["above"] > 0 for x in stats)
    return {(True, True): "both", (True, False): "min", (False, True): "max", (False, False): "neither"}[(low, high)]


def group_anchor_traces(panels):
    # Match the reference gates themselves, not each map's nearest gate bin.
    sources = [p["anchor"].diagnostics["anchors"] for p in panels]
    source_paths = [set(row["reference_path"] for row in site) for site in sources]
    if source_paths[0] & source_paths[1]:
        raise ValueError("The same reference file was assigned to both sites. Supply separately measured site spectra.")
    for refs, other in zip(source_paths, reversed(panels)):
        provenance = other["panel"].provenance
        input_paths = {r["file"] for r in provenance.get("acquisition_order", [])} | {provenance["path"]}
        if refs & input_paths:
            raise ValueError("A reference is also an input to the opposite map. Use independent site spectra.")
    groups = []
    for i, p in enumerate(panels):
        for trace in p["anchor"].traces:
            group = next((g for g in groups if np.isclose(
                trace.gate_v, g[0][1].gate_v, rtol=0, atol=1e-6)), None)
            if group is None:
                group = []
                groups.append(group)
            group.append((i, trace))
    return groups


def held_out_ratios(panels, group):
    # A ratio needs exactly one independently acquired spectrum at each site.
    if sorted(i for i, _ in group) != [0, 1]:
        return []
    windows = []
    for i, trace in sorted(group, key=lambda item: item[0]):
        fit = panels[i]["anchor"]
        j = next(j for j, item in enumerate(fit.traces) if trace is item)
        windows.append({tuple(w["window_mv"]): w for w in fit.diagnostics["anchors"][j]["check_windows"]})
    result = []
    for interval in sorted(windows[0].keys() & windows[1].keys()):
        a, b = windows[0][interval], windows[1][interval]
        lo = max(w["measured_range_mv"][0] for w in (a, b))
        hi = min(w["measured_range_mv"][1] for w in (a, b))
        supported = lo < hi and all(lo - 1e-9 <= w[k] <= hi + 1e-9 for w in (a, b)
                                    for k in ("reference_max_bias_mv", "scaled_map_max_bias_mv"))
        positive = all(w[k] > 0 for w in (a, b) for k in ("reference_max", "scaled_map_max"))
        valid = supported and positive
        result.append({"window_mv": interval, "site_a": panels[0]["title"], "site_b": panels[1]["title"],
                       "paired_samples_A": a["n"], "paired_samples_B": b["n"],
                       "common_measured_range_mv": [lo, hi] if lo < hi else None,
                       "maxima_within_common_range": supported,
                       "reference_B_over_A": b["reference_max"] / a["reference_max"] if valid else None,
                       "transferred_map_B_over_A": b["scaled_map_max"] / a["scaled_map_max"] if valid else None,
                       "definition": "Ratios of positive maxima in the common held-out window, without background subtraction."})
    return result


def draw_anchor_lines(ax, panels, group):
    gate = group[0][1].gate_v
    for i, trace in group:
        p = panels[i]
        conversion = DISPLAY[p["anchor"].unit][0]
        ref = trace.ref_signal * conversion
        transferred = trace.map_signal * p["anchor"].factor * conversion
        row_note = "" if np.isclose(trace.map_gate_v, trace.gate_v, rtol=0, atol=1e-6) else f" ({trace.map_gate_v:g} V)"
        # A wide pale reference remains visible under an exactly coincident dashed cut.
        ax.plot(trace.ref_bias_mv, ref, color=COLORS[i], lw=2.2, alpha=.60,
                label=f"{p['title']} ref.")
        ax.plot(trace.map_bias_mv, transferred, color=COLORS[i], lw=1.0, ls="--",
                label=f"{p['title']} map{row_note}")
    p = panels[group[0][0]]
    name = "dI/dV" if p["anchor"].unit == "S" else "Readout"
    ax.set(xlabel="Sample bias (mV)", ylabel=f"{name} ({p['unit']})")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.015), title=f"Reference check at {gate:g} V",
              title_fontsize=8.5, frameon=False, borderaxespad=0, fontsize=7, ncol=2)


def draw_maps(panels, args, scale, main_groups=()):
    shared = scale in ("shared", "shared-signal")
    if (args.vmin is not None or args.vmax is not None) and len({p["unit"] for p in panels}) != 1:
        raise ValueError("A fixed bound across panels requires matching displayed units.")
    if shared:
        units = {p["panel"].unit for p in panels}
        if scale == "shared-signal":
            if len(units) != 1 or not units.issubset({"A", "V", "a.u."}):
                raise ValueError("A shared detector-readout scale requires two raw signals with identical non-conductance units.")
        elif args.quantity == "raw" and units != {"S"}:
            raise ValueError("A shared dI/dV scale requires calibration to S. For matched detector signals in the same units, use --scale shared-signal.")
        elif args.quantity == "anchored" and len({p["anchor"].unit for p in panels}) != 1:
            raise ValueError("Both sites' independent spectra must have the same calibrated target unit.")
        norms = [color_norm(np.concatenate([p["finite"] for p in panels]), args)] * len(panels)
    else:
        norms = [color_norm(p["finite"], args) for p in panels]
    n = len(panels)
    if main_groups:
        fig = plt.figure(figsize=(10.2, 3.25 if len(main_groups) == 1 else 4.85), layout="constrained")
        row = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.22])
        first = fig.add_subplot(row[0])
        second = fig.add_subplot(row[1], sharex=first, sharey=first)
        second.tick_params(labelleft=False)
        axes = [first, second]
        right = row[2].subgridspec(len(main_groups), 1)
        for i, group in enumerate(main_groups):
            draw_anchor_lines(fig.add_subplot(right[i]), panels, group)
    else:
        fig, grid = plt.subplots(1, n, figsize=(3.55 if n == 1 else 7.16, 2.95),
                                 squeeze=False, layout="constrained", sharex=n > 1, sharey=n > 1)
        axes = grid[0]
    cmap = matplotlib.colormaps[args.cmap].with_extremes(bad="#d9d9d9")
    meshes = []
    stats = []
    for ax, p, norm in zip(axes, panels, norms):
        mesh = ax.pcolormesh(chosen_edges(p["x"], p["xi"]), chosen_edges(p["y"], p["mi"]),
                             np.ma.masked_invalid(p["z"]), shading="flat", cmap=cmap, norm=norm,
                             rasterized=True, linewidth=0, antialiased=False)
        ax.set_xlabel("Sample bias (mV)")
        if p["title"]:
            ax.set_title(p["title"])
        stat = clipped(p["finite"], norm)
        p["info"].update({"display_limits": [norm.vmin, norm.vmax], "clipped_fraction_of_finite": stat})
        if p["display_gain"] is not None:
            display_gain = p["display_gain"]
            p["info"]["equivalent_unscaled_map_limits"] = {
                "unit": p["panel"].unit,
                "values": [norm.vmin / display_gain, norm.vmax / display_gain]}
        meshes.append(mesh)
        stats.append(stat)
    axes[0].set_ylabel("Gate voltage (V)")
    gate_ticks = np.unique(np.concatenate([p["y"][p["mi"]] for p in panels]))
    if gate_ticks.size <= 9:
        axes[0].set_yticks(gate_ticks)
    if args.bias_range:
        axes[0].set_xlim(args.bias_range)
    if args.gate_range:
        axes[0].set_ylim(args.gate_range)
    if shared:
        cb = fig.colorbar(meshes[0], ax=list(axes), extend=extend(stats), pad=.025)
        label = ("Shared lock-in readout (" + panels[0]["unit"] + ")"
                 if scale == "shared-signal" else panels[0]["label"])
        cb.set_label(label)
        for p in panels:
            p["info"]["colorbar_label"] = label
        if cb.solids is not None:
            cb.solids.set_rasterized(True)
    else:
        for ax, p, mesh, stat in zip(axes, panels, meshes, stats):
            cb = fig.colorbar(mesh, ax=ax, extend=extend([stat]), pad=.025)
            suffix = " · local scale" if n > 1 else ""
            cb.set_label(p["label"] + suffix)
            if cb.solids is not None:
                cb.solids.set_rasterized(True)
    return fig


def draw_anchor_check(panels, group):
    fig, (ax, residual_ax) = plt.subplots(2, 1, figsize=(4.5, 3.65), layout="constrained",
                                          sharex=True, height_ratios=[2.3, 1.0])
    draw_anchor_lines(ax, panels, group)
    ax.set_xlabel("")
    residual_ax.axhline(0, color=".6", lw=.6)
    magnitude, residual_max = 0., 0.
    common_windows = None
    for i, trace in group:
        factor, unit = DISPLAY[panels[i]["anchor"].unit]
        residual = trace.residual_signal * factor
        residual_max = max(residual_max, float(np.nanmax(np.abs(residual))))
        magnitude = max(magnitude, float(np.nanmax(np.abs(trace.ref_signal))) * factor)
        windows = set(map(tuple, panels[i]["anchor"].diagnostics["check_windows_mv"]))
        common_windows = windows if common_windows is None else common_windows & windows
        residual_ax.plot(trace.residual_bias_mv, residual, color=COLORS[i],
                         lw=.9, linestyle="-" if i == 0 else "--")
    if residual_max <= 64 * abs(np.spacing(magnitude)):
        # An exact transfer produces only floating-point residuals.
        residual_ax.set_ylim(-.01 * magnitude, .01 * magnitude)
    for j, (lo, hi) in enumerate(sorted(common_windows or [])):
        residual_ax.axvspan(lo, hi, facecolor=".85", alpha=.40, zorder=0,
                            label="Held out" if j == 0 else None)
    if common_windows:
        residual_ax.legend(loc="best", frameon=False, fontsize=6)
    residual_ax.set(xlabel="Sample bias (mV)", ylabel=f"Map − ref. ({unit})")
    return fig


def draw_cut(panels, target, args):
    n = len(panels)
    fig, grid = plt.subplots(1, n, figsize=(3.55*n, 2.5), layout="constrained", squeeze=False,
                             sharey=n > 1 and args.scale in ("shared", "shared-signal"))
    for ax, p, color in zip(grid[0], panels, COLORS):
        x = p["x"]
        xi = p["xi"]
        # Do not turn out-of-window requests into endpoint cuts.
        if not x[xi[0]] <= target <= x[xi[-1]]:
            raise ValueError(f"{p['title']}: cut {target:g} mV lies outside the displayed sampled bias range.")
        j = int(xi[np.argmin(np.abs(x[xi] - target))])
        actual = float(x[j])
        y = p["y"][p["yi"]]
        trace = p["field"][p["yi"], j]
        ax.plot(y, trace, color=color, marker=".", markersize=2.2)
        if not np.any(np.isfinite(trace)):
            ax.text(.5, .5, "All values masked", ha="center", va="center", transform=ax.transAxes)
        ax.set(xlabel="Gate voltage (V)", ylabel=p["label"], title=f"{p['title']}   {actual:g} mV".strip())
        p["info"]["fixed_bias_cuts"].append({"requested_mv": target, "actual_mv": actual,
                                             "finite_points": int(np.isfinite(trace).sum()), "gate_points": int(y.size)})
    return fig


def draw_spectra(panels, target, args, scale):
    overlay = scale in ("shared", "shared-signal")
    n = 1 if overlay else len(panels)
    fig, grid = plt.subplots(1, n, figsize=(3.55*n, 2.55), squeeze=False, layout="constrained")
    for i, p in enumerate(panels):
        ax = grid[0, 0 if overlay else i]
        yi = p["yi"]
        gates = p["y"][yi]
        if not gates[0] <= target <= gates[-1]:
            raise ValueError(f"{p['title']}: cut {target:g} V lies outside the displayed sampled gate range.")
        j = int(yi[np.argmin(np.abs(gates - target))])
        actual = float(p["y"][j])
        values = p["field"][j, p["xi"]]
        label = f"{p['title']}  {actual:g} V".strip()
        style = "--" if overlay and i == 1 else "-"
        ax.plot(p["x"][p["xi"]], values, color=COLORS[i], linestyle=style, label=label)
        ax.set(xlabel="Sample bias (mV)", ylabel=p["label"])
        ax.legend(frameon=False)
        p["info"]["fixed_gate_spectra"].append({"requested_v": target, "actual_v": actual,
                                               "finite_points": int(np.isfinite(values).sum()),
                                               "bias_points": int(values.size)})
    return fig


def draw_waterfall(panels, args):
    n = len(panels)
    fig, grid = plt.subplots(1, n, figsize=(3.55*n, 4.4), squeeze=False, layout="constrained")
    for ax, p in zip(grid[0], panels):
        raw, label, unit = shown_quantity(p["panel"], "raw", args)
        raw = smooth(raw, p["x"], 1, args.sigma_bias)
        rows = select(p["y"], args.waterfall_gate_range or args.gate_range, "waterfall gate")[::args.waterfall_step]
        cols = p["xi"]
        raw = raw[np.ix_(rows, cols)]
        if not np.any(np.isfinite(raw)):
            raise ValueError("No finite values in waterfall selection.")
        step = args.shift
        if step is None:
            spread = np.nanpercentile(raw[np.isfinite(raw)], [5, 95])
            step = float((spread[1] - spread[0]) * .22)
        annotated = np.unique(np.linspace(0, len(rows)-1, min(4, len(rows))).round().astype(int))
        x = p["x"][cols]
        for i, (row, trace) in enumerate(zip(rows, raw)):
            gate = p["y"][row]
            accent = args.highlight and args.highlight[0] <= gate <= args.highlight[1]
            line, = ax.plot(x, trace + i*step, color="#227156" if accent else "#333333", lw=1. if accent else .65)
            measured = np.flatnonzero(np.isfinite(trace))
            if i in annotated and measured.size:
                j = measured[-1]
                ax.annotate(f"{gate:g} V", (x[j], trace[j] + i*step), xytext=(3, 0),
                            textcoords="offset points", color=line.get_color(), fontsize=6, va="center")
        ax.margins(x=.15)
        ax.set(xlabel="Sample bias (mV)", ylabel=f"{label} + offset", title=p["title"])
        p["info"]["waterfall"] = {"shift": step, "raw_display_unit": unit, "gate_v": p["y"][rows].tolist(),
                                  "sigma_bias_points": args.sigma_bias, "sigma_gate_points": 0}
    return fig


def save_figure(fig, stem, tmp, args):
    outputs = []
    try:
        for ext in dict.fromkeys(args.formats):
            name = f"{stem}.{ext}"
            fig.savefig(tmp/name, format=ext, dpi=args.dpi)
            outputs.append(name)
    finally:
        plt.close(fig)
    return outputs


def run(args):
    validate(args)
    resolved_font = publication_style(args.font, args.strict_font)
    if resolved_font.casefold() != args.font.casefold():
        print(f"Font substitution: {args.font} -> {resolved_font}", file=sys.stderr)
    labels = args.label or ([""] if len(args.inputs) == 1 else ["A", "B"])
    configs = [args.settings_a, args.settings_b]
    loaded = [load_spec(path, config, args.quantity, args.bias_range, args.gate_range)
              for path, config in zip(args.inputs, configs)]
    contrast = contrast_summary(loaded) if args.quantity == "contrast" else None
    panels = [prepare(*entry, label, args) for entry, label in zip(loaded, labels)]
    scale = "single" if len(panels) == 1 else args.scale or "independent"
    groups = group_anchor_traces(panels) if args.quantity == "anchored" else []
    main_groups = []
    if groups:
        paired = next((g for g in groups if len({i for i, _ in g}) == 2), None)
        if paired is None:
            # Distinct gates are legitimate independent calibration checks. Keep them on separate axes.
            main_groups = [next(g for g in groups if g[0][0] == i) for i in range(len(panels))]
        else:
            main_groups = [paired]
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".gate-sts-", dir=args.output) as stage:
        tmp = Path(stage)
        stem = f"{args.quantity}-{scale}"
        files = save_figure(draw_maps(panels, args, scale, main_groups), stem+"-map", tmp, args)
        anchor_checks = []
        for ix, group in enumerate(groups, start=1):
            check = save_figure(draw_anchor_check(panels, group), f"{stem}-anchor-check-{ix}", tmp, args)
            files.extend(check)
            anchor_checks.append({
                "entries": [{"panel": panels[i]["title"], "reference_gate_v": float(trace.gate_v),
                             "map_gate_v": float(trace.map_gate_v)} for i, trace in group],
                "common_held_out_window_ratios": held_out_ratios(panels, group),
                "shown_on_main_map": any(group is g for g in main_groups), "figures": check})
        if args.waterfall:
            files.extend(save_figure(draw_waterfall(panels, args), stem+"-raw-waterfall", tmp, args))
        for i, target in enumerate(args.cut_mv or [], start=1):
            files.extend(save_figure(draw_cut(panels, target, args), f"{stem}-cut-{i}-{target:g}mV", tmp, args))
        for i, target in enumerate(args.cut_gate_v or [], start=1):
            files.extend(save_figure(draw_spectra(panels, target, args, scale), f"{stem}-spectrum-{i}-{target:g}V", tmp, args))
        info = {"quantity": args.quantity, "scale": scale, "colormap": args.cmap, "font_requested": args.font,
                "font_rendered": resolved_font, "versions": {"numpy": np.__version__, "matplotlib": matplotlib.__version__},
                "settings": {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
                "limit_population": "finite displayed gate/bias pixels; concatenate panels for shared percentile limits",
                "smoothing": "Gaussian in samples on uniform axes, reflecting within finite runs; maps normalized before filtering",
                "masked_color": "#d9d9d9", "panels": [p["info"] for p in panels], "figures": files}
        if contrast is not None:
            info["display_contrast"] = contrast
        if groups:
            info["anchor_checks"] = anchor_checks
            info["anchor_trace_processing"] = ("Unsmoothed reference and raw map row, at their native bias grids; "
                                               "the displayed transferred row is multiplied once by its site's factor. "
                                               "Comparisons use the measurement scale of the reference spectra.")
        metadata = stem+"-plot.json"
        (tmp/metadata).write_text(json.dumps(info, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
        for name in files + [metadata]:
            os.replace(tmp/name, args.output/name)
    if contrast is not None:
        print(f"Reference median feature B/A = {contrast['target_reference_median_B_over_A']:.6g}; "
              f"display-scaled map median feature B/A = {contrast['displayed_map_feature_median_B_over_A']:.6g}.")
        for p in panels:
            unused = p["info"]["display_contrast"]["unused_references"]
            if unused:
                print(f"{p['title']}: skipped {len(unused)} undefined reference assignment(s); "
                      f"see unused_references in {metadata}.", file=sys.stderr)
    print(f"Saved {len(files)} figure file(s); metadata: {args.output/metadata}")


if __name__ == "__main__":
    cli = parser()
    try:
        run(cli.parse_args())
    except (ValueError, OSError, KeyError) as error:
        cli.exit(2, f"gate-sts: {error}\n")
