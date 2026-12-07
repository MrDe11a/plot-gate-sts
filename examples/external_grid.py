"""Use three pixels from a separate spectroscopy grid to set two gate-map color scales."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def gaussian(bias_mv, center_mv, width_mv):
    return np.exp(-0.5 * ((bias_mv - center_mv) / width_mv) ** 2)


def make_inputs(directory):
    gate_v = np.arange(-4.0, 5.0)
    map_bias = np.linspace(-30, 5, 281)
    for label, peak_ns, center_mv in [("A", 6.0, -10.0), ("B", 3.0, -8.0)]:
        peak = gaussian(map_bias, center_mv + 0.5 * gate_v[:, None], 1.6)
        map_ns = peak_ns * (0.08 + 0.92 * peak)
        np.savez_compressed(directory / f"gate-{label}.npz", gate_v=gate_v,
                            bias_v=map_bias / 1000, didv_s=map_ns * 1e-9)

    # A separate positive-bias acquisition. Its peaks are broad, with a sharp secondary peak.
    # The 50 V spatial scan is outside both gate scans; each map uses its own 0 V row.
    grid_bias = np.linspace(10, 50, 161)
    pixels = []
    for peak_ns in [2.0, 3.8, 4.2]:
        main = 0.25 + 0.75 * gaussian(grid_bias, 23.0, 4.5)
        secondary = 0.25 + 0.45 * gaussian(grid_bias, 40.0, 1.3)
        pixels.append(peak_ns * np.maximum(main, secondary))
    np.savez_compressed(directory / "spatial.npz", bias_v=grid_bias / 1000,
                        gate_v=50.0, didv_s=np.array([pixels]) * 1e-9)
    for label, columns in [("A", [0]), ("B", [1, 2])]:
        entries = [
            {"path": "spatial.npz", "pixel_yx": [0, col], "map_gate_v": 0,
             "map_window_mv": [-13, -5], "reference_window_mv": [16, 30]}
            for col in columns
        ]
        settings = {"display_contrast": {"spectra": entries}}
        (directory / f"{label}.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("sts-demo") / "external-grid")
    args = parser.parse_args()
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    make_inputs(directory)

    repo = Path(__file__).resolve().parents[1]
    plotter = repo / ".agents" / "skills" / "plot-gate-sts" / "scripts" / "plot_gate_sts.py"
    subprocess.run([
        sys.executable, str(plotter), "gate-A.npz", "gate-B.npz",
        "--quantity", "contrast", "--settings-a", "A.json", "--settings-b", "B.json",
        "--label", "Site A", "--label", "Site B", "--cut-gate-v", "0", "--output", "figures",
    ], cwd=directory, check=True)
    report = json.loads((directory / "figures" / "contrast-shared-plot.json").read_text(encoding="utf-8"))
    summary = report["display_contrast"]
    np.testing.assert_allclose(summary["target_reference_median_B_over_A"], 2)
    np.testing.assert_allclose(summary["displayed_map_feature_median_B_over_A"], 2)
    print("Original 0 V map B/A = 0.50. External target and displayed feature B/A = 2.00.")
    print(f"Figures and plotting metadata: {directory / 'figures'}")


if __name__ == "__main__":
    main()
