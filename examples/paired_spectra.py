"""Generate a synthetic two-site STS example, plot it, and verify the result."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def conductance_s(bias_mv, gate_v, peak_ns):
    """Single moving peak with the stated maximum in nS, returned in siemens."""
    center_mv = -10.0 + 0.6 * gate_v[:, None]
    peak = np.exp(-0.5 * ((bias_mv - center_mv) / 2.5) ** 2)
    return 1e-9 * peak_ns * (0.2 + 0.8 * peak)


def write_site(directory, site, peak_ns, map_gain):
    gate_v = np.arange(-5.0, 6.0)
    map_bias_mv = np.linspace(-30, 30, 241)
    np.savez_compressed(
        directory / f"map-{site}.npz", gate_v=gate_v, bias_v=map_bias_mv / 1000,
        didv_s=map_gain * conductance_s(map_bias_mv, gate_v, peak_ns),
    )

    # Simulate a separate point spectrum at zero gate on a coarser bias grid.
    ref_gate_v = np.array([0.0])
    ref_bias_mv = np.linspace(-30, 30, 121)
    ref_name = f"point-{site}.npz"
    np.savez_compressed(
        directory / ref_name, gate_v=ref_gate_v, bias_v=ref_bias_mv / 1000,
        didv_s=conductance_s(ref_bias_mv, ref_gate_v, peak_ns),
    )
    settings = {"anchor_calibration": {
        "spectra": [{"path": ref_name}],
        "fit_windows_mv": [[-28, -20], [10, 26]],
        "check_windows_mv": [[-16, -4]],
        "conditions_note": "Synthetic A and B references use the same conductance scale and resolution.",
    }}
    (directory / f"settings-{site}.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("sts-demo"), help="Directory for synthetic inputs and figures")
    args = parser.parse_args()
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=True)

    # The raw map peaks are 4 and 12 nS. Common-condition point spectra peak at 2 and 3 nS.
    write_site(directory, "A", peak_ns=2.0, map_gain=2.0)
    write_site(directory, "B", peak_ns=3.0, map_gain=4.0)

    repo = Path(__file__).resolve().parents[1]
    plotter = repo / ".agents" / "skills" / "plot-gate-sts" / "scripts" / "plot_gate_sts.py"
    subprocess.run([
        sys.executable, str(plotter), "map-A.npz", "map-B.npz", "--quantity", "anchored",
        "--settings-a", "settings-A.json", "--settings-b", "settings-B.json", "--output", "figures",
    ], cwd=directory, check=True)

    report = json.loads((directory / "figures" / "anchored-shared-plot.json").read_text(encoding="utf-8"))
    factors = [panel["anchor_calibration"]["factor"] for panel in report["panels"]]
    peaks = report["anchor_checks"][0]["common_held_out_window_ratios"][0]
    np.testing.assert_allclose(factors, [0.5, 0.25])
    np.testing.assert_allclose([peaks["reference_B_over_A"], peaks["transferred_map_B_over_A"]], [1.5, 1.5])
    print(f"Verified map factors A={factors[0]:.2f}, B={factors[1]:.2f}; held-out peak ratio B/A=1.50.")
    print(f"Figures and plotting metadata: {directory / 'figures'}")


if __name__ == "__main__":
    main()
