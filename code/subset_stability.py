"""Compare all four leave-one-view-out calibrations against the full fit."""
import csv
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from calibrate import RESULTS, calibrate
from evaluate import reprojection_errors, rmse_px


def run():
    model = json.loads((RESULTS / "model_comparison/experiment.json").read_text())
    flags = int(model["subset_flags"])
    with np.load(RESULTS / "corners/corners.npz", allow_pickle=False) as data:
        objects = data["object_points"]
        pixels = data["image_points_refined"]
        size = data["image_size"].tolist()
        names = data["image_names"].tolist()
        square_mm = float(data["square_size_mm"].item())
    if len(names) != 4 or square_mm != model["subset_square_mm"]:
        raise ValueError("Expected four views at the Chapter 5 board scale.")

    rows = []
    fits = []
    for excluded in [None, *range(len(names))]:
        used = [i for i in range(len(names)) if i != excluded]
        label = "all" if excluded is None else f"omit_{excluded + 1}"
        rms, matrix, distortion, rotations, translations = calibrate(
            objects[used], pixels[used], size, flags=flags
        )
        errors = reprojection_errors(
            objects[used], pixels[used], matrix, distortion, rotations, translations
        )
        train_rmse = rmse_px(np.concatenate([view.distances for view in errors]))
        if abs(train_rmse - rms) > 1e-6:
            raise RuntimeError(f"{label}: OpenCV and independent RMSE disagree.")
        focal = np.diag(matrix)[:2]
        principal = matrix[:2, 2]
        if excluded is None:
            full_focal, full_principal = focal.copy(), principal.copy()
        focal_change = (focal / full_focal - 1) * 100
        principal_shift = float(np.linalg.norm(principal - full_principal))
        coeffs = distortion.ravel()
        rows.append(dict(
            fit=label, train_views=" ".join(names[i] for i in used),
            omitted_view="" if excluded is None else names[excluded],
            train_points=sum(len(objects[i]) for i in used), train_rmse_px=train_rmse,
            fx_px=focal[0], fy_px=focal[1], cx_px=principal[0], cy_px=principal[1],
            k1=coeffs[0], k2=coeffs[1], fx_change_pct=focal_change[0],
            fy_change_pct=focal_change[1], principal_shift_px=principal_shift,
        ))
        fits.append(dict(
            fit=label, image_names=[names[i] for i in used], K=matrix.tolist(),
            dist_coeffs=coeffs.tolist(), rvecs=[r.ravel().tolist() for r in rotations],
            tvecs_mm=[t.ravel().tolist() for t in translations],
            per_view_train_rmse_px=[rmse_px(view.distances) for view in errors],
        ))

    output = RESULTS / "subset_stability"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    metadata = dict(
        model=model["subset_model"], flags=flags, square_mm=square_mm,
        image_size=size, distortion_order=["k1", "k2", "p1", "p2", "k3"],
        free_distortion=model["subset_free_distortion"], opencv_version=cv2.__version__,
        fits=fits,
    )
    (output / "fits.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    labels = ["All 4", *[f"Omit L{i + 1}" for i in range(len(names))]]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.2, 2.8), layout="constrained")
    for field, marker, color in [("fx_change_pct", "o", "black"), ("fy_change_pct", "s", "0.5")]:
        offset = -0.08 if marker == "o" else 0.08
        ax.scatter(x + offset, [row[field] for row in rows], marker=marker,
                   color=color, label=field[:2])
    ax.axhline(0, color="0.65", linewidth=0.9)
    ax.set(xticks=x, xticklabels=labels, ylabel="Focal length change (%)")
    ax.legend(ncols=2)
    fig.savefig(output / "focal_change.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 2.8), layout="constrained")
    ax.bar(x, [row["principal_shift_px"] for row in rows], color="0.35", width=0.56)
    ax.set(xticks=x, xticklabels=labels, ylabel="Principal point shift (px)")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    fig.savefig(output / "principal_shift.png", dpi=200)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    run()
