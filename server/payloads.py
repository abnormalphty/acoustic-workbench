"""Wire data and scientific file exports produced by a worker process."""

import csv
import json
from pathlib import Path

import meshio
import numpy as np

from analysis import amplitude, spl

# Subdivision of a VTK quadratic tetrahedron into eight linear tetrahedra.
_SUB_TET = np.array([
    [0, 4, 6, 7], [4, 1, 5, 8], [6, 5, 2, 9], [7, 8, 9, 3],
    [4, 6, 7, 9], [4, 6, 5, 9], [4, 7, 8, 9], [4, 5, 8, 9],
])
_EDGE_VERTICES = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))


def dump(path, data):
    with Path(path).open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _quadratic_surface(boundaries, cells):
    node = {}
    for col, (a, b) in enumerate(_EDGE_VERTICES, 4):
        pairs = np.sort(cells[:, [a, b]], axis=1)
        node.update((tuple(pair), value) for pair, value in zip(pairs, cells[:, col]))
    refined = {}
    for name, faces in boundaries.items():
        triangles = []
        for a, b, c in faces:
            ab = node[tuple(sorted((a, b)))]
            bc = node[tuple(sorted((b, c)))]
            ca = node[tuple(sorted((c, a)))]
            triangles.extend(((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)))
        refined[name] = np.asarray(triangles, dtype=np.int32)
    return refined


def write_mesh(path, mesh, model=None):
    points, tets, boundaries = mesh.points, mesh.tets, mesh.boundaries
    if model is not None:
        cell_type, cells = model.vtu_cells()
        points = model.basis.doflocs.T
        tets = cells
        if cell_type == "tetra10":
            tets = cells[:, _SUB_TET].reshape(-1, 4)
            boundaries = _quadratic_surface(boundaries, cells)
    dump(path, {
        "points": np.round(points, 9).tolist(),
        "tets": tets.tolist(),
        "boundaries": {name: tris.tolist() for name, tris in boundaries.items()},
        "info": mesh.info,
    })


def _complex_rows(values):
    array = np.asarray(values)
    return [
        [float(value.real), float(value.imag)] if np.isfinite(value) else None
        for value in array.flat
    ]


def field_samples(model, p, cfg, scene, frequency):
    tube = scene["tube"]
    size = np.asarray(scene["room"]["size"])
    if tube["enabled"]:
        axis = np.asarray(tube["axis"])
        start = np.asarray(tube["start"])
        length = tube["length"]
        extension = min(3 * tube["radius"], 0.18)
        distance = np.linspace(-extension, length + extension, 240)
        points = start + distance[:, None] * axis
        # Arrow samples run along the tube and include offsets in its cross-section.
        direction = np.eye(3)[np.argmin(abs(axis))]
        side = np.cross(axis, direction)
        side /= np.linalg.norm(side)
        up = np.cross(axis, side)
        radial = 0.55 * tube["radius"]
        offsets = np.array([np.zeros(3), radial * side, -radial * side, radial * up, -radial * up])
        centerline = start + np.linspace(-extension / 2, length + extension / 2, 27 if cfg["study"]["field_resolution"] == 1 else 49)[:, None] * axis
        arrows = (centerline[:, None, :] + offsets).reshape(-1, 3)
    else:
        distance = np.linspace(0, size[0], 240)
        points = np.column_stack((distance, np.full(240, size[1] / 2), np.full(240, size[2] / 2)))
        arrow_grid = [np.linspace(length * 0.15, length * 0.85, 6) for length in size]
        arrows = np.stack(np.meshgrid(*arrow_grid, indexing="ij"), axis=-1).reshape(-1, 3)

    values = model.velocity(p, arrows, frequency)
    valid = np.isfinite(values).all(axis=1)
    return {
        "frequency": frequency,
        "pressure": _complex_rows(p),
        "axis": {"distance": distance.tolist(), "pressure": _complex_rows(model.sample(p, points))},
        "velocity": {
            "points": arrows[valid].tolist(),
            "values": [_complex_rows(vector) for vector in values[valid]],
        },
    }


def write_vtu(path, mesh, model=None, pressure=None, frequency=None):
    if model is None:
        output = meshio.Mesh(mesh.points, [("tetra", mesh.tets)])
    else:
        cell_type, cells = model.vtu_cells()
        data = {
            "Pressure_real_Pa": pressure.real, "Pressure_imag_Pa": pressure.imag,
            "Pressure_magnitude_Pa": np.abs(pressure), "SPL_dB_re_20uPa": spl(np.abs(pressure)),
            "Phase_deg": np.angle(pressure, deg=True), "Frequency_Hz": np.full(len(pressure), frequency),
        }
        output = meshio.Mesh(model.basis.doflocs.T, [(cell_type, cells)], point_data=data)
    output.write(path)


def _dependent(pair):
    if pair is None:
        return [None] * 5
    scalar = complex(*pair)
    return [scalar.real, scalar.imag, abs(scalar), float(spl(abs(scalar))), np.angle(scalar, deg=True)]


def write_csv(path, curves):
    reference_count = max(
        (len(point["references"]) for curve in curves for point in curve["points"]), default=0
    )
    mic = ["Mic_pressure_re_Pa", "Mic_pressure_im_Pa", "Mic_magnitude_Pa", "Mic_SPL_dB", "Mic_phase_deg"]
    headers = ["Case", "Frequency_Hz", *mic, "Relative_residual"]
    for i in range(1, 1 + reference_count):
        headers.extend([
            f"Ref{i}_pressure_re_Pa", f"Ref{i}_pressure_im_Pa", f"Ref{i}_magnitude_Pa",
            f"Ref{i}_SPL_dB", f"Ref{i}_phase_deg", f"H{i}_re", f"H{i}_im",
            f"H{i}_magnitude", f"H{i}_gain_dB", f"H{i}_phase_deg",
        ])
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        for curve in curves:
            for point in curve["points"]:
                refs = point["references"]
                row = [curve["name"], point["frequency"], *_dependent(point["mic"]), point.get("residual")]
                for i in range(reference_count):
                    reference = refs[i] if i < len(refs) else None
                    transfer = [None] * 5
                    if reference is not None and amplitude(reference) > 1e-15:
                        ratio = complex(*point["mic"]) / complex(*reference)
                        transfer = [
                            ratio.real, ratio.imag, abs(ratio),
                            20 * np.log10(max(abs(ratio), 1e-15)), np.angle(ratio, deg=True),
                        ]
                    row.extend([*_dependent(reference), *transfer])
                writer.writerow(row)
