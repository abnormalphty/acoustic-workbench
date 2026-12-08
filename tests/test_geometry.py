"""Exercise the real OpenCASCADE Boolean and tetrahedral mesh path."""
from copy import deepcopy
from itertools import combinations

import numpy as np
import pytest

from geometry import build_mesh, estimate_mesh, geometry_info


def example():
    rigid = {"kind": "rigid"}
    return {
        "room": {
            "size": [1.25, 1.0, 0.84],
            "walls": dict.fromkeys(("left", "right", "front", "back", "bottom", "top"), rigid),
        },
        "air": {"mode": "manual", "temperature": 20, "c": 343.0, "rho": 1.2, "alpha0": 0.05, "alpha1": 0},
        "tube": {
            "enabled": True, "start": [0.40, 0.42, 0.35], "yaw": 27, "pitch": -12,
            "length": 0.42, "radius": 0.071, "thickness": 0.006,
            "start_bc": {"kind": "open"}, "end_bc": rigid, "wall_bc": rigid,
        },
        "speaker": {
            "center": [0.22, 0.32, 0.37], "body": "box", "width": 0.15,
            "height": 0.15, "depth": 0.08, "radius": 0.043, "yaw": 0,
            "pitch": 0, "auto_aim": True, "aim_end": "start", "velocity": 0.01,
        },
        "mic": {
            "model": "point", "position": [0.63, 0.55, 0.29], "yaw": 0, "pitch": 0,
            "radius": 0.012, "length": 0.090, "mount": "free", "face_bc": rigid,
        },
        "references": [[0.7, 0.2, 0.4]],
        "mesh": {"preset": "preview", "order": 1, "solver": "direct"},
    }


def triangle_area(points, triangles):
    faces = points[triangles]
    return np.linalg.norm(np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]), axis=1) / 2


@pytest.mark.parametrize("mount", ["axial", "radial"])
def test_rotated_tube_with_real_mic_and_flush_box_piston(mount):
    cfg = example()
    scene = geometry_info(cfg)
    start, axis = np.asarray(scene["tube"]["start"]), np.asarray(scene["tube"]["axis"])
    aim = start - np.asarray(scene["speaker"]["center"])
    np.testing.assert_allclose(scene["speaker"]["axis"], aim / np.linalg.norm(aim), atol=1e-12)
    if mount == "axial":
        position = start + 0.35 * axis
    else:
        side = np.cross(axis, [0, 0, 1])
        side /= np.linalg.norm(side)
        position = start + 0.21 * axis + 0.023 * side
    cfg["mic"].update(model="solid", mount=mount, position=position.tolist())
    mesh = build_mesh(cfg, 495)
    assert mesh.points.ndim == 2 and mesh.points.shape[1] == 3
    assert mesh.tets.ndim == 2 and mesh.tets.shape[1] == 4
    assert mesh.tets.min() == 0
    assert mesh.tets.max() == len(mesh.points) - 1
    assert mesh.info["tetrahedra"] == len(mesh.tets)
    assert mesh.info["actual_per_wavelength"] >= 0.999 * mesh.info["min_per_wavelength"]
    faces = np.vstack([mesh.tets[:, indices] for indices in combinations(range(4), 3)])
    unique_faces, adjacency = np.unique(np.sort(faces, axis=1), axis=0, return_counts=True)
    boundary_faces = np.vstack(list(mesh.boundaries.values()))
    assert len(boundary_faces) == len(unique_faces[adjacency == 1])
    np.testing.assert_array_equal(
        np.unique(np.sort(boundary_faces, axis=1), axis=0),
        unique_faces[adjacency == 1],
    )
    for name in ["left", "right", "front", "back", "bottom", "top", "speaker", "mic", "tube_wall", "tube_end"]:
        assert len(mesh.boundaries[name]) > 0
    assert "tube_start" not in mesh.boundaries
    for tag in ("speaker", "mic"):
        nominal = np.pi * cfg[tag]["radius"] ** 2
        area = triangle_area(mesh.points, mesh.boundaries[tag]).sum()
        assert 0.84 * nominal < area <= nominal * 1.002
    assert mesh.info["h_local"] < mesh.info["h_global"]
    h_surface = mesh.points[mesh.boundaries["mic"]]
    assert np.max(np.linalg.norm(h_surface - position, axis=-1)) <= cfg["mic"]["radius"] + 1e-7


def test_estimate_varies_with_frequency_preset_and_order():
    cfg = example()
    baseline = estimate_mesh(cfg, 420)
    faster_waves = estimate_mesh(cfg, 840)
    assert faster_waves["h_global"] < baseline["h_global"]
    assert faster_waves["tetrahedra"] > baseline["tetrahedra"]
    fine = deepcopy(cfg)
    fine["mesh"].update(preset="fine", order=2)
    estimate = estimate_mesh(fine, 420)
    assert estimate["dof"] > estimate["nodes"]


def test_rotated_tube_wall_clearance_accounts_for_radius():
    cfg = example()
    cfg["tube"]["start"][2] = 0.03
    with pytest.raises(ValueError, match="谐振管"):
        geometry_info(cfg)
