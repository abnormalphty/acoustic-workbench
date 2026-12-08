"""Numerical regressions for the three-dimensional acoustic model."""

from types import SimpleNamespace

import numpy as np
import pytest
from skfem import MeshTet


def tensor_mesh(x, y, z):
    mesh = MeshTet.init_tensor(x, y, z)
    points = mesh.p.T.copy()
    surface = mesh.facets[:, mesh.boundary_facets()].T
    centers = points[surface].mean(axis=1)
    boundaries = {
        name: surface[np.isclose(centers[:, axis], value)]
        for name, axis, value in [
            ("left", 0, x[0]), ("right", 0, x[-1]),
            ("front", 1, y[0]), ("back", 1, y[-1]),
            ("bottom", 2, z[0]), ("top", 2, z[-1]),
        ]
    }
    return SimpleNamespace(points=points, tets=mesh.t.T.copy(), boundaries=boundaries, info={})


def test_rigid_box_modes():
    from solver import eigenfrequencies

    c = 343.0
    lengths = np.array([1.6, 1.2, 1.1])
    mesh = tensor_mesh(*(np.linspace(0, side, 9) for side in lengths))
    frequency = eigenfrequencies(mesh, c=c, order=2, count=4)
    modes = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]])
    theory = c / 2 * np.linalg.norm(modes / lengths, axis=1)
    relative = np.abs(frequency / theory - 1)
    print(f"Rigid room modes [Hz]: FEM {frequency}; theory {theory}; error [%] {100 * relative}")
    assert np.max(relative) < 0.01


@pytest.mark.parametrize("order", [1, 2])
def test_pressure_interpolation_and_velocity(order):
    from solver import prepare

    mesh = tensor_mesh(*(np.linspace(0, 1, 4) for _ in range(3)))
    cfg = {
        "room": {"walls": {}},
        "air": {"mode": "manual", "c": 343.0, "rho": 1.2, "alpha0": 0, "alpha1": 0},
        "tube": {"enabled": False}, "speaker": {"velocity": 0},
        "mic": {"model": "point", "position": [0.4, 0.5, 0.6]},
        "references": [[0.1, 0.2, 0.3]], "mesh": {"order": order, "solver": "direct"},
    }
    model = prepare(cfg, mesh, scene={"mic": cfg["mic"]})
    points = np.array([[0.1, 0.2, 0.3], [0.44, 0.53, 0.66], [1.0, 0.4, 0.5], [1.1, 0, 0]])
    gradient = np.array([3 + 1j, -2j, 5])
    pressure = 1 + model.basis.doflocs.T @ gradient
    pred = model.sample(pressure, points)
    np.testing.assert_allclose(pred[:3], 1 + points[:3] @ gradient)
    assert np.isnan(pred[-1])
    velocity = model.velocity(pressure, points, 100.0)
    expected_velocity = -gradient / (1j * 2 * np.pi * 100 * 1.2)
    np.testing.assert_allclose(velocity[:3], np.tile(expected_velocity, (3, 1)), atol=1e-12)
    np.testing.assert_allclose(model.node_pressure(pressure), 1 + mesh.points @ gradient)


def occ_mesh(domain, face_labels, h, local_size=None, refine=None):
    """Build a simple Gmsh reference domain independently of the application CAD."""
    import gmsh

    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        if refine is None:
            gmsh.option.setNumber("Mesh.MeshSizeMin", min(h, local_size or h))
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.model.add("validation")
        volumes = domain(gmsh.model.occ)
        gmsh.model.occ.synchronize()
        faces = [tag for dim, tag in gmsh.model.getBoundary(volumes, oriented=False) if dim == 2]
        labels = face_labels(gmsh, faces)
        if local_size:
            distance = gmsh.model.mesh.field.add("Distance")
            gmsh.model.mesh.field.setNumbers(distance, "SurfacesList", labels["mic"])
            threshold = gmsh.model.mesh.field.add("Threshold")
            gmsh.model.mesh.field.setNumber(threshold, "InField", distance)
            gmsh.model.mesh.field.setNumber(threshold, "SizeMin", local_size)
            gmsh.model.mesh.field.setNumber(threshold, "SizeMax", h)
            gmsh.model.mesh.field.setNumber(threshold, "DistMin", local_size)
            gmsh.model.mesh.field.setNumber(threshold, "DistMax", 4 * local_size)
            gmsh.model.mesh.field.setAsBackgroundMesh(threshold)
        if refine is not None:
            gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
            refine(gmsh.model.mesh.field)
        gmsh.model.mesh.generate(3)
        tags, raw_points, _ = gmsh.model.mesh.getNodes()
        order = np.argsort(tags)
        points = raw_points.reshape(-1, 3)[order]
        tags = tags[order]
        tets = np.searchsorted(tags, gmsh.model.mesh.getElementsByType(4)[1]).reshape(-1, 4)
        boundary = {
            name: np.concatenate([
                np.searchsorted(tags, gmsh.model.mesh.getElementsByType(2, face)[1]).reshape(-1, 3)
                for face in group
            ])
            for name, group in labels.items() if group
        }
        return SimpleNamespace(points=points, tets=tets, boundaries=boundary, info={})
    finally:
        gmsh.finalize()


def test_rigid_cylinder_longitudinal_modes():
    from solver import eigenfrequencies

    c, radius, length = 343.0, 0.035, 0.50

    def domain(occ):
        return [(3, occ.addCylinder(0, 0, 0, length, 0, 0, radius))]

    def faces(gmsh, surfaces):
        return {"tip": [face for face in surfaces
                        if np.isclose(gmsh.model.occ.getCenterOfMass(2, face)[0], length)]}

    mesh = occ_mesh(domain, faces, 0.022)
    for release, modes in [((), np.arange(1, 4)), (("tip",), np.arange(0.5, 3))]:
        frequency = eigenfrequencies(mesh, c=c, order=2, count=3, pressure_release=release)
        theory = c * modes / (2 * length)
        relative = np.abs(frequency / theory - 1)
        label = "Rigid / p=0" if release else "Rigid / rigid"
        print(f"{label} cylinder modes [Hz]: FEM {frequency}; theory {theory}; error [%] {100 * relative}")
        assert np.max(relative) < 0.01


@pytest.mark.parametrize("method", ["direct", "gmres", "bicgstab"])
def test_piston_sign_and_matched_boundary(method):
    from config import default_config
    from solver import prepare

    x = np.linspace(0, 1.0, 9)
    lateral = np.linspace(0, 0.30, 4)
    mesh = tensor_mesh(x, lateral, lateral)
    mesh.boundaries["speaker"] = mesh.boundaries.pop("left")
    cfg = default_config()
    cfg["air"].update(mode="manual", c=343.0, rho=1.2, alpha0=0, alpha1=0)
    cfg["tube"]["enabled"] = False
    cfg["room"]["walls"]["right"].update(kind="absorption", alpha=1.0)
    cfg["mic"]["position"] = [0.5, 0.15, 0.15]
    cfg["references"] = []
    cfg["mesh"].update(order=2, solver=method)
    model = prepare(cfg, mesh, scene={"mic": cfg["mic"]})
    frequency = 171.5
    pressure = model.solve(frequency)
    microphone = complex(*model.response(pressure)["mic"])
    theory = 1.2 * 343 * cfg["speaker"]["velocity"] * np.exp(-1j * np.pi / 2)
    assert abs(microphone / theory - 1) < 8e-4
    assert model.last_residual < 1e-7
    cell_type, cells = model.vtu_cells()
    positions = model.basis.doflocs.T[cells[0]]
    edges = [[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]]
    assert cell_type == "tetra10"
    np.testing.assert_allclose(positions[4:], positions[edges].mean(axis=1))


def _absorption(cfg, alpha):
    cfg["room"]["walls"] = {
        name: {"kind": "absorption", "alpha": alpha}
        for name in cfg["room"]["walls"]
    }


def _responses(cfg, frequencies):
    from geometry import build_mesh
    from solver import prepare

    model = prepare(cfg, build_mesh(cfg, max(frequencies)))
    return np.array([complex(*model.response(model.solve(f))["mic"]) for f in frequencies])


def test_unflanged_three_dimensional_end_correction():
    from config import air_properties, default_config
    from scipy.optimize import minimize_scalar
    from solver import prepare

    room = [1.45, 1.12, 1.05]
    start = np.array([0.52, 0.56, 0.525])
    length, radius, wall = 0.56, 0.05, 0.003
    cfg = default_config()
    cfg["room"]["size"] = room
    cfg["tube"].update(start=start.tolist(), length=length, radius=radius, thickness=wall)
    cfg["mic"]["position"] = (start + [length - 0.04, 0, 0]).tolist()
    cfg["references"] = []
    cfg["mesh"].update(order=2, solver="gmres")
    cfg["air"].update(alpha0=0.01, alpha1=0.002)
    _absorption(cfg, 0.99)

    def domain(occ):
        outer = occ.addCylinder(*start, length + wall, 0, 0, radius + wall)
        inner = occ.addCylinder(*(start - [0.001, 0, 0]), length + 0.001, 0, 0, radius)
        shell = occ.cut([(3, outer)], [(3, inner)])[0]
        return occ.cut([(3, occ.addBox(0, 0, 0, *room))], shell)[0]

    def faces(gmsh, surfaces):
        extents = {face: np.asarray(gmsh.model.getBoundingBox(2, face)).reshape(2, 3)
                   for face in surfaces}
        locations = [
            ("left", 0, 0), ("right", 0, room[0]), ("front", 1, 0), ("back", 1, room[1]),
            ("bottom", 2, 0), ("top", 2, room[2]),
            # Drive from the inside of the closed cap to isolate radiation at
            # the open end from the scattering of a separate speaker body.
            ("speaker", 0, start[0] + length),
        ]
        return {name: [face for face, bbox in extents.items()
                       if np.allclose(bbox[:, axis], value, atol=1e-6)]
                for name, axis, value in locations}

    def refine(fields):
        tube_field = fields.add("Box")
        opening = fields.add("Ball")
        box_limits = {
            "VIn": 0.023, "VOut": 0.29, "Thickness": 0.12,
            "XMin": start[0] - 0.08, "XMax": start[0] + length + 0.08,
            "YMin": start[1] - 0.085, "YMax": start[1] + 0.085,
            "ZMin": start[2] - 0.085, "ZMax": start[2] + 0.085,
        }
        lip_limits = {
            "VIn": 0.014, "VOut": 0.28, "Radius": 0.065, "Thickness": 0.12,
            "XCenter": start[0], "YCenter": start[1], "ZCenter": start[2],
        }
        for tag, limits in ((tube_field, box_limits), (opening, lip_limits)):
            for key, value in limits.items():
                fields.setNumber(tag, key, value)
        mesh_field = fields.add("Min")
        fields.setNumbers(mesh_field, "FieldsList", [tube_field, opening])
        fields.setAsBackgroundMesh(mesh_field)

    mesh = occ_mesh(domain, faces, h=0.29, refine=refine)
    model = prepare(cfg, mesh, scene={"mic": cfg["mic"]})
    ideal = air_properties(cfg)[0] / (4 * length)

    def objective(frequency):
        return -abs(complex(*model.response(model.solve(frequency))["mic"]))

    result = minimize_scalar(objective, bounds=(ideal * 0.91, ideal * 0.98),
                             method="bounded", options={"xatol": 0.04})
    correction = (air_properties(cfg)[0] / (4 * result.x) - length) / radius
    print(f"Open-tube end correction: peak {result.x:.4f} Hz vs p=0 {ideal:.4f} Hz; ΔL/R = {correction:.4f}")
    assert result.success
    assert result.x < 0.98 * ideal
    assert 0.5 < correction < 0.75


def test_room_mode_changes_tube_drive_from_node_to_antinode():
    from config import air_properties, default_config

    cfg = default_config()
    cfg["tube"].update(radius=0.040, thickness=0.003, length=0.47)
    cfg["speaker"].update(center=[0.18, 0.29, 0.48], yaw=90, pitch=0, auto_aim=False)
    frequency = air_properties(cfg)[0] / (2 * cfg["room"]["size"][0])
    responses = []
    for x in (0.80, 0.24):
        cfg["tube"]["start"] = [x, 0.61, 0.52]
        cfg["mic"]["position"] = [x + 0.41, 0.61, 0.52]
        responses.append(abs(_responses(cfg, [frequency])[0]))
    ratio = responses[1] / responses[0]
    print(f"Room mode x at {frequency:.4f} Hz: node/antinode [Pa] {responses}; antinode/node {ratio:.3f}×")
    assert ratio > 2


def test_high_absorption_approaches_enlarged_room_reference():
    from config import default_config

    from copy import deepcopy

    cfg = default_config()
    cfg["tube"].update(radius=0.046, thickness=0.003, length=0.51)
    cfg["mic"]["position"] = [1.02, 0.61, 0.52]
    cfg["speaker"]["radius"] = 0.048
    frequencies = [91.0, 110.0, 139.0]
    expanded = deepcopy(cfg)
    margin = 0.42
    expanded["room"]["size"] = [width + 2 * margin for width in cfg["room"]["size"]]
    for part, name in (("tube", "start"), ("speaker", "center"), ("mic", "position")):
        expanded[part][name] = [coordinate + margin for coordinate in expanded[part][name]]
    expanded["references"] = []
    _absorption(expanded, 0.99)
    reference = _responses(expanded, frequencies)
    errors = []
    for alpha in (0.01, 0.75, 0.99):
        _absorption(cfg, alpha)
        response = _responses(cfg, frequencies)
        errors.append(np.linalg.norm(response - reference) / np.linalg.norm(reference))
    print(f"Room impedance relative complex FRF distance to enlarged α=0.99 room at {frequencies} Hz; "
          f"α=0.01,0.75,0.99: {np.array(errors) * 100}%")
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 0.25


def test_solid_microphone_converges_to_ideal_point():
    from config import default_config
    from solver import prepare

    length, cross, x_front = 0.74, 0.36, 0.37
    center = np.array([x_front, cross / 2, cross / 2])
    cfg = default_config()
    cfg["tube"]["enabled"] = False
    cfg["room"]["walls"]["right"].update(kind="absorption", alpha=1.0)
    cfg["air"].update(mode="manual", c=343.0, rho=1.2, alpha0=0, alpha1=0)
    cfg["mesh"].update(order=2)
    cfg["mic"]["position"] = center.tolist()
    cfg["references"] = []
    frequency = 190.0

    def microphone(radius):
        def domain(occ):
            box = [(3, occ.addBox(0, 0, 0, length, cross, cross))]
            if radius is None:
                return box
            body = occ.addCylinder(*center, 2 * radius, 0, 0, radius)
            return occ.cut(box, [(3, body)])[0]

        def faces(gmsh, surfaces):
            extents = {face: np.asarray(gmsh.model.getBoundingBox(2, face))[[0, 3]] for face in surfaces}
            return {
                name: [face for face, x in extents.items() if np.allclose(x, axial, atol=1e-6)]
                for name, axial in (("speaker", 0), ("right", length), ("mic", x_front))
            }

        mesh = occ_mesh(domain, faces, h=0.10, local_size=radius / 2.5 if radius else None)
        cfg["mic"]["model"] = "point" if radius is None else "solid"
        model = prepare(cfg, mesh, scene={"mic": cfg["mic"]})
        return complex(*model.response(model.solve(frequency))["mic"])

    reference = microphone(None)
    radii = (0.065, 0.042, 0.026, 0.009)
    errors = [abs(microphone(radius) / reference - 1) for radius in radii]
    print(f"Rigid cylindrical mic relative complex error vs ideal point, radius [m] {radii}, "
          f"body length = 2r: {100 * np.array(errors)}%")
    assert np.all(np.diff(errors) < 0)
    assert errors[-1] < 0.02


def test_virtual_microphone_averages_complex_pressure_before_magnitude():
    from config import default_config
    from solver import prepare

    mesh = tensor_mesh(*(np.linspace(0, 1, 5) for _ in range(3)))
    cfg = default_config()
    cfg["tube"]["enabled"] = False
    cfg["speaker"]["velocity"] = 0
    cfg["mic"].update(model="disk", position=[0.5, 0.5, 0.5], radius=0.17)
    cfg["mesh"]["order"] = 2
    cfg["references"] = []
    model = prepare(cfg, mesh, scene={"mic": cfg["mic"] | {"axis": [0, 0, 1]}})
    x, y, _ = model.basis.doflocs - 0.5
    pressure = 4 - 2j + x**2 + 3j * y**2 + (1 + 4j) * x
    sample = complex(*model.response(pressure)["mic"])
    expected = 4 - 2j + (1 + 3j) * cfg["mic"]["radius"] ** 2 / 4
    assert abs(sample - expected) < 1e-12
