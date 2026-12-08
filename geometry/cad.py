"""Geometry is expressed in metres and yaw/pitch angles in degrees."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations
from threading import Lock

import numpy as np

ROOM_FACES = (("left", "right"), ("front", "back"), ("bottom", "top"))
PRESETS = {
    # Nominal characteristic lengths, minimum coverage measured on mesh edges,
    # and target local cells per circular feature radius.
    "preview": ((6, 4), (4, 3), 3.2),
    "standard": ((8, 5), (5, 4), 4.5),
    "fine": ((10, 7), (6, 5), 6.0),
}
GMSH_LOCK = Lock()


@dataclass
class MeshData:
    points: np.ndarray
    tets: np.ndarray
    boundaries: dict[str, np.ndarray]
    info: dict


def _unit(vector):
    length = np.linalg.norm(vector)
    if length < 1e-12:
        raise ValueError("无法从重合位置确定朝向")
    return vector / length


def _direction(yaw, pitch):
    yaw, pitch = np.deg2rad([yaw, pitch])
    return np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])


def _frame(item, axis):
    reference = [0, 0, 1] if abs(axis[2]) < 0.9999 else [0, 1, 0]
    right = _unit(np.cross(reference, axis))
    item.update(axis=axis.tolist(), right=right.tolist(), up=np.cross(axis, right).tolist())


def _assert_inside(low, high, room, label):
    clearance = max(2e-6, 1e-6 * max(room))
    if np.any(low < clearance) or np.any(high > room - clearance):
        raise ValueError(f"{label}与房壁相交或间隙过小")


def _cylinder_extent(start, end, axis, radius):
    half_width = radius * np.sqrt(np.maximum(0, 1 - axis**2))
    return np.minimum(start, end) - half_width, np.maximum(start, end) + half_width


def _tube_dimensions(tube):
    start = np.asarray(tube["start"], dtype=float)
    axis = np.asarray(tube["axis"], dtype=float)
    length, thickness = tube["length"], tube["thickness"]
    start_closed = tube["start_bc"]["kind"] != "open"
    end_closed = tube["end_bc"]["kind"] != "open"
    return start, axis, length, start_closed * thickness, end_closed * thickness


def _inside_tube_solid(samples, tube):
    if not tube["enabled"]:
        return np.zeros(len(samples), dtype=bool)
    start, axis, length, start_cap, end_cap = _tube_dimensions(tube)
    delta = samples - start
    station = delta @ axis
    radial = np.linalg.norm(delta - station[:, None] * axis, axis=1)
    within_solid = (station >= -start_cap) & (station <= length + end_cap)
    outside_bore = (radial >= tube["radius"]) | (station < 0) | (station > length)
    return within_solid & outside_bore & (radial <= tube["radius"] + tube["thickness"])


def _inside_speaker(samples, speaker):
    delta = samples - speaker["center"]
    forward = delta @ speaker["axis"]
    within_depth = (forward <= 0) & (forward >= -speaker["depth"])
    if speaker["body"] == "box":
        within_shape = (np.abs(delta @ speaker["right"]) <= speaker["width"] / 2) & (
            np.abs(delta @ speaker["up"]) <= speaker["height"] / 2
        )
    else:
        lateral = delta - forward[:, None] * speaker["axis"]
        within_shape = np.linalg.norm(lateral, axis=1) <= speaker["radius"]
    return within_depth & within_shape


def _inside_mic(samples, mic):
    if mic["model"] != "solid":
        return np.zeros(len(samples), dtype=bool)
    delta = samples - mic["position"]
    forward = delta @ mic["axis"]
    lateral = delta - forward[:, None] * mic["axis"]
    return (
        (forward <= 0)
        & (forward >= -mic["length"])
        & (np.linalg.norm(lateral, axis=1) <= mic["radius"])
    )


def _probe_points(center, radius, right, up):
    if radius == 0:
        return np.asarray([center])
    angle = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    ring = np.cos(angle)[:, None] * right + np.sin(angle)[:, None] * up
    return np.vstack([center, center + 0.5 * radius * ring, center + radius * ring])


def geometry_info(cfg):
    """Resolve the geometry for both visualization and CAD; validate clearances."""
    scene = {key: deepcopy(cfg[key]) for key in ("room", "tube", "speaker", "mic", "references")}
    room = np.asarray(scene["room"]["size"], dtype=float)
    tube, speaker, mic = (scene[key] for key in ("tube", "speaker", "mic"))
    tube.setdefault("enabled", True)
    start = np.asarray(tube["start"], dtype=float)
    tube_axis = _direction(tube["yaw"], tube["pitch"])
    end = start + tube["length"] * tube_axis
    _frame(tube, tube_axis)
    tube["end"] = end.tolist()
    if tube["enabled"]:
        _, _, _, start_cap, end_cap = _tube_dimensions(tube)
        extent = _cylinder_extent(
            start - start_cap * tube_axis,
            end + end_cap * tube_axis,
            tube_axis,
            tube["radius"] + tube["thickness"],
        )
        _assert_inside(*extent, room, "谐振管")

    piston = np.asarray(speaker["center"], dtype=float)
    speaker_axis = _direction(speaker["yaw"], speaker["pitch"])
    if speaker["auto_aim"]:
        # In the empty-room control keep aiming at the original reference opening.
        speaker_axis = _unit((end if speaker["aim_end"] == "end" else start) - piston)
    _frame(speaker, speaker_axis)
    back = piston - speaker["depth"] * speaker_axis
    speaker["back"] = back.tolist()
    if speaker["body"] == "box":
        half_width = np.abs(speaker["right"]) * speaker["width"] / 2
        half_width += np.abs(speaker["up"]) * speaker["height"] / 2
        extent = np.minimum(back, piston) - half_width, np.maximum(back, piston) + half_width
        if speaker["radius"] >= min(speaker["width"], speaker["height"]) / 2:
            raise ValueError("扬声器活塞必须完全位于箱体前面板内部")
    else:
        extent = _cylinder_extent(back, piston, speaker_axis, speaker["radius"])
    _assert_inside(*extent, room, "扬声器箱体")

    center = np.asarray(mic["position"], dtype=float)
    mic_axis = _direction(mic["yaw"], mic["pitch"])
    mount = mic["mount"]
    if mic["model"] == "solid" and mount != "free":
        delta = center - start
        station = delta @ tube_axis
        lateral = delta - station * tube_axis
        if mount == "axial":
            mic_axis = tube_axis if station <= tube["length"] / 2 else -tube_axis
        else:
            direction = -lateral if np.linalg.norm(lateral) >= 1e-10 else (
                mic_axis - (mic_axis @ tube_axis) * tube_axis
            )
            if np.linalg.norm(direction) < 1e-10:
                direction = np.asarray(tube["right"])
            mic_axis = _unit(direction)
    _frame(mic, mic_axis)
    back = center - mic["length"] * mic_axis
    mic["back"] = back.tolist()
    if mic["model"] == "solid":
        extent = _cylinder_extent(back, center, mic_axis, mic["radius"])
    elif mic["model"] == "disk":
        extent = _cylinder_extent(center, center, mic_axis, mic["radius"])
    else:
        extent = center, center
    _assert_inside(*extent, room, "麦克风")

    radius = mic["radius"] if mic["model"] != "point" else 0
    samples = _probe_points(center, radius, mic["right"], mic["up"])
    if np.any(_inside_speaker(samples, speaker) | _inside_tube_solid(samples, tube)):
        raise ValueError("麦克风的测量位置或感声面与扬声器或谐振管实体相交")
    if scene["references"]:
        references = np.asarray(scene["references"], dtype=float)
        _assert_inside(references.min(axis=0), references.max(axis=0), room, "参考探针")
        if np.any(
            _inside_speaker(references, speaker)
            | _inside_tube_solid(references, tube)
            | _inside_mic(references, mic)
        ):
            raise ValueError("房间参考探针位于实体内部")
    return scene


def _sizes(cfg, scene, fmax):
    from config import air_properties

    if not np.isfinite(fmax) or fmax <= 0:
        raise ValueError("网格设计频率必须大于 0")
    c, _ = air_properties(cfg)
    options = cfg["mesh"]
    p1, p2, local_divisor = PRESETS[options["preset"]]
    nominal, minimum = p2 if options["order"] == 2 else p1
    wavelength = c / fmax
    h_global = min(wavelength / nominal, min(scene["room"]["size"]) / 4)
    if options.get("max_size"):
        h_global = min(h_global, options["max_size"])
    radii = {"speaker": scene["speaker"]["radius"]}
    if scene["tube"]["enabled"]:
        radii["tube"] = scene["tube"]["radius"]
    if scene["mic"]["model"] in {"disk", "solid"}:
        radii["mic"] = scene["mic"]["radius"]
    local = {name: min(h_global, radius / local_divisor) for name, radius in radii.items()}
    if options.get("local_size"):
        local = {name: min(size, options["local_size"]) for name, size in local.items()}
    return h_global, local, radii, wavelength, nominal, minimum


def estimate_mesh(cfg, fmax):
    """Estimate mesh cost from target element size and local feature volumes."""
    scene = geometry_info(cfg)
    h_global, local, radii, wavelength, nominal, minimum = _sizes(cfg, scene, fmax)
    volume = float(np.prod(scene["room"]["size"]))
    # Approximate only the strongly refined portion of each gradation envelope.
    refined = 0.0
    for name, radius in radii.items():
        length = {
            "speaker": 0.4 * scene["speaker"]["depth"],
            "tube": scene["tube"]["length"],
            "mic": 0.4 * scene["mic"]["length"],
        }[name]
        core_volume = np.pi * (1.35 * radius)**2 * (length + radius)
        refined += core_volume * max(0, local[name]**-3 - h_global**-3)
    # Include the graded transition and tightening that the longest-edge check
    # may require. These factors were calibrated on the compact room mesh.
    tetrahedra = max(1, round(14.0 * volume / h_global**3 + 14.0 * refined))
    nodes = max(4, round(tetrahedra / 5.4))
    dof = nodes if cfg["mesh"]["order"] == 1 else round(nodes + 1.2 * tetrahedra)
    return {
        "estimated": True, "nodes": nodes, "tetrahedra": tetrahedra, "dof": dof,
        "h_global": h_global, "h_local": min(local.values()),
        "wavelength": wavelength, "per_wavelength": nominal,
        "min_per_wavelength": minimum,
    }


def _cylinder(occ, start, end, radius):
    return (3, occ.addCylinder(*start, *(end - start), radius))


def _tube_solid(occ, tube):
    start, axis, length, start_cap, end_cap = _tube_dimensions(tube)
    radius, thickness = tube["radius"], tube["thickness"]
    end = start + length * axis
    outside = _cylinder(occ, start - start_cap * axis, end + end_cap * axis, radius + thickness)
    # Extend the cutting bore at open ends; this removes coincident Boolean sheets.
    overlap = max(2e-5, 0.1 * thickness)
    bore_start = start if start_cap else start - overlap * axis
    bore_end = end if end_cap else end + overlap * axis
    bore = _cylinder(occ, bore_start, bore_end, radius)
    result, _ = occ.cut([outside], [bore])
    return [entity for entity in result if entity[0] == 3]


def _speaker_solid(occ, speaker):
    center = np.asarray(speaker["center"])
    back = np.asarray(speaker["back"])
    if speaker["body"] == "cylinder":
        return _cylinder(occ, back, center, speaker["radius"])
    width, height, depth = (speaker[key] for key in ("width", "height", "depth"))
    tag = occ.addBox(-depth, -width / 2, -height / 2, depth, width, height)
    transform = np.eye(4)
    transform[:3] = np.column_stack([speaker["axis"], speaker["right"], speaker["up"], center])
    occ.affineTransform([(3, tag)], transform.flatten())
    return (3, tag)


def _overlap_volume(occ, a, b):
    if not a or not b:
        return 0
    common, _ = occ.intersect(occ.copy(a), occ.copy(b))
    volume = sum(occ.getMass(3, tag) for dim, tag in common if dim == 3)
    occ.remove(common, recursive=True)
    return volume


def _construct(gmsh, scene):
    occ = gmsh.model.occ
    room = (3, occ.addBox(0, 0, 0, *scene["room"]["size"]))
    tube, speaker, mic = (scene[name] for name in ("tube", "speaker", "mic"))
    tube_parts = _tube_solid(occ, tube) if tube["enabled"] else []
    speaker_body = _speaker_solid(occ, speaker)
    mic_parts = []
    if mic["model"] == "solid":
        mic_parts = [_cylinder(occ, np.asarray(mic["back"]), np.asarray(mic["position"]), mic["radius"])]
    if _overlap_volume(occ, [speaker_body], tube_parts + mic_parts) > 1e-11:
        raise ValueError("扬声器箱体与谐振管或麦克风相交")
    if mic_parts and tube_parts and mic["mount"] == "free":
        if _overlap_volume(occ, mic_parts, tube_parts) > 1e-11:
            raise ValueError("自由安装的麦克风探头与管壁相交，请选择轴向或径向插入")
    # Fusing the shaft and shell makes a sealed penetration with a conforming fluid boundary.
    solids = tube_parts + mic_parts
    if tube_parts and mic_parts:
        solids, _ = occ.fuse(tube_parts, mic_parts)
        solids = [entity for entity in solids if entity[0] == 3]
    fluid, _ = occ.cut([room], [speaker_body, *solids])
    fluid = [entity for entity in fluid if entity[0] == 3]
    if not fluid:
        raise ValueError("布尔运算后没有空气域")
    if speaker["body"] == "box":
        # Imprint the circular membrane on the flush front face of the rigid enclosure.
        face = occ.addDisk(*speaker["center"], speaker["radius"], speaker["radius"], zAxis=speaker["axis"])
        fragments, _ = occ.fragment(fluid, [(2, face)])
        fluid = [entity for entity in fragments if entity[0] == 3]
    occ.synchronize()
    return fluid


def _range_in_cylinder(vertices, center, axis):
    delta = vertices - center
    station = delta @ axis
    lateral = delta - station[..., None] * axis
    return station, np.linalg.norm(lateral, axis=-1)


def _face_groups(gmsh, fluid, scene):
    """Classify exact CAD surfaces for local sizing by their center of mass."""
    occ = gmsh.model.occ
    faces = [tag for dim, tag in gmsh.model.getBoundary(fluid, combined=True, oriented=False) if dim == 2]
    groups = {name: [] for name in ("tube", "speaker", "mic")}
    room = np.asarray(scene["room"]["size"])
    tube, speaker, mic = (scene[name] for name in ("tube", "speaker", "mic"))
    tolerance = 5e-7
    for face in faces:
        location = np.asarray(occ.getCenterOfMass(2, face))
        if np.any(np.abs(location) < tolerance) or np.any(np.abs(location - room) < tolerance):
            continue
        rel = location - speaker["center"]
        depth = rel @ speaker["axis"]
        if speaker["body"] == "box":
            within = (
                abs(rel @ speaker["right"]) <= speaker["width"] / 2 + tolerance
                and abs(rel @ speaker["up"]) <= speaker["height"] / 2 + tolerance
            )
        else:
            within = np.linalg.norm(rel - depth * np.asarray(speaker["axis"])) <= speaker["radius"] + tolerance
        if within and -speaker["depth"] - tolerance <= depth <= tolerance:
            groups["speaker"].append(face)
            continue
        if mic["model"] == "solid":
            station, radial = _range_in_cylinder(location, mic["position"], mic["axis"])
            if radial <= mic["radius"] + tolerance and -mic["length"] - tolerance <= station <= tolerance:
                groups["mic"].append(face)
                continue
        if tube["enabled"]:
            groups["tube"].append(face)
    return faces, groups


def _refinement_field(gmsh, groups, scene, h_global, local, radii):
    fields = gmsh.model.mesh.field
    thresholds = []
    for name, size in local.items():
        faces = groups[name]
        if name == "mic" and scene["mic"]["model"] == "disk":
            # The virtual disk remains transparent to the solver. Auxiliary CAD
            # points guide sizing but are not embedded or extracted as FEM nodes.
            points = _probe_points(
                np.asarray(scene["mic"]["position"]), radii[name],
                scene["mic"]["right"], scene["mic"]["up"],
            )
            point_tags = [gmsh.model.occ.addPoint(*point) for point in points[::8]]
            gmsh.model.occ.synchronize()
        else:
            point_tags = []
        if not faces and not point_tags:
            continue
        distance = fields.add("Distance")
        fields.setNumber(distance, "Sampling", 34)
        if faces:
            edges = {
                tag for dim, tag in gmsh.model.getBoundary(
                    [(2, surface) for surface in faces], combined=False, oriented=False
                ) if dim == 1
            }
            fields.setNumbers(distance, "SurfacesList", faces)
            if edges:
                fields.setNumbers(distance, "CurvesList", sorted(edges))
        if point_tags:
            fields.setNumbers(distance, "PointsList", point_tags)
        far = fields.add("Threshold")
        fields.setNumber(far, "InField", distance)
        fields.setNumber(far, "SizeMin", min(size, h_global))
        fields.setNumber(far, "SizeMax", h_global)
        fields.setNumber(far, "DistMin", 0.95 * radii[name])
        fields.setNumber(far, "DistMax", max(3 * radii[name], 0.8 * h_global))
        thresholds.append(far)
    if thresholds:
        minimum = fields.add("Min")
        fields.setNumbers(minimum, "FieldsList", thresholds)
        fields.setAsBackgroundMesh(minimum)


def _tag_triangles(vertices, scene):
    """Detect the CAD support of each flat mesh facet from its vertices."""
    names = np.full(len(vertices), "rigid", dtype="<U20")
    room = scene["room"]["size"]
    tube, speaker, mic = (scene[key] for key in ("tube", "speaker", "mic"))
    tolerance = max(6e-7, max(room) * 1e-7)
    for axis, sides in enumerate(ROOM_FACES):
        for wall, level in zip(sides, (0.0, room[axis]), strict=True):
            same_plane = (np.abs(vertices[:, :, axis] - level) < tolerance).all(axis=1)
            names[same_plane] = wall
    if tube["enabled"]:
        start, axis, length, start_cap, end_cap = _tube_dimensions(tube)
        station, radial = _range_in_cylinder(vertices, start, axis)
        radius, thick = tube["radius"], tube["thickness"]
        within_length = ((station >= -start_cap - tolerance) & (station <= length + end_cap + tolerance)).all(axis=1)
        within_radius = ((radial >= radius - tolerance) & (radial <= radius + thick + tolerance)).all(axis=1)
        names[within_length & within_radius] = "tube_wall"
        for end_name, plane, cap, sign in (
            ("tube_start", 0.0, start_cap, -1), ("tube_end", length, end_cap, 1),
        ):
            if cap:
                within_bore = (radial <= radius + tolerance).all(axis=1)
                names[within_bore & (np.abs(station - plane) < tolerance).all(axis=1)] = end_name
                exterior = (np.abs(station - (plane + sign * cap)) < tolerance).all(axis=1)
                names[exterior & (radial <= radius + thick + tolerance).all(axis=1)] = "rigid"
    station, radial = _range_in_cylinder(vertices, speaker["center"], speaker["axis"])
    names[((np.abs(station) < tolerance) & (radial <= speaker["radius"] + tolerance)).all(axis=1)] = "speaker"
    if mic["model"] == "solid":
        station, radial = _range_in_cylinder(vertices, mic["position"], mic["axis"])
        names[((np.abs(station) < tolerance) & (radial <= mic["radius"] + tolerance)).all(axis=1)] = "mic"
    return names


def _mesh_connectivity(gmsh, faces):
    node_tags, flat_points, _ = gmsh.model.mesh.getNodes()
    coordinates = flat_points.reshape(-1, 3)
    _, tet_nodes = gmsh.model.mesh.getElementsByType(4)
    if not len(tet_nodes):
        raise ValueError("Gmsh 未生成可用的四面体网格")
    used = np.unique(tet_nodes)
    sorter = np.argsort(node_tags)
    points = coordinates[sorter[np.searchsorted(node_tags, used, sorter=sorter)]]
    tetrahedra = np.searchsorted(used, tet_nodes).reshape(-1, 4).astype(np.int32)
    facet_tags = np.concatenate([gmsh.model.mesh.getElementsByType(2, face)[1] for face in faces])
    triangles = np.searchsorted(used, facet_tags).reshape(-1, 3).astype(np.int32)
    if np.any(triangles >= len(used)) or not np.array_equal(used[triangles.ravel()], facet_tags):
        raise ValueError("边界三角形与四面体流体域不共形")
    return points, tetrahedra, triangles


def _longest_edge(points, tetrahedra):
    return max(
        np.linalg.norm(points[tetrahedra[:, a]] - points[tetrahedra[:, b]], axis=1).max()
        for a, b in combinations(range(4), 2)
    )


def _generate(gmsh, scene, cfg, fmax, check):
    h_global, local, radii, wavelength, nominal, minimum = _sizes(cfg, scene, fmax)
    try:
        fluid = _construct(gmsh, scene)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Gmsh 无法构建三维流体域：{exc}") from exc
    check()
    faces, groups = _face_groups(gmsh, fluid, scene)
    settings = {
        "Mesh.MeshSizeFromPoints": 0, "Mesh.MeshSizeFromCurvature": 0,
        "Mesh.MeshSizeExtendFromBoundary": 0, "Mesh.Algorithm3D": 1,
        "Mesh.MeshSizeMin": min(local.values()) * 0.6,
        "Mesh.Optimize": 1, "Mesh.RandomSeed": 17,
    }
    for option, value in settings.items():
        gmsh.option.setNumber(option, value)
    _refinement_field(gmsh, groups, scene, h_global, local, radii)
    h_max = h_global
    max_edge = wavelength / minimum
    for _ in range(4):
        gmsh.option.setNumber("Mesh.MeshSizeMax", h_max)
        try:
            gmsh.model.mesh.generate(3)
        except Exception as exc:
            raise ValueError(f"Gmsh 无法生成有效流体网格：{exc}") from exc
        check()
        points, tetrahedra, triangles = _mesh_connectivity(gmsh, faces)
        longest = _longest_edge(points, tetrahedra)
        if longest <= max_edge * 1.001:
            break
        gmsh.model.mesh.clear()
        h_max *= float(0.95 * max_edge / longest)
    else:
        raise ValueError("网格最长边未达到所选预设的最低波长分辨率，请减小网格尺寸")
    names = _tag_triangles(points[triangles], scene)
    boundaries = {str(name): triangles[names == name] for name in np.unique(names)}
    required = {wall for pair in ROOM_FACES for wall in pair} | {"speaker"}
    if scene["mic"]["model"] == "solid":
        required.add("mic")
    if scene["tube"]["enabled"]:
        required.add("tube_wall")
        for end in ("start", "end"):
            if scene["tube"][f"{end}_bc"]["kind"] != "open":
                required.add(f"tube_{end}")
    if missing := required - boundaries.keys():
        raise ValueError(f"几何边界标记缺失：{', '.join(sorted(missing))}")

    dof = len(points)
    if cfg["mesh"]["order"] == 2:
        edges = np.concatenate([tetrahedra[:, [a, b]] for a, b in combinations(range(4), 2)], axis=0)
        dof += len(np.unique(np.sort(edges, axis=1), axis=0))
    info = {
        "estimated": False, "nodes": len(points), "tetrahedra": len(tetrahedra), "dof": dof,
        "h_global": h_max, "h_local": min(local.values()), "wavelength": wavelength,
        "per_wavelength": nominal, "min_per_wavelength": minimum,
        "edge_max": float(longest), "actual_per_wavelength": float(wavelength / longest),
        "boundary_triangles": len(triangles), "fluid_regions": len(fluid),
    }
    return MeshData(points, tetrahedra, boundaries, info)


def build_mesh(cfg, fmax, check=None):
    """Build a conforming tetrahedral air mesh with named physical boundary facets."""
    import gmsh

    if check is None:
        def check():
            return None
    scene = geometry_info(cfg)
    check()
    with GMSH_LOCK:
        gmsh.initialize(readConfigFiles=False, interruptible=False)
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            # Fixed thread count and random seed keep benchmark meshes reproducible.
            gmsh.option.setNumber("General.NumThreads", 1)
            gmsh.model.add("acoustic_fluid")
            return _generate(gmsh, scene, cfg, fmax, check)
        finally:
            gmsh.finalize()
