"""Assemble the tetrahedral Helmholtz problem in pressure degrees of freedom."""

from collections.abc import Callable
from dataclasses import dataclass
import warnings

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, MatrixRankWarning, bicgstab, eigsh, gmres, spilu, spsolve
from skfem import Basis, ElementTetP1, ElementTetP2, FacetBasis, LinearForm, MeshTet, asm
from skfem.models.poisson import laplace, mass

from config import air_properties

from .sampling import TetrahedralSampler, disk_quadrature

Callback = Callable[[], None]
WALLS = ("left", "right", "front", "back", "bottom", "top")


@LinearForm
def surface_integral(v, w):
    return v


def _no_check():
    pass


def _basis_and_facets(mesh_data, order):
    mesh = MeshTet(np.asarray(mesh_data.points).T.copy(), np.asarray(mesh_data.tets).T.copy())
    element = ElementTetP2() if order == 2 else ElementTetP1()
    basis = Basis(mesh, element, intorder=2 * order)
    boundary_lookup = {
        tuple(sorted(mesh.facets[:, index])): int(index)
        for index in mesh.boundary_facets()
    }
    boundaries = {
        name: np.asarray([boundary_lookup[tuple(sorted(nodes))] for nodes in triangles], dtype=np.int32)
        for name, triangles in mesh_data.boundaries.items()
    }
    return basis, boundaries


def _boundary_conditions(cfg):
    yield from ((wall, cfg["room"]["walls"].get(wall, {})) for wall in WALLS)
    if cfg["tube"]["enabled"]:
        for tag, key in (("tube_start", "start_bc"), ("tube_end", "end_bc"), ("tube_wall", "wall_bc")):
            yield tag, cfg["tube"][key]
    if cfg["mic"]["model"] == "solid":
        yield "mic", cfg["mic"]["face_bc"]


def _relative_admittance(condition, c, rho):
    """Return the normal admittance divided by 1/(rho*c)."""
    kind = condition.get("kind", "rigid")
    if kind in ("rigid", "open"):
        return 0j
    if kind == "absorption":
        reflected = np.sqrt(1 - condition["alpha"])
        return complex((1 - reflected) / (1 + reflected))
    if kind == "impedance":
        z = complex(condition["z_re"], condition["z_im"])
        if z == 0 or z.real < 0:
            raise ValueError("复声阻抗须非零，且实部不得为负。")
        return rho * c / z
    raise ValueError(f"未知的声学边界条件：{kind}")


def _face_basis(basis, facets):
    return FacetBasis(basis.mesh, basis.elem, facets=facets, intorder=2 * basis.elem.maxdeg)


def _complex_pair(value):
    return [float(value.real), float(value.imag)]


@dataclass
class AcousticModel:
    basis: Basis
    stiffness: csr_matrix
    mass: csr_matrix
    boundary: csr_matrix
    load: np.ndarray
    c: float
    rho: float
    alpha0: float
    alpha1: float
    method: str
    _sampler: TetrahedralSampler
    _mic_weights: csr_matrix | np.ndarray
    _reference_weights: csr_matrix
    last_residual: float | None = None

    def solve(self, frequency, check: Callback | None = None):
        check = check or _no_check
        if not np.isfinite(frequency) or frequency <= 0:
            raise ValueError("求解频率必须是有限正数。")
        check()
        omega = 2 * np.pi * frequency
        k0 = omega / self.c
        k = k0 - 1j * (self.alpha0 + self.alpha1 * np.sqrt(frequency / 1000))
        # Keep the physical impedance law exact with attenuation in the volume.
        # Equivalently the last term is i*k times (k0/k)*B.
        operator = (self.stiffness - k**2 * self.mass + 1j * k0 * self.boundary).tocsc()
        rhs = 1j * omega * self.rho * self.load
        rhs_norm = np.linalg.norm(rhs)
        if rhs_norm == 0:
            self.last_residual = 0.0
            return np.zeros(self.basis.N, dtype=complex)
        if self.method == "direct":
            with warnings.catch_warnings():
                warnings.simplefilter("error", MatrixRankWarning)
                try:
                    pressure = spsolve(operator, rhs, permc_spec="MMD_AT_PLUS_A")
                except MatrixRankWarning as exc:
                    raise RuntimeError("矩阵奇异。请避开无阻尼本征频率或加入衰减。") from exc
        else:
            pressure = self._iterative(operator, rhs, k, check)
        check()
        residual = float(np.linalg.norm(operator @ pressure - rhs) / rhs_norm)
        self.last_residual = residual
        if not np.all(np.isfinite(pressure)) or not np.isfinite(residual) or residual > 5e-6:
            raise RuntimeError(f"{frequency:g} Hz 的有限元解未达到残差要求（相对残差 {residual:.2e}）。")
        return pressure

    def _iterative(self, operator, rhs, k, check):
        # Shifted Laplacian avoids building the preconditioner at a cavity resonance.
        shifted = (self.stiffness + (0.25 + 0.65j) * abs(k) ** 2 * self.mass).tocsc()
        try:
            ilu = spilu(shifted, drop_tol=2e-3, fill_factor=12, permc_spec="MMD_AT_PLUS_A")
            preconditioner = LinearOperator(operator.shape, ilu.solve, dtype=complex)
        except RuntimeError:
            diagonal = shifted.diagonal()
            preconditioner = LinearOperator(operator.shape, lambda x: x / diagonal, dtype=complex)
        check()

        def on_iteration(_value):
            check()

        arguments = dict(M=preconditioner, rtol=1e-8, atol=0.0, callback=on_iteration)
        if self.method == "gmres":
            pressure, info = gmres(operator, rhs, restart=60, maxiter=30, callback_type="pr_norm", **arguments)
        elif self.method == "bicgstab":
            pressure, info = bicgstab(operator, rhs, maxiter=1500, **arguments)
        else:
            raise ValueError(f"未知线性求解器：{self.method}")
        if info != 0:
            raise RuntimeError(
                f"{self.method} 未收敛（状态 {info}）。可选直接求解、缩小研究规模，或在物理允许时增加阻尼。"
            )
        return pressure

    def response(self, pressure):
        mic = (self._mic_weights @ pressure).item()
        return {
            "mic": _complex_pair(mic),
            "references": [_complex_pair(value) for value in self._reference_weights @ pressure],
        }

    def sample(self, pressure, points):
        """Interpolate complex pressure at an N×3 array, using NaN outside air."""
        return self._sampler.pressure(pressure, points)

    def velocity(self, pressure, points, frequency):
        """Return −∇p/(iωρ) in the physical x, y, z directions."""
        if not np.isfinite(frequency) or frequency <= 0:
            raise ValueError("振速频率必须是有限正数。")
        return -self._sampler.gradient(pressure, points) / (1j * 2 * np.pi * frequency * self.rho)

    def node_pressure(self, pressure):
        """Pressure on the original linear mesh vertices."""
        return pressure[self.basis.nodal_dofs[0]]

    def vtu_cells(self):
        """MeshIO cell type and DOF connectivity in VTK node order."""
        if self.basis.elem.maxdeg == 1:
            return "tetra", self.basis.element_dofs.T
        return "tetra10", self.basis.element_dofs[self._sampler.vtk_permutation].T


def _receiver_weights(cfg, scene, basis, boundaries, sampler):
    mic = scene["mic"]
    if mic["model"] == "solid":
        faces = boundaries.get("mic", np.empty(0, dtype=int))
        if not faces.size:
            raise ValueError("网格中没有找到实体麦克风的感声端面。")
        integral = asm(surface_integral, _face_basis(basis, faces))
        area = np.sum(integral)
        if area <= 0:
            raise ValueError("实体麦克风感声端面积必须大于零。")
        mic_weights = integral[np.newaxis] / area
    else:
        if mic["model"] == "disk":
            points, area_weights = disk_quadrature(mic["position"], mic["axis"], mic["radius"])
        else:
            points, area_weights = [mic["position"]], np.ones(1)
        weights, valid = sampler.interpolation(points)
        if not np.all(valid):
            raise ValueError("麦克风测量位置必须位于流体域内，虚拟振膜不得穿过实体。")
        mic_weights = csr_matrix(area_weights[np.newaxis]) @ weights

    references, valid = sampler.interpolation(cfg.get("references", []))
    if not np.all(valid):
        invalid = np.flatnonzero(~valid) + 1
        raise ValueError(f"房间参考探针 {', '.join(map(str, invalid))} 必须位于流体域内。")
    return mic_weights, references


def prepare(cfg, mesh_data, check: Callback | None = None, *, scene=None):
    """Assemble reusable K, M, B and unit-frequency forcing on a tagged mesh."""
    check = check or _no_check
    check()
    if scene is None:
        from geometry import geometry_info

        scene = geometry_info(cfg)
    c, rho = air_properties(cfg)
    basis, boundaries = _basis_and_facets(mesh_data, cfg["mesh"]["order"])
    stiffness = asm(laplace, basis)
    inertia = asm(mass, basis)
    check()
    robin = csr_matrix(stiffness.shape, dtype=complex)
    for name, condition in _boundary_conditions(cfg):
        facets = boundaries.get(name, np.empty(0, dtype=int))
        admittance = _relative_admittance(condition, c, rho)
        if facets.size and admittance:
            robin = robin + admittance * asm(mass, _face_basis(basis, facets))
    speaker = boundaries.get("speaker", np.empty(0, dtype=int))
    velocity = cfg["speaker"]["velocity"]
    if velocity != 0 and not speaker.size:
        raise ValueError("网格中没有找到扬声器振膜。")
    load = velocity * asm(surface_integral, _face_basis(basis, speaker)) if speaker.size else np.zeros(basis.N)
    check()
    sampler = TetrahedralSampler(basis)
    mic, references = _receiver_weights(cfg, scene, basis, boundaries, sampler)
    air = cfg["air"]
    return AcousticModel(
        basis, stiffness, inertia, robin, load, c, rho, air["alpha0"], air["alpha1"],
        cfg["mesh"]["solver"], sampler, mic, references,
    )


def eigenfrequencies(mesh_data, *, c, order=2, count=4, pressure_release=()):
    """Compute lossless FE eigenfrequencies with rigid or ideal p=0 walls."""
    basis, boundaries = _basis_and_facets(mesh_data, order)
    stiffness, inertia = asm(laplace, basis), asm(mass, basis)
    fixed_facets = [boundaries[name] for name in pressure_release]
    if fixed_facets:
        constrained = basis.get_dofs(facets=np.concatenate(fixed_facets)).all()
        free = np.setdiff1d(np.arange(basis.N), constrained)
        stiffness, inertia = stiffness[free][:, free], inertia[free][:, free]
    # The rigid case includes the spatially constant zero-frequency mode.
    value_count = count + (not fixed_facets)
    values = eigsh(stiffness, k=value_count, M=inertia, sigma=-1e-3, which="LM", return_eigenvectors=False)
    values = np.sort(values)[0 if fixed_facets else 1 :]
    return c / (2 * np.pi) * np.sqrt(np.maximum(values, 0))
