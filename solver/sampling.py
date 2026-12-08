"""Point location and consistent P1/P2 interpolation on straight tetrahedra."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree


class TetrahedralSampler:
    def __init__(self, basis):
        self._dofs = basis.element_dofs.T
        self._n_dofs = basis.N
        vertices = basis.mesh.p[:, basis.mesh.t].transpose(2, 1, 0)
        self._origin = vertices[:, 0]
        jacobian = (vertices[:, 1:] - vertices[:, :1]).transpose(0, 2, 1)
        self._inverse = np.linalg.inv(jacobian)
        self._extent = (basis.mesh.p.min(axis=1), basis.mesh.p.max(axis=1))
        self._epsilon = 2e-9 * max(np.ptp(basis.mesh.p, axis=1))
        centers = vertices.mean(axis=1)
        self._radius = np.linalg.norm(vertices - centers[:, np.newaxis], axis=2).max(axis=1)
        self._tree = cKDTree(centers)
        if self._dofs.shape[1] == 10:
            # Identify the library's local edge-node ordering from reference coordinates.
            vertices_ref = basis.elem.doflocs[:4]
            edge_start, edge_end = [], []
            for point in basis.elem.doflocs[4:]:
                endpoints = [pair for pair in ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))
                             if np.allclose(point, vertices_ref[list(pair)].mean(axis=0))]
                start, end = endpoints[0]
                edge_start.append(start)
                edge_end.append(end)
            self._edge_start = np.array(edge_start)
            self._edge_end = np.array(edge_end)
            edge_slots = {pair: i + 4 for i, pair in enumerate(zip(edge_start, edge_end))}
            vtk_edges = ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))
            self.vtk_permutation = [0, 1, 2, 3] + [edge_slots[pair] for pair in vtk_edges]
        else:
            self._edge_start = None

    def _barycentric(self, points, cells):
        tail = np.einsum("...ij,...j->...i", self._inverse[cells], points - self._origin[cells])
        return np.concatenate((1 - tail.sum(axis=-1, keepdims=True), tail), axis=-1)

    def locate(self, points):
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        cell = np.full(len(points), -1, dtype=np.int32)
        barycentric = np.zeros((len(points), 4))
        low, high = self._extent
        inside_box = np.flatnonzero(np.all((points >= low - self._epsilon) & (points <= high + self._epsilon), axis=1))
        # Most queries find a tetrahedron among the nearest centroid candidates.
        candidate_count = min(12, len(self._dofs))
        for start in range(0, inside_box.size, 4096):
            indices = inside_box[start:start + 4096]
            distances, candidates = self._tree.query(points[indices], k=list(range(1, candidate_count + 1)))
            coordinates = self._barycentric(points[indices, np.newaxis], candidates)
            hit = (coordinates.min(axis=2) >= -1e-8) & (distances <= self._radius[candidates] + self._epsilon)
            found, first = hit.any(axis=1), hit.argmax(axis=1)
            rows = np.flatnonzero(found)
            cell[indices[rows]] = candidates[rows, first[rows]]
            barycentric[indices[rows]] = coordinates[rows, first[rows]]
        # A strongly graded mesh and points on large boundary facets need a
        # conservative fallback. A tetrahedron lies within its centroid ball.
        remaining = inside_box[cell[inside_box] < 0]
        if remaining.size:
            radius = self._radius.max() + self._epsilon
            for start in range(0, remaining.size, 128):
                indices = remaining[start:start + 128]
                nearby = self._tree.query_ball_point(points[indices], radius)
                for index, candidates in zip(indices, nearby, strict=True):
                    if not candidates:
                        continue
                    candidates = np.asarray(candidates)
                    distance = np.linalg.norm(self._tree.data[candidates] - points[index], axis=1)
                    candidates = candidates[distance <= self._radius[candidates] + self._epsilon]
                    coordinates = self._barycentric(points[index], candidates)
                    hits = np.flatnonzero(coordinates.min(axis=1) >= -1e-8)
                    if hits.size:
                        first = hits[0]
                        cell[index] = candidates[first]
                        barycentric[index] = coordinates[first]
        return cell, barycentric

    def _shape(self, barycentric):
        if self._edge_start is None:
            return barycentric
        vertex_shapes = barycentric * (2 * barycentric - 1)
        edge_shapes = 4 * barycentric[:, self._edge_start] * barycentric[:, self._edge_end]
        return np.column_stack((vertex_shapes, edge_shapes))

    def interpolation(self, points):
        cells, barycentric = self.locate(points)
        mask = cells >= 0
        dofs = self._dofs[cells[mask]]
        shape = self._shape(barycentric[mask])
        rows = np.repeat(np.flatnonzero(mask), dofs.shape[1])
        return csr_matrix((shape.ravel(), (rows, dofs.ravel())), shape=(len(cells), self._n_dofs)), mask

    def pressure(self, pressure, points):
        cells, barycentric = self.locate(points)
        mask = cells >= 0
        dofs = self._dofs[cells[mask]]
        result = np.full(len(cells), complex(np.nan, np.nan))
        result[mask] = np.einsum("ij,ij->i", self._shape(barycentric[mask]), pressure[dofs])
        return result

    def gradient(self, pressure, points):
        cells, barycentric = self.locate(points)
        mask = cells >= 0
        eligible = cells[mask]
        barycentric = barycentric[mask]
        tail = self._inverse[eligible]
        grad_l = np.concatenate((-tail.sum(axis=1, keepdims=True), tail), axis=1)
        gradient = grad_l
        if self._edge_start is not None:
            left, right = self._edge_start, self._edge_end
            left_terms = barycentric[:, left, np.newaxis] * grad_l[:, right]
            right_terms = barycentric[:, right, np.newaxis] * grad_l[:, left]
            gradient = np.concatenate(((4 * barycentric[..., np.newaxis] - 1) * grad_l,
                                       4 * (left_terms + right_terms)), axis=1)
        result = np.full((len(cells), 3), complex(np.nan, np.nan))
        result[mask] = np.einsum("ijk,ij->ik", gradient, pressure[self._dofs[eligible]])
        return result


def disk_quadrature(center, axis, radius):
    """Quadrature for the area-normalized disk integral in physical coordinates."""
    normal = np.asarray(axis, dtype=float)
    normal /= np.linalg.norm(normal)
    guide = np.eye(3)[np.argmin(np.abs(normal))]
    u = np.cross(normal, guide)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    abscissa, weights = np.polynomial.legendre.leggauss(8)
    radii = radius * np.sqrt((abscissa + 1) / 2)
    angles = np.arange(32) * (2 * np.pi / 32)
    directions = np.cos(angles)[:, np.newaxis] * u + np.sin(angles)[:, np.newaxis] * v
    nodes = np.asarray(center) + radii[:, np.newaxis, np.newaxis] * directions[np.newaxis]
    return nodes.reshape(-1, 3), np.repeat(weights / 64, 32)
