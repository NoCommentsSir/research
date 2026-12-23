import numpy as np
import open3d as o3d
import torch
import random
from collections import deque
from pathlib import Path

from ..utils.tools import read_file

EPS = 1e-4
SUPPORTED_FORMATS = {
    '.off',
    '.obj'
}

def triangle_area(A, B, C):
    return np.linalg.norm(np.cross(B - A, C - A)) / 2

def signed_volume(vertices: torch.Tensor, triangles: torch.Tensor) -> torch.Tensor:

    A = vertices[triangles[:, 0]]
    B = vertices[triangles[:, 1]]
    C = vertices[triangles[:, 2]]

    volumes = torch.sum(A * torch.linalg.cross(B, C, dim=1), dim=1) / 6.0

    return volumes.sum()

class Model:
    
    def __init__(self, file:str):
        self.file = Path(file)
        self.vertices = []
        self.triangles = []
        self.edges = {}
        self.areas = []
        self.point_cloud = torch.tensor([], dtype=torch.float32)
        self.normals = []
        self.normal_indices = []
        self.components = []
    
        self.v = 0
        self.t = 0
    
        self._load()
    
        if not self.vertices:
            raise ValueError(
                f"No vertices loaded from {self.file}"
            )
        
        if not self.triangles:
            raise ValueError(
                f"No triangles loaded from {self.file}"
            )
    
        self.vertices = torch.tensor(self.vertices, dtype = torch.float32)
        self.triangles = torch.tensor(self.triangles, dtype = torch.long)
        self.normals = torch.tensor(self.normals, dtype = torch.float32)
        self.normal_indices = torch.tensor(self.normal_indices, dtype = torch.long)
    
        self._build_geometry()

    def _load(self):
        extension = self.file.suffix.lower()
        if extension == ".off":
            self._load_off()
        elif extension == ".obj":
            self._load_obj()

    def _load_off(self):
        model_gen = read_file(self.file)
        next(model_gen)
        self.v, self.t, _ = list(map(int, next(model_gen).split()))

        for _ in range(self.v):
            self.vertices.append(list(map(float, next(model_gen).split())))

        for _ in range(self.t):
            tri = list(map(int, next(model_gen).split()))[1:]
            self.triangles.append(tri)

    def _load_obj(self):
        model_gen = read_file(self.file)
    
        for line in model_gen:
            data = line.split()
    
            if not data:
                continue
    
            if data[0] == "v":
                self.vertices.append(
                    list(map(float, data[1:4]))
                )
    
            elif data[0] == "vn":
                self.normals.append(
                    list(map(float, data[1:4]))
                )
    
            elif data[0] == "f":
                vertices = []
                normals = []
    
                for vertex in data[1:]:
                    indices = vertex.split("/")
    
                    vertices.append(
                        int(indices[0]) - 1
                    )
    
                    if len(indices) > 2 and indices[2]:
                        normals.append(
                            int(indices[2]) - 1
                        )
                    else:
                        normals.append(-1)
    
                for i in range(1, len(vertices) - 1):
                    tri = [
                        vertices[0],
                        vertices[i],
                        vertices[i + 1]
                    ]
    
                    normal = [
                        normals[0],
                        normals[i],
                        normals[i + 1]
                    ]
    
                    self.triangles.append(tri)
                    self.normal_indices.append(normal)
    
        self.v = len(self.vertices)
        self.t = len(self.triangles)

    def _build_geometry(self):
        self.edges = {}
        self.areas = []

        for tri_idx, tri in enumerate(self.triangles):
            a, b, c = tri.tolist()

            area = triangle_area(
                self.vertices[a].numpy(),
                self.vertices[b].numpy(),
                self.vertices[c].numpy()
            )

            self.areas.append(area)

            for u, v in [(a, b), (b, c), (c, a)]:
                key = (min(u, v), max(u, v))
                sign = 1 if (u, v) == key else -1

                if key not in self.edges:
                    self.edges[key] = []

                self.edges[key].append((tri_idx, sign))

        self.areas = torch.tensor(self.areas, dtype=torch.float32)

        self.triangles_graph = {}

        for key in self.edges:

            if len(self.edges[key]) != 2:
                continue

            tri1, sign1 = self.edges[key][0]
            tri2, sign2 = self.edges[key][1]

            if tri1 not in self.triangles_graph:
                self.triangles_graph[tri1] = []

            if tri2 not in self.triangles_graph:
                self.triangles_graph[tri2] = []

            need_flip = sign1 == sign2

            self.triangles_graph[tri1].append([tri2, need_flip])

            self.triangles_graph[tri2].append([tri1, need_flip])

    def normalize(self):
        v_arr = self.vertices
        center = torch.mean(v_arr, dim=0)
        v_arr -= center
        
        max_distance = torch.max(torch.norm(v_arr, dim=1))
        if max_distance > 1e-12:
            v_arr /= max_distance

        self.vertices = v_arr

    
    def build_raycasting_scene(self):
        mesh = o3d.t.geometry.TriangleMesh()
    
        mesh.vertex.positions = o3d.core.Tensor(
            self.vertices.cpu().numpy(),
            dtype=o3d.core.Dtype.Float32
        )
    
        mesh.triangle.indices = o3d.core.Tensor(
            self.triangles.cpu().numpy(),
            dtype=o3d.core.Dtype.UInt32
        )
    
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(mesh)
    
        return scene

    def count_ray_intersections(
        self,
        scene,
        origin,
        direction,
        step_eps=1e-5,
        max_hits=100
    ):
        origin = np.asarray(origin, dtype=np.float32)
        direction = np.asarray(direction, dtype=np.float32)

        direction = direction / np.linalg.norm(direction)

        hits = 0
        current_origin = origin.copy()

        for _ in range(max_hits):

            ray = np.array([[
                current_origin[0],
                current_origin[1],
                current_origin[2],
                direction[0],
                direction[1],
                direction[2]
            ]], dtype=np.float32)

            ray_tensor = o3d.core.Tensor(
                ray,
                dtype=o3d.core.Dtype.Float32
            )

            result = scene.cast_rays(ray_tensor)

            t_hit = result["t_hit"].numpy()[0]

            if not np.isfinite(t_hit):
                break

            hits += 1

            current_origin = (
                current_origin
                + direction * (t_hit + step_eps)
            )

        return hits

    def is_inside_multiray_batch(
        self,
        scene,
        points,
        directions
    ):
        """
        points:      [N, 3]
        directions: [R, 3]
    
        return:
            inside: [N]
        """
    
        points = np.asarray(
            points,
            dtype=np.float32
        )
    
        directions = np.asarray(
            directions,
            dtype=np.float32
        )
    
        N = points.shape[0]
        R = directions.shape[0]
    
        # [N, R, 3]
        origins = np.broadcast_to(
            points[:, None, :],
            (N, R, 3)
        )
    
        dirs = np.broadcast_to(
            directions[None, :, :],
            (N, R, 3)
        )
    
        # [N, R, 6]
        rays = np.concatenate(
            [origins, dirs],
            axis=2
        )
    
        # Open3D может принять [N, R, 6]
        rays_tensor = o3d.core.Tensor(
            rays,
            dtype=o3d.core.Dtype.Float32
        )
    
        counts = scene.count_intersections(
            rays_tensor
        ).numpy()
    
        # [N, R]
        votes = counts % 2 == 1
    
        # majority vote
        inside = votes.sum(axis=1) > (R // 2)
    
        return inside

    def sample_points(
        self,
        n: int,
        eps: float = 0.005,
        num_rays: int = 5
    ):
        probs = self.areas / self.areas.sum()
    
        triangle_indices = torch.multinomial(
            probs,
            num_samples=n,
            replacement=True
        )
    
        triangles = self.triangles[triangle_indices]
    
        A = self.vertices[triangles[:, 0]]
        B = self.vertices[triangles[:, 1]]
        C = self.vertices[triangles[:, 2]]
    
        AB = B - A
        AC = C - A
    
        face_normals = torch.linalg.cross(AB, AC, dim=1)
    
        lengths = torch.linalg.norm(
            face_normals,
            dim=1,
            keepdim=True
        )
    
        valid = lengths[:, 0] > 1e-12
    
        A = A[valid]
        AB = AB[valid]
        AC = AC[valid]
        face_normals = face_normals[valid]
        lengths = lengths[valid]
        triangle_indices = triangle_indices[valid]
    
        face_normals = face_normals / lengths
    
        n_valid = A.shape[0]
    
        uv = torch.rand(
            n_valid,
            2,
            device=A.device
        )
    
        u = uv[:, 0]
        v = uv[:, 1]
    
        mask = (u + v) > 1
    
        u[mask] = 1 - u[mask]
        v[mask] = 1 - v[mask]
    
        points = (
            A
            + u[:, None] * AB
            + v[:, None] * AC
        )
    
        normals = face_normals
    
        if self.normals.numel() > 0:
            indices = self.normal_indices[triangle_indices]
    
            valid_normals = torch.all(
                indices >= 0,
                dim=1
            )
    
            normal_A = self.normals[indices[valid_normals, 0]]
            normal_B = self.normals[indices[valid_normals, 1]]
            normal_C = self.normals[indices[valid_normals, 2]]
    
            vertex_normals = (
                normal_A
                + normal_B
                + normal_C
            ) / 3
    
            vertex_normals = vertex_normals / torch.linalg.norm(
                vertex_normals,
                dim=1,
                keepdim=True
            ).clamp_min(1e-12)
    
            normals[valid_normals] = vertex_normals
    
        self.point_cloud = points
        self.normals = normals
    
        # # ---------------------------
        # # 4. +/- epsilon
        # # ---------------------------
        # p_plus = points + eps * normals
        # p_minus = points - eps * normals
    
        # # ---------------------------
        # # 5. Raycasting
        # # ---------------------------
        # scene = self.build_raycasting_scene()
    
        # directions = np.random.normal(
        #     size=(num_rays, 3)
        # ).astype(np.float32)
    
        # directions /= np.linalg.norm(
        #     directions,
        #     axis=1,
        #     keepdims=True
        # )
    
        # plus_inside = self.is_inside_multiray_batch(
        #     scene,
        #     p_plus.cpu().numpy(),
        #     directions
        # )
    
        # minus_inside = self.is_inside_multiray_batch(
        #     scene,
        #     p_minus.cpu().numpy(),
        #     directions
        # )
    
        # # ---------------------------
        # # 6. Переворачиваем нормали
        # # ---------------------------
        # flip_mask = plus_inside & ~minus_inside
    
        # normals[torch.from_numpy(flip_mask).to(normals.device)] *= -1
    
        self.point_cloud = points
        self.normals = normals

    def reverse_triangles(self):
        flags = [None] * self.t

        for i in range(self.t):

            if flags[i] is not None:
                continue

            flags[i] = False
            q = deque([i])

            component = []
            while q:
                current = q.popleft()
                component.append(current)

                for tri, flg in self.triangles_graph.get(current, []):
                    to_flip = flags[current] ^ flg
                    if flags[tri] is None:
                        flags[tri] = to_flip
                        q.append(tri)
                        
            self.components.append(component)

        for i, need_flip in enumerate(flags):
            if need_flip:
                tmp = self.triangles[i, 1].clone()
                self.triangles[i, 1] = self.triangles[i, 2]
                self.triangles[i, 2] = tmp      

    def orient_outward(self):
        for i, component in enumerate(self.components):

            indices = torch.tensor(
                component,
                dtype=torch.long
            )

            component_triangles = self.triangles[indices]

            volume = signed_volume(
                self.vertices,
                component_triangles
            )

            if volume < 0:
                triangles = component_triangles.clone()
                triangles[:, [1, 2]] = triangles[:, [2, 1]]
                self.triangles[indices] = triangles

    def get_point_cloud(self, n:int):
        self.normalize()
    
        if self.normals.numel() == 0:
            self.reverse_triangles()
            self.orient_outward()
    
        self.sample_points(n)

    def visualize_meshes(self):
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(self.vertices)
        mesh.triangles = o3d.utility.Vector3iVector(self.triangles)
        mesh.compute_vertex_normals()
        o3d.visualization.draw_geometries([mesh])
        

if __name__ == '__main__':
    file = "path/to/model.off"

    model = Model(file)

    model.normalize()
    model.reverse_triangles()

    print("========== COMPONENTS ==========")
    print(f"Triangles:  {model.t}")
    print(f"Components: {len(model.components)}")

    # 1. Проверка компонент
    assert len(model.components) > 0, "Нет компонент"

    empty_components = [
        i for i, component in enumerate(model.components)
        if len(component) == 0
    ]

    assert not empty_components, (
        f"Найдены пустые компоненты: {empty_components}"
    )

    component_triangles = sum(len(c) for c in model.components)

    print(f"Triangles in components: {component_triangles}")

    assert component_triangles == model.t, (
        f"Не все треугольники попали в компоненты: "
        f"{component_triangles}/{model.t}"
    )

    # 2. Ориентируем наружу и семплируем
    model.orient_outward()
    model.sample_points(10_000)

    points = model.point_cloud
    normals = model.normals

    print("\n========== POINT CLOUD ==========")
    print(f"Points shape:  {points.shape}")
    print(f"Normals shape: {normals.shape}")

    # 3. Проверка точек
    assert points.ndim == 2 and points.shape[1] == 3, (
        f"Некорректная форма points: {points.shape}"
    )

    assert len(points) > 0, "Point cloud пустой"

    assert torch.isfinite(points).all(), (
        "В points есть NaN или Inf"
    )

    # 4. Проверка нормалей
    assert normals.ndim == 2 and normals.shape[1] == 3, (
        f"Некорректная форма normals: {normals.shape}"
    )

    assert len(normals) > 0, "Normals пустые"

    assert len(points) == len(normals), (
        f"Количество точек и нормалей не совпадает: "
        f"{len(points)} != {len(normals)}"
    )

    assert torch.isfinite(normals).all(), (
        "В normals есть NaN или Inf"
    )

    lengths = torch.linalg.norm(normals, dim=1)

    assert torch.all(lengths > 1e-8), (
        "Найдены нулевые нормали"
    )

    print("\n========== NORMALS ==========")
    print(f"Min length:  {lengths.min().item():.6f}")
    print(f"Max length:  {lengths.max().item():.6f}")
    print(f"Mean length: {lengths.mean().item():.6f}")

    assert torch.allclose(
        lengths,
        torch.ones_like(lengths),
        atol=1e-4
    ), "Не все нормали единичные"

    print("\n[OK] Model passed all checks")