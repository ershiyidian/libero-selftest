from collections.abc import Iterable
import fcl
import numpy as np
from scipy.spatial import ConvexHull


def collision_shape(model, geom_id: int):
    kind = int(model.geom_type[geom_id])
    size = np.asarray(model.geom_size[geom_id], dtype=np.float64)
    if kind == 2:
        return fcl.Sphere(float(size[0]))
    if kind == 3:
        return fcl.Capsule(float(size[0]), float(2 * size[1]))
    if kind == 4:
        return fcl.Ellipsoid(*size)
    if kind == 5:
        return fcl.Cylinder(float(size[0]), float(2 * size[1]))
    if kind == 6:
        return fcl.Box(*(2 * size))
    if kind != 7:
        raise ValueError(f'Unsupported collision geometry type {kind} for geom {geom_id}')
    mesh = int(model.geom_dataid[geom_id])
    start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
    vertices = np.asarray(model.mesh_vert[start:start + count], dtype=np.float64)
    # MuJoCo mesh collision uses convex hulls; do not treat visual meshes as collision surfaces.
    hull = ConvexHull(vertices)
    faces = hull.simplices.copy()
    for index, face in enumerate(faces):
        normal = np.cross(vertices[face[1]] - vertices[face[0]], vertices[face[2]] - vertices[face[0]])
        if np.dot(normal, hull.equations[index, :3]) < 0:
            faces[index] = face[[0, 2, 1]]
    polygons = np.column_stack((np.full(len(faces), 3, dtype=np.int64), faces))
    return fcl.Convex(vertices, len(faces), polygons.ravel())


def body_collision_geoms(model, body_id: int) -> list[int]:
    bodies = {int(body_id)}
    for candidate in range(int(model.nbody)):
        parent = candidate
        while parent > 0 and parent not in bodies:
            parent = int(model.body_parentid[parent])
        if parent in bodies:
            bodies.add(candidate)
    return [i for i in range(int(model.ngeom)) if int(model.geom_bodyid[i]) in bodies
            and (int(model.geom_contype[i]) or int(model.geom_conaffinity[i]))]


class CollisionGap:
    def __init__(self, model, first_ids: Iterable[int], second_ids: Iterable[int]):
        self.first_ids = tuple(sorted(set(int(i) for i in first_ids)))
        self.second_ids = tuple(sorted(set(int(i) for i in second_ids)))
        if not self.first_ids or not self.second_ids:
            raise ValueError('Both collision geometry sets must be nonempty')
        identifiers = set(self.first_ids) | set(self.second_ids)
        self.objects = {i: fcl.CollisionObject(collision_shape(model, i)) for i in identifiers}

    def measure(self, data) -> dict:
        for identifier, obj in self.objects.items():
            rotation = np.asarray(data.geom_xmat[identifier], dtype=np.float64).reshape(3, 3)
            position = np.asarray(data.geom_xpos[identifier], dtype=np.float64)
            obj.setTransform(fcl.Transform(rotation, position))
        best, best_pair = float('inf'), None
        for first in self.first_ids:
            for second in self.second_ids:
                collision = fcl.CollisionResult()
                overlap = fcl.collide(self.objects[first], self.objects[second],
                                      fcl.CollisionRequest(), collision) > 0
                if overlap:
                    return {'gap_m': 0., 'overlap': True, 'geom_ids': [first, second]}
                result = fcl.DistanceResult()
                distance = float(fcl.distance(self.objects[first], self.objects[second],
                                              fcl.DistanceRequest(), result))
                if not np.isfinite(distance) or distance < 0:
                    raise ValueError(f'Invalid non-collision distance: {distance}')
                if distance < best:
                    best, best_pair = distance, [first, second]
        return {'gap_m': best, 'overlap': False, 'geom_ids': best_pair}


def finger_geometry_ids(env, side: str) -> list[int]:
    if side not in ('left', 'right'):
        raise ValueError(side)
    model = env.env.sim.model
    groups = env.env.robots[0].gripper.important_geoms
    names = {name for key, values in groups.items() if key.startswith(side + '_finger') for name in values}
    ids = [int(model.geom_name2id(name)) for name in sorted(names)]
    return [i for i in ids if int(model.geom_contype[i]) or int(model.geom_conaffinity[i])]


def object_finger_gaps(env, object_name: str):
    model = env.env.sim.model
    body_id = int(env.env.env.obj_body_id[object_name])
    target = body_collision_geoms(model, body_id)
    return {side: CollisionGap(model, finger_geometry_ids(env, side), target) for side in ('left', 'right')}
