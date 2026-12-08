"""Paired scene crops and a differentiable signed-distance query."""
from copy import copy
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch.nn import functional as F


class Clearance(NamedTuple):
    field: torch.Tensor
    bounds: torch.Tensor
    rotation: torch.Tensor
    origin: torch.Tensor
    registration: torch.Tensor
    boxes: torch.Tensor
    floor: float
    outside_occupied: bool

    def __call__(self, local):
        world = local.float() @ self.rotation + self.origin
        native = world @ self.registration[:3, :3].T + self.registration[:3, 3]
        unit = 2 * (native - self.bounds[0]) / (self.bounds[1] - self.bounds[0]) - 1
        grid = unit.flip(-1).reshape(1, 1, 1, -1, 3)
        sampled = F.grid_sample(self.field, grid, padding_mode="border", align_corners=False)
        result = torch.minimum(sampled.reshape(local.shape[:-1]), world[..., 1] - self.floor)
        boundary = torch.minimum(native - self.bounds[0], self.bounds[1] - native).amin(-1)
        if self.outside_occupied:
            result = torch.minimum(result, boundary)
        else:
            result = torch.where(boundary >= 0, result, world[..., 1] - self.floor)
        if len(self.boxes):
            box = torch.maximum(self.boxes[:, 0] - native[..., None, :], native[..., None, :] - self.boxes[:, 1])
            signed = box.clamp_min(0).norm(dim=-1) + box.amax(-1).clamp_max(0)
            result = torch.minimum(result, signed.amin(-1))
        return result


class Scene:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.occupied = np.asarray(data["occupancy"], dtype=bool)
            self.bounds = np.asarray(data["bounds"], dtype=np.float64)
            self.registration = data.get("world_to_grid", np.eye(4))
            self.floor = float(data.get("floor", 0.0))
            self.outside_occupied = bool(data.get("outside_occupied", True))
            self.boxes = np.asarray(data.get("boxes", np.empty((0, 2, 3))))
            objects = data.get("object_points")
            self.sdf = data.get("sdf")
        self._device_fields = {}
        self._device_geometry = {}
        if self.occupied.ndim != 3 or self.bounds.shape != (2, 3) or np.any(self.bounds[1] <= self.bounds[0]):
            raise ValueError("Expected a three-dimensional scene and increasing metric XYZ bounds")
        self.spacing = (self.bounds[1] - self.bounds[0]) / self.occupied.shape
        if objects is not None:
            self._occupy(objects)

    def _occupy(self, objects):
        points = self.native(np.asarray(objects).reshape(-1, 3))
        within = ((points >= self.bounds[0]) & (points < self.bounds[1])).all(-1)
        cells = np.floor((points[within] - self.bounds[0]) / self.spacing).astype(int)
        self.occupied[tuple(cells.T)] = True
        self.sdf = None

    def with_objects(self, objects):
        if not len(objects):
            return self
        scene = copy(self)
        scene.occupied = self.occupied.copy()
        scene._device_fields = {}
        scene._device_geometry = {}
        scene._occupy(objects)
        return scene

    def native(self, world):
        return world @ self.registration[:3, :3].T + self.registration[:3, 3]

    def query(self, world):
        points = self.native(world)
        within = ((points >= self.bounds[0]) & (points < self.bounds[1])).all(-1)
        occupied = np.full(points.shape[:-1], self.outside_occupied, dtype=bool)
        indices = np.floor((points[within] - self.bounds[0]) / self.spacing).astype(int)
        occupied[within] = self.occupied[tuple(indices.T)]
        return occupied | (world[..., 1] <= self.floor)

    def query_gpu(self, world):
        device = world.device
        if device not in self._device_geometry:
            self._device_geometry[device] = (
                torch.as_tensor(self.occupied, device=device),
                torch.as_tensor(self.bounds, device=device),
                torch.as_tensor(self.spacing, device=device),
                torch.as_tensor(self.registration, device=device),
            )
        occupied, bounds, spacing, registration = self._device_geometry[device]
        native = world @ registration[:3, :3].T + registration[:3, 3]
        within = ((native >= bounds[0]) & (native < bounds[1])).all(-1)
        index = ((native - bounds[0]) / spacing).floor().long()
        i, j, k = index.unbind(-1)
        occupied_at_point = occupied[i.clamp(0, occupied.shape[0] - 1),
                                     j.clamp(0, occupied.shape[1] - 1),
                                     k.clamp(0, occupied.shape[2] - 1)]
        outside = ~within if self.outside_occupied else torch.zeros_like(within)
        return (within & occupied_at_point) | outside | (world[..., 1] <= self.floor)

    def clearance(self, placement, device):
        # Signed distance is positive in free space and negative in occupied voxels.
        if self.sdf is None:
            free = distance_transform_edt(~self.occupied, sampling=self.spacing)
            filled = distance_transform_edt(self.occupied, sampling=self.spacing)
            self.sdf = (free - filled).astype(np.float32)
        device = torch.device(device)
        if device not in self._device_fields:
            self._device_fields[device] = torch.as_tensor(self.sdf, dtype=torch.float32, device=device)[None, None]
        field = self._device_fields[device]
        bounds = torch.as_tensor(self.bounds, dtype=torch.float32, device=device)
        rotation = torch.as_tensor(placement.rotation, dtype=torch.float32, device=device)
        origin = torch.as_tensor(placement.origin, dtype=torch.float32, device=device)
        registration = torch.as_tensor(self.registration, dtype=torch.float32, device=device)
        boxes = torch.as_tensor(self.boxes, dtype=torch.float32, device=device)

        return (Clearance(field, bounds, rotation, origin, registration, boxes, self.floor, self.outside_occupied),
                float(self.spacing.max()))


@lru_cache(maxsize=8)
def read_scene(path):
    return Scene(Path(path))


@lru_cache(maxsize=16)
def read_object_tracks(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in ("frames", "matrices", "names", "points", "offsets")}


def observed_scene(scene, tracks, frame, target):
    frames = tracks["frames"]
    row = int(np.searchsorted(frames, frame, side="right")) - 1
    if row < 0:
        raise ValueError("No scene packet at or before the last observed frame")
    matrices = tracks["matrices"][row]
    known = np.isfinite(matrices).all(axis=(1, 2))
    names = list(tracks["names"])
    offsets = tracks["offsets"]

    def goal(binding):
        if binding is None:
            return None
        if "world" in binding:
            return binding["world"]
        if "components" in binding:
            return np.mean([goal(part) for part in binding["components"]], axis=0)
        object_name = f'{binding["source"]}:{binding["object"]}'
        if object_name not in names or not known[names.index(object_name)]:
            raise ValueError(f"Target {object_name} is absent from the scene at this observation time")
        matrix = matrices[names.index(object_name)]
        return np.asarray(binding["local"]) @ matrix[:3, :3].T + matrix[:3, 3]

    occupied_points = []
    for index in np.flatnonzero(known):
        matrix = matrices[index]
        local = tracks["points"][offsets[index]:offsets[index + 1]]
        occupied_points.append(local @ matrix[:3, :3].T + matrix[:3, 3])
    if occupied_points:
        scene = scene.with_objects(np.concatenate(occupied_points))
    return scene, goal(target)


@lru_cache(maxsize=8)
def _crop_grid(device=None):
    axes = (np.linspace(-0.6, 0.6, 32), np.linspace(0.1, 1.2, 32), np.linspace(-0.6, 0.6, 32))
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    return grid if device is None else torch.as_tensor(grid, device=device)


def scene_context(scene, placement, pelvis, goal, elapsed, axes=(0, 1, 2), *, device=None):
    # Sample pelvis- and goal-centered 32³ occupancy grids in the same yaw
    # and ground plane. Stack their vertical slices as channels.
    current = np.array(pelvis, dtype=np.float64, copy=True)
    destination = current.copy() if goal is None else np.array(goal, dtype=np.float64, copy=True)
    current[1] = destination[1] = 0 if scene is None else scene.floor
    occupancy = np.zeros((64, 32, 32), dtype=np.float32)
    if scene is not None and device is not None:
        rotation = torch.as_tensor(placement.rotation, device=device)
        offsets = torch.as_tensor(np.stack((current, destination)), device=device)
        grid = _crop_grid(device) @ rotation
        worlds = grid[None] + offsets[:, None, None, None]
        occupancy = scene.query_gpu(worlds).transpose(1, 2).reshape(64, 32, 32).float()
    elif scene is not None:
        grid = _crop_grid() @ placement.rotation
        occupancy = np.concatenate((scene.query(grid + current).transpose(1, 0, 2),
                                    scene.query(grid + destination).transpose(1, 0, 2))).astype(np.float32)
    local_goal = np.zeros(3) if goal is None else placement.points(goal)
    local_goal[list(set(range(3)) - set(axes))] = 0
    return dict(occupancy=occupancy, present=scene is not None,
                centers=placement.points(np.stack((current, destination))).astype(np.float32),
                goal=local_goal.astype(np.float32), goal_valid=goal is not None,
                clock=np.array((elapsed, 1.0), dtype=np.float32))


def rest_geometry(path, device):
    with np.load(path, allow_pickle=False) as data:
        return torch.as_tensor(data["rest"], device=device), tuple(data["parents"].tolist())
