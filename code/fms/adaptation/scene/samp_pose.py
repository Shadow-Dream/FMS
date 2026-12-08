"""SAMP pose conditioning from recent motion and the requested pelvis trajectory."""
import torch
from torch import nn

from fms.dfot.spatial_controls import empty_command


def block(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, outputs), nn.LayerNorm(outputs), nn.SiLU())


class PosePredictor(nn.Module):
    def __init__(self, statistics):
        super().__init__()
        for name, tensor in statistics.items():
            self.register_buffer(name, tensor.float().clone())
        self.history = block(132, 256)
        self.root = block(81, 128)
        self.text = block(768, 128)
        self.scene = block(3, 32)
        self.merge = block(544, 512)
        self.residual = nn.Sequential(block(512, 512), nn.Dropout(.1), block(512, 512))
        self.output = nn.Linear(512, 21 * 68)

    def forward(self, history, pelvis, text, scene, length):
        valid = torch.arange(20, device=pelvis.device)[None] * 3 < length[:, None]
        pose = self.history((history - self.feature_mean) / self.feature_std)
        root = ((pelvis - self.root_mean) / self.root_std).masked_fill(~valid[..., None], 0)
        root = self.root(torch.cat((root.flatten(1), valid, length[:, None] / 60), -1))
        text = self.text(torch.nn.functional.normalize(text, dim=-1, eps=1e-8) * 768 ** 0.5)
        scene = self.scene((scene - self.scene_mean) / self.scene_std)
        hidden = self.merge(torch.cat((pose, root, text, scene), -1))
        values = self.output(hidden + self.residual(hidden)).reshape(-1, 21, 68)
        return values[..., :66], values[..., 66:]

    def physical(self, positions):
        return positions * self.pose_std + self.pose_mean


def history_features(history):
    pose = history[..., :66].reshape(*history.shape[:2], 22, 3)
    relative = pose - pose[:, :, :1]
    # Read the latest pose and its physical displacement over one latent.
    interval = min(3, relative.shape[1] - 1)
    displacement = (relative[:, -1] - relative[:, -1 - interval]) / max(1, interval)
    return torch.cat((relative[:, -1].flatten(1), displacement.flatten(1)), -1)


def scene_dimensions(scene):
    if scene is None:
        return (1.0, 1.0, 1.0)
    x, height, z = scene.bounds[1] - scene.bounds[0]
    return min(x, z), height, max(x, z)


def pose_commands(predictor, command, past, text, scene_size, count):
    value, mask, _, _ = command
    result, known, heading, heading_mask = empty_command(1, value.device)
    if not past.shape[1] or not mask[0, :count, :3].all(-1).any():
        return result, known, heading, heading_mask
    if not mask[0, :count, :3].all():
        # Interpolate sparse external pelvis targets on their known span.
        times = mask[0, :count, :3].all(-1).nonzero().flatten()
        frame = torch.arange(count, device=value.device)
        right = torch.searchsorted(times, frame).clamp_max(len(times) - 1)
        left = (right - 1).clamp_min(0)
        fraction = ((frame - times[left]) / (times[right] - times[left]).clamp_min(1)).clamp(0, 1)
        root = torch.lerp(value[0, times[left], :3], value[0, times[right], :3], fraction[:, None])
    else:
        root = value[0, :count, :3]
    root = torch.cat((root, root[-1:].expand(60 - count, -1)))
    positions, direction = predictor(history_features(past), root[None, ::3], text, scene_size,
                                      torch.tensor([count], device=value.device))
    positions = predictor.physical(positions).reshape(21, 22, 3)
    direction = direction[0]
    times = sorted({min(time, count - 1) for time in (15, 30, 45, 59) if min(time, count - 1) >= 15})
    for ordinal, time in enumerate(times):
        lower = time // 3
        upper = lower + 1 if 3 * (lower + 1) < count else 20
        upper_time = 3 * upper if upper < 20 else count - 1
        ratio = (time - 3 * lower) / max(1, upper_time - 3 * lower)
        result[0, time, :3] = root[time]
        known[0, time, :3] = True
        for joint in (15, 20, 21, 7 + ordinal % 2):
            columns = slice(3 * joint, 3 * joint + 3)
            result[0, time, columns] = root[time] + torch.lerp(positions[lower, joint], positions[upper, joint], ratio)
            known[0, time, columns] = True
        result[0, time, 66:69] = root[time] - root[time - 1]
        known[0, time, 66:69] = True
        heading[0, time] = torch.nn.functional.normalize(torch.lerp(direction[lower], direction[upper], ratio), dim=0, eps=1e-6)
        heading_mask[0, time] = True
    return result, known, heading, heading_mask
