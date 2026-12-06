"""Read the original Unity scene and mesh placements for SAMP."""

import argparse
import json
from pathlib import Path
from typing import Any

import UnityPy

from common import RELEASE, read_jsonl


OBJECTS: dict[str, dict[str, Any]] = {
    "armchair": {"mesh": "armchair.obj", "model_name": "Model"},
    "chair_mo": {"mesh": "chair_mo.fbx", "model_name": "model"},
    "highstool": {"mesh": "highstool.obj", "model_name": "Model"},
    "reebokstep": {"mesh": "reebokstep.FBX", "model_name": "reebokstep"},
    "sofa": {"mesh": "sofa.obj", "model_name": "Model"},
    "sofa_large": {"mesh": "sofa.obj", "model_name": "Model"},
    "table": {"mesh": "table.obj", "model_name": "Model"},
}


TRANSFORM_FIELDS = {
    "m_LocalPosition.x": ("position", 0),
    "m_LocalPosition.y": ("position", 1),
    "m_LocalPosition.z": ("position", 2),
    "m_LocalRotation.x": ("rotation", 0),
    "m_LocalRotation.y": ("rotation", 1),
    "m_LocalRotation.z": ("rotation", 2),
    "m_LocalRotation.w": ("rotation", 3),
    "m_LocalScale.x": ("scale", 0),
    "m_LocalScale.y": ("scale", 1),
    "m_LocalScale.z": ("scale", 2),
}


def vec3(value: Any) -> list[float]:
    return [float(value.x), float(value.y), float(value.z)]


def quat(value: Any) -> list[float]:
    return [float(value.x), float(value.y), float(value.z), float(value.w)]


def prefab_transforms(prefab: Path, object_type: str) -> dict[str, list[float]]:
    env = UnityPy.load(str(prefab))
    game_objects = {}
    for obj in env.objects:
        if obj.type.name != "GameObject":
            continue
        try:
            game_objects[obj.path_id] = obj.read().m_Name
        except AttributeError:
            continue
    transforms = []
    for obj in env.objects:
        if obj.type.name != "Transform":
            continue
        item = obj.read()
        transforms.append(
            {
                "path_id": obj.path_id,
                "name": game_objects.get(item.m_GameObject.path_id, ""),
                "parent": item.m_Father.path_id if item.m_Father else 0,
                "position": vec3(item.m_LocalPosition),
                "rotation": quat(item.m_LocalRotation),
                "scale": vec3(item.m_LocalScale),
            }
        )
    roots = [item for item in transforms if item["parent"] == 0]
    root = next((item for item in roots if item["name"] == object_type), None)
    if root is None:
        raise RuntimeError(f"{prefab}: cannot identify root transform {object_type}")

    model_name = OBJECTS[object_type]["model_name"]
    children = [
        item
        for item in transforms
        if item["parent"] == root["path_id"] and item["name"] == model_name
    ]
    if object_type == "reebokstep":
        children = [item for item in children if item["path_id"] != root["path_id"]]
    if len(children) != 1:
        raise RuntimeError(
            f"{prefab}: expected one model transform {model_name}, got {len(children)}"
        )
    model = children[0]
    return {
        "position": root["position"],
        "rotation": root["rotation"],
        "scale": root["scale"],
        "model_position": model["position"],
        "model_rotation": model["rotation"],
        "model_scale": model["scale"],
    }


def augmentation_transforms(
    prefab: Path, object_type: str, physical_base: dict[str, list[float]]
) -> dict[str, dict[str, list[float]]]:
    """Resolve wrapper and nested physical-object transforms.

    SAMP scenes instantiate Palette/DataAugmentation/<type>.prefab.  That prefab
    has its own root transform and nests Palette/PSObjects/<type>.prefab.  The two
    scales are hierarchical (multiplicative), not overrides on one transform.
    """
    env = UnityPy.load(str(prefab))
    game_objects = {}
    for obj in env.objects:
        if obj.type.name != "GameObject":
            continue
        try:
            game_objects[obj.path_id] = obj.read().m_Name
        except AttributeError:
            continue
    roots = []
    for obj in env.objects:
        if obj.type.name != "Transform":
            continue
        try:
            item = obj.read()
            if not item.m_Father:
                roots.append(
                    {
                        "name": game_objects.get(item.m_GameObject.path_id, ""),
                        "position": vec3(item.m_LocalPosition),
                        "rotation": quat(item.m_LocalRotation),
                        "scale": vec3(item.m_LocalScale),
                    }
                )
        except AttributeError:
            continue
    wrapper = next((item for item in roots if item["name"] == object_type), None)
    if wrapper is None:
        raise RuntimeError(f"{prefab}: cannot identify augmentation wrapper {object_type}")

    nested_candidates = [
        item
        for item in read_prefab_instance(prefab)
        if item["name"] == object_type
    ]
    if len(nested_candidates) != 1:
        raise RuntimeError(
            f"{prefab}: expected one nested physical object {object_type}, "
            f"got {len(nested_candidates)}"
        )
    nested = final_transform(physical_base, nested_candidates[0]["values"])
    return {"wrapper": wrapper, "nested": nested}


def read_prefab_instance(scene_path: Path) -> list[dict[str, Any]]:
    env = UnityPy.load(str(scene_path))
    instances: list[dict[str, Any]] = []
    for obj in env.objects:
        if obj.type.name != "PrefabInstance":
            continue
        tree = obj.read_typetree()
        modifications = tree.get("m_Modification", {}).get("m_Modifications", [])
        values = {
            item.get("propertyPath"): item.get("value")
            for item in modifications
            if item.get("propertyPath") in set(TRANSFORM_FIELDS) | {"m_Name"}
        }
        name = values.get("m_Name")
        if not name:
            continue
        instances.append({"name": str(name), "values": values})
    return instances


def final_transform(base: dict[str, list[float]], values: dict[str, str]) -> dict[str, list[float]]:
    result = {
        "position": list(base["position"]),
        "rotation": list(base["rotation"]),
        "scale": list(base["scale"]),
    }
    for property_path, (group, index) in TRANSFORM_FIELDS.items():
        if property_path in values and values[property_path] not in (None, ""):
            result[group][index] = float(values[property_path])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="SAMP Unity project repository")
    parser.add_argument("--output", type=Path, required=True, help="Local scene bindings JSON")
    parser.add_argument("--release", type=Path, default=RELEASE / "samp", help="FMS metadata directory")
    args = parser.parse_args()
    assets = args.source / "Assets" / "Palette"
    prefabs = assets / "PSObjects" / "prefabs"
    augmentation = assets / "DataAugmentation"
    bindings = {}
    objects = {}
    for record in read_jsonl(args.release / "recordings.jsonl"):
        if "scene_source" not in record:
            continue
        name = record["object_type"]
        if name not in objects:
            prefab = prefab_transforms(prefabs / f"{name}.prefab", name)
            wrapper = augmentation_transforms(augmentation / f"{name}.prefab", name, prefab)
            objects[name] = prefab, wrapper
        prefab, wrapper = objects[name]
        instances = read_prefab_instance(args.source / record["scene_source"])
        instance = next(item for item in instances if item["name"] == name)
        transform = final_transform(wrapper["wrapper"], instance["values"])
        bindings[record["id"]] = {
            "mesh_file": OBJECTS[name]["mesh"],
            **transform,
            **{f"nested_{key}": val for key, val in wrapper["nested"].items()},
            **{key: val for key, val in prefab.items() if key.startswith("model_")},
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(bindings, indent=2) + "\n", encoding="utf-8")
    print(f"Read {len(bindings)} official SAMP furniture placements")


if __name__ == "__main__":
    main()
