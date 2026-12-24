# Copyright (c) Mark Colley, 2026.
# SPDX-License-Identifier: Apache-2.0
"""Adapt MuJoCo ``.skn`` and rigged ``.glb`` body skins and SOMA configs to v0.3 models."""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from myosuite_soma.glb import _TO_GLTF, export_rigged_glb
from myosuite_soma.soma import AnimatedMesh, SomaAnimation, SomaConfig

_NAME_BYTES = 40
_COMPONENTS = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}

_PHALANX = re.compile(
    r"^(proxph|midph|distph)(\d)(_[lr])$|^(\d)(proxph|midph|distph)(_[lr])$"
)
_HAND_DISTAL = re.compile(
    r"^(?:(?:proxph|midph|distph)\d|\d(?:proxph|midph|distph)|"
    r"(?:first|second|third|fourth|fifth)mc|"
    r"(?:proximal|distal)_thumb|"
    r"trapezium|trapezoid|capitate|hamate|scaphoid|triquetrum|pisiform)"
    r"_([lr])$"
)
_CERVICAL_CHAIN = (
    "myohead_cerv7",
    "myohead_cerv6",
    "myohead_cerv5",
    "myohead_cerv4",
    "myohead_cerv3",
    "myohead_cerv2",
    "myohead_cerv1",
)


@dataclass
class Skin:
    """A MuJoCo visual skin mesh with per-bone linear-blend vertex weights."""

    vert: np.ndarray
    texcoord: np.ndarray
    face: np.ndarray
    bone_names: list[str]
    bindpos: np.ndarray
    bindquat: np.ndarray
    vertid: list[np.ndarray]
    vertweight: list[np.ndarray]


def resolve_skin_body_id(model: mujoco.MjModel, name: str) -> int:
    """Return body ID for ``name`` or its bidirectional phalanx alias, else ``-1``."""
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    match = _PHALANX.match(name)
    if body >= 0 or match is None:
        return body
    phalanx, finger, side = (
        (match[1], match[2], match[3]) if match[1] else (match[5], match[4], match[6])
    )
    alias = f"{finger}{phalanx}{side}" if match[1] else f"{phalanx}{finger}{side}"
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, alias)


def _quat_to_mat(quat: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    if np.any(norm <= 0) or not np.isfinite(norm).all():
        raise ValueError("Quaternions must be finite and nonzero")
    w, x, y, z = np.moveaxis(quat / norm, -1, 0)
    return np.stack(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    ).transpose(2, 0, 1)


def _project_so3(matrix: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(np.asarray(matrix, dtype=np.float64))
    rot = u @ vt
    if np.linalg.det(rot) < 0:
        u = u.copy()
        u[:, -1] *= -1.0
        rot = u @ vt
    return rot


def _rest_data(model: mujoco.MjModel) -> mujoco.MjData:
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    mujoco.mj_forward(model, data)
    return data


def _dense_weights(skin: Skin) -> np.ndarray:
    nvert = len(skin.vert)
    nbone = len(skin.bone_names)
    if not nvert or not nbone:
        raise ValueError("Skin must contain at least one vertex and one bone")
    weights = np.zeros((nvert, nbone), dtype=np.float64)
    for bone, (ids, values) in enumerate(zip(skin.vertid, skin.vertweight)):
        idx = np.asarray(ids, dtype=np.int64)
        val = np.asarray(values, dtype=np.float64)
        if idx.ndim != 1 or val.shape != idx.shape:
            raise ValueError(
                f"Mismatched bone index/weight arrays on {skin.bone_names[bone]}"
            )
        if idx.size and (idx.min() < 0 or idx.max() >= nvert):
            raise ValueError(f"Vertex index out of range on {skin.bone_names[bone]}")
        if not np.isfinite(val).all() or np.any(val < 0):
            raise ValueError(
                f"Skin weights must be finite and nonnegative on {skin.bone_names[bone]}"
            )
        np.add.at(weights[:, bone], idx, val)
    sums = weights.sum(axis=1, keepdims=True)
    if np.any(sums <= 0) or not np.isfinite(sums).all():
        raise ValueError(
            "Every skin vertex must have a positive finite total bone weight"
        )
    return weights / sums


def _sparse_weights(
    weights: np.ndarray, *, min_weight: float = 1e-6
) -> tuple[list[np.ndarray], list[np.ndarray], list[int]]:
    clipped = np.where(weights > min_weight, weights, 0.0)
    sums = clipped.sum(axis=1, keepdims=True)
    missing = (sums[:, 0] <= 0) & (weights.sum(axis=1) > 0)
    if np.any(missing):
        best = np.argmax(weights[missing], axis=1)
        clipped[missing, best] = 1.0
        sums = clipped.sum(axis=1, keepdims=True)
    normalized = clipped / np.where(sums > 0, sums, 1.0)
    active_bones: list[int] = []
    vertid: list[np.ndarray] = []
    vertweight: list[np.ndarray] = []
    for bone in range(normalized.shape[1]):
        ids = np.flatnonzero(normalized[:, bone] > 0).astype(np.int32)
        if ids.size:
            active_bones.append(bone)
            vertid.append(ids)
            vertweight.append(normalized[ids, bone].astype(np.float32))
    return vertid, vertweight, active_bones


def load_skn(path: Path | str) -> Skin:
    """Read and validate a MuJoCo binary ``.skn`` file."""
    resolved = Path(path)
    buf = resolved.read_bytes()
    offset = 0

    def take(dtype: type, count: int) -> np.ndarray:
        nonlocal offset
        size = np.dtype(dtype).itemsize * count
        if offset + size > len(buf):
            raise ValueError(f"Truncated skin file: {resolved}")
        out = np.frombuffer(buf, dtype=dtype, count=count, offset=offset)
        offset += size
        return out.copy()

    nvert, ntex, nface, nbone = (int(n) for n in take(np.int32, 4))
    if min(nvert, ntex, nface, nbone) < 0 or nvert == 0 or nface == 0 or nbone == 0:
        raise ValueError(f"Invalid skin counts in {resolved}")
    if ntex not in (0, nvert):
        raise ValueError(
            f"Invalid skin texcoord count {ntex} for {nvert} vertices in {resolved}"
        )
    vert = take(np.float32, 3 * nvert).reshape(-1, 3)
    texcoord = take(np.float32, 2 * ntex).reshape(-1, 2)
    face = take(np.int32, 3 * nface).reshape(-1, 3)
    if not np.isfinite(vert).all() or (ntex and not np.isfinite(texcoord).all()):
        raise ValueError(f"Non-finite coordinates in {resolved}")
    if face.min() < 0 or face.max() >= nvert:
        raise ValueError(f"Face vertex index out of range in {resolved}")

    names: list[str] = []
    bindpos: list[np.ndarray] = []
    bindquat: list[np.ndarray] = []
    vertid: list[np.ndarray] = []
    vertweight: list[np.ndarray] = []
    for _ in range(nbone):
        raw = take(np.uint8, _NAME_BYTES).tobytes()
        name = raw.split(b"\0", 1)[0].decode("utf-8")
        if not name:
            raise ValueError(f"Empty bone name in {resolved}")
        names.append(name)
        pos = take(np.float32, 3)
        quat = take(np.float32, 4)
        if (
            not np.isfinite(pos).all()
            or not np.isfinite(quat).all()
            or np.linalg.norm(quat) <= 0
        ):
            raise ValueError(f"Invalid bind transform for bone {name} in {resolved}")
        bindpos.append(pos)
        bindquat.append(quat)
        count = int(take(np.int32, 1)[0])
        if count < 0:
            raise ValueError(
                f"Negative vertex influence count for bone {name} in {resolved}"
            )
        ids = take(np.int32, count)
        weights = take(np.float32, count)
        if ids.size and (ids.min() < 0 or ids.max() >= nvert):
            raise ValueError(f"Bone vertex index out of range for {name} in {resolved}")
        if not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError(f"Invalid weights for bone {name} in {resolved}")
        vertid.append(ids)
        vertweight.append(weights)
    if offset != len(buf):
        raise ValueError(f"Unexpected trailing bytes in {resolved}")
    skin = Skin(
        vert=vert,
        texcoord=texcoord,
        face=face,
        bone_names=names,
        bindpos=np.asarray(bindpos, dtype=np.float32).reshape(-1, 3),
        bindquat=np.asarray(bindquat, dtype=np.float32).reshape(-1, 4),
        vertid=vertid,
        vertweight=vertweight,
    )
    _dense_weights(skin)
    return skin


def save_skn(skin: Skin, path: Path | str, *, overwrite: bool = False) -> Path:
    """Write ``skin`` atomically as a MuJoCo binary ``.skn`` file."""
    requested = Path(path)
    target = requested.resolve()
    if target.suffix.lower() != ".skn" or requested.is_symlink():
        raise ValueError(
            "Output skin file must have a .skn suffix and not be a symlink"
        )
    if target.exists() and not overwrite:
        raise ValueError(f"Refusing to overwrite existing .skn file: {target}")
    nvert = len(skin.vert)
    ntex = len(skin.texcoord)
    nface = len(skin.face)
    nbone = len(skin.bone_names)
    if ntex not in (0, nvert):
        raise ValueError("skin.texcoord must be empty (0, 2) or match vertex count")
    _dense_weights(skin)
    chunks = [
        np.array([nvert, ntex, nface, nbone], dtype="<i4").tobytes(),
        np.asarray(skin.vert, dtype="<f4").tobytes(),
        np.asarray(skin.texcoord, dtype="<f4").tobytes(),
        np.asarray(skin.face, dtype="<i4").tobytes(),
    ]
    for name, pos, quat, ids, weights in zip(
        skin.bone_names, skin.bindpos, skin.bindquat, skin.vertid, skin.vertweight
    ):
        encoded = name.encode("utf-8")
        if not encoded or len(encoded) >= _NAME_BYTES:
            raise ValueError(
                f"Bone name must be 1..{_NAME_BYTES - 1} UTF-8 bytes: {name!r}"
            )
        chunks.extend(
            (
                encoded.ljust(_NAME_BYTES, b"\0"),
                np.asarray(pos, dtype="<f4").reshape(3).tobytes(),
                np.asarray(quat, dtype="<f4").reshape(4).tobytes(),
                np.array([len(ids)], dtype="<i4").tobytes(),
                np.asarray(ids, dtype="<i4").tobytes(),
                np.asarray(weights, dtype="<f4").tobytes(),
            )
        )
    payload = b"".join(chunks)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=target.parent, prefix=".soma-skn-", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(temporary, target)
            temporary = None
        else:
            os.link(temporary, target)
    except FileExistsError as exc:
        raise ValueError(f"Refusing to overwrite existing .skn file: {target}") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target


class SkinPose:
    """Linear-blend skin poser matching MuJoCo's ``mjv_updateSkin``."""

    def __init__(self, skin: Skin, body_ids: np.ndarray, inflate: float = 0.0) -> None:
        self.skin = skin
        self.body_ids = np.asarray(body_ids, dtype=np.int64)
        self.inflate = float(inflate)
        self._bone = np.concatenate(
            [np.full(len(v), b, dtype=np.int64) for b, v in enumerate(skin.vertid)]
        )
        self._vert = np.concatenate(skin.vertid).astype(np.int64)
        weight = np.concatenate(skin.vertweight).astype(np.float64)
        total = np.bincount(self._vert, weight, len(skin.vert))
        self._weight = weight / np.where(total > 0, total, 1.0)[self._vert]
        bind_rot = _quat_to_mat(skin.bindquat.astype(np.float64))
        self._local = np.einsum(
            "nji,nj->ni",
            bind_rot[self._bone],
            skin.vert.astype(np.float64)[self._vert]
            - skin.bindpos.astype(np.float64)[self._bone],
        )

    @classmethod
    def bind(cls, skin: Skin, model: mujoco.MjModel, inflate: float = 0.0) -> SkinPose:
        """Bind ``skin`` bones to named bodies of ``model``."""
        ids = np.array(
            [resolve_skin_body_id(model, n) for n in skin.bone_names], dtype=np.int64
        )
        missing = [n for n, i in zip(skin.bone_names, ids) if i < 0]
        if missing:
            raise ValueError(f"Skin bones missing from the model: {missing}")
        return cls(skin, ids, inflate)

    def vertices(self, data: mujoco.MjData) -> np.ndarray:
        """Compute posed world-space float32 vertices from ``data``."""
        rot = _quat_to_mat(data.xquat[self.body_ids])[self._bone]
        world = np.einsum("nij,nj->ni", rot, self._local)
        world += data.xpos[self.body_ids][self._bone]
        vert = np.zeros((len(self.skin.vert), 3), dtype=np.float64)
        np.add.at(vert, self._vert, self._weight[:, None] * world)
        if self.inflate:
            vert += self.inflate * self.normals(vert)
        return vert.astype(np.float32)

    def normals(self, vert: np.ndarray) -> np.ndarray:
        """Compute area-weighted unit vertex normals."""
        pts = np.asarray(vert, dtype=np.float64)
        f0, f1, f2 = self.skin.face[:, 0], self.skin.face[:, 1], self.skin.face[:, 2]
        cross = np.cross(pts[f1] - pts[f0], pts[f2] - pts[f0])
        normals = np.column_stack(
            [
                np.bincount(f0, cross[:, axis], minlength=len(pts))
                + np.bincount(f1, cross[:, axis], minlength=len(pts))
                + np.bincount(f2, cross[:, axis], minlength=len(pts))
                for axis in range(3)
            ]
        )
        norm = np.linalg.norm(normals, axis=1, keepdims=True)
        return np.where(
            norm > 1e-12, normals / np.maximum(norm, 1e-12), [0.0, 0.0, 1.0]
        )


def export_skin_glb(skin: Skin, model: mujoco.MjModel, output: Path | str) -> Path:
    """Export ``skin`` at ``model.qpos0`` as a validator-clean rigged ``.glb``."""
    pose = SkinPose.bind(skin, model)
    data = _rest_data(model)
    rest_vert = pose.vertices(data)
    dense = _dense_weights(skin)

    used: set[int] = {int(b) for b in pose.body_ids}
    for body in tuple(used):
        parent = int(model.body_parentid[body])
        while parent > 0:
            if model.body(parent).name:
                used.add(parent)
            parent = int(model.body_parentid[parent])
    body_ids = sorted(used)
    body_names = tuple(model.body(b).name for b in body_ids)
    columns = {body: col for col, body in enumerate(body_ids)}
    parents = np.full(len(body_ids), -1, dtype=np.int64)
    for col, body in enumerate(body_ids):
        parent = int(model.body_parentid[body])
        while parent > 0 and parent not in columns:
            parent = int(model.body_parentid[parent])
        if parent in columns:
            parents[col] = columns[parent]

    matrices = np.broadcast_to(np.eye(4), (len(body_ids), 4, 4)).copy()
    matrices[:, :3, :3] = data.xmat[body_ids].reshape(-1, 3, 3)
    matrices[:, :3, 3] = data.xpos[body_ids]

    folded = np.zeros((len(rest_vert), len(body_ids)), dtype=np.float64)
    for bone_col, body in enumerate(pose.body_ids):
        folded[:, columns[int(body)]] += dense[:, bone_col]

    texcoord = skin.texcoord if len(skin.texcoord) else None
    animation = SomaAnimation(
        time=np.array([0.0], dtype=np.float64),
        meshes=(
            AnimatedMesh(
                name="Skin",
                faces=skin.face.astype(np.int32),
                points=rest_vert[None],
                texcoord=texcoord,
                kind="skin",
            ),
        ),
        metadata={
            "coordinate_system": "mujoco_world",
            "units": "m",
            "skin_rig": "mujoco_body_lbs_qpos0",
            "active_bone_count": len(skin.bone_names),
            "skeleton_joint_count": len(body_names),
        },
    )
    return export_rigged_glb(
        animation,
        output,
        body_names=body_names,
        parents=parents,
        bind_matrices=matrices,
        weights={"Skin": folded},
    )


def _gltf_node_world_matrices(gltf: Mapping[str, Any]) -> list[np.ndarray]:
    nodes = gltf["nodes"]
    local: list[np.ndarray] = []
    for node in nodes:
        if "matrix" in node:
            local.append(np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T)
            continue
        mat = np.eye(4, dtype=np.float64)
        x, y, z, w = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
        rot = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rot, np.array([w, x, y, z], dtype=np.float64))
        mat[:3, :3] = rot.reshape(3, 3) * np.asarray(
            node.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64
        )
        mat[:3, 3] = np.asarray(
            node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64
        )
        local.append(mat)
    parent = {
        child: idx
        for idx, node in enumerate(nodes)
        for child in node.get("children", [])
    }
    cache: dict[int, np.ndarray] = {}

    def world(idx: int) -> np.ndarray:
        if idx not in cache:
            cache[idx] = (
                world(parent[idx]) @ local[idx] if idx in parent else local[idx]
            )
        return cache[idx]

    return [world(i) for i in range(len(local))]


def read_skin_glb(path: Path | str, model: mujoco.MjModel) -> Skin:
    """Read a rigged ``.glb`` skin and bind its active joints to ``model`` at ``qpos0``."""
    resolved = Path(path)
    buf = resolved.read_bytes()
    if len(buf) < 28:
        raise ValueError(f"Truncated glTF binary: {resolved}")
    magic, version, _ = struct.unpack_from("<4sII", buf, 0)
    if magic != b"glTF" or version != 2:
        raise ValueError(f"Not a glTF 2.0 binary: {resolved}")
    json_len, json_type = struct.unpack_from("<I4s", buf, 12)
    if json_type != b"JSON" or 20 + json_len + 8 > len(buf):
        raise ValueError(f"Invalid glTF JSON chunk in {resolved}")
    gltf = json.loads(buf[20 : 20 + json_len].decode("utf-8"))
    bin_len, bin_type = struct.unpack_from("<I4s", buf, 20 + json_len)
    if bin_type != b"BIN\0":
        raise ValueError(f"Missing glTF BIN chunk in {resolved}")
    blob = buf[28 + json_len : 28 + json_len + bin_len]

    def read_accessor(index: int) -> np.ndarray:
        acc = gltf["accessors"][index]
        if "sparse" in acc or "bufferView" not in acc:
            raise ValueError(f"Unsupported sparse/bufferless accessor in {resolved}")
        view = gltf["bufferViews"][acc["bufferView"]]
        dtype = np.dtype(_COMPONENTS[acc["componentType"]])
        width = _WIDTH[acc["type"]]
        stride = int(view.get("byteStride") or dtype.itemsize * width)
        start = int(view.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        count = int(acc["count"])
        span = (count - 1) * stride + dtype.itemsize * width if count else 0
        if start < 0 or start + span > len(blob):
            raise ValueError(f"Accessor out of BIN bounds in {resolved}")
        raw = np.frombuffer(blob, dtype=np.uint8, count=span, offset=start)
        rows = np.lib.stride_tricks.as_strided(
            raw, shape=(count, dtype.itemsize * width), strides=(stride, 1)
        )
        out = rows.copy().view(dtype).reshape(count, width).astype(np.float64)
        if acc.get("normalized"):
            out /= np.iinfo(dtype).max
        return out

    skinned_nodes = [
        (idx, node)
        for idx, node in enumerate(gltf.get("nodes", []))
        if "mesh" in node and "skin" in node
    ]
    if not skinned_nodes:
        raise ValueError(f"No skinned mesh node in {resolved}")
    node_idx, node = skinned_nodes[0]
    joint_nodes = gltf["skins"][node["skin"]]["joints"]
    joint_names = [str(gltf["nodes"][j].get("name", "")) for j in joint_nodes]
    to_world = _gltf_node_world_matrices(gltf)[node_idx]

    verts: list[np.ndarray] = []
    uvs: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    has_uv = False
    for prim in gltf["meshes"][node["mesh"]]["primitives"]:
        attr = prim["attributes"]
        base = sum(len(v) for v in verts)
        pos = read_accessor(attr["POSITION"])
        verts.append(pos @ to_world[:3, :3].T + to_world[:3, 3])
        if "TEXCOORD_0" in attr:
            has_uv = True
            uvs.append(read_accessor(attr["TEXCOORD_0"]) * [1.0, -1.0] + [0.0, 1.0])
        else:
            uvs.append(np.zeros((len(pos), 2), dtype=np.float64))
        faces.append(
            read_accessor(prim["indices"]).astype(np.int32).reshape(-1, 3) + base
        )
        w = np.zeros((len(pos), len(joint_names)), dtype=np.float64)
        slot = 0
        while f"JOINTS_{slot}" in attr:
            j_idx = read_accessor(attr[f"JOINTS_{slot}"]).astype(np.int64)
            w_val = read_accessor(attr[f"WEIGHTS_{slot}"])
            for col in range(j_idx.shape[1]):
                np.add.at(w, (np.arange(len(pos)), j_idx[:, col]), w_val[:, col])
            slot += 1
        weights.append(w)

    vert_mj = (np.concatenate(verts, axis=0) @ _TO_GLTF).astype(np.float32)
    uv_mj = (
        np.concatenate(uvs, axis=0).astype(np.float32)
        if has_uv
        else np.zeros((0, 2), dtype=np.float32)
    )
    face_mj = np.concatenate(faces, axis=0).astype(np.int32)
    weight_all = np.concatenate(weights, axis=0)

    body_ids = [resolve_skin_body_id(model, name) for name in joint_names]
    missing = [name for name, bid in zip(joint_names, body_ids) if bid < 0]
    if missing:
        raise ValueError(f"GLB skin joints missing from target model: {missing}")

    vertid, vertweight, active = _sparse_weights(weight_all, min_weight=0.0)
    data = _rest_data(model)
    active_ids = [body_ids[b] for b in active]
    return Skin(
        vert=vert_mj,
        texcoord=uv_mj,
        face=face_mj,
        bone_names=[model.body(b).name for b in active_ids],
        bindpos=data.xpos[active_ids].astype(np.float32),
        bindquat=data.xquat[active_ids].astype(np.float32),
        vertid=vertid,
        vertweight=vertweight,
    )


def _resolve_missing_bone_target(
    bone_name: str,
    target_model: mujoco.MjModel,
    hierarchy_model: mujoco.MjModel | None,
) -> tuple[int, str]:
    direct = resolve_skin_body_id(target_model, bone_name)
    if direct >= 0:
        return direct, target_model.body(direct).name
    if hierarchy_model is not None:
        src_id = resolve_skin_body_id(hierarchy_model, bone_name)
        if src_id > 0:
            parent = int(hierarchy_model.body_parentid[src_id])
            while parent > 0:
                parent_name = hierarchy_model.body(parent).name
                cand = resolve_skin_body_id(target_model, parent_name)
                if cand >= 0:
                    return cand, target_model.body(cand).name
                parent = int(hierarchy_model.body_parentid[parent])
    hand_match = _HAND_DISTAL.match(bone_name)
    if hand_match is not None:
        wrist_name = f"lunate_{hand_match.group(1)}"
        cand = resolve_skin_body_id(target_model, wrist_name)
        if cand >= 0:
            return cand, target_model.body(cand).name
    if bone_name in _CERVICAL_CHAIN or bone_name == "myohead_base":
        for fallback in ("neck", "torso"):
            cand = resolve_skin_body_id(target_model, fallback)
            if cand >= 0:
                return cand, target_model.body(cand).name
    raise ValueError(
        f"Cannot fold missing skin bone {bone_name!r} into target model; "
        "provide --hierarchy-model / --hierarchy-myo-sim with the unreduced body tree."
    )


def fold_skin_bones(
    skin: Skin,
    target_model: mujoco.MjModel,
    *,
    hierarchy_model: mujoco.MjModel | None = None,
) -> tuple[Skin, dict[str, str]]:
    """Fold missing bones in ``skin`` onto their nearest surviving target ancestor."""
    dense = _dense_weights(skin)
    rest = _rest_data(target_model)
    folded_map: dict[str, str] = {}
    target_ids: list[int] = []
    id_to_col: dict[int, int] = {}

    # Preserve cervical gradient when collapsing HYOID cervical vertebrae onto a
    # rigid-neck model that retains both torso and head.
    torso_id = resolve_skin_body_id(target_model, "torso")
    head_id = resolve_skin_body_id(target_model, "head")
    cerv_frac = {
        name: (idx + 1) / (len(_CERVICAL_CHAIN) + 1)
        for idx, name in enumerate(_CERVICAL_CHAIN)
    }

    for name in skin.bone_names:
        if (
            name in cerv_frac
            and resolve_skin_body_id(target_model, name) < 0
            and torso_id >= 0
            and head_id >= 0
        ):
            for bid in (torso_id, head_id):
                if bid not in id_to_col:
                    id_to_col[bid] = len(target_ids)
                    target_ids.append(bid)
            folded_map[name] = f"torso+head({cerv_frac[name]:.3f})"
            continue
        bid, resolved_name = _resolve_missing_bone_target(
            name, target_model, hierarchy_model
        )
        if resolved_name != name and resolve_skin_body_id(target_model, name) < 0:
            folded_map[name] = resolved_name
        if bid not in id_to_col:
            id_to_col[bid] = len(target_ids)
            target_ids.append(bid)

    merged = np.zeros((len(skin.vert), len(target_ids)), dtype=np.float64)
    for bone_idx, name in enumerate(skin.bone_names):
        if (
            name in cerv_frac
            and resolve_skin_body_id(target_model, name) < 0
            and torso_id >= 0
            and head_id >= 0
        ):
            alpha = cerv_frac[name]
            merged[:, id_to_col[torso_id]] += (1.0 - alpha) * dense[:, bone_idx]
            merged[:, id_to_col[head_id]] += alpha * dense[:, bone_idx]
        else:
            bid, _ = _resolve_missing_bone_target(name, target_model, hierarchy_model)
            merged[:, id_to_col[bid]] += dense[:, bone_idx]

    vertid, vertweight, active = _sparse_weights(merged)
    active_ids = [target_ids[col] for col in active]
    return (
        Skin(
            vert=skin.vert.copy(),
            texcoord=skin.texcoord.copy(),
            face=skin.face.copy(),
            bone_names=[target_model.body(b).name for b in active_ids],
            bindpos=rest.xpos[active_ids].astype(np.float32),
            bindquat=rest.xquat[active_ids].astype(np.float32),
            vertid=vertid,
            vertweight=vertweight,
        ),
        folded_map,
    )


def _wendland_smooth_displacement(
    vertices: np.ndarray, raw_displacement: np.ndarray, support_radius_m: float
) -> np.ndarray:
    if support_radius_m < 0 or not np.isfinite(support_radius_m):
        raise ValueError("support_radius_m must be finite and nonnegative")
    if support_radius_m == 0 or np.allclose(raw_displacement, 0.0):
        return raw_displacement.copy()
    pts = np.asarray(vertices, dtype=np.float64)
    tree = cKDTree(pts)
    pairs = tree.sparse_distance_matrix(
        tree, max_distance=float(support_radius_m), output_type="coo_matrix"
    )
    q = pairs.data / float(support_radius_m)
    kernel = pairs.copy()
    kernel.data = ((1.0 - q) ** 4) * (4.0 * q + 1.0)
    csr = kernel.tocsr()
    denom = np.asarray(csr.sum(axis=1)).ravel()[:, None]
    return (csr @ raw_displacement) / np.maximum(denom, 1e-12)


def _split_cervical_weights(
    weights: np.ndarray,
    body_ids: list[int],
    target_model: mujoco.MjModel,
    rest_data: mujoco.MjData,
) -> tuple[np.ndarray, list[int], list[str]]:
    torso_id = resolve_skin_body_id(target_model, "torso")
    head_id = resolve_skin_body_id(target_model, "head")
    cerv_ids = [resolve_skin_body_id(target_model, name) for name in _CERVICAL_CHAIN]
    if (
        torso_id < 0
        or head_id < 0
        or any(cid < 0 for cid in cerv_ids)
        or torso_id not in body_ids
        or head_id not in body_ids
        or any(cid in body_ids for cid in cerv_ids)
    ):
        return weights, body_ids, []
    # Only split when the cervical vertebrae actually articulate in target_model.
    if not any(int(target_model.body_jntnum[cid]) > 0 for cid in cerv_ids):
        return weights, body_ids, []

    torso_col = body_ids.index(torso_id)
    head_col = body_ids.index(head_id)
    w_torso = weights[:, torso_col]
    w_head = weights[:, head_col]
    w_total = w_torso + w_head
    transition = (w_torso > 0.0) & (w_head > 0.0)
    if not np.any(transition):
        return weights, body_ids, []

    # Knot positions follow cervical vertebral Z spacing from C7 collar to skull.
    base_id = resolve_skin_body_id(target_model, "cervical_spine")
    z_start = (
        float(rest_data.xpos[base_id, 2])
        if base_id >= 0
        else float(rest_data.xpos[cerv_ids[0], 2]) - 0.02
    )
    z_chain = np.array(
        [
            z_start,
            *(float(rest_data.xpos[cid, 2]) for cid in cerv_ids),
            float(rest_data.xpos[head_id, 2]),
        ],
        dtype=np.float64,
    )
    diffs = np.maximum(np.diff(z_chain), 1e-4)
    knots = np.concatenate(([0.0], np.cumsum(diffs) / np.sum(diffs)))
    knots[-1] = 1.0

    updated = np.hstack(
        [weights, np.zeros((len(weights), len(cerv_ids)), dtype=np.float64)]
    )
    new_ids = [*body_ids, *cerv_ids]
    chain_cols = [
        torso_col,
        *(len(body_ids) + i for i in range(len(cerv_ids))),
        head_col,
    ]

    u = w_head[transition] / w_total[transition]
    total_trans = w_total[transition]
    updated[transition, torso_col] = 0.0
    updated[transition, head_col] = 0.0
    for idx, col in enumerate(chain_cols):
        t_mid = knots[idx]
        left = (
            (u - knots[idx - 1]) / (t_mid - knots[idx - 1])
            if idx > 0
            else np.ones_like(u)
        )
        right = (
            (knots[idx + 1] - u) / (knots[idx + 1] - t_mid)
            if idx + 1 < len(knots)
            else np.ones_like(u)
        )
        hat = np.clip(np.minimum(left, right), 0.0, 1.0)
        updated[transition, col] = total_trans * hat

    return updated, new_ids, [target_model.body(cid).name for cid in cerv_ids]


# Blend half-widths of the segment splits (metres). The midtarsal blend spans the
# navicular and cuboid; the interphalangeal blend spans the hallux IP crease; the
# geodesic toe-cleft scale separates hallux from lesser toes along the skin surface
# (preventing LBS shrinkage across the interdigital web), with a Euclidean fallback
# for disconnected meshes. When lower_chest, mid_chest, and torso all carry visual
# bone meshes, thoracic weights follow a 3D bone-mesh softmax (_CHEST_MESH_SIGMA_M).
_MIDTARSAL_HALF_WIDTH_M = 0.012
_HALLUX_IP_HALF_WIDTH_M = 0.006
_TOE_CLEFT_SCALE_M = 0.002
_TOE_GEODESIC_SCALE_M = 0.0005
_TOE_SEED_RADIUS_M = 0.008
_TOE_SEED_MARGIN_M = 0.004
_THORACOLUMBAR_HALF_WIDTH_M = 0.025
_RIB_BAND_RAMP_M = 0.03
_CHEST_MESH_SIGMA_M = 0.012


def _hinge_level(model: mujoco.MjModel, data: mujoco.MjData, body: int) -> float | None:
    """Height of a body's non-vertical hinge anchors, the level of its joint."""
    levels = [
        float(data.xanchor[j, 2])
        for j in range(
            int(model.body_jntadr[body]),
            int(model.body_jntadr[body]) + int(model.body_jntnum[body]),
        )
        if abs(float(data.xaxis[j, 2])) < 0.9
    ]
    return max(levels) if levels else None


def _smoothstep(x: np.ndarray) -> np.ndarray:
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _body_chain(model: mujoco.MjModel, body: int) -> list[int]:
    chain = [body]
    while chain[-1] > 0:
        chain.append(int(model.body_parentid[chain[-1]]))
    return chain


def _moves_relative(model: mujoco.MjModel, a: int, b: int) -> bool:
    """Whether a joint lies on the kinematic tree path between bodies ``a`` and ``b``."""
    chain_a = _body_chain(model, a)
    chain_b = _body_chain(model, b)
    common = next(x for x in chain_a if x in set(chain_b))
    path = chain_a[: chain_a.index(common)] + chain_b[: chain_b.index(common)]
    return any(int(model.body_jntnum[x]) > 0 for x in path)


def _first_joint_anchor(
    model: mujoco.MjModel, data: mujoco.MjData, body: int
) -> np.ndarray | None:
    if int(model.body_jntnum[body]) == 0:
        return None
    return data.xanchor[int(model.body_jntadr[body])].copy()


def _body_mesh_points(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    bodies: Sequence[int],
    *,
    visual_group_only: bool = False,
    skip_emblem: bool = True,
) -> np.ndarray:
    points = []
    for geom in np.flatnonzero(np.isin(model.geom_bodyid, list(bodies))):
        if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        if visual_group_only and int(model.geom_group[geom]) != 0:
            continue
        if skip_emblem and "emblem" in (model.geom(int(geom)).name or "").lower():
            continue
        mesh = int(model.geom_dataid[geom])
        start = int(model.mesh_vertadr[mesh])
        local = model.mesh_vert[start : start + int(model.mesh_vertnum[mesh])]
        points.append(
            local @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
        )
    return np.vstack(points) if points else np.zeros((0, 3))


def _welded_surface_graph(
    pts: np.ndarray, faces: np.ndarray
) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    """Build an undirected edge-length graph on unique 3D vertex positions.

    Welding co-located UV-seam vertices ensures geodesic distances stay identical
    across UV boundaries.
    """
    _, inv = np.unique(pts.round(6), axis=0, return_inverse=True)
    n_unique = int(inv.max()) + 1
    unique_pts = np.zeros((n_unique, 3), dtype=np.float64)
    unique_pts[inv] = pts
    tri = inv[np.asarray(faces, dtype=np.int64)]
    edges = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    undirected = np.vstack([edges, edges[:, ::-1]])
    lengths = np.linalg.norm(
        unique_pts[undirected[:, 0]] - unique_pts[undirected[:, 1]], axis=1
    )
    graph = sparse.csr_matrix(
        (lengths, (undirected[:, 0], undirected[:, 1])), shape=(n_unique, n_unique)
    )
    return graph, unique_pts, inv


def _move_weight_fraction(
    weights: np.ndarray,
    body_ids: list[int],
    src: int,
    dst: int,
    fraction: np.ndarray,
) -> tuple[np.ndarray, list[int]]:
    if dst not in body_ids:
        weights = np.hstack([weights, np.zeros((len(weights), 1))])
        body_ids = [*body_ids, dst]
    src_col, dst_col = body_ids.index(src), body_ids.index(dst)
    moved = weights[:, src_col] * np.clip(fraction, 0.0, 1.0)
    weights = weights.copy()
    weights[:, src_col] -= moved
    weights[:, dst_col] += moved
    return weights, body_ids


def _split_segment_weights(
    weights: np.ndarray,
    body_ids: list[int],
    vertices: np.ndarray,
    faces: np.ndarray,
    model: mujoco.MjModel,
    rest: mujoco.MjData,
) -> tuple[np.ndarray, list[int], dict[str, str]]:
    """Give articulated foot and chest segments their share of the parent weights.

    Each rule moves part of an existing bone's weight onto a body that the skin
    does not bind yet, only where that body moves relative to the source bone.
    The fractions depend on rest positions (and welded surface topology) only,
    so co-located UV-seam duplicates always receive identical weights.
    """
    pts = np.asarray(vertices, dtype=np.float64)
    added: dict[str, str] = {}
    surface_cache: tuple[sparse.csr_matrix, np.ndarray, np.ndarray] | None = None

    def body(name: str) -> int:
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)

    def usable(src: int, dst: int) -> bool:
        return (
            src > 0
            and dst > 0
            and src in body_ids
            and dst not in body_ids
            and _moves_relative(model, src, dst)
        )

    def axial_fraction(
        anchor: np.ndarray, distal: np.ndarray, half_width: float
    ) -> np.ndarray:
        axis = distal - anchor
        axis /= max(float(np.linalg.norm(axis)), 1e-12)
        t = (pts - anchor) @ axis
        return _smoothstep((t + half_width) / (2.0 * half_width))

    for side in ("r", "l"):
        calcn, forefoot = body(f"calcn_{side}"), body(f"forefoot_{side}")
        toes, hallux = body(f"toes_{side}"), body(f"hallux_{side}")
        hallux_distal = body(f"hallux_distal_{side}")

        # calcn -> forefoot, blended across the midtarsal (Chopart) joint centre.
        if usable(calcn, forefoot) and toes > 0:
            chopart = _first_joint_anchor(model, rest, forefoot)
            mtp = _first_joint_anchor(model, rest, toes)
            if chopart is not None and mtp is not None:
                frac = axial_fraction(chopart, mtp, _MIDTARSAL_HALF_WIDTH_M)
                weights, body_ids = _move_weight_fraction(
                    weights, body_ids, calcn, forefoot, frac
                )
                added[model.body(forefoot).name] = (
                    f"{model.body(calcn).name} across the midtarsal joint"
                )

        # toes -> hallux for the big toe, preferring surface geodesic distance on
        # the welded skin mesh so the cleft does not jump across the air gap
        # between the big toe and the second toe.
        if usable(toes, hallux):
            big = _body_mesh_points(
                model, rest, [b for b in (hallux, hallux_distal) if b > 0]
            )
            lesser = _body_mesh_points(model, rest, [toes])
            if len(big) and len(lesser):
                if surface_cache is None and len(faces):
                    surface_cache = _welded_surface_graph(pts, faces)
                d_big = cKDTree(big).query(pts)[0]
                d_lesser = cKDTree(lesser).query(pts)[0]
                frac = 1.0 / (
                    1.0
                    + np.exp(-np.clip((d_lesser - d_big) / _TOE_CLEFT_SCALE_M, -50, 50))
                )
                method = "euclidean"
                if surface_cache is not None:
                    graph, u_pts, inv = surface_cache
                    du_big = cKDTree(big).query(u_pts)[0]
                    du_les = cKDTree(lesser).query(u_pts)[0]
                    u_toes = np.zeros(len(u_pts), dtype=np.float64)
                    np.maximum.at(u_toes, inv, weights[:, body_ids.index(toes)])
                    big_seeds = np.flatnonzero(
                        (u_toes > 0.5)
                        & (du_big < _TOE_SEED_RADIUS_M)
                        & (du_big + _TOE_SEED_MARGIN_M < du_les)
                    )
                    les_seeds = np.flatnonzero(
                        (u_toes > 0.5)
                        & (du_les < _TOE_SEED_RADIUS_M)
                        & (du_les + _TOE_SEED_MARGIN_M < du_big)
                    )
                    if len(big_seeds) and len(les_seeds):
                        g_big = dijkstra(
                            graph, directed=False, indices=big_seeds, min_only=True
                        )
                        g_les = dijkstra(
                            graph, directed=False, indices=les_seeds, min_only=True
                        )
                        reachable = np.isfinite(g_big[inv]) & np.isfinite(g_les[inv])
                        if np.any(reachable):
                            geo_diff = g_les[inv[reachable]] - g_big[inv[reachable]]
                            frac = frac.copy()
                            frac[reachable] = 1.0 / (
                                1.0
                                + np.exp(
                                    -np.clip(geo_diff / _TOE_GEODESIC_SCALE_M, -50, 50)
                                )
                            )
                            method = "surface geodesic"
                weights, body_ids = _move_weight_fraction(
                    weights, body_ids, toes, hallux, frac
                )
                added[model.body(hallux).name] = (
                    f"{model.body(toes).name} for the big toe ({method})"
                )

        # hallux -> hallux_distal, blended across the interphalangeal joint.
        if usable(hallux, hallux_distal):
            hallux_mtp = _first_joint_anchor(model, rest, hallux)
            hallux_ip = _first_joint_anchor(model, rest, hallux_distal)
            if hallux_mtp is not None and hallux_ip is not None:
                frac = axial_fraction(
                    hallux_ip, 2.0 * hallux_ip - hallux_mtp, _HALLUX_IP_HALF_WIDTH_M
                )
                weights, body_ids = _move_weight_fraction(
                    weights, body_ids, hallux, hallux_distal, frac
                )
                added[model.body(hallux_distal).name] = (
                    f"{model.body(hallux).name} across the interphalangeal joint"
                )

    # torso -> lower_chest / mid_chest / torso along the thorax. When all three
    # chest bodies carry visual bone meshes (e.g. lower_chest_ribs, mid_chest_ribs,
    # and upper ribcage/vertebrae), distribute thorax weights by 3D bone-mesh
    # distance softmax. Otherwise fall back to an oblique plane fitted to the
    # mid_chest rib 5-7 attachment sites.
    torso, mid_chest, lower_chest = (
        body("torso"),
        body("mid_chest"),
        body("lower_chest"),
    )
    sites = np.flatnonzero(model.site_bodyid == mid_chest) if mid_chest > 0 else []
    mid_mesh = (
        _body_mesh_points(model, rest, [mid_chest], visual_group_only=True)
        if mid_chest > 0
        else np.zeros((0, 3))
    )
    if usable(torso, mid_chest) and (len(mid_mesh) or len(sites)):
        split_lower = lower_chest > 0 and usable(torso, lower_chest)
        # Lumbar weights above the thoracolumbar joint belong to the thorax once
        # the thorax articulates: the lumbar vertebrae end at T12/L1.
        level = _hinge_level(model, rest, lower_chest) if split_lower else None
        if level is not None:
            lumbar = [b for b in body_ids if model.body(b).name.startswith("lumbar")]
            for src in lumbar:
                if not _moves_relative(model, src, lower_chest):
                    continue
                frac = _smoothstep(
                    (pts[:, 2] - (level - _THORACOLUMBAR_HALF_WIDTH_M))
                    / (2.0 * _THORACOLUMBAR_HALF_WIDTH_M)
                )
                weights, body_ids = _move_weight_fraction(
                    weights, body_ids, src, torso, frac
                )
            if lumbar:
                added["lower_chest"] = "torso and lumbar weights above T12/L1"

        low_mesh = (
            _body_mesh_points(model, rest, [lower_chest], visual_group_only=True)
            if split_lower
            else np.zeros((0, 3))
        )
        up_mesh = _body_mesh_points(model, rest, [torso], visual_group_only=True)
        if split_lower and len(low_mesh) and len(mid_mesh) and len(up_mesh):
            dists = np.column_stack(
                [
                    cKDTree(low_mesh).query(pts)[0],
                    cKDTree(mid_mesh).query(pts)[0],
                    cKDTree(up_mesh).query(pts)[0],
                ]
            )
            logits = -dists / _CHEST_MESH_SIGMA_M
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            lower_share, mid_share = probs[:, 0], probs[:, 1]
            mid_reason = "torso via 3D chest bone-mesh distance"
        elif len(sites):
            # Fallback when mid_chest carries sites only: fit z = c0 + c1 x + c2 y
            # through the mid_chest rib 5-7 sites.
            site_pos = rest.site_xpos[sites]
            design = np.c_[np.ones(len(site_pos)), site_pos[:, :2]]
            coef = np.linalg.lstsq(design, site_pos[:, 2], rcond=None)[0]
            residual = site_pos[:, 2] - design @ coef
            s_lo, s_hi = float(residual.min()), float(residual.max())
            height = pts[:, 2] - np.c_[np.ones(len(pts)), pts[:, :2]] @ coef
            above_lower = _smoothstep(
                (height - (s_lo - _RIB_BAND_RAMP_M)) / _RIB_BAND_RAMP_M
            )
            above_band = _smoothstep((height - s_hi) / _RIB_BAND_RAMP_M)
            mid_share = above_lower * (1.0 - above_band)
            lower_share = 1.0 - above_lower
            if not split_lower:
                mid_share = mid_share + lower_share
            mid_reason = "torso for the rib 5-7 band"
        else:
            d_mid = cKDTree(mid_mesh).query(pts)[0]
            d_up = (
                cKDTree(up_mesh).query(pts)[0]
                if len(up_mesh)
                else np.full(len(pts), np.inf)
            )
            mid_share = 1.0 / (
                1.0 + np.exp(-np.clip((d_up - d_mid) / _CHEST_MESH_SIGMA_M, -50, 50))
            )
            lower_share = np.zeros(len(pts), dtype=np.float64)
            mid_reason = "torso via 3D chest bone-mesh distance"

        src_col = body_ids.index(torso)
        original = weights[:, src_col].copy()
        weights, body_ids = _move_weight_fraction(
            weights, body_ids, torso, mid_chest, mid_share
        )
        added["mid_chest"] = mid_reason
        if split_lower:
            remaining = weights[:, body_ids.index(torso)]
            lower_fraction = np.divide(
                original * lower_share,
                remaining,
                out=np.zeros_like(remaining),
                where=remaining > 1e-12,
            )
            weights, body_ids = _move_weight_fraction(
                weights, body_ids, torso, lower_chest, lower_fraction
            )
            added.setdefault("lower_chest", "torso below the rib 5-7 band")
    return weights, body_ids, added


def adapt_skin_to_model(
    skin: Skin,
    target_model: mujoco.MjModel,
    *,
    hierarchy_model: mujoco.MjModel | None = None,
    support_radius_m: float = 0.105,
    split_cervical: bool = True,
    split_segments: bool = True,
) -> tuple[Skin, dict[str, Any]]:
    """Adapt ``skin`` rest vertices, bone bindings, and weights to ``target_model``.

    Translational rest-pose shifts between ``skin.bindpos`` and ``target_model`` at
    ``qpos0`` are blended with a compactly-supported 3D Wendland C2 Shepard kernel.
    Co-located UV-seam vertices therefore receive identical displacements without
    tearing, while pure internal coordinate-frame redefinitions (such as v0.3
    clavicle and scapulothoracic body axes) update ``bindquat`` without twisting the
    neutral standing surface.
    """
    dense = _dense_weights(skin)
    target_rest = _rest_data(target_model)
    hier_rest = _rest_data(hierarchy_model) if hierarchy_model is not None else None

    bone_shifts = np.zeros((len(skin.bone_names), 3), dtype=np.float64)
    for idx, name in enumerate(skin.bone_names):
        t_id = resolve_skin_body_id(target_model, name)
        if t_id >= 0:
            bone_shifts[idx] = target_rest.xpos[t_id] - skin.bindpos[idx].astype(
                np.float64
            )
        elif hier_rest is not None and hierarchy_model is not None:
            h_id = resolve_skin_body_id(hierarchy_model, name)
            if h_id >= 0:
                bone_shifts[idx] = hier_rest.xpos[h_id] - skin.bindpos[idx].astype(
                    np.float64
                )
                continue
            anc_id, _ = _resolve_missing_bone_target(
                name, target_model, hierarchy_model
            )
            bone_shifts[idx] = target_rest.xpos[anc_id] - skin.bindpos[idx].astype(
                np.float64
            )
        else:
            anc_id, _ = _resolve_missing_bone_target(name, target_model, None)
            # When folding welded distal segments without a fine hierarchy model,
            # use the surviving ancestor's own rest shift if present in the skin.
            anc_name = target_model.body(anc_id).name
            anc_skin_idx = next(
                (
                    k
                    for k, n in enumerate(skin.bone_names)
                    if resolve_skin_body_id(target_model, n) == anc_id or n == anc_name
                ),
                -1,
            )
            if anc_skin_idx >= 0:
                bone_shifts[idx] = target_rest.xpos[anc_id] - skin.bindpos[
                    anc_skin_idx
                ].astype(np.float64)
            else:
                bone_shifts[idx] = target_rest.xpos[anc_id] - skin.bindpos[idx].astype(
                    np.float64
                )

    orig_vert = skin.vert.astype(np.float64)
    raw_disp = dense @ bone_shifts
    smooth_disp = _wendland_smooth_displacement(orig_vert, raw_disp, support_radius_m)
    warped_vert = (orig_vert + smooth_disp).astype(np.float32)

    folded_skin, folded_map = fold_skin_bones(
        Skin(
            vert=warped_vert,
            texcoord=skin.texcoord.copy(),
            face=skin.face.copy(),
            bone_names=list(skin.bone_names),
            bindpos=skin.bindpos.copy(),
            bindquat=skin.bindquat.copy(),
            vertid=[v.copy() for v in skin.vertid],
            vertweight=[w.copy() for w in skin.vertweight],
        ),
        target_model,
        hierarchy_model=hierarchy_model,
    )

    folded_dense = _dense_weights(folded_skin)
    folded_ids = [resolve_skin_body_id(target_model, n) for n in folded_skin.bone_names]
    cervical_added: list[str] = []
    if split_cervical:
        folded_dense, folded_ids, cervical_added = _split_cervical_weights(
            folded_dense, folded_ids, target_model, target_rest
        )
    segments_added: dict[str, str] = {}
    if split_segments:
        folded_dense, folded_ids, segments_added = _split_segment_weights(
            folded_dense, folded_ids, warped_vert, skin.face, target_model, target_rest
        )

    vertid, vertweight, active = _sparse_weights(folded_dense)
    active_ids = [folded_ids[col] for col in active]
    adapted = Skin(
        vert=warped_vert,
        texcoord=skin.texcoord.copy(),
        face=skin.face.copy(),
        bone_names=[target_model.body(b).name for b in active_ids],
        bindpos=target_rest.xpos[active_ids].astype(np.float32),
        bindquat=target_rest.xquat[active_ids].astype(np.float32),
        vertid=vertid,
        vertweight=vertweight,
    )

    # Compute mesh-quality, UV-seam, and rest-pose parity diagnostics.
    new_v64 = adapted.vert.astype(np.float64)
    f0, f1, f2 = adapted.face[:, 0], adapted.face[:, 1], adapted.face[:, 2]
    n_orig = np.cross(orig_vert[f1] - orig_vert[f0], orig_vert[f2] - orig_vert[f0])
    n_new = np.cross(new_v64[f1] - new_v64[f0], new_v64[f2] - new_v64[f0])
    a_orig = np.linalg.norm(n_orig, axis=1)
    a_new = np.linalg.norm(n_new, axis=1)
    cos_sim = np.sum(n_orig * n_new, axis=1) / np.maximum(a_orig * a_new, 1e-15)
    area_ratio = a_new / np.maximum(a_orig, 1e-15)

    _, inv_idx = np.unique(orig_vert.round(6), axis=0, return_inverse=True)
    first_idx = np.unique(inv_idx, return_index=True)[1]
    seam_split = float(
        np.max(np.linalg.norm(new_v64 - new_v64[first_idx[inv_idx]], axis=1))
    )

    posed_rest = SkinPose.bind(adapted, target_model).vertices(target_rest)
    rest_err = float(np.max(np.linalg.norm(posed_rest - adapted.vert, axis=1)))

    report: dict[str, Any] = {
        "nvert": len(adapted.vert),
        "ntex": len(adapted.texcoord),
        "nface": len(adapted.face),
        "nbone_source": len(skin.bone_names),
        "nbone_adapted": len(adapted.bone_names),
        "support_radius_m": float(support_radius_m),
        "folded_bones": folded_map,
        "cervical_bones_added": cervical_added,
        "segment_bones_added": segments_added,
        "max_displacement_m": float(np.max(np.linalg.norm(smooth_disp, axis=1))),
        "min_normal_cosine": float(np.min(cos_sim)),
        "inverted_faces": int(np.sum(cos_sim <= 0.0)),
        "area_ratio_min": float(np.min(area_ratio)),
        "area_ratio_max": float(np.max(area_ratio)),
        "uv_seam_max_split_m": seam_split,
        "rest_pose_max_error_m": rest_err,
    }
    return adapted, report


def attach_skin_to_spec(
    spec: mujoco.MjSpec,
    skin: Skin | Path | str,
    *,
    name: str = "body_skin",
    rgba: Sequence[float] = (0.85, 0.70, 0.62, 1.0),
    group: int = 2,
    inflate: float = 0.0,
) -> Any:
    """Attach a ``.skn`` path or in-memory ``Skin`` directly to an ``MjSpec``."""
    mjs_skin = spec.add_skin()
    mjs_skin.name = name
    mjs_skin.rgba = list(rgba)
    mjs_skin.group = int(group)
    mjs_skin.inflate = float(inflate)
    if isinstance(skin, (str, Path)):
        mjs_skin.file = str(Path(skin).resolve())
        return mjs_skin
    mjs_skin.vert = skin.vert.astype(np.float32).ravel().tolist()
    if len(skin.texcoord):
        mjs_skin.texcoord = skin.texcoord.astype(np.float32).ravel().tolist()
    mjs_skin.face = skin.face.astype(np.int32).ravel().tolist()
    mjs_skin.bodyname = list(skin.bone_names)
    mjs_skin.bindpos = skin.bindpos.astype(np.float32).ravel().tolist()
    mjs_skin.bindquat = skin.bindquat.astype(np.float32).ravel().tolist()
    mjs_skin.vertid = [v.astype(np.int32).tolist() for v in skin.vertid]
    mjs_skin.vertweight = [w.astype(np.float32).tolist() for w in skin.vertweight]
    return mjs_skin


def _kinematic_spec_from_model(model: mujoco.MjModel) -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    spec.compiler.degree = False
    bodies: list[Any] = [spec.worldbody]
    for b in range(1, model.nbody):
        parent = bodies[int(model.body_parentid[b])]
        b_spec = parent.add_body()
        raw_name = model.body(b).name
        b_spec.name = raw_name if raw_name else f"_anon_body_{b}"
        b_spec.pos = model.body_pos[b].tolist()
        b_spec.quat = model.body_quat[b].tolist()
        b_spec.mass = 1.0
        b_spec.inertia = [1e-3, 1e-3, 1e-3]
        j_start = int(model.body_jntadr[b])
        j_num = int(model.body_jntnum[b])
        for j in range(j_start, j_start + j_num):
            kind = int(model.jnt_type[j])
            qadr = int(model.jnt_qposadr[j])
            j_name = model.joint(j).name or f"_anon_jnt_{j}"
            if kind == int(mujoco.mjtJoint.mjJNT_FREE):
                b_spec.pos = model.qpos0[qadr : qadr + 3].tolist()
                b_spec.quat = model.qpos0[qadr + 3 : qadr + 7].tolist()
                j_spec = b_spec.add_freejoint()
                j_spec.name = j_name
            else:
                j_spec = b_spec.add_joint()
                j_spec.name = j_name
                j_spec.type = mujoco.mjtJoint(kind)
                j_spec.pos = model.jnt_pos[j].tolist()
                j_spec.axis = model.jnt_axis[j].tolist()
                if kind in (
                    int(mujoco.mjtJoint.mjJNT_HINGE),
                    int(mujoco.mjtJoint.mjJNT_SLIDE),
                ):
                    j_spec.ref = float(model.qpos0[qadr])
                if model.jnt_limited[j]:
                    j_spec.limited = mujoco.mjtLimited.mjLIMITED_TRUE
                    j_spec.range = model.jnt_range[j].tolist()
        bodies.append(b_spec)
    return spec


def verify_mujoco_skin(
    skin_path: Path | str,
    model: mujoco.MjModel,
    qpos: np.ndarray | None = None,
) -> dict[str, float]:
    """Compile ``skin_path`` through MuJoCo's C ``.skn`` loader and check LBS parity."""
    resolved = Path(skin_path).resolve()
    skin = load_skn(resolved)
    pose = SkinPose.bind(skin, model)

    spec = _kinematic_spec_from_model(model)
    attach_skin_to_spec(spec, resolved)
    kin_model = spec.compile()
    kin_data = mujoco.MjData(kin_model)
    src_data = mujoco.MjData(model)

    opt = mujoco.MjvOption()
    cam = mujoco.MjvCamera()
    scene = mujoco.MjvScene(kin_model, maxgeom=max(256, kin_model.ngeom + 16))

    samples = (
        model.qpos0[None].copy()
        if qpos is None
        else np.vstack([model.qpos0[None], np.atleast_2d(qpos)])
    )
    max_parity = 0.0
    rest_err = 0.0
    for idx, row in enumerate(samples):
        src_data.qpos[:] = row
        mujoco.mj_kinematics(model, src_data)
        py_vert = pose.vertices(src_data)

        kin_data.qpos[:] = row
        mujoco.mj_kinematics(kin_model, kin_data)
        mujoco.mjv_updateScene(
            kin_model,
            kin_data,
            opt,
            None,
            cam,
            int(mujoco.mjtCatBit.mjCAT_ALL),
            scene,
        )
        c_vert = np.asarray(scene.skinvert, dtype=np.float32).reshape(-1, 3)[
            : len(skin.vert)
        ]
        err = float(np.max(np.linalg.norm(c_vert - py_vert, axis=1)))
        max_parity = max(max_parity, err)
        if idx == 0:
            rest_err = float(np.max(np.linalg.norm(c_vert - skin.vert, axis=1)))

    return {
        "mjv_rest_error_m": rest_err,
        "mjv_parity_error_m": max_parity,
    }


def _source_rest_rotations(
    raw_config: Mapping[str, Any],
    target_model: mujoco.MjModel,
    target_rest: mujoco.MjData,
    *,
    source_model: mujoco.MjModel | None,
    source_skin: Skin | None,
) -> dict[str, np.ndarray]:
    rotations: dict[str, np.ndarray] = {"world": np.eye(3, dtype=np.float64)}
    if source_model is not None:
        data = mujoco.MjData(source_model)
        rest = raw_config.get("rest_qpos")
        if rest is not None and len(rest) == source_model.nq:
            data.qpos[:] = np.asarray(rest, dtype=np.float64)
        else:
            data.qpos[:] = source_model.qpos0
        mujoco.mj_kinematics(source_model, data)
        for b in range(source_model.nbody):
            name = source_model.body(b).name
            if name:
                rotations[name] = data.xmat[b].reshape(3, 3).copy()
        return rotations

    # Free-joint root orientation from rest_qpos[:7] when present.
    root_body = raw_config.get("root_body")
    rest = raw_config.get("rest_qpos")
    if (
        isinstance(root_body, str)
        and root_body
        and isinstance(rest, list)
        and len(rest) >= 7
    ):
        quat = np.asarray(rest[3:7], dtype=np.float64)
        if np.isclose(np.linalg.norm(quat), 1.0, atol=1e-4):
            rotations[root_body] = _quat_to_mat(quat[None])[0]
    if source_skin is not None:
        mats = _quat_to_mat(source_skin.bindquat.astype(np.float64))
        for name, mat in zip(source_skin.bone_names, mats):
            rotations[name] = mat
            # Canonical target alias if phalanx naming differs.
            bid = resolve_skin_body_id(target_model, name)
            if bid > 0:
                rotations.setdefault(target_model.body(bid).name, mat)
        # Infer unweighted intermediate ancestors (such as sacrum from lumbar5)
        # via target rest relative transforms when child rest frame is known.
        changed = True
        while changed:
            changed = False
            for child in range(1, target_model.nbody):
                c_name = target_model.body(child).name
                parent = int(target_model.body_parentid[child])
                if parent <= 0 or c_name not in rotations:
                    continue
                p_name = target_model.body(parent).name
                if p_name and p_name not in rotations:
                    r_p_t = target_rest.xmat[parent].reshape(3, 3)
                    r_c_t = target_rest.xmat[child].reshape(3, 3)
                    r_rel = r_p_t.T @ r_c_t
                    rotations[p_name] = rotations[c_name] @ r_rel.T
                    changed = True
    return rotations


def adapt_soma_config_dict(
    raw_config: Mapping[str, Any],
    target_model: mujoco.MjModel,
    *,
    source_model: mujoco.MjModel | None = None,
    source_skin: Skin | None = None,
    environment: str | None = None,
) -> dict[str, Any]:
    """Adapt a calibrated SOMA JSON mapping to ``target_model``'s rest frames and ``nq``.

    Preserves world-space relative segment rotations ``W_parent^T W_body`` across
    redefined parent body frames (such as v0.3 ``clavicle_r`` and ``clavicle_l``)
    via ``basis_new = basis_old @ R_parent_old^T @ R_parent_new`` and updates
    ``rest_qpos`` to ``target_model.qpos0``.
    """
    if not isinstance(raw_config, Mapping):
        raise ValueError("raw_config must be a JSON object mapping")
    adapted: dict[str, Any] = json.loads(json.dumps(dict(raw_config)))
    if environment is not None:
        adapted["environment"] = environment
    elif "environment" in adapted:
        del adapted["environment"]

    global_basis = (
        np.asarray(adapted["basis"], dtype=np.float64)
        if "basis" in adapted
        else np.eye(3, dtype=np.float64)
    )
    target_rest = _rest_data(target_model)
    source_rots = _source_rest_rotations(
        raw_config,
        target_model,
        target_rest,
        source_model=source_model,
        source_skin=source_skin,
    )

    body_map = adapted.get("body_map", {})
    if not isinstance(body_map, dict):
        raise ValueError("body_map must be a JSON object")
    new_body_map: dict[str, Any] = {}
    for joint_name, spec in body_map.items():
        body_name = spec["body"]
        parent_name = spec.get("parent_body", "world")
        b_id = mujoco.mj_name2id(target_model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        p_id = mujoco.mj_name2id(target_model, mujoco.mjtObj.mjOBJ_BODY, parent_name)
        if b_id < 0 or p_id < 0:
            raise ValueError(
                f"SOMA joint {joint_name} references body missing from target model: "
                f"body={body_name!r}, parent_body={parent_name!r}"
            )
        anc = int(target_model.body_parentid[b_id])
        while anc != p_id and anc != 0:
            anc = int(target_model.body_parentid[anc])
        if b_id == p_id or anc != p_id:
            raise ValueError(
                f"parent_body {parent_name!r} is not an ancestor of {body_name!r}"
            )
        if parent_name not in source_rots:
            raise ValueError(
                f"Missing source rest orientation for parent_body {parent_name!r}; "
                "supply --source-model or --source-skin."
            )
        r_parent_old = source_rots[parent_name]
        r_parent_new = target_rest.xmat[p_id].reshape(3, 3)
        old_basis = np.asarray(spec.get("basis", np.eye(3)), dtype=np.float64)
        eff_old = global_basis @ old_basis
        eff_new = eff_old @ r_parent_old.T @ r_parent_new
        spec_new = dict(spec)
        spec_new["basis"] = _project_so3(global_basis.T @ eff_new).tolist()
        if "rest_rotation" in spec_new:
            spec_new["rest_rotation"] = _project_so3(
                np.asarray(spec_new["rest_rotation"], dtype=np.float64)
            ).tolist()
        new_body_map[joint_name] = spec_new
    adapted["body_map"] = new_body_map
    adapted["rest_qpos"] = target_model.qpos0.astype(np.float64).tolist()

    # Prune any muscle_map entries whose actuators are absent in target_model.
    if isinstance(adapted.get("muscle_map"), dict) and adapted["muscle_map"]:
        actuators = {
            target_model.actuator(i).name
            for i in range(target_model.nu)
            if target_model.actuator(i).name
        }
        pruned: dict[str, dict[str, float]] = {}
        for mesh, weights in adapted["muscle_map"].items():
            kept = {act: float(w) for act, w in weights.items() if act in actuators}
            if kept and max(kept.values()) > 0:
                pruned[mesh] = kept
        adapted["muscle_map"] = pruned

    if isinstance(adapted.get("geometry"), dict):
        geom = dict(adapted["geometry"])
        landmarks = geom.get("landmarks", {})
        kept_landmarks: dict[str, Any] = {}
        for lm_name, lm_spec in landmarks.items():
            if "body" in lm_spec and lm_spec["body"] is not None:
                if (
                    mujoco.mj_name2id(
                        target_model, mujoco.mjtObj.mjOBJ_BODY, lm_spec["body"]
                    )
                    >= 0
                ):
                    kept_landmarks[lm_name] = lm_spec
            elif (
                "joint" in lm_spec
                and lm_spec["joint"] is not None
                and mujoco.mj_name2id(
                    target_model, mujoco.mjtObj.mjOBJ_JOINT, lm_spec["joint"]
                )
                >= 0
            ):
                kept_landmarks[lm_name] = lm_spec
        geom["landmarks"] = kept_landmarks
        if "heldout_landmarks" in geom:
            geom["heldout_landmarks"] = [
                n for n in geom["heldout_landmarks"] if n in kept_landmarks
            ]
        adapted["geometry"] = geom

    return adapted


def _load_cli_model(
    *,
    model_path: Path | None,
    env_name: str | None,
    myo_sim_name: str | None,
) -> tuple[mujoco.MjModel, Any]:
    env: Any = None
    if env_name is not None:
        try:
            from myosuite import make_env
        except ImportError as exc:
            raise ImportError(
                "--env requires optional MyoSuite; use --myo-sim or --model instead"
            ) from exc
        env = make_env(env_name)
        return env.unwrapped.model, env
    if myo_sim_name is not None:
        try:
            import myo_sim
        except ImportError as exc:
            raise ImportError(
                "--myo-sim requires the myo-sim package; use --model instead"
            ) from exc
        return myo_sim.load_model(myo_sim_name), None
    assert model_path is not None
    resolved = model_path.resolve()
    suffix = resolved.suffix.lower()
    if suffix == ".mjb":
        return mujoco.MjModel.from_binary_path(str(resolved)), None
    if suffix == ".zip":
        with resolved.open("rb") as stream:
            return mujoco.MjSpec.from_zip(stream).compile(), None
    return mujoco.MjModel.from_xml_path(str(resolved)), None


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for ``myosuite-soma skin``."""
    parser = argparse.ArgumentParser(prog="myosuite-soma skin")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    adapt = sub.add_parser(
        "adapt",
        help="Adapt a .skn or .glb body skin to a target MuJoCo / myo_sim model",
    )
    adapt.add_argument("--input", type=Path, required=True, help="Source .skn or .glb")
    target_src = adapt.add_mutually_exclusive_group(required=True)
    target_src.add_argument("--model", type=Path, help="Target XML, ZIP, or MJB model")
    target_src.add_argument("--env", help="Target MyoSuite environment")
    target_src.add_argument(
        "--myo-sim", help="Target standalone myo_sim model (e.g. myofullbody)"
    )
    adapt.add_argument("--output", type=Path, required=True, help="Output .skn path")
    adapt.add_argument("--glb", type=Path, help="Optional rigged .glb output path")
    adapt.add_argument("--report", type=Path, help="Optional JSON metrics report path")
    adapt.add_argument(
        "--hierarchy-model",
        type=Path,
        help="Optional unreduced XML/ZIP/MJB model for folding welded bones",
    )
    adapt.add_argument(
        "--hierarchy-myo-sim",
        help="Optional unreduced myo_sim model (e.g. myofullbody) for folding bones",
    )
    adapt.add_argument(
        "--support-radius",
        type=float,
        default=0.105,
        help="Wendland C2 spatial smoothing support radius in metres (default: 0.105)",
    )
    adapt.add_argument(
        "--no-cervical-split",
        action="store_true",
        help="Keep neck weights on torso/head without splitting across myohead_cerv7..1",
    )
    adapt.add_argument(
        "--no-segment-split",
        action="store_true",
        help="Skip the forefoot, hallux, and chest band weight splits",
    )
    adapt.add_argument(
        "--verify-mujoco",
        action="store_true",
        help="Compile output .skn via MuJoCo C loader and check mjv_updateSkin parity",
    )
    adapt.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting the output .skn and report files",
    )

    soma_cfg = sub.add_parser(
        "adapt-soma-config",
        help="Adapt a calibrated SOMA JSON config to a target MuJoCo / myo_sim model",
    )
    soma_cfg.add_argument("--config", type=Path, required=True, help="Source SOMA JSON")
    cfg_target = soma_cfg.add_mutually_exclusive_group(required=True)
    cfg_target.add_argument("--model", type=Path, help="Target XML, ZIP, or MJB model")
    cfg_target.add_argument("--env", help="Target MyoSuite environment")
    cfg_target.add_argument(
        "--myo-sim", help="Target standalone myo_sim model (e.g. myofullbody)"
    )
    soma_cfg.add_argument("--output", type=Path, required=True, help="Output JSON path")
    soma_cfg.add_argument(
        "--source-skin",
        type=Path,
        help="Legacy .skn supplying source rest orientations when source model is absent",
    )
    soma_cfg.add_argument(
        "--source-model",
        type=Path,
        help="Optional source XML/ZIP/MJB model for source rest orientations",
    )
    soma_cfg.add_argument(
        "--overwrite", action="store_true", help="Allow overwriting output JSON"
    )

    args = parser.parse_args(argv)
    env: Any = None
    hier_env: Any = None
    src_env: Any = None
    try:
        model, env = _load_cli_model(
            model_path=args.model, env_name=args.env, myo_sim_name=args.myo_sim
        )
        if args.subcommand == "adapt":
            hier_model: mujoco.MjModel | None = None
            if args.hierarchy_model is not None or args.hierarchy_myo_sim is not None:
                hier_model, hier_env = _load_cli_model(
                    model_path=args.hierarchy_model,
                    env_name=None,
                    myo_sim_name=args.hierarchy_myo_sim,
                )
            src_skin = (
                read_skin_glb(args.input, hier_model or model)
                if args.input.suffix.lower() == ".glb"
                else load_skn(args.input)
            )
            adapted, report = adapt_skin_to_model(
                src_skin,
                model,
                hierarchy_model=hier_model,
                support_radius_m=args.support_radius,
                split_cervical=not args.no_cervical_split,
                split_segments=not args.no_segment_split,
            )
            out_skn = save_skn(adapted, args.output, overwrite=args.overwrite)
            report["output_skn"] = str(out_skn)
            if args.glb is not None:
                out_glb = export_skin_glb(adapted, model, args.glb)
                report["output_glb"] = str(out_glb)
            if args.verify_mujoco:
                report.update(verify_mujoco_skin(out_skn, model))
            if args.report is not None:
                rep_path = args.report.resolve()
                if rep_path.exists() and not args.overwrite:
                    raise ValueError(
                        f"Refusing to overwrite existing report: {rep_path}"
                    )
                rep_path.parent.mkdir(parents=True, exist_ok=True)
                rep_path.write_text(
                    json.dumps(report, indent=2) + "\n", encoding="utf-8"
                )
            print(json.dumps(report, indent=2))
            return

        # adapt-soma-config
        SomaConfig.from_json(args.config)
        raw = json.loads(args.config.resolve().read_text(encoding="utf-8"))
        src_model: mujoco.MjModel | None = None
        if args.source_model is not None:
            src_model, src_env = _load_cli_model(
                model_path=args.source_model, env_name=None, myo_sim_name=None
            )
        src_skin_obj = (
            load_skn(args.source_skin) if args.source_skin is not None else None
        )
        adapted_cfg = adapt_soma_config_dict(
            raw,
            model,
            source_model=src_model,
            source_skin=src_skin_obj,
            environment=args.env,
        )
        out_cfg = args.output.resolve()
        if out_cfg.exists() and not args.overwrite:
            raise ValueError(f"Refusing to overwrite existing config: {out_cfg}")
        # Asset paths are relative to the config file, which may move.
        source_dir = args.config.resolve().parent
        for key in ("data_root", "checkpoint", "conditioning_model"):
            value = adapted_cfg.get(key)
            if value is None or Path(value).is_absolute():
                continue
            asset = (source_dir / value).resolve()
            try:
                value = Path(os.path.relpath(asset, out_cfg.parent)).as_posix()
            except ValueError:  # Windows: asset and output on different drives
                value = str(asset)
            adapted_cfg[key] = value
        out_cfg.parent.mkdir(parents=True, exist_ok=True)
        out_cfg.write_text(json.dumps(adapted_cfg, indent=2) + "\n", encoding="utf-8")
        # Validate round-trip parse on the written config.
        SomaConfig.from_json(out_cfg)
        print(out_cfg)
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))
    finally:
        for handle in (env, hier_env, src_env):
            if handle is not None:
                handle.close()


if __name__ == "__main__":
    main()
