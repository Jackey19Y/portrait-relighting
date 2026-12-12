"""Export the reference probe as a glTF sphere with baked lighting."""

import json
import struct

import numpy as np

from . import irradiance


def export_probe(path, coefficients):
    rings, segments = 32, 64
    theta = np.arange(1, rings)[:, None] * np.pi / rings
    phi = np.arange(segments)[None, :] * 2 * np.pi / segments
    x, y, z = np.broadcast_arrays(
        np.sin(theta) * np.cos(phi), np.cos(theta), np.sin(theta) * np.sin(phi)
    )
    positions = np.vstack((
        [0, 1, 0], np.stack((x, y, z), axis=-1).reshape(-1, 3), [0, -1, 0],
    )).astype("<f4")
    bottom = len(positions) - 1
    triangles = []
    for segment in range(segments):
        first = 1 + segment
        next_first = 1 + (segment + 1) % segments
        triangles.append((0, next_first, first))
        for ring in range(rings - 2):
            a, b = first + ring * segments, next_first + ring * segments
            c, d = a + segments, b + segments
            triangles.extend(((a, b, c), (b, d, c)))
        triangles.append((bottom, first + (rings - 2) * segments,
                          next_first + (rings - 2) * segments))
    indices = np.array(triangles, dtype="<u2").reshape(-1)
    light = irradiance(positions, coefficients)
    colors = (light / (1 + light)).astype("<f4")
    arrays = (positions, colors, indices)
    chunks = [array.tobytes() for array in arrays]
    offsets = np.cumsum([0] + [len(chunk) for chunk in chunks[:-1]])
    binary = b"".join(chunks)
    document = {
        "asset": {"version": "2.0", "generator": "PhysGeo-ICLight"},
        "extensionsUsed": ["KHR_materials_unlit"],
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "Light probe"}],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": 0, "COLOR_0": 1}, "indices": 2, "material": 0,
        }]}],
        "materials": [{"extensions": {"KHR_materials_unlit": {}}}],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": int(offset), "byteLength": len(chunk),
             "target": target}
            for offset, chunk, target in zip(offsets, chunks, (34962, 34962, 34963))
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(positions),
             "type": "VEC3", "min": positions.min(0).tolist(), "max": positions.max(0).tolist()},
            {"bufferView": 1, "componentType": 5126, "count": len(colors), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5123, "count": len(indices), "type": "SCALAR"},
        ],
    }
    metadata = json.dumps(document, separators=(",", ":")).encode()
    metadata += b" " * (-len(metadata) % 4)
    binary += b"\0" * (-len(binary) % 4)
    path.write_bytes(
        struct.pack("<4sII", b"glTF", 2, 28 + len(metadata) + len(binary))
        + struct.pack("<I4s", len(metadata), b"JSON") + metadata
        + struct.pack("<I4s", len(binary), b"BIN\0") + binary
    )
