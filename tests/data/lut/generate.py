"""Makes tag_7.lut and prints the expected values of LutTableTest.MatchesThePythonReference.

    python3 generate.py <folder of the Pose-Estimation-LUT repository>

The file is written and searched by that project's own lut_format.py and lookup.py, on a much coarser grid than real
tables to keep it small. Run it again when the file format changes. Needs numpy.
"""

import importlib
import json
import math
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TAG, PARTNER, TAG_SIZE = 7, 23, 0.1651
XY, THETA = 0.25, 5.0
CAMERA = {"fx": 900.0, "fy": 905.0, "cx": 640.0, "cy": 360.0, "image_width": 1280, "image_height": 720}
MOUNT = {"position": (0.25, -0.1, 0.5), "roll": 2.0, "pitch": -15.0, "yaw": 20.0}


def rotation(roll, pitch, yaw):
    (cr, cp, cy), (sr, sp, sy) = (f(np.radians([roll, pitch, yaw])) for f in (np.cos, np.sin))
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


def main():
    # Import the two modules without the package's __init__, which needs a GPU library.
    package = types.ModuleType("vector_vision")
    package.__path__ = [str(Path(sys.argv[1]) / "vector_vision" / "vector_vision")]
    sys.modules["vector_vision"] = package
    sys.modules.setdefault("scipy", types.ModuleType("scipy"))  # only needed for lookups without a heading
    sys.modules.setdefault("scipy.spatial", types.SimpleNamespace(cKDTree=None))
    lut_format = importlib.import_module("vector_vision.lut_format")
    lookup = importlib.import_module("vector_vision.lookup")

    field = json.loads((HERE.parents[2] / "field_maps" / "2026-rebuilt.json").read_text())
    length, width = field["field"]["length"], field["field"]["width"]
    pose = next(t["pose"] for t in field["tags"] if t["ID"] == TAG)
    t, q = pose["translation"], pose["rotation"]["quaternion"]
    h = TAG_SIZE / 2
    local = np.array([[0, h, -h], [0, -h, -h], [0, -h, h], [0, h, h]])
    tag_rotation = rotation(0, 0, math.degrees(2 * math.atan2(q["Z"], q["W"])))
    corners = local @ tag_rotation.T + [t["x"], t["y"], t["z"]]
    robot_from_camera = rotation(MOUNT["roll"], MOUNT["pitch"], MOUNT["yaw"])

    def project(x, y, heading):
        field_from_robot = rotation(0, 0, math.degrees(heading))
        camera = field_from_robot @ MOUNT["position"] + [x, y, 0]
        p = (corners - camera) @ (field_from_robot @ robot_from_camera)
        visible = (p[:, 0] > 0.1).all() and p[:, 0].max() < 7 and (camera - corners.mean(0)) @ tag_rotation[:, 0] > 0
        if not visible:
            return None
        px = np.column_stack([CAMERA["cx"] - CAMERA["fx"] * p[:, 1] / p[:, 0],
                              CAMERA["cy"] - CAMERA["fy"] * p[:, 2] / p[:, 0]])
        inside = (px >= -0.5).all() and (px <= [CAMERA["image_width"] - 0.5, CAMERA["image_height"] - 0.5]).all()
        return px.ravel() if inside else None

    entries = [(i, j, k, px) for i in range(round(360 / THETA)) for j in range(math.ceil(length / XY))
               for k in range(math.ceil(width / XY))
               if (px := project(j * XY, k * XY, math.radians(i * THETA))) is not None]
    roll, pitch, yaw = (math.radians(MOUNT[k]) / 2 for k in ("roll", "pitch", "yaw"))
    cr, sr, cp, sp, cy, sy = (f(a) for a in (roll, pitch, yaw) for f in (math.cos, math.sin))
    quaternion = (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy,
                  cr * cp * cy + sr * sp * sy)
    theta, x, y, pixels = zip(*entries)
    table = lut_format.build_table(theta, x, y, np.array(pixels), {
        "tag_id": TAG, "partner_id": PARTNER, "n_theta": round(360 / THETA), "x_min": 0.0, "y_min": 0.0,
        "xy_resolution": XY, "theta_resolution_deg": THETA, "field_length": length, "field_width": width, **CAMERA,
        "cam_to_robot": [*MOUNT["position"], *quaternion], "field_layout": "2026-rebuilt-welded.json"})
    lut_format.write_table(HERE / "tag_7.lut", table)
    print(f"// {len(entries)} entries")

    search = lookup.LookupTable({TAG: lut_format.read_table(HERE / "tag_7.lut")})
    random = np.random.default_rng(1)
    count = 0
    while count < 6:
        px = project(*(true := (random.uniform(12, 16.5), random.uniform(0, 4), random.uniform(-math.pi, math.pi))))
        if px is None:
            continue
        px = np.round(px + random.normal(0, 1, 8), 3)
        heading = round(true[2] + random.normal(0, 0.03), 4)
        r = search.lookup(TAG, px, heading, math.radians(8))
        print(f"{{{{{', '.join(f'{v:.3f}' for v in px)}}}, {heading}, {r.x:.4f}, {r.y:.4f}, {r.heading:.6f}, {r.error_px:.5f}}},")
        count += 1


if __name__ == "__main__":
    main()
