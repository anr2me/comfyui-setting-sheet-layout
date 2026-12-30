"""Turn boxes on a 360 image into a floor plan and a 360 line layout (NumPy only)."""
import math
import re
import zlib

import numpy as np

# label keyword: (kind, default depth in m, RGB). The first match wins.
TYPES = [
    ("door", ("door", 0.05, (110, 70, 40))),
    ("window", ("window", 0.05, (190, 224, 242))),
    ("globe", ("item", 0.30, (77, 140, 180))),
    ("lantern", ("item", 0.18, (240, 190, 50))),
    ("book", ("item", 0.25, (46, 92, 76))),
    ("tool chest", ("floor", 0.45, (190, 25, 20))),
    ("chest", ("floor", 0.45, (190, 25, 20))),
    ("trunk", ("floor", 0.50, (165, 72, 22))),
    ("crate", ("floor", 0.45, (215, 178, 108))),
    ("basket", ("floor", 0.45, (205, 165, 65))),
    ("stool", ("legs", 0.35, (105, 42, 20))),
    ("chair", ("legs", 0.45, (105, 60, 30))),
    ("workbench", ("surface", 0.60, (204, 158, 102))),
    ("bench", ("surface", 0.55, (204, 158, 102))),
    ("desk", ("surface", 0.65, (115, 61, 36))),
    ("table", ("surface", 0.80, (120, 86, 52))),
    ("easel", ("floor", 0.08, (235, 227, 205))),
    ("board", ("floor", 0.08, (235, 227, 205))),
    ("clock", ("floor", 0.35, (82, 38, 20))),
    ("shelf", ("floor", 0.35, (125, 85, 50))),
    ("cabinet", ("floor", 0.50, (125, 85, 50))),
]

DETECT_PROMPT = (
    "This is a 360 degree equirectangular image of one room. Locate the door, "
    "each window, each piece of furniture and each object, including objects "
    "under tables and behind boards, such as crates, trunks, chests and baskets. "
    "Give a stack or group of the same small objects as ONE box. Never repeat an "
    'entry. Use short labels. Output only JSON: [{"label": "...", '
    '"bbox_2d": [x1, y1, x2, y2]}]'
)

# A label with more entries than this comes from a repetition loop.
LOOP_LIMIT = 8


def overlap(a, b):
    """Intersection over union of two boxes."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def parse(text):
    """Read label and bbox_2d pairs. Cut-off replies still give complete entries.

    Duplicate boxes are removed. A label that repeats in a loop keeps one box.
    """
    found = []
    for block in re.findall(r"\{[^{}]*\}", text):
        label = re.search(r'"(?:label|name)"\s*:\s*"([^"]+)"', block)
        box = re.search(r'"bbox_2d"\s*:\s*\[([^\]]+)\]', block)
        if not (label and box):
            continue
        try:
            x1, y1, x2, y2 = [float(v) for v in box.group(1).split(",")]
        except ValueError:
            continue
        if x2 > x1 and y2 > y1:
            found.append((label.group(1).lower(), (x1, y1, x2, y2)))
    labels = [label for label, _ in found]
    kept = []
    for label, box in found:
        if labels.count(label) > LOOP_LIMIT and any(k == label for k, _ in kept):
            continue
        # The same box twice, also with two names (for example, chest and trunk).
        if any(overlap(box, other) > (0.5 if k == label else 0.9) for k, other in kept):
            continue
        kept.append((label, box))
    return kept


# Labels that the plan draws as circles.
ROUND = ("round", "stool", "barrel", "globe", "basket")


def is_round(label):
    return any(key in label for key in ROUND)


def flatten(boxes):
    """Accept one box, a list of boxes, or a list of lists of boxes."""
    if isinstance(boxes, dict):
        return [boxes]
    return [box for item in (boxes or []) for box in flatten(item)]


def from_boxes(boxes, label, width, height, min_score=0.0, previous=""):
    """Add SAM boxes (pixels) to a detections text (0-1000 coordinates)."""
    found = parse(previous)
    number = 0
    for b in sorted(flatten(boxes), key=lambda b: -b.get("score", 1.0)):
        if b.get("score", 1.0) < min_score:
            continue
        box = (b["x"] * 1000 / width, b["y"] * 1000 / height,
               (b["x"] + b["width"]) * 1000 / width,
               (b["y"] + b["height"]) * 1000 / height)
        if any(overlap(box, other) > 0.8 for _, other in found):
            continue
        number += 1
        found.append(("%s %d" % (label.strip().lower(), number), box))
    return "[" + ",".join(
        '{"label":"%s","bbox_2d":[%.1f,%.1f,%.1f,%.1f]}' % ((name,) + box)
        for name, box in found) + "]"


def grow(mask, radius):
    """Make a boolean mask larger by radius pixels (square shape)."""
    if radius <= 0:
        return mask
    for axis in (0, 1):
        pad = [(radius + 1, radius) if i == axis else (0, 0) for i in (0, 1)]
        total = np.cumsum(np.pad(mask.astype(np.int32), pad), axis=axis)
        size = mask.shape[axis]
        high = np.take(total, range(2 * radius + 1, 2 * radius + 1 + size), axis)
        mask = high - np.take(total, range(size), axis) > 0
    return mask


def edge_mask(masks, inset=0.01, margin=3, expand=8):
    """Mask of the image frame plus each object that touches the frame.

    masks: (count, height, width) array, one object per entry. 1 = repaint.
    """
    _, height, width = masks.shape
    out = np.zeros((height, width), bool)
    for one in masks > 0.5:
        if (one[:margin + 1].any() or one[-margin - 1:].any()
                or one[:, :margin + 1].any() or one[:, -margin - 1:].any()):
            out |= one
    out = grow(out, expand)
    bx, by = int(round(width * inset)), int(round(height * inset))
    if by:
        out[:by] = out[-by:] = True
    if bx:
        out[:, :bx] = out[:, -bx:] = True
    return out


def classify(label):
    for key, value in TYPES:
        if key in label:
            return value
    h = zlib.crc32(label.encode())
    return ("floor", 0.4, (90 + h % 120, 90 + (h >> 8) % 120, 90 + (h >> 16) % 120))


def wall_hit(az, west, east, south, north):
    """Distance from the camera to the wall, and the wall name, for one direction.

    west, east, south and north are the camera distances to each wall.
    """
    sx, sy = math.sin(az), math.cos(az)
    tx = (east if sx > 0 else west) / abs(sx) if abs(sx) > 1e-9 else math.inf
    ty = (north if sy > 0 else south) / abs(sy) if abs(sy) > 1e-9 else math.inf
    if tx < ty:
        return tx, "east" if sx > 0 else "west"
    return ty, "north" if sy > 0 else "south"


def camera_position(room_w, room_d, cam_x, cam_y, gap=0.3):
    """Keep the camera inside the room."""
    limit_x, limit_y = max(0.0, room_w / 2 - gap), max(0.0, room_d / 2 - gap)
    return (max(-limit_x, min(cam_x, limit_x)), max(-limit_y, min(cam_y, limit_y)))


def solve(detections, room_w=4.0, room_d=5.0, room_h=3.0, cam_h=1.6,
          cam_x=0.0, cam_y=0.0):
    """Convert image boxes (0-1000) to room boxes in metres.

    cam_x and cam_y move the camera from the room centre (east and north).
    """
    cam_x, cam_y = camera_position(room_w, room_d, cam_x, cam_y)
    # Work with the camera at (0, 0). Then move the results to room positions.
    xmin, xmax = -room_w / 2 - cam_x, room_w / 2 - cam_x
    ymin, ymax = -room_d / 2 - cam_y, room_d / 2 - cam_y
    objects, hosts = [], []
    ordered = sorted(detections, key=lambda d: classify(d[0])[0] == "item")
    for label, (x1, y1, x2, y2) in ordered:
        kind, depth, color = classify(label)
        az = ((x1 + x2) / 2000 - 0.5) * 2 * math.pi
        span = min((x2 - x1) / 1000 * 2 * math.pi, 2.4)
        el_top = (0.5 - y1 / 1000) * math.pi
        el_bot = (0.5 - y2 / 1000) * math.pi
        wall_d, wall = wall_hit(az, -xmin, xmax, -ymin, ymax)
        base = 0.0
        # A box fully above eye level hangs on a wall (for example, a wall clock).
        if kind == "floor" and el_bot > 0.02:
            kind = "wall"
        if kind in ("door", "window", "wall"):
            dist = wall_d
            width = 2 * dist * math.tan(span / 2)
            z0 = 0.0 if kind == "door" else max(0.0, cam_h + dist * math.tan(el_bot))
            z1 = min(room_h, cam_h + dist * math.tan(el_top))
            along = dist * math.sin(az) if wall in ("north", "south") else dist * math.cos(az)
            low, high = (xmin, xmax) if wall in ("north", "south") else (ymin, ymax)
            a0, a1 = max(low, along - width / 2), min(high, along + width / 2)
            if wall in ("north", "south"):
                y = ymax if wall == "north" else ymin
                lo, hi = (a0, y - 0.03, z0), (a1, y + 0.03, z1)
            else:
                x = xmax if wall == "east" else xmin
                lo, hi = (x - 0.03, a0, z0), (x + 0.03, a1, z1)
        else:
            if kind == "item":
                u, v = (x1 + x2) / 2, y2
                for host in hosts:
                    hx1, hy1, hx2, hy2 = host["box"]
                    if hx1 <= u <= hx2 and hy1 - 40 <= v <= hy2:
                        base = host["hi"][2]
                        break
            if el_bot < -0.02 and base < cam_h:
                near = (cam_h - base) / math.tan(-el_bot)
            else:
                near = wall_d - depth
            near = max(0.3, min(near, wall_d - min(depth, 0.1)))
            dist = near + depth / 2
            width = max(0.08, min(2 * dist * math.tan(span / 2), room_w * 0.6))
            if is_round(label):
                # The image width gives the diameter.
                depth = width = max(0.15, min(2 * near * math.tan(span / 2), 3.0))
                dist = near + depth / 2
            top = cam_h + near * math.tan(el_top)
            top = max(base + 0.1, min(top, room_h))
            cx, cy = dist * math.sin(az), dist * math.cos(az)
            # A box aligned with the walls, with its width across the view.
            if abs(math.sin(az)) > abs(math.cos(az)):
                sx, sy = depth, width
            else:
                sx, sy = width, depth
            cx = max(xmin + sx / 2, min(cx, xmax - sx / 2))
            cy = max(ymin + sy / 2, min(cy, ymax - sy / 2))
            lo = (cx - sx / 2, cy - sy / 2, base)
            hi = (cx + sx / 2, cy + sy / 2, top)
        lo = (lo[0] + cam_x, lo[1] + cam_y, lo[2])
        hi = (hi[0] + cam_x, hi[1] + cam_y, hi[2])
        obj = dict(label=label, kind=kind, color=color, lo=lo, hi=hi,
                   wall=wall, box=(x1, y1, x2, y2))
        objects.append(obj)
        if kind == "surface":
            hosts.append(obj)
    return objects


def parts(obj):
    """Split an object into solid boxes. Tables get a top and legs."""
    lo, hi = obj["lo"], obj["hi"]
    if obj["kind"] not in ("surface", "legs"):
        return [(lo, hi)]
    top = hi[2] - 0.08
    out = [((lo[0], lo[1], top), hi)]
    for x in (lo[0], hi[0] - 0.06):
        for y in (lo[1], hi[1] - 0.06):
            out.append(((x, y, lo[2]), (x + 0.06, y + 0.06, top)))
    return out


def render_360(objects, room_w=4.0, room_d=5.0, room_h=3.0, cam_h=1.6,
               width=1280, height=640, cam_x=0.0, cam_y=0.0):
    """White edges on black, in equirectangular projection. Image centre = north."""
    az = ((np.arange(width) + 0.5) / width - 0.5) * 2 * np.pi
    el = (0.5 - (np.arange(height) + 0.5) / height) * np.pi
    az, el = np.meshgrid(az, el)
    rd = np.stack([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)], -1)
    rd[np.abs(rd) < 1e-9] = 1e-9
    cam_x, cam_y = camera_position(room_w, room_d, cam_x, cam_y)
    ro = np.array([cam_x, cam_y, cam_h])
    lo = np.array([-room_w / 2, -room_d / 2, 0.0])
    hi = np.array([room_w / 2, room_d / 2, room_h])
    exits = np.maximum((lo - ro) / rd, (hi - ro) / rd)
    best = exits.min(-1)
    axis = exits.argmin(-1)
    ids = axis * 2 + (np.take_along_axis(rd, axis[..., None], -1)[..., 0] > 0)
    number = 10
    for obj in objects:
        for a, b in parts(obj):
            t0, t1 = (np.array(a) - ro) / rd, (np.array(b) - ro) / rd
            near, far = np.minimum(t0, t1).max(-1), np.maximum(t0, t1).min(-1)
            # Wall objects sit on the wall plane, so allow a small margin.
            margin = 0.05 if obj["kind"] in ("door", "window", "wall") else 0.0
            hit = (near <= far) & (near > 0) & (near < best + margin)
            face = np.minimum(t0, t1).argmax(-1)
            ids = np.where(hit, number + face, ids)
            best = np.where(hit, near, best)
            number += 3
    edge = (ids != np.roll(ids, 1, 1))
    edge[1:] |= ids[1:] != ids[:-1]
    edge[:, 1:] |= edge[:, :-1].copy()
    return np.repeat((edge * 255).astype(np.uint8)[..., None], 3, -1)


def render_plan(objects, room_w=4.0, room_d=5.0, width=512, height=640,
                camera=None):
    """Colored top-down plan. North is at the top."""
    scale = min(width / (room_w + 0.4), height / (room_d + 0.4))
    x = (np.arange(width) + 0.5 - width / 2) / scale
    y = (height / 2 - np.arange(height) - 0.5) / scale
    x, y = np.meshgrid(x, y)
    img = np.full((height, width, 3), 255.0)
    hw, hd = room_w / 2, room_d / 2
    img[(np.abs(x) < hw + 0.1) & (np.abs(y) < hd + 0.1)] = (52, 102, 102)
    img[(np.abs(x) < hw) & (np.abs(y) < hd)] = (158, 107, 61)
    line = 1.2 / scale
    ink = (30, 18, 10)

    def disc(lo, hi, color, alpha=1.0):
        d = np.hypot(x - (lo[0] + hi[0]) / 2, y - (lo[1] + hi[1]) / 2) - (hi[0] - lo[0]) / 2
        img[d < 0] = img[d < 0] * (1 - alpha) + np.array(color) * alpha
        img[np.abs(d) < line] = ink

    def draw(obj, alpha=1.0):
        shape = disc if is_round(obj["label"]) else rect
        shape(obj["lo"], obj["hi"], obj["color"], alpha)

    def rect(lo, hi, color, alpha=1.0):
        d = np.maximum(np.maximum(lo[0] - x, x - hi[0]), np.maximum(lo[1] - y, y - hi[1]))
        img[d < 0] = img[d < 0] * (1 - alpha) + np.array(color) * alpha
        img[np.abs(d) < line] = ink

    floor = [o for o in objects if o["kind"] not in ("door", "window", "wall")]
    floor.sort(key=lambda o: o["hi"][2])
    for obj in floor:
        draw(obj)
    # Draw objects that a table top hides again, so they stay visible.
    for obj in floor:
        for top in floor:
            if top["kind"] == "surface" and obj is not top and obj["hi"][2] <= top["hi"][2] \
                    and obj["lo"][0] < top["hi"][0] and obj["hi"][0] > top["lo"][0] \
                    and obj["lo"][1] < top["hi"][1] and obj["hi"][1] > top["lo"][1]:
                draw(obj, 0.85)
                break
    for obj in objects:
        lo, hi, wall = obj["lo"], obj["hi"], obj["wall"]
        across = wall in ("north", "south")
        if obj["kind"] in ("window", "wall"):
            grow = (0.0, 0.05) if across else (0.05, 0.0)
            rect((lo[0] - grow[0], lo[1] - grow[1]), (hi[0] + grow[0], hi[1] + grow[1]),
                 obj["color"])
        elif obj["kind"] == "door":
            if across:
                wy = hd if wall == "north" else -hd
                size, inward = hi[0] - lo[0], -1 if wall == "north" else 1
                img[(x > lo[0]) & (x < hi[0]) & (np.abs(y - wy) < 0.11)
                    & ((y - wy) * inward <= 0)] = 255
                hinge = (hi[0], wy)
                leaf = (np.abs(x - hinge[0]) < line) & ((y - wy) * inward > 0) \
                    & (np.abs(y - wy) < size)
                quad = (x <= hinge[0]) & ((y - wy) * inward >= 0)
            else:
                wx = hw if wall == "east" else -hw
                size, inward = hi[1] - lo[1], -1 if wall == "east" else 1
                img[(y > lo[1]) & (y < hi[1]) & (np.abs(x - wx) < 0.11)
                    & ((x - wx) * inward <= 0)] = 255
                hinge = (wx, hi[1])
                leaf = (np.abs(y - hinge[1]) < line) & ((x - wx) * inward > 0) \
                    & (np.abs(x - wx) < size)
                quad = (y <= hinge[1]) & ((x - wx) * inward >= 0)
            arc = np.abs(np.hypot(x - hinge[0], y - hinge[1]) - size) < line
            img[leaf | (arc & quad)] = ink
    if camera is not None:
        # A ring with a short line that points north (the image centre).
        px, py = camera_position(room_w, room_d, *camera)
        r = 6.0 / scale
        ring = np.abs(np.hypot(x - px, y - py) - r) < line * 1.5
        nose = (np.abs(x - px) < line * 1.5) & (y >= py + r) & (y < py + 2.2 * r)
        img[ring | nose] = (235, 235, 235)
    return img.astype(np.uint8)


def report(objects):
    lines = []
    for o in objects:
        cx, cy = [(o["lo"][i] + o["hi"][i]) / 2 for i in (0, 1)]
        lines.append("%s: x=%.2f y=%.2f w=%.2f d=%.2f z=%.2f-%.2f" % (
            o["label"], cx, cy, o["hi"][0] - o["lo"][0], o["hi"][1] - o["lo"][1],
            o["lo"][2], o["hi"][2]))
    return "\n".join(lines)


def describe(objects):
    """Directions for the panorama prompt, from left to right."""
    names = []
    for o in sorted(objects, key=lambda o: o["box"][0] + o["box"][2]):
        u = (o["box"][0] + o["box"][2]) / 2000
        where = ["far left", "left", "center", "right", "far right"][min(4, int(u * 5))]
        names.append("%s: %s" % (where, o["label"]))
    return "; ".join(names)


def camera_view(pano, yaw=0.0, pitch=0.0, fov=75.0, width=1280, height=720):
    """Make a normal (rectilinear) view from an equirectangular image.

    pano: (rows, columns, channels) array. yaw: degrees to the east of the image
    centre. pitch: degrees up. fov: horizontal field of view in degrees.
    """
    rows, cols = pano.shape[:2]
    f = (width / 2) / math.tan(math.radians(fov) / 2)
    x = (np.arange(width) + 0.5 - width / 2) / f
    y = (height / 2 - np.arange(height) - 0.5) / f
    x, y = np.meshgrid(x, y)
    p, a = math.radians(pitch), math.radians(yaw)
    # Camera ray (right x, forward 1, up y): tilt first, then turn.
    forward = math.cos(p) - y * math.sin(p)
    up = math.sin(p) + y * math.cos(p)
    east = x * math.cos(a) + forward * math.sin(a)
    north = forward * math.cos(a) - x * math.sin(a)
    az = np.arctan2(east, north)
    el = np.arctan2(up, np.hypot(east, north))
    u = (az / (2 * math.pi) + 0.5) * cols - 0.5
    v = np.clip((0.5 - el / math.pi) * rows - 0.5, 0, rows - 1)
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    du, dv = (u - u0)[..., None], (v - v0)[..., None]
    u1, u0 = (u0 + 1) % cols, u0 % cols  # The left and right edges join.
    v1 = np.minimum(v0 + 1, rows - 1)
    top = pano[v0, u0] * (1 - du) + pano[v0, u1] * du
    bottom = pano[v1, u0] * (1 - du) + pano[v1, u1] * du
    return (top * (1 - dv) + bottom * dv).astype(pano.dtype)
