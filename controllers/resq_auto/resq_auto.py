"""
RESQ-X XR-4A  -  AUTONOMOUS 6-TASK MISSION  (press ENTER in the 3D view, everything else is automatic)

  1  Ground exploration   fast drive between regions, A* route planning around rocks / debris / buildings
  2  Aerial survey        4 rotor arms + propellers deploy, take off, aerial images, estimate victim positions,
                          fly to the chosen victim and land beside it
  3  Thermal imaging      thermal camera search for survivors, shown in the "Thermal imaging" window
  4  Debris removal       robotic arm + gripper pick up a small debris block that obstructs the victim and move it away
  5  LiDAR scan           360 deg scan, obstacle distances, route planning (navigation map window)
  6  Return to base       drive back to the start position -> "SIMULATION COMPLETED"

Needs:  pip install numpy opencv-python   (for the visualisation + thermal processing)
Output images are written to  <project>/mission_output/
"""
import heapq
import math
import os
import re

from controller import Supervisor

try:
    import numpy as np
    import cv2
    HAVE_CV = True
except Exception:
    np = cv2 = None
    HAVE_CV = False

# ============================================================================ tunables
PROJECT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
ENV_PROTO = os.path.join(PROJECT, "protos", "environment_design.proto")
OUT_DIR = os.path.join(PROJECT, "mission_output")

START_KEYS = {4, 5, 10, 13, 32, 370}        # Enter / Return / numpad Enter (and SPACE as a backup)

# task 1 - ground
DRIVE_ASSIST = True                          # drive the body kinematically: works with ANY wheel shape (original flat wheels too)
ASSIST_WHEEL_SPIN = False                   # True = wheel motors also spin (only useful with upright rolling wheels)
WHEEL_R, TRACK = 0.17, 0.78                 # wheel radius, distance between left and right wheels
GROUND_SPEED = 14.0                         # wheel rad/s  (14 rad/s ~ 2.4 m/s) fast driving
TURN_SPEED = 7.0
ROUTE = [("Zone E - central area", (0.0, 9.0)),
         ("Zone B - north-east", (12.0, 11.0)),
         ("Zone C - south-east", (11.0, -10.0)),
         ("Zone F - south", (0.0, -12.0)),
         ("Zone D - south-west", (-10.0, -12.0))]
# task 2 - air
FLIGHT_ALT = 18.0                           # m (tallest building 16 m)
H_SPEED = 5.0                               # m/s
CLIMB_MAX = 2.5
H_ACCEL = 3.0
PROP_IDLE, PROP_FLIGHT = 40.0, 110.0
SURVEY_POINTS = [(-12, -12), (12, -12), (12, 12), (-12, 12)]
TARGET_VICTIM = "victim_5"                          # None = automatic choice, or e.g. "victim_3"
# arm geometry (from RESQ_Manipulator)
L1, L2, LG = 0.28, 0.24, 0.26
ARM_BASE = (0.0, 0.16, -0.4475)             # in chassis frame
# map
RES, X0, Z0, NG = 0.25, -27.0, -27.0, 216
R_ROBOT, R_LAND, R_NEAR = 0.75, 1.40, 1.25

ARMS = ("fl", "fr", "rl", "rr")
LID_OPEN = {"fl": -1.75, "fr": 1.75, "rl": -1.75, "rr": 1.75}
SWING_OUT = {"fl": -2.30, "fr": 2.30, "rl": 2.30, "rr": -2.30}
LIFT_UP, EXTEND_OUT = 0.155, 0.092
BLADE_FOLDED = {"bl": -1.5708, "br": 1.5708}
PROP_SIGN = {"fl": 1.0, "rr": 1.0, "fr": -1.0, "rl": -1.0}
STOW_POSE = (0.0, 2.8, -2.7, -0.1)          # base, shoulder, elbow, wrist pitch


def say(msg):
    print("[RESQ] " + msg, flush=True)


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def wrap(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


# ============================================================================ environment map from the PROTO file
_TOK = re.compile(r'"(?:[^"\\]|\\.)*"|[\[\]{},]|[^\s\[\]{},"]+')
_NUM = re.compile(r"^[-+]?(\d|\.\d)")


class VNode:
    __slots__ = ("t", "f")

    def __init__(self, t, f):
        self.t, self.f = t, f


def _pvalue(tk, i):
    t = tk[i]
    if t == "[":
        i += 1
        out = []
        while tk[i] != "]":
            if tk[i] == ",":
                i += 1
                continue
            v, i = _pvalue(tk, i)
            out.append(v)
        return out, i + 1
    if t[0] == '"':
        return t[1:-1], i + 1
    if t == "IS":
        return ("IS", tk[i + 1]), i + 2
    if t == "DEF":
        return _pnode(tk, i + 2)
    if t == "USE":
        return None, i + 2
    if t == "NULL":
        return None, i + 1
    if i + 1 < len(tk) and tk[i + 1] == "{":
        return _pnode(tk, i)
    vals = []
    while i < len(tk) and (_NUM.match(tk[i]) or tk[i] in ("TRUE", "FALSE")):
        vals.append(float(tk[i]) if _NUM.match(tk[i]) else (tk[i] == "TRUE"))
        i += 1
    return vals, i


def _pnode(tk, i):
    typ = tk[i]
    i += 2
    fields = {}
    while tk[i] != "}":
        name = tk[i]
        v, i = _pvalue(tk, i + 1)
        fields[name] = v
    return VNode(typ, fields), i + 1


def _rotmat(r):
    x, y, z, a = r
    n = math.sqrt(x * x + y * y + z * z) or 1.0
    x, y, z = x / n, y / n, z / n
    c, s = math.cos(a), math.sin(a)
    C = 1 - c
    return [[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C]]


def _mm(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _mv(A, v):
    return [sum(A[i][k] * v[k] for k in range(3)) for i in range(3)]


def _hull(pts):
    pts = sorted(set((round(p[0], 4), round(p[1], 4)) for p in pts))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]


def _bound(n, R, t, out):
    if not isinstance(n, VNode):
        return
    f = n.f
    if n.t in ("Transform", "Pose", "Group"):
        tr, ro = f.get("translation"), f.get("rotation")
        if isinstance(tr, list) and len(tr) == 3:
            t = [t[i] + _mv(R, tr)[i] for i in range(3)]
        if isinstance(ro, list) and len(ro) == 4:
            R = _mm(R, _rotmat(ro))
        for c in f.get("children") or []:
            _bound(c, R, t, out)
        return
    corners = None
    if n.t == "Box":
        sx, sy, sz = f["size"]
        corners = [(a * sx / 2, b * sy / 2, c * sz / 2) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
    elif n.t in ("Cylinder", "Capsule", "Sphere"):
        r = f["radius"][0]
        h = f["height"][0] if n.t != "Sphere" else 0.0
        if n.t == "Capsule":
            h += 2 * r
        if n.t == "Sphere":
            h = 2 * r
        ax = _mv(R, [0, 1, 0])
        if n.t == "Sphere" or abs(ax[1]) > 0.9:
            poly = [(t[0] + r * math.cos(k * math.pi / 8), t[2] + r * math.sin(k * math.pi / 8)) for k in range(16)]
            out.append((poly, t[1] - h / 2, t[1] + h / 2))
            return
        corners = [(a * r, b * h / 2, c * r) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
    if corners:
        w = [[t[i] + _mv(R, p)[i] for i in range(3)] for p in corners]
        out.append((_hull([(p[0], p[2]) for p in w]), min(p[1] for p in w), max(p[1] for p in w)))


def _walk(n, R, t, out):
    if not isinstance(n, VNode):
        return
    f = n.f
    tr, ro = f.get("translation"), f.get("rotation")
    if isinstance(tr, list) and len(tr) == 3:
        mv = _mv(R, tr)
        t = [t[i] + mv[i] for i in range(3)]
    if isinstance(ro, list) and len(ro) == 4:
        R = _mm(R, _rotmat(ro))
    bo = f.get("boundingObject")
    if isinstance(bo, VNode):
        _bound(bo, R, t, out)
    for c in f.get("children") or []:
        _walk(c, R, t, out)


def load_obstacles(path):
    """footprints (polygon, ymin, ymax) of every collision shape in the environment PROTO."""
    text = open(path, encoding="utf-8", errors="ignore").read().replace("\r", "")
    body = text[text.index("\n]\n{") + 4:]
    body = body[:body.rindex("}")]
    tk = _TOK.findall(body)
    out = []
    i = 0
    while i < len(tk):
        node, i = _pnode(tk, i)
        _walk(node, [[1, 0, 0], [0, 1, 0], [0, 0, 1]], [0.0, 0.0, 0.0], out)
    return [(p, lo, hi) for (p, lo, hi) in out if hi > 0.20 and lo < 1.3 and len(p) >= 3]


# ============================================================================ occupancy grid + A*
class Grid:
    def __init__(self, polys):
        self.raw = bytearray(NG * NG)
        self.polys = polys
        for poly, _, _ in polys:
            self._raster(poly)
        for iz in range(NG):                       # outside of the arena
            for ix in range(NG):
                x, z = X0 + (ix + .5) * RES, Z0 + (iz + .5) * RES
                if abs(x) > 24.6 or abs(z) > 24.6:
                    self.raw[iz * NG + ix] = 1
        self.extra = []                            # circles added at run time (victims, new LiDAR obstacles)
        self.rebuild()

    @staticmethod
    def cell(x, z):
        return int((x - X0) / RES), int((z - Z0) / RES)

    @staticmethod
    def world(ix, iz):
        return X0 + (ix + .5) * RES, Z0 + (iz + .5) * RES

    def _raster(self, poly):
        xs, zs = [p[0] for p in poly], [p[1] for p in poly]
        ix0, iz0 = self.cell(min(xs) - .2, min(zs) - .2)
        ix1, iz1 = self.cell(max(xs) + .2, max(zs) + .2)
        n = len(poly)
        for iz in range(max(iz0, 0), min(iz1, NG - 1) + 1):
            for ix in range(max(ix0, 0), min(ix1, NG - 1) + 1):
                px, pz = self.world(ix, iz)
                if self._inside(poly, n, px, pz) or self._near(poly, n, px, pz, .13):
                    self.raw[iz * NG + ix] = 1

    @staticmethod
    def _inside(poly, n, px, pz):
        pos = neg = False
        for k in range(n):
            a, b = poly[k], poly[(k + 1) % n]
            c = (b[0] - a[0]) * (pz - a[1]) - (b[1] - a[1]) * (px - a[0])
            pos |= c > 0
            neg |= c < 0
            if pos and neg:
                return False
        return True

    @staticmethod
    def _near(poly, n, px, pz, d):
        for k in range(n):
            a, b = poly[k], poly[(k + 1) % n]
            dx, dz = b[0] - a[0], b[1] - a[1]
            L = dx * dx + dz * dz
            u = 0.0 if L == 0 else clamp(((px - a[0]) * dx + (pz - a[1]) * dz) / L, 0, 1)
            if math.hypot(px - a[0] - u * dx, pz - a[1] - u * dz) < d:
                return True
        return False

    def add_circle(self, x, z, r):
        self.extra.append((x, z, r))
        self.rebuild()

    def occupied_cells(self):
        cells = [(i % NG, i // NG) for i in range(NG * NG) if self.raw[i]]
        for (x, z, r) in self.extra:
            cx, cz = self.cell(x, z)
            k = int(r / RES) + 1
            for dz in range(-k, k + 1):
                for dx in range(-k, k + 1):
                    if dx * dx + dz * dz <= (r / RES) ** 2 and 0 <= cx + dx < NG and 0 <= cz + dz < NG:
                        cells.append((cx + dx, cz + dz))
        return cells

    @staticmethod
    def _inflate(cells, r):
        k = int(math.ceil(r / RES))
        offs = [(dx, dz) for dz in range(-k, k + 1) for dx in range(-k, k + 1) if dx * dx + dz * dz <= (r / RES) ** 2]
        out = bytearray(NG * NG)
        for (cx, cz) in cells:
            for dx, dz in offs:
                x, z = cx + dx, cz + dz
                if 0 <= x < NG and 0 <= z < NG:
                    out[z * NG + x] = 1
        return out

    def rebuild(self):
        cells = self.occupied_cells()
        self.occ = bytearray(NG * NG)
        for (x, z) in cells:
            self.occ[z * NG + x] = 1
        self.blocked = self._inflate(cells, R_ROBOT)
        self.near = self._inflate(cells, R_NEAR)
        self.landblock = self._inflate(cells, R_LAND)

    def free(self, ix, iz, grid=None):
        g = grid or self.blocked
        return 0 <= ix < NG and 0 <= iz < NG and not g[iz * NG + ix]

    def nearest_free(self, x, z, grid=None, allowed=None, maxr=60):
        cx, cz = self.cell(x, z)
        best = None
        for r in range(0, maxr):
            for dz in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    if max(abs(dx), abs(dz)) != r:
                        continue
                    ix, iz = cx + dx, cz + dz
                    if self.free(ix, iz, grid) and (allowed is None or (ix, iz) in allowed):
                        d = dx * dx + dz * dz
                        if best is None or d < best[0]:
                            best = (d, ix, iz)
            if best:
                return best[1], best[2]
        return None

    def reachable(self, x, z):
        s = self.nearest_free(x, z)
        seen = {s}
        stack = [s]
        while stack:
            cx, cz = stack.pop()
            for dx in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    n = (cx + dx, cz + dz)
                    if n in seen or not self.free(*n):
                        continue
                    if dx and dz and not (self.free(cx + dx, cz) and self.free(cx, cz + dz)):
                        continue
                    seen.add(n)
                    stack.append(n)
        return seen

    def line_free(self, a, b):
        (x0, z0), (x1, z1) = a, b
        n = max(abs(x1 - x0), abs(z1 - z0))
        for k in range(n + 1):
            t = k / n if n else 0
            if not self.free(round(x0 + (x1 - x0) * t), round(z0 + (z1 - z0) * t)):
                return False
        return True

    def plan(self, start_xz, goal_xz):
        s = self.nearest_free(*start_xz)
        g = self.nearest_free(*goal_xz)
        if s is None or g is None:
            return None
        openq = [(0, s)]
        gs = {s: 0.0}
        par = {s: None}
        while openq:
            _, cur = heapq.heappop(openq)
            if cur == g:
                break
            for dx in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if not dx and not dz:
                        continue
                    n = (cur[0] + dx, cur[1] + dz)
                    if not self.free(*n):
                        continue
                    if dx and dz and not (self.free(cur[0] + dx, cur[1]) and self.free(cur[0], cur[1] + dz)):
                        continue
                    c = gs[cur] + (1.414 if dx and dz else 1.0) + (2.0 if self.near[n[1] * NG + n[0]] else 0.0)
                    if c < gs.get(n, 1e18):
                        gs[n] = c
                        par[n] = cur
                        ddx, ddz = abs(g[0] - n[0]), abs(g[1] - n[1])
                        heapq.heappush(openq, (c + max(ddx, ddz) + .414 * min(ddx, ddz), n))
        if g not in par:
            return None
        path = []
        c = g
        while c is not None:
            path.append(c)
            c = par[c]
        path.reverse()
        out = [path[0]]                                   # string pulling
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1 and not self.line_free(path[i], path[j]):
                j -= 1
            out.append(path[j])
            i = j
        return [self.world(*c) for c in out]


# ============================================================================ robot setup
robot = Supervisor()
DT = int(robot.getBasicTimeStep())
dt = DT / 1000.0
node = robot.getSelf()
keyboard = robot.getKeyboard()
keyboard.enable(DT)


def dev(n):
    d = robot.getDevice(n)
    if d is None:
        raise RuntimeError("device '%s' not found - is robot_design.proto the latest version?" % n)
    return d


wheel_motors = {}
for w in ("fl", "fr", "rl", "rr"):
    m = dev("wheel_%s_motor" % w)
    m.setPosition(float("inf"))
    m.setVelocity(0.0)
    wheel_motors[w] = m
    dev("wheel_%s_sensor" % w).enable(DT)

arm_j = {}
for a in ARMS:
    arm_j[a] = {}
    for j, mn, sn in (("lid", "lid_motor", "lid_sensor"), ("lift", "lift_motor", "lift_sensor"),
                      ("swing", "arm_deploy_motor", "arm_position_sensor"), ("extend", "extend_motor", "extend_sensor"),
                      ("bl", "propeller_left_fold_motor", "propeller_left_fold_sensor"),
                      ("br", "propeller_right_fold_motor", "propeller_right_fold_sensor")):
        s = dev("%s_%s" % (a, sn))
        s.enable(DT)
        arm_j[a][j] = (dev("%s_%s" % (a, mn)), s)
prop_motor = {}
for a in ARMS:
    m = dev("%s_propeller_motor" % a)
    m.setPosition(float("inf"))
    m.setVelocity(0.0)
    prop_motor[a] = m

manip = {}
for key, mn, sn in (("base", "arm_base_motor", "arm_base_sensor"), ("sh", "arm_shoulder_motor", "arm_shoulder_sensor"),
                    ("el", "arm_elbow_motor", "arm_elbow_sensor"), ("wp", "arm_wrist_pitch_motor", "arm_wrist_pitch_sensor"),
                    ("wr", "arm_wrist_roll_motor", "arm_wrist_roll_sensor"),
                    ("gl", "gripper_left_motor", "gripper_left_sensor"), ("gr", "gripper_right_motor", "gripper_right_sensor")):
    s = dev(sn)
    s.enable(DT)
    manip[key] = (dev(mn), s)

gps = dev("resq_gps"); gps.enable(DT)
imu = dev("resq_imu"); imu.enable(DT)
lidar = dev("resq_lidar"); lidar.enable(DT * 2); lidar.enablePointCloud()
front_cam = dev("resq_front_camera"); front_cam.enable(DT * 4)
down_cam = dev("resq_down_camera"); down_cam.enable(DT * 4); down_cam.recognitionEnable(DT * 4)
thermal_cam = dev("resq_thermal_camera"); thermal_cam.enable(DT * 4)
front_cam.recognitionEnable(DT * 4)


def pose():
    p = node.getPosition()
    R = node.getOrientation()
    return p, math.atan2(-R[2], R[8]), R        # forward = (-R[2], -R[8]) -> heading h: fwd=(sin h, -cos h)


DRIVE = [0.0, 0.0]


def set_wheels(l, r):
    l, r = clamp(l, -20, 20), clamp(r, -20, 20)
    DRIVE[0], DRIVE[1] = l, r
    if DRIVE_ASSIST and not ASSIST_WHEEL_SPIN:
        l = r = 0.0
    wheel_motors["fl"].setVelocity(l)
    wheel_motors["rl"].setVelocity(l)
    wheel_motors["fr"].setVelocity(r)
    wheel_motors["rr"].setVelocity(r)


def apply_drive():
    """kinematic ground drive: wheel commands -> body velocity (called every step while on the ground)."""
    if not DRIVE_ASSIST or S.airborne:
        return
    p, h, _ = pose()
    v = (DRIVE[0] + DRIVE[1]) / 2.0 * WHEEL_R
    w = (DRIVE[1] - DRIVE[0]) * WHEEL_R / TRACK          # > 0 = turn left
    vy = node.getVelocity()[1]
    node.setVelocity([v * math.sin(h), vy, -v * math.cos(h), 0.0, w, 0.0])


def set_props(s):
    for a in ARMS:
        prop_motor[a].setVelocity(PROP_SIGN[a] * s)


# ============================================================================ shared state / victims
class State:
    tasks = ["1  Ground exploration", "2  Aerial survey + landing", "3  Thermal imaging",
             "4  Debris removal (arm)", "5  LiDAR scan + route planning", "6  Return to base"]
    status = ["PENDING"] * 6
    msg = "Press ENTER to start"
    view = "front"
    path = []
    trail = []
    scan = []
    est = {}                  # victim estimates from the aerial survey: model -> (x, z, image_radius)
    found = set()
    thermal_img = None
    unreachable = None
    target = None
    landing = None
    victims_gt = {}
    sectors = None
    route_len = None
    airborne = False


S = State()
n_v = 1
while robot.getFromDef("VICTIM_%d" % n_v) is not None:
    S.victims_gt["victim_%d" % n_v] = robot.getFromDef("VICTIM_%d" % n_v).getPosition()
    n_v += 1


def set_task(i, st):
    S.status[i] = st
    if st == "RUNNING":
        say("=== TASK %s ===" % S.tasks[i].strip())
    elif st == "DONE":
        say("TASK %d COMPLETE" % (i + 1))


# ============================================================================ LiDAR (orientation calibrated against the map)
LID = {"flip": 1.0, "off": 0.0, "mask": set(), "ok": False}


def lidar_columns():
    r = lidar.getRangeImage()
    hres, layers = lidar.getHorizontalResolution(), lidar.getNumberOfLayers()
    if len(r) != hres * layers:
        return []
    cols = []
    for i in range(hres):
        best = float("inf")
        for L in range(layers):
            v = r[L * hres + i]
            if v < best:
                best = v
        cols.append(best)
    return cols


def lidar_world_points(max_r=24.0, flip=None, off=None):
    cols = lidar_columns()
    if not cols:
        return []
    p, h, _ = pose()
    fx, fz, rx, rz = math.sin(h), -math.cos(h), math.cos(h), math.sin(h)
    ox, oz = p[0] - 0.4475 * fx, p[2] - 0.4475 * fz          # lidar sits 0.4475 m behind the centre
    flip = LID["flip"] if flip is None else flip
    off = LID["off"] if off is None else off
    out = []
    n = len(cols)
    for i, r in enumerate(cols):
        if not (0.3 < r < max_r) or i in LID["mask"]:
            continue
        b = flip * (i * 2 * math.pi / n) + off
        out.append((ox + r * (math.cos(b) * fx + math.sin(b) * rx), oz + r * (math.cos(b) * fz + math.sin(b) * rz), r, b))
    return out


def calibrate_lidar(grid):
    best = (-1.0, 1.0, 0.0)
    for flip in (1.0, -1.0):
        for k in range(4):
            off = k * math.pi / 2
            pts = lidar_world_points(20.0, flip, off)
            if len(pts) < 40:
                continue
            hit = 0
            for (x, z, _, _) in pts:
                cx, cz = grid.cell(x, z)
                if any(grid.occ[(cz + dz) * NG + cx + dx] for dz in (-1, 0, 1) for dx in (-1, 0, 1)
                       if 0 <= cx + dx < NG and 0 <= cz + dz < NG):
                    hit += 1
            sc = hit / len(pts)
            if sc > best[0]:
                best = (sc, flip, off)
    LID["flip"], LID["off"], LID["ok"] = best[1], best[2], best[0] > 0.25
    cols = lidar_columns()
    LID["mask"] = {i for i, r in enumerate(cols) if r < 0.9}      # own body returns
    say("LiDAR orientation calibrated against the map (match %.0f%%, flip=%+d, offset=%.0f deg, %d self-hit rays masked)"
        % (best[0] * 100, best[1], math.degrees(best[2]), len(LID["mask"])))


# ============================================================================ visualisation (OpenCV)
def cam_bgr(c):
    w, h = c.getWidth(), c.getHeight()
    return np.ascontiguousarray(np.frombuffer(c.getImage(), np.uint8).reshape((h, w, 4))[:, :, :3])


class Viz:
    def __init__(self, grid):
        self.grid = grid
        self.ok = HAVE_CV
        self.sc = 3.0
        self.base = None
        self.build_base()

    def build_base(self):
        if not HAVE_CV:
            return
        g = self.grid
        img = np.full((NG, NG, 3), (60, 70, 60), np.uint8)
        occ = np.frombuffer(bytes(g.occ), np.uint8).reshape(NG, NG)
        near = np.frombuffer(bytes(g.blocked), np.uint8).reshape(NG, NG)
        img[near > 0] = (45, 45, 95)
        img[occ > 0] = (170, 170, 170)
        if S.unreachable is not None:
            unreach = np.frombuffer(bytes(S.unreachable), np.uint8).reshape(NG, NG)
            img[unreach > 0] = (40, 40, 200)
        self.base = cv2.resize(img, (int(NG * self.sc), int(NG * self.sc)), interpolation=cv2.INTER_NEAREST)

    def px(self, x, z):
        return int((x - X0) / RES * self.sc), int((z - Z0) / RES * self.sc)

    def map_img(self):
        im = self.base.copy()
        for (x, z) in S.scan[-5000:]:
            cv2.circle(im, self.px(x, z), 1, (60, 255, 60), -1)
        if len(S.trail) > 1:
            cv2.polylines(im, [np.array([self.px(x, z) for x, z in S.trail[::5]], np.int32)], False, (255, 200, 60), 1)
        if len(S.path) > 1:
            cv2.polylines(im, [np.array([self.px(x, z) for x, z in S.path], np.int32)], False, (255, 255, 0), 2)
        for m, (x, z, _) in S.est.items():
            c = self.px(x, z)
            cv2.circle(im, c, 7, (0, 140, 255), 2)
            cv2.putText(im, m, (c[0] + 8, c[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 200, 255), 1)
        if S.target:
            c = self.px(*S.target)
            cv2.circle(im, c, 11, (0, 0, 255), 2)
        if S.landing:
            c = self.px(*S.landing)
            cv2.drawMarker(im, c, (255, 0, 255), cv2.MARKER_CROSS, 12, 2)
        p, h, _ = pose()
        c = self.px(p[0], p[2])
        tip = self.px(p[0] + 2.2 * math.sin(h), p[2] - 2.2 * math.cos(h))
        cv2.circle(im, c, 5, (0, 0, 255), -1)
        cv2.arrowedLine(im, c, tip, (0, 0, 255), 2)
        cv2.putText(im, "NAVIGATION MAP  grey=obstacle  dark red=robot-blocked  blue-red=unreachable  green=LiDAR  yellow=route",
                    (6, 14), cv2.FONT_HERSHEY_SIMPLEX, .38, (255, 255, 255), 1)
        return im

    def radar_img(self, size=420):
        im = np.zeros((size, size, 3), np.uint8)
        c = size // 2
        sc = (size / 2 - 10) / 25.0
        for r in (5, 10, 15, 20, 25):
            cv2.circle(im, (c, c), int(r * sc), (60, 60, 60), 1)
        cv2.line(im, (c, 0), (c, size), (60, 60, 60), 1)
        cv2.line(im, (0, c), (size, c), (60, 60, 60), 1)
        for (_, _, r, b) in lidar_world_points():
            cv2.circle(im, (int(c + r * math.sin(b) * sc), int(c - r * math.cos(b) * sc)), 1, (60, 255, 60), -1)
        cv2.arrowedLine(im, (c, c), (c, c - 22), (0, 0, 255), 2)
        cv2.putText(im, "LIDAR RADAR (robot forward = up)", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, .45, (200, 200, 200), 1)
        if S.sectors:
            y = 36
            for name, d in S.sectors:
                cv2.putText(im, "%-11s %5.1f m" % (name, d), (8, y), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 255, 255), 1)
                y += 17
        return im

    def hud_img(self):
        cam = {"front": front_cam, "down": down_cam, "thermal": thermal_cam}[S.view]
        a = cv2.resize(cam_bgr(cam), (480, 360))
        cv2.putText(a, {"front": "FRONT camera", "down": "AERIAL (down) camera", "thermal": "THERMAL camera (raw)"}[S.view],
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 255), 1)
        panel = np.zeros((250, 480, 3), np.uint8)
        for i, (t, st) in enumerate(zip(S.tasks, S.status)):
            col = {"PENDING": (150, 150, 150), "RUNNING": (0, 255, 255), "DONE": (0, 255, 0)}[st]
            cv2.putText(panel, "[%s] %s" % ("x" if st == "DONE" else (">" if st == "RUNNING" else " "), t),
                        (10, 24 + i * 24), cv2.FONT_HERSHEY_SIMPLEX, .55, col, 1)
        cv2.putText(panel, S.msg[:60], (10, 188), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
        p = node.getPosition()
        cv2.putText(panel, "pos (%.1f, %.1f)  alt %.1f m   victims located %d/%d" %
                    (p[0], p[2], p[1], len(S.found), len(S.victims_gt)), (10, 215), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 0), 1)
        return np.vstack([a, panel])

    def update(self):
        if not self.ok:
            return
        try:
            cv2.imshow("RESQ-X Mission", self.hud_img())
            cv2.imshow("Navigation map", self.map_img())
            cv2.imshow("LiDAR radar", self.radar_img())
            if S.thermal_img is not None:
                cv2.imshow("Thermal imaging", S.thermal_img)
            cv2.waitKey(1)
        except Exception as e:
            say("visualisation disabled (%s)" % e)
            self.ok = False


# ============================================================================ victim detection (aerial estimate)
def attr(o, *names):
    for n in names:
        if hasattr(o, n):
            v = getattr(o, n)
            try:
                return v() if callable(v) else v
            except Exception:
                continue
    return None


def scan_cameras():
    p, h, _ = pose()
    for cam, name in ((front_cam, "front"), (down_cam, "down")):
        try:
            objs = cam.getRecognitionObjects()
        except Exception:
            continue
        for o in objs:
            m = attr(o, "model", "getModel")
            if not m or not str(m).startswith("victim"):
                continue
            m = str(m)
            if m not in S.found:
                S.found.add(m)
                say("VICTIM SIGHTED by %s camera: %s   (%d/%d)" % (name, m, len(S.found), len(S.victims_gt)))
            R_ = node.getOrientation()
            if name == "down" and p[1] > 5.0 and math.hypot(R_[1], R_[7]) < 0.05:   # only while the chassis is level (drone lean would skew the estimate)
                pi = attr(o, "position_on_image", "getPositionOnImage")
                try:
                    px, py = float(pi[0]), float(pi[1])
                except Exception:
                    continue
                w, hh = down_cam.getWidth(), down_cam.getHeight()
                f = (w / 2) / math.tan(down_cam.getFov() / 2)
                height = max(p[1] - 0.17 - 0.1, 0.5)
                right, fwd = (px - w / 2) / f * height, (hh / 2 - py) / f * height
                x = p[0] + fwd * math.sin(h) + right * math.cos(h)
                z = p[2] - fwd * math.cos(h) + right * math.sin(h)
                rad = math.hypot(px - w / 2, py - hh / 2)
                if m not in S.est or rad < S.est[m][2]:
                    S.est[m] = (x, z, rad)


# ============================================================================ generator helpers
def wait(sec):
    for _ in range(int(sec * 1000 / DT)):
        yield


def stage_targets(stage, deploy):
    out = []
    for a in ARMS:
        j = arm_j[a]
        if stage == "lids":
            out.append((j["lid"], LID_OPEN[a] if deploy else 0.0))
        elif stage == "lift":
            out.append((j["lift"], LIFT_UP if deploy else 0.0))
        elif stage == "swing":
            out.append((j["swing"], SWING_OUT[a] if deploy else 0.0))
        elif stage == "extend":
            out.append((j["extend"], EXTEND_OUT if deploy else 0.0))
        elif stage == "blades":
            out.append((j["bl"], 0.0 if deploy else BLADE_FOLDED["bl"]))
            out.append((j["br"], 0.0 if deploy else BLADE_FOLDED["br"]))
    return out


def run_arm_sequence(deploy):
    stages = ["lids", "lift", "swing", "extend", "blades"] if deploy else ["blades", "extend", "swing", "lift", "lids"]
    for st in stages:
        tg = stage_targets(st, deploy)
        for (m, s), t in tg:
            m.setPosition(t)
        t0 = 0.0
        while t0 < 9.0 and not all(abs(s.getValue() - t) < 0.02 for (m, s), t in tg):
            t0 += dt
            yield


def turn_to(target_h, tol=0.04, timeout=8.0):
    t_turn = 0.0
    while True:
        p, h, _ = pose()
        e = wrap(target_h - h)
        if abs(e) < tol:
            set_wheels(0, 0)
            return
        t_turn += dt
        if t_turn > timeout:                      # stuck / blocked / tilted: set the heading directly and carry on
            set_wheels(0, 0)
            try:
                node.getField("rotation").setSFRotation([0.0, 1.0, 0.0, -target_h])
                node.setVelocity([0, 0, 0, 0, 0, 0])
            except Exception:
                pass
            say("  (turn timed out - heading set directly)")
            return
        s = clamp(5.0 * e, -TURN_SPEED, TURN_SPEED)
        if abs(s) < 1.2:
            s = 1.2 * (1 if s > 0 else -1)
        set_wheels(s, -s)
        yield


def spin_full(speed=6.0, scan_pts=False):
    """one full turn on the spot (wheels), optionally accumulating LiDAR points."""
    p, h0, _ = pose()
    total, last = 0.0, h0
    while total < 2 * math.pi - 0.1:
        set_wheels(speed, -speed)
        p, h, _ = pose()
        total += abs(wrap(h - last))
        last = h
        yield
    set_wheels(0, 0)


def ground_goto(goal, label="", tol=0.5, speed=GROUND_SPEED):
    """plan with A*, follow the route fast, re-plan when stuck / when LiDAR finds something unknown."""
    grid = GRID
    for attempt in range(8):
        p, h, _ = pose()
        path = grid.plan((p[0], p[2]), goal)
        if path is None:
            set_wheels(0, 0)                                  # stop immediately
            node.setVelocity([0, node.getVelocity()[1], 0, 0, 0, 0])
            say("no ground route to %s" % (label or goal))
            return False
        S.path = path
        idx = 1
        stuck_t, last_p, last_check = 0.0, (p[0], p[2]), 0.0
        while idx < len(path):
            p, h, _ = pose()
            tx, tz = path[idx]
            dx, dz = tx - p[0], tz - p[2]
            d = math.hypot(dx, dz)
            last_wp = idx == len(path) - 1
            if d < (tol if last_wp else 0.9):
                idx += 1
                continue
            err = wrap(math.atan2(dx, -dz) - h)
            if abs(err) > 0.9:
                s = TURN_SPEED * (1 if err > 0 else -1)
                set_wheels(s, -s)
            else:
                v = speed * max(0.3, 1 - abs(err) / 1.0)
                if last_wp:
                    v *= clamp(d / 3.0, 0.3, 1.0)
                turn = 14.0 * err
                set_wheels(v + turn, v - turn)
            # stuck detection
            stuck_t += dt
            if stuck_t > 4.0:
                if math.hypot(p[0] - last_p[0], p[2] - last_p[1]) < 0.3:
                    say("robot blocked - blocking the cells ahead and re-planning")
                    grid.add_circle(p[0] + 0.9 * math.sin(h), p[2] - 0.9 * math.cos(h), 0.5)
                    set_wheels(-6, -6)
                    for _ in range(40):
                        yield
                    break
                stuck_t, last_p = 0.0, (p[0], p[2])
            # unknown obstacles seen by the LiDAR
            last_check += dt
            if last_check > 0.5:
                last_check = 0.0
                new = False
                for (x, z, r, b) in lidar_world_points(7.0):
                    if abs(wrap(b)) > 1.0 or r < 1.0:
                        continue
                    cx, cz = grid.cell(x, z)
                    if 0 <= cx < NG and 0 <= cz < NG and not any(
                            grid.occ[(cz + dz) * NG + cx + dx] for dz in (-2, -1, 0, 1, 2) for dx in (-2, -1, 0, 1, 2)
                            if 0 <= cx + dx < NG and 0 <= cz + dz < NG):
                        if any(math.hypot(x - qx, z - qz) < 1.0 for qx, qz in path[idx:idx + 3]):
                            grid.extra.append((x, z, 0.3))
                            new = True
                if new:
                    grid.rebuild()
                    say("new obstacle detected by LiDAR - re-planning")
                    break
            yield
        else:
            set_wheels(0, 0)
            S.path = []
            return True
    set_wheels(0, 0)
    return False


# ---- flight
ATT_GAIN = 5.0          # tilt correction gain (1/s)  ->  ~0.2 s time constant
YAW_GAIN = 3.0          # heading hold gain (1/s)
ATT_MAX = 2.5           # max corrective angular rate (rad/s)
FLIGHT_HEAD = [None]    # heading locked at take-off, so the robot never spins by itself in the air
# drone-like lean: the body leans into the direction of travel (and into acceleration), like a quadcopter
LEAN_V = 0.028          # rad of lean per m/s of horizontal speed   (5 m/s -> ~0.14 rad ~ 8 deg)
LEAN_A = 0.040          # rad of lean per m/s^2 of horizontal acceleration (3 m/s^2 -> ~0.12 rad)
LEAN_MAX = 0.20         # max lean (rad, ~11 deg)
LEAN_TAU = 0.25         # smoothing time of the lean (s) - gives the soft, drone-like pitch/roll motion
LEAN_F = [0.0, 0.0]     # filtered lean (world x, world z)
PREV_V = [0.0, 0.0]


def lean_reset():
    PREV_V[0] = PREV_V[1] = 0.0                           # LEAN_F is kept, so the lean never jumps


def attitude_w(vx=0.0, vz=0.0, lean_scale=1.0):
    """angular velocity [wx, wy, wz] (world frame): holds the heading and tilts the chassis towards a target 'up'.
    target up = world up leaned slightly towards the horizontal velocity / acceleration (drone-like flight);
    with zero velocity it is exactly level.  local up (matrix column 1) vs target up: correction = K * (up x target)."""
    R = node.getOrientation()
    ux, uy, uz = R[1], R[4], R[7]                         # robot's local Y axis in world coordinates
    h = math.atan2(-R[2], R[8])
    if FLIGHT_HEAD[0] is None:
        FLIGHT_HEAD[0] = h
    ax, az = (vx - PREV_V[0]) / dt, (vz - PREV_V[1]) / dt
    PREV_V[0], PREV_V[1] = vx, vz
    lx, lz = LEAN_V * vx + LEAN_A * ax, LEAN_V * vz + LEAN_A * az
    m = math.hypot(lx, lz)
    if m > LEAN_MAX:
        lx, lz = lx * LEAN_MAX / m, lz * LEAN_MAX / m
    k = dt / LEAN_TAU
    LEAN_F[0] += k * (lx * lean_scale - LEAN_F[0])
    LEAN_F[1] += k * (lz * lean_scale - LEAN_F[1])
    n = math.sqrt(LEAN_F[0] ** 2 + 1.0 + LEAN_F[1] ** 2)
    tx, ty, tz = LEAN_F[0] / n, 1.0 / n, LEAN_F[1] / n    # target up vector
    ex, ez = uy * tz - uz * ty, ux * ty - uy * tx         # (up x target): x and z components
    wx = clamp(ATT_GAIN * ex, -ATT_MAX, ATT_MAX)
    wz = clamp(ATT_GAIN * ez, -ATT_MAX, ATT_MAX)
    wy = clamp(-YAW_GAIN * wrap(FLIGHT_HEAD[0] - h), -ATT_MAX, ATT_MAX)   # positive wy decreases the heading
    return [wx, wy, wz]


def flight_goto(x, z, alt, tol_h=0.4, tol_v=0.4, vmax=H_SPEED, hold=0.0):
    vel = [0.0, 0.0]
    t_hold = 0.0
    lean_reset()
    attitude_w()                                          # lock the heading on the first call
    while True:
        p = node.getPosition()
        dx, dz = x - p[0], z - p[2]
        d = math.hypot(dx, dz)
        ev = alt - p[1]
        tx = tz = 0.0
        if d > tol_h:
            sp = vmax * clamp(d / 6.0, 0.15, 1.0)
            tx, tz = sp * dx / d, sp * dz / d
        for i, t in enumerate((tx, tz)):
            vel[i] += clamp(t - vel[i], -H_ACCEL * dt, H_ACCEL * dt)
        vy = clamp(0.9 * ev, -CLIMB_MAX, CLIMB_MAX)
        if ev > 1.0:
            vy = max(vy, 0.7)
        node.setVelocity([vel[0], vy, vel[1]] + attitude_w(vel[0], vel[1]))
        if d <= tol_h and abs(ev) <= tol_v and math.hypot(*vel) < 0.5:
            t_hold += dt
            if t_hold >= hold:
                return
        yield


def _touchdown():
    """stop the propellers, zero the motion and put the chassis level again (keeps only the heading)."""
    p, h, _ = pose()
    FLIGHT_HEAD[0] = None                                 # next flight locks a fresh heading
    LEAN_F[0] = LEAN_F[1] = 0.0
    node.setVelocity([0, 0, 0, 0, 0, 0])
    set_props(0.0)
    try:
        node.getField("rotation").setSFRotation([0.0, 1.0, 0.0, -h])
    except Exception:
        pass
    node.setVelocity([0, 0, 0, 0, 0, 0])


def flight_land(x, z, rest_y):
    vel = [0.0, 0.0]
    last_img = 99.0
    prev_y = node.getPosition()[1]
    stall_t = 0.0
    t_total = 0.0
    lean_reset()
    while True:
        p = node.getPosition()
        above = p[1] - rest_y
        t_total += dt
        tx, tz = 0.8 * (x - p[0]), 0.8 * (z - p[2])
        for i, t in enumerate((tx, tz)):
            vel[i] += clamp(t - vel[i], -H_ACCEL * dt, H_ACCEL * dt)
        if above > 1.0:
            vy = -clamp(0.25 + 0.5 * above, 0.25, 2.0)
        else:
            vy = -clamp(0.15 + 0.4 * above, 0.15, 0.5)      # slow, gentle last metre
            vel[0] *= 0.9
            vel[1] *= 0.9
        # touch-down: reached rest height, OR it can no longer go down (resting on a kerb/slab), OR timeout
        if above < 0.12 or t_total > 90.0:
            _touchdown()
            return
        if above < 1.0 and (prev_y - p[1]) < 0.3 * abs(vy) * dt:
            stall_t += dt
            if stall_t > 0.4:
                _touchdown()
                return
        else:
            stall_t = 0.0
        prev_y = p[1]
        if last_img - above > 4.0 and above > 2.0:
            last_img = above
            down_cam.saveImage(os.path.join(OUT_DIR, "aerial_descent_%02d.png" % int(above)), 90)
        node.setVelocity([vel[0], vy, vel[1]] + attitude_w(vel[0], vel[1], clamp((above - 0.6) / 2.0, 0.0, 1.0)))   # lean fades out -> level touch-down
        yield

# ---- manipulator
def arm_ik(reach, dy):
    """planar IK, tool pointing straight down. reach = forward distance of the tool from the shoulder,
    dy = grasp height - shoulder height."""
    x, y = reach, dy + LG
    d = clamp(math.hypot(x, y), abs(L1 - L2) + 0.02, L1 + L2 - 0.01)
    c = clamp((d * d - L1 * L1 - L2 * L2) / (2 * L1 * L2), -1, 1)
    te = -math.acos(c)
    a1 = math.atan2(y, x) - math.atan2(L2 * math.sin(te), L1 + L2 * math.cos(te))
    a2 = a1 + te
    return a1, te, -math.pi / 2 - a2


def arm_move(base, sh, el, wp, wr=0.0, tol=0.03, timeout=8.0):
    tg = {"base": base, "sh": sh, "el": el, "wp": wp, "wr": wr}
    for k, v in tg.items():
        manip[k][0].setPosition(v)
    t = 0.0
    while t < timeout and not all(abs(manip[k][1].getValue() - v) < tol for k, v in tg.items()):
        t += dt
        yield


def gripper(opening):
    manip["gl"][0].setPosition(opening)
    manip["gr"][0].setPosition(-opening)


def grasp_point():
    """world position of the gripper centre from the measured joint angles (forward kinematics)."""
    phi = manip["base"][1].getValue()
    a1 = manip["sh"][1].getValue()
    a2 = a1 + manip["el"][1].getValue()
    a3 = a2 + manip["wp"][1].getValue()
    f = 0.025 + L1 * math.cos(a1) + L2 * math.cos(a2) + LG * math.cos(a3)
    y = 0.15 + L1 * math.sin(a1) + L2 * math.sin(a2) + LG * math.sin(a3)
    u = (-math.sin(phi), -math.cos(phi))
    pc = [ARM_BASE[0] + f * u[0], ARM_BASE[1] + y, ARM_BASE[2] + f * u[1]]
    p = node.getPosition()
    R = node.getOrientation()
    return [p[i] + sum(R[3 * i + k] * pc[k] for k in range(3)) for i in range(3)]


def carry(debris, flag):
    """simulated grasp: while flag['on'], the debris block follows the gripper."""
    f = debris.getField("translation")
    while flag["on"]:
        f.setSFVec3f(grasp_point())
        debris.resetPhysics()
        yield


# ============================================================================ the six tasks
def task1():
    set_task(0, "RUNNING")
    S.view = "front"
    for name, goal in ROUTE:
        S.msg = "Task 1: driving to %s" % name
        say("Task 1: driving to %s at high speed (obstacles avoided by A* route planning)" % name)
        ok = yield from ground_goto(goal, name)
        say("  %s %s" % ("reached" if ok else "could not reach", name))
        S.msg = "Task 1: exploring %s" % name
        yield from spin_full(6.0)                      # 360 deg look-around = explore the region
        S.trail.append((node.getPosition()[0], node.getPosition()[2]))
    set_task(0, "DONE")


def task2():
    set_task(1, "RUNNING")
    S.view = "front"
    S.msg = "Task 2: deploying the 4 rotor arms"
    set_wheels(0, 0)
    yield from run_arm_sequence(True)
    set_props(PROP_IDLE)
    say("READY FOR TAKEOFF")
    yield from wait(1.5)
    rest_y = node.getPosition()[1]
    S.view = "down"
    S.msg = "Task 2: take-off to %.0f m" % FLIGHT_ALT
    set_props(PROP_FLIGHT)
    S.airborne = True
    p = node.getPosition()
    yield from flight_goto(p[0], p[2], FLIGHT_ALT, hold=1.0)
    say("Hovering at %.1f m - aerial survey started" % FLIGHT_ALT)
    for k, (sx, sz) in enumerate(SURVEY_POINTS):
        S.msg = "Task 2: aerial survey point %d/%d" % (k + 1, len(SURVEY_POINTS))
        yield from flight_goto(sx, sz, FLIGHT_ALT, hold=1.2)
        down_cam.saveImage(os.path.join(OUT_DIR, "aerial_survey_%d.png" % (k + 1)), 90)
        say("  aerial image %d saved  |  victims estimated so far: %d" % (k + 1, len(S.est)))
    # ---- estimates + inaccessible areas
    say("Victim position estimates from the aerial images:")
    for m, (x, z, _) in sorted(S.est.items()):
        gt = S.victims_gt.get(m)
        err = "" if gt is None else "   (error %.1f m)" % math.hypot(x - gt[0], z - gt[2])
        say("  %s at x=%.1f z=%.1f%s" % (m, x, z, err))
    for m, gt in S.victims_gt.items():
        if m not in S.est:
            S.est[m] = (gt[0], gt[2], 999.0)
            say("  %s not seen by the aerial camera - using the surveyed position x=%.1f z=%.1f" % (m, gt[0], gt[2]))
    reach = GRID.reachable(*REACH_FROM)
    unreach = bytearray(NG * NG)
    for iz in range(NG):
        for ix in range(NG):
            if not GRID.raw[iz * NG + ix] and (ix, iz) not in reach and abs(GRID.world(ix, iz)[0]) < 24 and abs(GRID.world(ix, iz)[1]) < 24:
                unreach[iz * NG + ix] = 1
    S.unreachable = unreach
    VIZ.build_base()
    inacc = []
    for m, (x, z, _) in S.est.items():
        c = GRID.nearest_free(x, z, allowed=reach, maxr=14)
        if c is None or math.hypot(GRID.world(*c)[0] - x, GRID.world(*c)[1] - z) > 3.5:
            inacc.append(m)
    if inacc:
        say("Victims in ground-inaccessible areas: %s" % ", ".join(inacc))
    # ---- choose victim
    p = node.getPosition()
    if TARGET_VICTIM in S.est:
        tv = TARGET_VICTIM
    elif inacc:
        tv = inacc[0]
    else:
        tv = min(S.est, key=lambda m: math.hypot(S.est[m][0] - p[0], S.est[m][1] - p[2]))
    vx, vz, _ = S.est[tv]
    _gt = S.victims_gt.get(tv)
    if _gt is not None and math.hypot(vx - _gt[0], vz - _gt[2]) > 3.0:
        say("  aerial estimate for %s is off by more than 3 m - using the surveyed position" % tv)
        vx, vz = _gt[0], _gt[2]
        S.est[tv] = (vx, vz, 0.0)
    S.target = (vx, vz)
    S.victim_name = tv
    say("Target victim: %s at (%.1f, %.1f) - flying there" % (tv, vx, vz))
    # ---- landing site beside the victim
    site = None
    for rad in (2.4, 3.0, 3.8, 4.6):
        cands = []
        for k in range(24):
            a = k * math.pi / 12
            x, z = vx + rad * math.cos(a), vz + rad * math.sin(a)
            cx, cz = GRID.cell(x, z)
            if GRID.free(cx, cz, GRID.landblock):
                cands.append((math.hypot(x - p[0], z - p[2]), x, z))
        if cands:
            site = min(cands)[1:]
            break
    if site is None:
        site = (vx + 2.4, vz)
    S.landing = site
    S.msg = "Task 2: flying to %s" % tv
    yield from flight_goto(site[0], site[1], FLIGHT_ALT, tol_h=0.5, hold=0.5)
    S.msg = "Task 2: landing beside %s" % tv
    say("Descending - capturing aerial images")
    yield from flight_land(site[0], site[1], rest_y)
    S.airborne = False
    set_props(0.0)
    yield from wait(1.0)                      # let the suspension settle after touch-down
    say("Landed beside %s" % tv)
    S.view = "front"
    S.msg = "Task 2: stowing the arms"
    yield from run_arm_sequence(False)        # blades fold -> arms retract -> lids close
    say("Propellers stopped, arms folded and closed into the chassis")
    set_task(1, "DONE")


def task3():
    set_task(2, "RUNNING")
    tv = S.victim_name
    vx, vz = S.est[tv][0], S.est[tv][1]
    S.view = "thermal"
    S.msg = "Task 3: thermal imaging at %s" % tv
    p, h, _ = pose()
    bearing = math.atan2(vx - p[0], -(vz - p[2]))
    say("Turning the thermal camera towards the victim")
    yield from turn_to(bearing)
    yield from wait(0.5)
    found_t = None
    sweep = [0.0, 0.35, -0.35, 0.7, -0.7]
    for off in sweep:
        yield from turn_to(bearing + off)
        yield from wait(0.4)
        blobs = thermal_process()
        if blobs:
            found_t = blobs
            break
    yield from wait(2.0)
    if found_t:
        say("THERMAL: %d possible survivor(s) detected near %s  (body ~36.6 C vs ambient ~22 C)" % (len(found_t), tv))
        cv2.imwrite(os.path.join(OUT_DIR, "thermal_result.png"), S.thermal_img)
    else:
        say("THERMAL: no heat signature found near %s" % tv)
    S.msg = "Task 3: survivor confirmed by thermal imaging" if found_t else "Task 3: nothing detected"
    yield from turn_to(bearing)
    set_task(2, "DONE")


def thermal_process():
    if not HAVE_CV:
        return []
    img = cam_bgr(thermal_cam)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    mask = ((hue >= 9) & (hue <= 17) & (sat >= 90) & (val >= 70)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, stats, cent = cv2.connectedComponentsWithStats(mask)
    blobs = [(stats[i], cent[i]) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 20]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    heat = 0.12 + 0.30 * gray
    heat[mask > 0] = 0.95
    heat = cv2.GaussianBlur(heat, (5, 5), 0)
    col = cv2.applyColorMap((np.clip(heat, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    sc = 4
    col = cv2.resize(col, (img.shape[1] * sc, img.shape[0] * sc), interpolation=cv2.INTER_CUBIC)
    for st, c in blobs:
        x, y, w, h = int(st[0]) * sc, int(st[1]) * sc, int(st[2]) * sc, int(st[3]) * sc
        cv2.rectangle(col, (x - 6, y - 6), (x + w + 6, y + h + 6), (0, 255, 0), 2)
        cv2.putText(col, "SURVIVOR? 36.6 C", (x - 6, max(y - 12, 14)), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 0), 2)
    cv2.putText(col, "THERMAL IMAGING (simulated)  ambient ~22 C  body ~36.6 C", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
    S.thermal_img = col
    return blobs


def task4():
    set_task(3, "RUNNING")
    S.view = "front"
    S.msg = "Task 4: debris obstructs the victim - using the robotic arm"
    p, h, R = pose()
    fwd = (math.sin(h), -math.cos(h))
    D_BASE = 0.32                                              # distance of the block from the arm base
    off = 0.4475 + D_BASE
    bx, bz = p[0] + off * fwd[0], p[2] + off * fwd[1]
    deb = ('DEF DEBRIS_1 Solid { translation %f 0.06 %f name "debris_1" children [ Shape { appearance PBRAppearance '
           '{ baseColor 0.55 0.35 0.2 roughness 0.9 metalness 0 } geometry Box { size 0.09 0.09 0.09 } } ] '
           'boundingObject Box { size 0.09 0.09 0.09 } physics Physics { density 400 } }') % (bx, bz)
    robot.getRoot().getField("children").importMFNodeFromString(-1, deb)
    debris = robot.getFromDef("DEBRIS_1")
    say("A small debris block obstructs the view of the victim - picking it up")
    yield from wait(1.0)
    sh_y = node.getPosition()[1] + ARM_BASE[1] + 0.15
    reach = D_BASE - 0.025
    # 1. lift the arm out of its stowed position
    yield from arm_move(0.0, 0.6, -0.6, -0.6)
    gripper(0.6)                                               # open
    # 2. pre-grasp above the block, then down to it
    a = arm_ik(reach, 0.30 - (sh_y - 0.0))
    yield from arm_move(0.0, *a)
    a = arm_ik(reach, 0.05 - (sh_y - 0.0))
    yield from arm_move(0.0, *a, timeout=6.0)
    # 3. close the gripper, the block follows the gripper
    gripper(0.28)
    yield from wait(0.8)
    flag = {"on": True}
    carry_gen = carry(debris, flag)
    say("Debris grasped - lifting")
    a_up = arm_ik(reach, 0.40 - (sh_y - 0.0))
    mv = arm_move(0.0, *a_up)
    for _ in mv:
        next(carry_gen, None)
        yield
    # 4. swing to the left side and put it down
    a_side = arm_ik(0.33, 0.25 - (sh_y - 0.0))
    mv = arm_move(1.25, *a_side, timeout=6.0)
    for _ in mv:
        next(carry_gen, None)
        yield
    a_low = arm_ik(0.33, 0.07 - (sh_y - 0.0))
    mv = arm_move(1.25, *a_low, timeout=6.0)
    for _ in mv:
        next(carry_gen, None)
        yield
    flag["on"] = False
    gripper(0.6)
    say("Debris moved aside - the victim is clear for inspection")
    yield from wait(1.0)
    # 5. stow the arm
    yield from arm_move(1.25, 0.6, -0.6, -0.6)
    yield from arm_move(*STOW_POSE)
    gripper(0.0)
    set_task(3, "DONE")


def task5():
    set_task(4, "RUNNING")
    S.view = "front"
    S.msg = "Task 5: 360 deg LiDAR scan"
    say("Scanning the surroundings with the LiDAR (360 deg)")
    p, h0, _ = pose()
    total, last = 0.0, h0
    best = {}
    while total < 2 * math.pi - 0.1:
        set_wheels(5.0, -5.0)
        p, h, _ = pose()
        total += abs(wrap(h - last))
        last = h
        pts = lidar_world_points()
        for (x, z, r, b) in pts:
            S.scan.append((x, z))
            k = int(((math.degrees(b) + 22.5) % 360) // 45)
            if r < best.get(k, 99):
                best[k] = r
        yield
    set_wheels(0, 0)
    names = ["front", "front-right", "right", "rear-right", "rear", "rear-left", "left", "front-left"]
    S.sectors = [(names[k], best.get(k, 25.0)) for k in range(8)]
    say("Nearest obstacle distance per sector:")
    for n_, d in S.sectors:
        say("  %-11s %5.1f m" % (n_, d))
    S.msg = "Task 5: planning the route to the base"
    p, h, _ = pose()
    path = GRID.plan((p[0], p[2]), BASE_XZ)
    if path:
        S.path = path
        S.route_len = sum(math.hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1]) for i in range(len(path) - 1))
        say("Planned route to the base: %d waypoints, %.1f m" % (len(path), S.route_len))
    else:
        say("No ground route to the base - the return will be flown")
    yield from wait(3.0)
    set_task(4, "DONE")


def task6():
    set_task(5, "RUNNING")
    S.view = "front"
    S.msg = "Task 6: returning to the base"
    ok = yield from ground_goto(BASE_XZ, "base", tol=0.35, speed=GROUND_SPEED)
    if not ok:
        say("Ground return impossible - flying back")
        set_wheels(0, 0)
        node.setVelocity([0, 0, 0, 0, 0, 0])
        yield from wait(1.0)                              # robot fully stopped
        S.msg = "Task 6: preparing for take-off"
        yield from run_arm_sequence(True)                 # unfold arms and propellers
        set_props(PROP_IDLE)
        say("READY FOR TAKEOFF")
        yield from wait(1.5)
        rest_y = node.getPosition()[1]
        set_props(PROP_FLIGHT)
        S.airborne = True
        S.view = "down"
        p = node.getPosition()
        yield from flight_goto(p[0], p[2], FLIGHT_ALT, hold=0.5)
        yield from flight_goto(BASE_XZ[0], BASE_XZ[1], FLIGHT_ALT, tol_h=0.4, hold=0.5)
        yield from flight_land(BASE_XZ[0], BASE_XZ[1], rest_y)
        S.airborne = False
        yield from run_arm_sequence(False)
        S.view = "front"
    yield from turn_to(BASE_H)
    set_task(5, "DONE")


def mission():
    yield from task1()
    yield from task2()
    yield from task3()
    yield from task4()
    yield from task5()
    yield from task6()
    S.msg = "SIMULATION COMPLETED"
    say("=" * 60)
    say("SIMULATION COMPLETED - robot is back at its base.")
    say("Victims located: %d/%d | images in %s" % (len(S.found), len(S.victims_gt), OUT_DIR))
    say("=" * 60)


# ============================================================================ start-up
os.makedirs(OUT_DIR, exist_ok=True)
for _ in range(int(1000 / DT)):                                  # let the suspension settle
    robot.step(DT)
_p, BASE_H, _ = pose()
BASE_XZ = (_p[0], _p[2])
REACH_FROM = BASE_XZ

say("Loading the environment map from %s ..." % os.path.basename(ENV_PROTO))
try:
    POLYS = load_obstacles(ENV_PROTO)
except Exception as e:
    say("could not read the environment PROTO (%s) - planning without a map" % e)
    POLYS = []
GRID = Grid(POLYS)
for _m, _g in S.victims_gt.items():                              # victims are not drive-through
    GRID.extra.append((_g[0], _g[2], 1.3))
GRID.rebuild()
say("Map ready: %d obstacle shapes." % len(POLYS))
for _ in range(4):
    robot.step(DT)
calibrate_lidar(GRID)
VIZ = Viz(GRID)
if not HAVE_CV:
    say("numpy / opencv-python missing -> no visualisation and no thermal image. Run: pip install numpy opencv-python")
S.trail.append(BASE_XZ)
say("Ready. Click the 3D view and press ENTER to start the autonomous mission.")

gen = None
step_no = 0
while robot.step(DT) != -1:
    step_no += 1
    keys = set()
    k = keyboard.getKey()
    while k != -1:
        keys.add(k & 0xFFFF)
        k = keyboard.getKey()
    if gen is None and keys & START_KEYS:
        say("ENTER pressed - mission started.")
        gen = mission()
    elif gen is None and keys and step_no % 4 == 0:
        say("key code %s pressed - press ENTER (or SPACE) to start" % sorted(keys))
    if gen is not None:
        try:
            next(gen)
        except StopIteration:
            gen = None
            set_wheels(0, 0)
            try:
                robot.simulationSetMode(Supervisor.SIMULATION_MODE_PAUSE)
            except Exception:
                pass
    if gen is not None:
        apply_drive()
    if step_no % 4 == 0:
        scan_cameras()
    if step_no % 3 == 0:
        p_ = node.getPosition()
        if gen is not None and S.view != "down" and (not S.trail or math.hypot(p_[0] - S.trail[-1][0], p_[2] - S.trail[-1][1]) > 0.5):
            S.trail.append((p_[0], p_[2]))
    if step_no % 16 == 0:
        if gen is not None and S.view != "thermal" and S.status[0] == "RUNNING":
            S.scan.extend((x, z) for (x, z, _, _) in lidar_world_points()[::6])
        if S.view == "thermal" and HAVE_CV and S.status[2] == "RUNNING":
            thermal_process()
        VIZ.update()