"""
RESQ-X XR-4A  -  keyboard controller (file: resq_controller.py) (ground drive + folding-rotor flight + victim search)

Click inside the Webots 3D window first so that it receives the keyboard.

GROUND MODE
  Arrow UP / DOWN            drive forward / backward
  Arrow LEFT / RIGHT         turn on the spot
  UP + RIGHT / UP + LEFT     forward, curving right / left
  DOWN + RIGHT / DOWN + LEFT backward, curving right / left   (robot's own right / left)
  D                          deploy the 4 rotor arms  -> console: "READY FOR TAKEOFF"
  G                          (extra) stow the arms again and go back to ground mode
  X                          return to the base position by ground movement

AIR MODE (after D, then F)
  F                          take off to FLIGHT_ALTITUDE and hover
  Arrow UP / DOWN            fly forward / backward
  Arrow LEFT / RIGHT         fly left / right (strafe)
  UP + RIGHT, UP + LEFT, DOWN + RIGHT, DOWN + LEFT   diagonal flight
  H                          hover (also cancels a return-to-base)
  X                          fly back to the base, land, stow the arms
Cameras + LiDAR run continuously; victims are reported in the console.
An OpenCV dashboard (camera + radar view) is shown if opencv-python and numpy are installed:
    pip install opencv-python numpy
"""
import math
from controller import Supervisor, Keyboard

try:
    import numpy as np
    import cv2
    HAVE_CV = True
except Exception:          # dashboard is optional
    HAVE_CV = False

# ----------------------------------------------------------------------------- tunables
GROUND_SPEED = 8.0         # wheel rad/s for forward / backward   (max 20)
TURN_SPEED = 5.0           # wheel rad/s when turning on the spot
CURVE_FACTOR = 0.30        # inner-side wheel speed while curving (fraction of outer side)

FLIGHT_ALTITUDE = 18.0     # m. tallest building in the arena is 16 m (5 floors x 3.2 m)
HORIZ_SPEED = 4.0          # m/s in the air
CLIMB_MAX = 2.5            # m/s
H_ACCEL = 3.0              # m/s^2, horizontal acceleration limit (smooth flight)
PROP_IDLE = 40.0           # rad/s propeller speed while waiting for takeoff
PROP_FLIGHT = 110.0        # rad/s propeller speed in flight

SHOW_DASHBOARD = True
DASH_EVERY = 4             # update dashboard every N steps
RADAR_RANGE = 25.0         # m (matches the LiDAR maxRange)
RADAR_FLIP = False         # set True if the radar picture looks mirrored
RADAR_ANGLE_OFFSET = 0.0   # rad, rotate the radar picture if it is turned

ARMS = ("fl", "fr", "rl", "rr")
LID_OPEN = {"fl": -1.75, "fr": 1.75, "rl": -1.75, "rr": 1.75}
SWING_OUT = {"fl": -2.30, "fr": 2.30, "rl": 2.30, "rr": -2.30}   # arms point to the 4 diagonals
LIFT_UP = 0.155
EXTEND_OUT = 0.092
BLADE_OPEN = 0.0           # left & right blade fold motors: 0 = blade straight out
BLADE_FOLDED = {"left": -1.5708, "right": 1.5708}
PROP_SIGN = {"fl": 1.0, "rr": 1.0, "fr": -1.0, "rl": -1.0}       # counter-rotating pairs

# ----------------------------------------------------------------------------- setup
robot = Supervisor()
DT = int(robot.getBasicTimeStep())
dt = DT / 1000.0
node = robot.getSelf()
keyboard = robot.getKeyboard()
keyboard.enable(DT)


def dev(name):
    return robot.getDevice(name)


wheel_motors = {}
for w in ("fl", "fr", "rl", "rr"):
    m = dev("wheel_%s_motor" % w)
    m.setPosition(float("inf"))
    m.setVelocity(0.0)
    wheel_motors[w] = m
    dev("wheel_%s_sensor" % w).enable(DT)

arm_motor = {}     # arm_motor[arm][joint] = (motor, sensor)
for a in ARMS:
    names = {
        "lid": ("%s_lid_motor" % a, "%s_lid_sensor" % a),
        "lift": ("%s_lift_motor" % a, "%s_lift_sensor" % a),
        "swing": ("%s_arm_deploy_motor" % a, "%s_arm_position_sensor" % a),
        "extend": ("%s_extend_motor" % a, "%s_extend_sensor" % a),
        "bl": ("%s_propeller_left_fold_motor" % a, "%s_propeller_left_fold_sensor" % a),
        "br": ("%s_propeller_right_fold_motor" % a, "%s_propeller_right_fold_sensor" % a),
    }
    arm_motor[a] = {}
    for j, (mn, sn) in names.items():
        s = dev(sn)
        s.enable(DT)
        arm_motor[a][j] = (dev(mn), s)

prop_motor = {}
for a in ARMS:
    m = dev("%s_propeller_motor" % a)
    m.setPosition(float("inf"))
    m.setVelocity(0.0)
    prop_motor[a] = m
    dev("%s_propeller_sensor" % a).enable(DT)

# sensors
gps = dev("resq_gps"); gps.enable(DT)
imu = dev("resq_imu"); imu.enable(DT)
gyro = dev("resq_gyroscope"); gyro.enable(DT)
accel = dev("resq_accelerometer"); accel.enable(DT)
compass = dev("resq_compass"); compass.enable(DT)
lidar = dev("resq_lidar"); lidar.enable(DT * 2); lidar.enablePointCloud()
front_cam = dev("resq_front_camera"); front_cam.enable(DT * 2); front_cam.recognitionEnable(DT * 2)
mast_cam = dev("resq_mast_camera"); mast_cam.enable(DT * 2); mast_cam.recognitionEnable(DT * 2)
down_cam = dev("resq_down_camera"); down_cam.enable(DT * 2); down_cam.recognitionEnable(DT * 2)
# other cameras exist (resq_rear_camera, resq_thermal_camera, resq_depth_camera); enable them here if needed.
CAMERAS = {"front": front_cam, "mast": mast_cam, "down": down_cam}

# ----------------------------------------------------------------------------- helpers
def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def wrap(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


def pose():
    """true position and heading from the supervisor. heading h: forward = (sin h, -cos h) in (x, z)."""
    p = node.getPosition()
    R = node.getOrientation()
    fx, fz = -R[2], -R[8]
    return p, math.atan2(fx, -fz)


def set_wheels(left, right):
    left = clamp(left, -20, 20)
    right = clamp(right, -20, 20)
    wheel_motors["fl"].setVelocity(left)
    wheel_motors["rl"].setVelocity(left)
    wheel_motors["fr"].setVelocity(right)
    wheel_motors["rr"].setVelocity(right)


def set_props(speed):
    for a in ARMS:
        prop_motor[a].setVelocity(PROP_SIGN[a] * speed)


def say(msg):
    print("[RESQ] " + msg, flush=True)


# ----------------------------------------------------------------------------- arm sequences
def stage_targets(stage, deploy):
    """list of (motor, sensor, target) for one stage of the deploy / stow sequence."""
    out = []
    for a in ARMS:
        j = arm_motor[a]
        if stage == "lids":
            out.append((j["lid"], LID_OPEN[a] if deploy else 0.0))
        elif stage == "lift":
            out.append((j["lift"], LIFT_UP if deploy else 0.0))
        elif stage == "swing":
            out.append((j["swing"], SWING_OUT[a] if deploy else 0.0))
        elif stage == "extend":
            out.append((j["extend"], EXTEND_OUT if deploy else 0.0))
        elif stage == "blades":
            out.append((j["bl"], BLADE_OPEN if deploy else BLADE_FOLDED["left"]))
            out.append((j["br"], BLADE_OPEN if deploy else BLADE_FOLDED["right"]))
    return out


DEPLOY_STAGES = ["lids", "lift", "swing", "extend", "blades"]
STOW_STAGES = ["blades", "extend", "swing", "lift", "lids"]


class Sequence:
    def __init__(self, deploy):
        self.deploy = deploy
        self.stages = DEPLOY_STAGES if deploy else STOW_STAGES
        self.i = -1
        self.t = 0.0
        self.targets = []
        self.done = False
        self.next_stage()

    def next_stage(self):
        self.i += 1
        if self.i >= len(self.stages):
            self.done = True
            return
        self.targets = stage_targets(self.stages[self.i], self.deploy)
        for (m, s), tgt in self.targets:
            m.setPosition(tgt)
        self.t = 0.0

    def step(self):
        if self.done:
            return
        self.t += dt
        reached = all(abs(s.getValue() - tgt) < 0.02 for (m, s), tgt in self.targets)
        if reached or self.t > 9.0:
            self.next_stage()


# ----------------------------------------------------------------------------- victims / dashboard
found = {}
TOTAL_VICTIMS = 0
try:
    while robot.getFromDef("VICTIM_%d" % (TOTAL_VICTIMS + 1)) is not None:
        TOTAL_VICTIMS += 1
except Exception:
    pass


def attr(o, *names):
    for n in names:
        if hasattr(o, n):
            v = getattr(o, n)
            try:
                return v() if callable(v) else v
            except Exception:
                continue
    return None


def scan_victims(cam_name):
    cam = CAMERAS[cam_name]
    try:
        objs = cam.getRecognitionObjects()
    except Exception:
        return
    for o in objs:
        model = attr(o, "model", "getModel")
        if not model or not str(model).startswith("victim"):
            continue
        model = str(model)
        pos = attr(o, "position", "getPosition")
        try:
            dist = math.sqrt(sum(float(pos[i]) ** 2 for i in range(3)))
        except Exception:
            dist = float("nan")
        if model not in found:
            n = robot.getFromDef(model.upper())
            loc = n.getPosition() if n is not None else None
            found[model] = loc
            where = "" if loc is None else "  location x=%.1f z=%.1f" % (loc[0], loc[2])
            say("VICTIM FOUND: %s  seen by %s camera at %.1f m%s   [%d/%d located]"
                % (model, cam_name, dist, where, len(found), TOTAL_VICTIMS))


def cam_to_bgr(cam):
    w, h = cam.getWidth(), cam.getHeight()
    img = np.frombuffer(cam.getImage(), np.uint8).reshape((h, w, 4))
    return np.ascontiguousarray(img[:, :, :3])


def radar_image(size=420):
    img = np.zeros((size, size, 3), np.uint8)
    c = size // 2
    sc = (size / 2 - 10) / RADAR_RANGE
    for r in (5, 10, 15, 20, 25):
        cv2.circle(img, (c, c), int(r * sc), (60, 60, 60), 1)
        cv2.putText(img, "%dm" % r, (c + 3, c - int(r * sc) + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (110, 110, 110), 1)
    cv2.line(img, (c, 0), (c, size), (60, 60, 60), 1)
    cv2.line(img, (0, c), (size, c), (60, 60, 60), 1)
    ranges = np.array(lidar.getRangeImage(), dtype=np.float32)
    hres, layers = lidar.getHorizontalResolution(), lidar.getNumberOfLayers()
    if ranges.size == hres * layers:
        grid = ranges.reshape((layers, hres))
        grid = np.where(np.isfinite(grid), grid, np.inf)
        best = grid.min(axis=0)
        ang = np.arange(hres) * (2 * np.pi / hres) + RADAR_ANGLE_OFFSET
        if RADAR_FLIP:
            ang = -ang
        ok = np.isfinite(best) & (best < RADAR_RANGE)
        xs = (c + best[ok] * np.sin(ang[ok]) * sc).astype(int)
        ys = (c - best[ok] * np.cos(ang[ok]) * sc).astype(int)
        for x, y in zip(xs, ys):
            cv2.circle(img, (int(x), int(y)), 1, (60, 255, 60), -1)
    cv2.circle(img, (c, c), 4, (0, 0, 255), -1)
    cv2.arrowedLine(img, (c, c), (c, c - 22), (0, 0, 255), 2)
    cv2.putText(img, "LIDAR RADAR (robot forward = up)", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    return img


dash_ok = HAVE_CV and SHOW_DASHBOARD


def update_dashboard(state, alt):
    global dash_ok
    if not dash_ok:
        return
    try:
        a = cv2.resize(cam_to_bgr(front_cam), (400, 300))
        b = cam_to_bgr(down_cam)
        cv2.putText(a, "FRONT camera", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        cv2.putText(b, "DOWN (aerial survey) camera", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        view = np.hstack([a, b])
        bar = np.zeros((34, view.shape[1], 3), np.uint8)
        cv2.putText(bar, "STATE: %s   ALT: %.1f m   VICTIMS: %d/%d" % (state, alt, len(found), TOTAL_VICTIMS),
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
        cv2.imshow("RESQ-X cameras", np.vstack([bar, view]))
        cv2.imshow("RESQ-X radar", radar_image())
        cv2.waitKey(1)
    except Exception as e:
        say("dashboard disabled (%s)" % e)
        dash_ok = False


# ----------------------------------------------------------------------------- state
state = "GROUND"          # GROUND DEPLOYING READY TAKEOFF FLYING RETURN_AIR LANDING STOWING RETURN_GROUND
seq = None
trail = []                # breadcrumb trail of the ground path, used by X on the ground
vel = [0.0, 0.0]          # smoothed horizontal velocity (x, z) in the air
prev_keys = set()
step_no = 0
last_telemetry = 0.0
settle_until = 0.0

# let the suspension settle, then remember the base
for _ in range(int(1000 / DT)):
    robot.step(DT)
(bx, by, bz), base_h = pose()
BASE_XZ = (bx, bz)
BASE_H = base_h
REST_Y = by
trail.append(BASE_XZ)
say("Controller started. Base = (%.1f, %.1f). Click the 3D view, then: arrows = drive, D = deploy arms, "
    "F = take off, H = hover, X = return to base, G = stow arms." % BASE_XZ)
if not HAVE_CV:
    say("Install 'opencv-python' and 'numpy' to get the live camera/radar windows.")
say("%d victims in the arena (VICTIM_1 .. VICTIM_%d)." % (TOTAL_VICTIMS, TOTAL_VICTIMS))


def steer_to(target, p, h, speed, stop_dist):
    """differential-drive go-to. returns True when arrived."""
    dx, dz = target[0] - p[0], target[1] - p[2]
    dist = math.hypot(dx, dz)
    if dist < stop_dist:
        return True
    err = wrap(math.atan2(dx, -dz) - h)       # > 0: target is on the robot's right
    if abs(err) > 0.5:
        s = TURN_SPEED * (1 if err > 0 else -1)
        set_wheels(s, -s)
    else:
        v = speed * clamp(dist / 1.5, 0.4, 1.0)
        turn = 8.0 * err
        set_wheels(v + turn, v - turn)
    return False


def align_heading(p, h, target_h):
    err = wrap(target_h - h)
    if abs(err) < 0.04:
        set_wheels(0, 0)
        return True
    s = clamp(4.0 * err, -TURN_SPEED, TURN_SPEED)
    if abs(s) < 1.0:
        s = 1.0 * (1 if s > 0 else -1)
    set_wheels(s, -s)
    return False


# ----------------------------------------------------------------------------- main loop
while robot.step(DT) != -1:
    step_no += 1
    now = robot.getTime()
    p, h = pose()
    alt = p[1]

    # ---- keyboard
    keys = set()
    k = keyboard.getKey()
    while k != -1:
        keys.add(k & 0xFFFF)
        k = keyboard.getKey()
    pressed = keys - prev_keys
    prev_keys = keys
    up, down = Keyboard.UP in keys, Keyboard.DOWN in keys
    left, right = Keyboard.LEFT in keys, Keyboard.RIGHT in keys
    any_arrow = up or down or left or right
    key_d, key_f, key_h, key_x, key_g = (ord("D") in pressed, ord("F") in pressed, ord("H") in pressed,
                                         ord("X") in pressed, ord("G") in pressed)

    # ================================================================= GROUND
    if state == "GROUND":
        v = (1 if up else 0) - (1 if down else 0)
        r = (1 if right else 0) - (1 if left else 0)
        if v != 0:
            base = v * GROUND_SPEED
            l_speed = base * (CURVE_FACTOR if r < 0 else 1.0)    # LEFT pressed  -> left wheels slower
            r_speed = base * (CURVE_FACTOR if r > 0 else 1.0)    # RIGHT pressed -> right wheels slower
            set_wheels(l_speed, r_speed)
        elif r != 0:
            set_wheels(r * TURN_SPEED, -r * TURN_SPEED)
        else:
            set_wheels(0, 0)
        if math.hypot(p[0] - trail[-1][0], p[2] - trail[-1][1]) > 0.4:
            trail.append((p[0], p[2]))
        if key_d:
            set_wheels(0, 0)
            say("Deploying the 4 rotor arms ...")
            seq = Sequence(True)
            state = "DEPLOYING"
        elif key_x:
            say("Returning to base by ground movement (retracing the driven path).")
            state = "RETURN_GROUND"

    # ================================================================= ground return
    elif state == "RETURN_GROUND":
        if any_arrow:
            set_wheels(0, 0)
            say("Manual control resumed - return cancelled.")
            state = "GROUND"
        else:
            while len(trail) > 1 and math.hypot(trail[-1][0] - p[0], trail[-1][1] - p[2]) < 0.6:
                trail.pop()
            if len(trail) > 1:
                steer_to(trail[-1], p, h, GROUND_SPEED * 0.8, 0.0)
            elif steer_to(BASE_XZ, p, h, GROUND_SPEED * 0.6, 0.35):
                if align_heading(p, h, BASE_H):
                    say("Back at the base position.")
                    trail[:] = [BASE_XZ]
                    state = "GROUND"

    # ================================================================= arm sequences
    elif state in ("DEPLOYING", "STOWING"):
        set_wheels(0, 0)
        seq.step()
        if seq.done:
            if state == "DEPLOYING":
                set_props(PROP_IDLE)
                say("READY FOR TAKEOFF  (press F)")
                state = "READY"
            else:
                state = "GROUND"
                say("Arms stowed. Ground mode.")

    elif state == "READY":
        set_wheels(0, 0)
        if key_f:
            set_props(PROP_FLIGHT)
            say("Takeoff to %.0f m ..." % FLIGHT_ALTITUDE)
            state = "TAKEOFF"
        elif key_g:
            set_props(0.0)
            say("Stowing the arms ...")
            seq = Sequence(False)
            state = "STOWING"

    # ================================================================= AIR
    elif state in ("TAKEOFF", "FLYING", "RETURN_AIR", "LANDING"):
        tx, tz = 0.0, 0.0          # wanted horizontal velocity
        vy = 0.0

        if state == "TAKEOFF":
            err = FLIGHT_ALTITUDE - alt
            vy = clamp(0.8 * err, 0.0, CLIMB_MAX)
            if err > 1.0:
                vy = max(vy, 0.7)
            if err < 0.3:
                state = "FLYING"
                say("Hovering at %.1f m. Cameras and radar scanning. Arrow keys fly, H hover, X return." % alt)

        elif state == "FLYING":
            vy = clamp(1.0 * (FLIGHT_ALTITUDE - alt), -CLIMB_MAX, CLIMB_MAX)
            vf = (1 if up else 0) - (1 if down else 0)
            vr = (1 if right else 0) - (1 if left else 0)
            if vf or vr:
                fx, fz = math.sin(h), -math.cos(h)
                rx, rz = math.cos(h), math.sin(h)
                nrm = math.hypot(vf, vr)
                tx = HORIZ_SPEED * (vf * fx + vr * rx) / nrm
                tz = HORIZ_SPEED * (vf * fz + vr * rz) / nrm
            if key_x:
                say("Returning to base (flying).")
                state = "RETURN_AIR"
            elif key_h:
                say("Hover.")

        elif state == "RETURN_AIR":
            vy = clamp(1.0 * (FLIGHT_ALTITUDE - alt), -CLIMB_MAX, CLIMB_MAX)
            dx, dz = BASE_XZ[0] - p[0], BASE_XZ[1] - p[2]
            d = math.hypot(dx, dz)
            if any_arrow or key_h:
                state = "FLYING"
                say("Return cancelled - hovering.")
            elif d < 0.35 and math.hypot(*vel) < 0.6:
                state = "LANDING"
                say("Over the base - landing.")
            else:
                sp = HORIZ_SPEED * clamp(d / 6.0, 0.15, 1.0)
                tx, tz = sp * dx / max(d, 1e-6), sp * dz / max(d, 1e-6)

        elif state == "LANDING":
            above = alt - REST_Y
            vy = -clamp(0.25 + 0.5 * above, 0.25, 2.0)
            dx, dz = BASE_XZ[0] - p[0], BASE_XZ[1] - p[2]
            tx, tz = 0.8 * dx, 0.8 * dz
            if above < 0.04:
                set_props(0.0)
                vel[0] = vel[1] = 0.0
                node.setVelocity([0, 0, 0, 0, 0, 0])
                say("Landed at the base. Stowing the arms ...")
                seq = Sequence(False)
                state = "STOWING"
                continue

        # smooth horizontal velocity, then command the body (gravity is cancelled by the flight controller)
        for i, t in enumerate((tx, tz)):
            vel[i] += clamp(t - vel[i], -H_ACCEL * dt, H_ACCEL * dt)
        node.setVelocity([vel[0], vy, vel[1], 0.0, 0.0, 0.0])

        if now - last_telemetry > 2.0:
            last_telemetry = now
            g = gps.getValues()
            rpy = imu.getRollPitchYaw()
            say("flight | alt %.1f m | gps (%.1f, %.1f, %.1f) | roll/pitch %.1f/%.1f deg | victims %d/%d"
                % (alt, g[0], g[1], g[2], math.degrees(rpy[0]), math.degrees(rpy[1]), len(found), TOTAL_VICTIMS))

    # ================================================================= continuous scanning
    if step_no % 4 == 0:
        scan_victims("front")
        scan_victims("mast")
        scan_victims("down")
        if step_no % (DASH_EVERY * 4) == 0:
            update_dashboard(state, alt)
