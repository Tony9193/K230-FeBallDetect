"""K230 steel-ball detector with touch tuning (traditional CV, no YOLO).

Keep the scene empty during background calibration. The right-side touch panel
changes detection parameters at runtime and can save them to the SD card.
"""

import gc
import json
import math
import os
import sys
import time

import cv2
import image
from machine import TOUCH
from media.sensor import *
from media.display import *
from media.media import *


# ---------------------------------------------------------------------------
# Hardware configuration
# ---------------------------------------------------------------------------
DETECT_WIDTH = 320
DETECT_HEIGHT = 240
CAPTURE_WIDTH = 320
CAPTURE_HEIGHT = 240
CAMERA_SOURCE_WIDTH = 1280
CAMERA_SOURCE_HEIGHT = 960
CAMERA_FPS = 45

DISPLAY_WIDTH = 800
DISPLAY_HEIGHT = 480
DISPLAY_TO_IDE = True
# Newer OpenCV firmware auto-detects the V3.0 board's CSI2 camera. Set True
# only when an older firmware cannot capture without Sensor(id=2).
USE_SENSOR_ID_2 = False

# The camera on this board is normally installed upside down.
# 0: none, 1: horizontal flip, 2: vertical flip, 3: rotate 180 degrees.
IMAGE_TRANSFORM = 3

# Detection region in 320x240 camera coordinates.
ROI = (0, 0, DETECT_WIDTH, DETECT_HEIGHT)

CAMERA_WARMUP_MS = 1800
CALIBRATION_COUNTDOWN_MS = 3000
CALIBRATION_FRAMES = 20
CALIBRATION_FRAME_INTERVAL_MS = 40
BACKGROUND_UPDATE_ALPHA = 0.12

BLUR_KERNEL = 5
CLOSE_KERNEL = 3
CLOSE_ITERATIONS = 1
OPEN_KERNEL = 3
OPEN_ITERATIONS = 1

# Only suspicious merged contours use local Hough circles. Running Hough on
# the full frame is slower and creates more false circles on metal highlights.
MERGE_SOLIDITY_THRESHOLD = 0.93
HOUGH_PARAM1 = 80
HOUGH_PARAM2 = 18
HOUGH_MAX_SPLIT_COUNT = 4

MIN_AREA = 35
MAX_AREA = 22000
MIN_ASPECT_RATIO = 0.62
MAX_ASPECT_RATIO = 1.45
MAX_FILL_RATIO = 1.20

CONFIRM_FRAMES = 2
MAX_MISSED_FRAMES = 3
TRACK_MATCH_DISTANCE = 22
POSITION_SMOOTHING_NUM = 2
POSITION_SMOOTHING_DEN = 3

PRINT_INTERVAL_MS = 500
RUN_GC_EVERY_N_FRAMES = 2
DRAW_DETAILS = True
DRAW_ROI = True

PARAMS_FILE = "/sdcard/ball_detector_params.json"


# ---------------------------------------------------------------------------
# Runtime parameters controlled from the touch panel
# key, label, step, minimum, maximum, decimal places
# ---------------------------------------------------------------------------
PARAM_SPECS = [
    ("sensitivity_level", "SENSE", 1, 1, 9, 0),
    ("diff_threshold", "DIFF", 2, 4, 100, 0),
    ("min_radius", "MIN R", 1, 2, 100, 0),
    ("max_radius", "MAX R", 1, 3, 150, 0),
    ("min_circularity", "CIRCLE", 0.02, 0.10, 0.98, 2),
    ("min_fill_ratio", "FILL", 0.02, 0.10, 0.98, 2),
]

DEFAULT_SETTINGS = {
    "sensitivity_level": 5,
    "diff_threshold": 24,
    "min_radius": 4,
    "max_radius": 80,
    "min_circularity": 0.48,
    "min_fill_ratio": 0.42,
}

settings = dict(DEFAULT_SETTINGS)


def _spec_for_key(key):
    for spec in PARAM_SPECS:
        if spec[0] == key:
            return spec
    return None


def _normalise_setting(key, value):
    spec = _spec_for_key(key)
    if spec is None:
        return None
    _, _, _, low, high, decimals = spec
    value = float(value)
    value = max(low, min(high, value))
    if decimals == 0:
        value = int(value + 0.5)
    return value


def enforce_radius_order():
    if settings["min_radius"] >= settings["max_radius"]:
        settings["max_radius"] = settings["min_radius"] + 1


def apply_sensitivity(level):
    """Map a simple 1..9 level to the three expert thresholds."""
    level = int(max(1, min(9, level)))
    offset = level - 5
    settings["sensitivity_level"] = level
    settings["diff_threshold"] = 24 - offset * 3
    settings["min_circularity"] = 0.48 - offset * 0.04
    settings["min_fill_ratio"] = 0.42 - offset * 0.04


def load_settings():
    try:
        with open(PARAMS_FILE, "r") as file:
            saved = json.loads(file.read())
        for key in DEFAULT_SETTINGS:
            if key in saved:
                value = _normalise_setting(key, saved[key])
                if value is not None:
                    settings[key] = value
        apply_sensitivity(settings["sensitivity_level"])
        enforce_radius_order()
        print("Loaded touch parameters from %s" % PARAMS_FILE)
        return True
    except Exception as error:
        print("No saved parameters; using defaults.")
        return False


def save_settings():
    try:
        with open(PARAMS_FILE, "w") as file:
            file.write(json.dumps(settings))
        print("Saved touch parameters to %s" % PARAMS_FILE)
        return True
    except Exception as error:
        print("Parameter save failed: %s" % error)
        return False


# ---------------------------------------------------------------------------
# Touch UI
# ---------------------------------------------------------------------------
UI_WIDTH = 210
UI_HEIGHT = 460
UI_X = DISPLAY_WIDTH - UI_WIDTH - 5
UI_Y = 10

# Button coordinates are local to the UI image.
BUTTONS = {
    "miss": (10, 75, 190, 44),
    "false": (10, 125, 190, 44),
    "smaller": (10, 175, 190, 44),
    "noise": (10, 225, 190, 44),
    "rotate": (10, 275, 190, 44),
    "calibrate": (10, 325, 190, 44),
    "save": (10, 375, 90, 44),
    "reset": (110, 375, 90, 44),
}


def _inside(px, py, rect):
    x, y, w, h = rect
    return x <= px < x + w and y <= py < y + h


class TouchPanel:
    def __init__(self):
        # This board was calibrated with ROT_0: raw touch coordinates already
        # match the 800x480 display coordinates.
        self.touch = TOUCH(0)
        # RGB565 uses about half the memory of ARGB8888. This matters because
        # the camera snapshot channel allocates buffers from the same pool.
        self.image = image.Image(UI_WIDTH, UI_HEIGHT, image.RGB565)
        self.touch_latched = False
        self.status = "READY"
        self.redraw()

    def _draw_button(self, name, label, color):
        x, y, w, h = BUTTONS[name]
        self.image.draw_rectangle(
            x, y, w, h, color=color, thickness=1, fill=True
        )
        text_x = x + 10
        self.image.draw_string_advanced(
            text_x, y + 9, 22, label, color=(255, 255, 255)
        )

    def redraw(self):
        self.image.draw_rectangle(
            0, 0, UI_WIDTH, UI_HEIGHT,
            color=(18, 18, 28), thickness=1, fill=True
        )
        self.image.draw_string_advanced(
            13, 8, 27, "钢珠检测", color=(80, 220, 255)
        )
        self.image.draw_string_advanced(
            13, 42, 21,
            "灵敏度:%d  最小球:%d" % (
                settings["sensitivity_level"], settings["min_radius"]
            ),
            color=(255, 220, 70)
        )

        self._draw_button("miss", "漏检：提高灵敏度", (45, 105, 65))
        self._draw_button("false", "误检：降低灵敏度", (110, 55, 55))
        self._draw_button("smaller", "识别更小钢珠", (45, 75, 115))
        self._draw_button("noise", "过滤小杂点", (85, 65, 105))
        self._draw_button("rotate", "切换画面方向", (95, 70, 35))
        self._draw_button("calibrate", "重新采集空背景", (120, 75, 30))
        self._draw_button("save", "保存", (45, 90, 120))
        self._draw_button("reset", "默认", (90, 55, 100))

        self.image.draw_string_advanced(
            13, 430, 19, self.status, color=(80, 255, 120)
        )
        Display.show_image(
            self.image, x=UI_X, y=UI_Y, layer=Display.LAYER_OSD1
        )

    def set_status(self, text):
        self.status = text
        self.redraw()

    def handle_press(self, screen_x, screen_y):
        global IMAGE_TRANSFORM
        px = screen_x - UI_X
        py = screen_y - UI_Y
        if px < 0 or py < 0 or px >= UI_WIDTH or py >= UI_HEIGHT:
            return None

        if _inside(px, py, BUTTONS["miss"]):
            apply_sensitivity(settings["sensitivity_level"] + 1)
            self.status = "更容易识别"
        elif _inside(px, py, BUTTONS["false"]):
            apply_sensitivity(settings["sensitivity_level"] - 1)
            self.status = "减少误检"
        elif _inside(px, py, BUTTONS["smaller"]):
            settings["min_radius"] = max(
                2, settings["min_radius"] - 1
            )
            self.status = "识别更小球"
        elif _inside(px, py, BUTTONS["noise"]):
            settings["min_radius"] = min(
                settings["max_radius"] - 1,
                settings["min_radius"] + 1
            )
            self.status = "过滤小杂点"
        elif _inside(px, py, BUTTONS["rotate"]):
            IMAGE_TRANSFORM = (IMAGE_TRANSFORM + 1) % 4
            apply_sensor_orientation()
            self.status = "方向%d，需标定" % IMAGE_TRANSFORM
            self.redraw()
            return "recalibrate"
        elif _inside(px, py, BUTTONS["calibrate"]):
            self.status = "CLEAR SCENE"
            self.redraw()
            return "recalibrate"
        elif _inside(px, py, BUTTONS["save"]):
            self.status = "SAVED" if save_settings() else "SAVE ERROR"
        elif _inside(px, py, BUTTONS["reset"]):
            settings.clear()
            settings.update(DEFAULT_SETTINGS)
            apply_sensitivity(settings["sensitivity_level"])
            self.status = "已恢复默认"
        else:
            return None

        self.redraw()
        return None

    def poll(self):
        try:
            points = self.touch.read(1)
        except Exception as error:
            print("touch read warning: %s" % error)
            return None

        pressed = False
        point = None
        if len(points) > 0:
            candidate = points[0]
            # Known firmware values: 1=down, 2=hold, 3=move, 4=up.
            # Some official examples also use event 0 as down.
            if candidate.event in (0, 1, 2, 3):
                pressed = True
                point = candidate

        action = None
        if pressed and not self.touch_latched:
            action = self.handle_press(point.x, point.y)
            self.touch_latched = True
        elif not pressed:
            self.touch_latched = False
        return action


# ---------------------------------------------------------------------------
# Image conversion and background calibration
# ---------------------------------------------------------------------------
def to_gray(img_np):
    bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def transform_frame(img_np):
    # Orientation is applied by the Sensor hardware so both the bound video
    # channel and the RGB888 CV channel stay aligned.
    return img_np


def _clamp_roi(roi):
    x, y, w, h = roi
    x = max(0, int(x))
    y = max(0, int(y))
    w = min(int(w), DETECT_WIDTH - x)
    h = min(int(h), DETECT_HEIGHT - y)
    if w <= 0 or h <= 0:
        return (0, 0, DETECT_WIDTH, DETECT_HEIGHT)
    return (x, y, w, h)


# ---------------------------------------------------------------------------
# Detector and tracker
# ---------------------------------------------------------------------------
class BallDetector:
    def __init__(self, background_gray):
        if background_gray is None:
            raise ValueError("background image is required")
        self.background_gray = background_gray
        self.roi = _clamp_roi(ROI)
        self.close_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (CLOSE_KERNEL, CLOSE_KERNEL)
        )
        self.open_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (OPEN_KERNEL, OPEN_KERNEL)
        )

    def make_mask(self, img_np):
        gray = to_gray(img_np)
        gray = cv2.GaussianBlur(gray, (BLUR_KERNEL, BLUR_KERNEL), 0)
        x, y, w, h = self.roi
        current_roi = gray[y:y + h, x:x + w]
        background_roi = self.background_gray[y:y + h, x:x + w]
        difference = cv2.absdiff(current_roi, background_roi)
        _, mask = cv2.threshold(
            difference, int(settings["diff_threshold"]),
            255, cv2.THRESH_BINARY
        )
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, self.close_kernel,
            iterations=CLOSE_ITERATIONS
        )
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, self.open_kernel,
            iterations=OPEN_ITERATIONS
        )
        return mask, current_roi

    def split_merged_contour(
            self, gray_roi, contour, bx, by, bw, bh, roi_x, roi_y):
        """Try to recover individual balls inside one suspicious contour."""
        pad = 3
        x0 = max(0, bx - pad)
        y0 = max(0, by - pad)
        x1 = min(gray_roi.shape[1], bx + bw + pad)
        y1 = min(gray_roi.shape[0], by + bh + pad)
        if x1 - x0 < 10 or y1 - y0 < 10:
            return []

        crop = gray_roi[y0:y1, x0:x1]
        blurred = cv2.GaussianBlur(crop, (5, 5), 1)
        min_radius = int(settings["min_radius"])
        max_radius = int(settings["max_radius"])
        local_limit = max(3, min(x1 - x0, y1 - y0) // 2)
        max_radius = min(max_radius, local_limit)
        if max_radius <= min_radius:
            return []

        circles = cv2.HoughCircles(
            blurred, 3, dp=1.0,
            minDist=max(8, min_radius * 2),
            param1=HOUGH_PARAM1, param2=HOUGH_PARAM2,
            minRadius=min_radius, maxRadius=max_radius
        )
        if circles is None:
            return []

        split = []
        for i in range(circles.shape[0]):
            local_cx = int(circles[i, 0])
            local_cy = int(circles[i, 1])
            radius = int(circles[i, 2])
            contour_x = local_cx + x0
            contour_y = local_cy + y0

            # A reflected highlight outside the foreground contour is not a
            # steel-ball centre.
            if cv2.pointPolygonTest(
                    contour, (contour_x, contour_y), False) < 0:
                continue

            duplicate = False
            for existing in split:
                dx = existing["cx"] - (contour_x + roi_x)
                dy = existing["cy"] - (contour_y + roi_y)
                min_sep = max(4, min(existing["r"], radius) // 2)
                if dx * dx + dy * dy < min_sep * min_sep:
                    duplicate = True
                    break
            if duplicate:
                continue

            split.append({
                "cx": contour_x + roi_x,
                "cy": contour_y + roi_y,
                "r": radius,
                "area": int(math.pi * radius * radius),
                "circularity": 1.0,
                "fill": 1.0,
            })
            if len(split) >= HOUGH_MAX_SPLIT_COUNT:
                break

        return split if len(split) >= 2 else []

    def detect(self, img_np):
        mask, gray_roi = self.make_mask(img_np)
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        roi_x, roi_y, _, _ = self.roi
        detections = []

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < MIN_AREA or area > MAX_AREA:
                continue
            perimeter = cv2.arcLength(contour, True)
            if perimeter <= 0:
                continue
            circularity = (4.0 * math.pi * area) / (perimeter * perimeter)

            bx, by, bw, bh = cv2.boundingRect(contour)
            if bw <= 0 or bh <= 0:
                continue
            aspect = float(bw) / float(bh)

            center, radius = cv2.minEnclosingCircle(contour)
            radius = float(radius)

            circle_area = math.pi * radius * radius
            fill_ratio = area / circle_area if circle_area > 0 else 0

            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 1.0
            suspicious_merge = (
                solidity < MERGE_SOLIDITY_THRESHOLD or
                aspect < MIN_ASPECT_RATIO or
                aspect > MAX_ASPECT_RATIO or
                circularity < settings["min_circularity"] or
                fill_ratio < settings["min_fill_ratio"]
            )
            if suspicious_merge:
                split = self.split_merged_contour(
                    gray_roi, contour, bx, by, bw, bh, roi_x, roi_y
                )
                if len(split) >= 2:
                    detections.extend(split)
                    continue

            if circularity < settings["min_circularity"]:
                continue
            if aspect < MIN_ASPECT_RATIO or aspect > MAX_ASPECT_RATIO:
                continue
            if (radius < settings["min_radius"] or
                    radius > settings["max_radius"]):
                continue
            if (fill_ratio < settings["min_fill_ratio"] or
                    fill_ratio > MAX_FILL_RATIO):
                continue

            detections.append({
                "cx": int(center[0]) + roi_x,
                "cy": int(center[1]) + roi_y,
                "r": int(radius + 0.5),
                "area": int(area),
                "circularity": circularity,
                "fill": fill_ratio,
            })
        return detections


class BallTracker:
    def __init__(self):
        self.tracks = []
        self.next_id = 1

    def _new_track(self, detection):
        track = dict(detection)
        track["id"] = self.next_id
        track["hits"] = 1
        track["misses"] = 0
        track["matched"] = True
        self.next_id += 1
        self.tracks.append(track)

    def update(self, detections):
        for track in self.tracks:
            track["matched"] = False

        max_distance_sq = TRACK_MATCH_DISTANCE * TRACK_MATCH_DISTANCE
        for detection in detections:
            best_track = None
            best_distance_sq = max_distance_sq + 1
            for track in self.tracks:
                if track["matched"]:
                    continue
                dx = track["cx"] - detection["cx"]
                dy = track["cy"] - detection["cy"]
                distance_sq = dx * dx + dy * dy
                if distance_sq < best_distance_sq:
                    best_distance_sq = distance_sq
                    best_track = track

            if best_track is None:
                self._new_track(detection)
                continue

            old_weight = POSITION_SMOOTHING_NUM
            denominator = POSITION_SMOOTHING_DEN
            new_weight = denominator - old_weight
            for key in ("cx", "cy", "r"):
                best_track[key] = (
                    best_track[key] * old_weight +
                    detection[key] * new_weight
                ) // denominator
            best_track["area"] = detection["area"]
            best_track["circularity"] = detection["circularity"]
            best_track["fill"] = detection["fill"]
            best_track["hits"] += 1
            best_track["misses"] = 0
            best_track["matched"] = True

        kept = []
        for track in self.tracks:
            if not track["matched"]:
                track["misses"] += 1
            if track["misses"] <= MAX_MISSED_FRAMES:
                kept.append(track)
        self.tracks = kept

        confirmed = []
        for track in self.tracks:
            if track["hits"] >= CONFIRM_FRAMES:
                confirmed.append(track)
        return confirmed


def draw_results(tracks, raw_count, fps, roi):
    osd_overlay.clear()
    scale_x = float(DISPLAY_WIDTH) / float(DETECT_WIDTH)
    scale_y = float(DISPLAY_HEIGHT) / float(DETECT_HEIGHT)

    if DRAW_ROI:
        x, y, w, h = roi
        osd_overlay.draw_rectangle(
            int(x * scale_x), int(y * scale_y),
            int(w * scale_x), int(h * scale_y),
            color=(255, 255, 160, 0), thickness=2, fill=False
        )

    for track in tracks:
        cx = int(track["cx"] * scale_x)
        cy = int(track["cy"] * scale_y)
        radius = int(track["r"] * scale_y)
        osd_overlay.draw_circle(
            cx, cy, radius, color=(255, 0, 255, 0),
            thickness=3, fill=False
        )
        osd_overlay.draw_circle(
            cx, cy, 4, color=(255, 255, 255, 0),
            thickness=1, fill=True
        )
        osd_overlay.draw_string_advanced(
            max(0, cx - radius), max(0, cy - radius - 27), 22,
            "#%d r=%d" % (track["id"], track["r"]),
            color=(255, 0, 255, 0)
        )
        if DRAW_DETAILS:
            osd_overlay.draw_string_advanced(
                max(0, cx - radius), min(DISPLAY_HEIGHT - 23, cy + radius),
                18,
                "C%.2f F%.2f" % (
                    track["circularity"], track["fill"]
                ),
                color=(255, 255, 255, 0)
            )

    osd_overlay.draw_string_advanced(
        8, 8, 24,
        "BALLS:%d RAW:%d FPS:%.1f" % (len(tracks), raw_count, fps),
        color=(255, 0, 255, 0)
    )
    Display.show_image(osd_overlay, layer=Display.LAYER_OSD0)


def show_overlay_message(text):
    osd_overlay.clear()
    osd_overlay.draw_string_advanced(
        170, 215, 32, text, color=(255, 255, 80, 80)
    )
    Display.show_image(osd_overlay, layer=Display.LAYER_OSD0)


# ---------------------------------------------------------------------------
# Camera, display, calibration and main loop
# ---------------------------------------------------------------------------
sensor = None
snapshot_failures = 0
osd_overlay = None


def create_sensor():
    if USE_SENSOR_ID_2:
        return Sensor(
            id=2, width=CAMERA_SOURCE_WIDTH,
            height=CAMERA_SOURCE_HEIGHT, fps=CAMERA_FPS
        )
    return Sensor(
        width=CAMERA_SOURCE_WIDTH,
        height=CAMERA_SOURCE_HEIGHT, fps=CAMERA_FPS
    )


def init_hardware():
    global sensor
    sensor = create_sensor()
    sensor.reset()

    apply_sensor_orientation()

    # Official dual-channel path:
    # ch0 YUV420SP is bound directly to the LCD video layer.
    sensor.set_framesize(
        width=DISPLAY_WIDTH, height=DISPLAY_HEIGHT, chn=CAM_CHN_ID_0
    )
    sensor.set_pixformat(Sensor.YUV420SP, chn=CAM_CHN_ID_0)
    bind_info = sensor.bind_info()
    Display.bind_layer(**bind_info, layer=Display.LAYER_VIDEO1)

    # ch1 supplies the small RGB888 snapshot used only by OpenCV.
    sensor.set_framesize(
        width=CAPTURE_WIDTH, height=CAPTURE_HEIGHT, chn=CAM_CHN_ID_1
    )
    sensor.set_pixformat(Sensor.RGB888, chn=CAM_CHN_ID_1)

    Display.init(
        Display.ST7701, width=DISPLAY_WIDTH, height=DISPLAY_HEIGHT,
        to_ide=DISPLAY_TO_IDE, osd_num=2
    )
    MediaManager.init()
    sensor.run()
    time.sleep_ms(CAMERA_WARMUP_MS)


def apply_sensor_orientation():
    if sensor is None:
        return
    hmirror = IMAGE_TRANSFORM in (1, 3)
    vflip = IMAGE_TRANSFORM in (2, 3)
    try:
        sensor.set_hmirror(hmirror)
        sensor.set_vflip(vflip)
    except Exception as error:
        print("sensor orientation warning: %s" % error)


def init_detection_overlay():
    global osd_overlay
    osd_overlay = image.Image(
        DISPLAY_WIDTH, DISPLAY_HEIGHT, image.ARGB8888
    )
    osd_overlay.clear()
    Display.show_image(osd_overlay, layer=Display.LAYER_OSD0)


def take_snapshot():
    global snapshot_failures
    try:
        img = sensor.snapshot(chn=CAM_CHN_ID_1)
        snapshot_failures = 0
        return img
    except RuntimeError as error:
        snapshot_failures += 1
        print("snapshot retry: %s" % error)
        gc.collect()
        if snapshot_failures >= 8:
            print("Restarting camera after repeated snapshot failures...")
            try:
                sensor.stop()
                time.sleep_ms(200)
                sensor.run()
                time.sleep_ms(CAMERA_WARMUP_MS)
            except Exception as restart_error:
                raise RuntimeError(
                    "camera restart failed: %s" % restart_error
                )
            snapshot_failures = 0
        time.sleep_ms(50)
        return None


def prime_camera():
    """Force the camera channel to allocate and deliver a frame before UI."""
    print("Waiting for first camera frame...")
    for _ in range(32):
        os.exitpoint()
        img = take_snapshot()
        if img is not None:
            print("First camera frame ready.")
            del img
            gc.collect()
            return
    raise RuntimeError(
        "camera channel has no frame; power-cycle the board and retry"
    )


def prepare_empty_scene(panel):
    panel.set_status("REMOVE BALLS")
    start = time.ticks_ms()
    while time.ticks_diff(time.ticks_ms(), start) < CALIBRATION_COUNTDOWN_MS:
        os.exitpoint()
        img = take_snapshot()
        if img is None:
            continue
        img_np = img.to_numpy_ref()
        transform_frame(img_np)
        remaining = CALIBRATION_COUNTDOWN_MS - time.ticks_diff(
            time.ticks_ms(), start
        )
        seconds = max(1, (remaining + 999) // 1000)
        show_overlay_message("REMOVE BALLS - %ds" % seconds)
        panel.poll()
        time.sleep_ms(20)


def calibrate_background(panel):
    prepare_empty_scene(panel)
    background = None
    frames_seen = 0
    panel.set_status("CALIBRATING")
    print("Calibrating empty background...")

    while frames_seen < CALIBRATION_FRAMES:
        os.exitpoint()
        img = take_snapshot()
        if img is None:
            continue
        img_np = img.to_numpy_ref()
        transform_frame(img_np)
        gray = to_gray(img_np)
        gray = cv2.GaussianBlur(gray, (BLUR_KERNEL, BLUR_KERNEL), 0)

        if background is None:
            background = cv2.addWeighted(gray, 1.0, gray, 0.0, 0.0)
        else:
            background = cv2.addWeighted(
                background, 1.0 - BACKGROUND_UPDATE_ALPHA,
                gray, BACKGROUND_UPDATE_ALPHA, 0.0
            )
        frames_seen += 1
        percent = (frames_seen * 100) // CALIBRATION_FRAMES
        show_overlay_message("CLEAR SCENE - CAL %d%%" % percent)
        panel.poll()
        gc.collect()
        time.sleep_ms(CALIBRATION_FRAME_INTERVAL_MS)

    panel.set_status("RUNNING")
    print("Background calibration complete.")
    return background


def detection_loop(background, panel):
    detector = BallDetector(background)
    tracker = BallTracker()
    frame_count = 0
    fps = 0.0
    fps_frames = 0
    fps_start = time.ticks_ms()
    last_print = fps_start

    while True:
        os.exitpoint()
        action = panel.poll()
        if action == "recalibrate":
            return "recalibrate"

        img = take_snapshot()
        if img is None:
            continue
        img_np = img.to_numpy_ref()
        transform_frame(img_np)
        detections = detector.detect(img_np)
        tracks = tracker.update(detections)

        now = time.ticks_ms()
        fps_frames += 1
        elapsed = time.ticks_diff(now, fps_start)
        if elapsed >= 1000:
            fps = (fps_frames * 1000.0) / elapsed
            fps_frames = 0
            fps_start = now

        draw_results(tracks, len(detections), fps, detector.roi)

        if time.ticks_diff(now, last_print) >= PRINT_INTERVAL_MS:
            result_text = []
            for track in tracks:
                result_text.append(
                    "id=%d,x=%d,y=%d,r=%d" % (
                        track["id"], track["cx"],
                        track["cy"], track["r"]
                    )
                )
            print("count=%d fps=%.1f [%s]" % (
                len(tracks), fps, "; ".join(result_text)
            ))
            last_print = now

        frame_count += 1
        if frame_count % RUN_GC_EVERY_N_FRAMES == 0:
            gc.collect()


def cleanup():
    global sensor
    try:
        if isinstance(sensor, Sensor):
            sensor.stop()
    except Exception as error:
        print("sensor cleanup warning: %s" % error)
    try:
        Display.deinit()
    except Exception as error:
        print("display cleanup warning: %s" % error)
    try:
        MediaManager.deinit()
    except Exception as error:
        print("media cleanup warning: %s" % error)
    try:
        os.exitpoint(os.EXITPOINT_ENABLE_SLEEP)
        time.sleep_ms(50)
    except Exception:
        pass


def main():
    try:
        os.exitpoint(os.EXITPOINT_ENABLE)
        load_settings()
        init_hardware()
        prime_camera()
        init_detection_overlay()
        panel = TouchPanel()
        while True:
            background = calibrate_background(panel)
            detection_loop(background, panel)
    except KeyboardInterrupt:
        print("Stopped by user.")
    except Exception as error:
        # IDE stop arrives as a regular Exception on this firmware.
        if "IDE interrupt" in str(error):
            print("Stopped by IDE.")
        else:
            print("Fatal error: %s" % error)
    finally:
        cleanup()


if __name__ == "__main__":
    main()
