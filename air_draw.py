import cv2
import mediapipe as mp
import numpy as np
import math
import urllib.request, os

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

MODEL_PATH = "hand_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("Downloading hand landmark model...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        MODEL_PATH
    )
    print("Done.")

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.75,
)
detector = HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

canvas = None
stroke_points = []
all_strokes = []

bar_colors = [(255, 100, 180), (0, 255, 255), (0, 255, 0),
              (0, 140, 255),   (255, 220, 0), (255, 255, 255), (0, 0, 0)]
bar_labels  = ["Pink", "Cyan", "Green", "Orange", "Yellow", "White", "Erase"]
current_color = bar_colors[0]
prev_x, prev_y = 0, 0
draw_mode = False

SHAPE_MODES = ["Freehand", "Line", "Circle", "Rectangle", "Triangle", "Arrow"]
shape_mode_idx = 0

def get_px(landmarks, idx, w, h):
    lm = landmarks[idx]
    return int(lm.x * w), int(lm.y * h)

def fingers_up(landmarks):
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    return [1 if landmarks[t].y < landmarks[p].y else 0
            for t, p in zip(tips, pips)]

def detect_shape(pts):
    if len(pts) < 8:
        return "freehand"
    arr = np.array(pts, dtype=np.float32)

    [vx, vy, cx, cy] = cv2.fitLine(arr, cv2.DIST_L2, 0, 0.01, 0.01)
    dists = [abs(vy * (px - cx) - vx * (py - cy)) for px, py in pts]
    if max(dists) < 18:
        return "line"

    start, end = np.array(pts[0]), np.array(pts[-1])
    total_len = sum(np.linalg.norm(np.array(pts[i+1]) - np.array(pts[i]))
                    for i in range(len(pts)-1))
    closed = np.linalg.norm(end - start) < total_len * 0.25

    if not closed:
        return "freehand"

    hull = cv2.convexHull(arr.astype(np.int32))
    area = cv2.contourArea(hull)
    perimeter = cv2.arcLength(hull, True)
    if perimeter == 0:
        return "freehand"

    circularity = 4 * math.pi * area / (perimeter ** 2)
    if circularity > 0.72:
        return "circle"

    approx = cv2.approxPolyDP(hull, 0.04 * perimeter, True)
    corners = len(approx)
    if corners == 3:
        return "triangle"
    if corners == 4:
        return "rectangle"

    return "freehand"

def draw_perfect_shape(layer, pts, color, shape=None):
    if shape is None:
        shape = detect_shape(pts)
    thick = 3

    if shape == "line":
        cv2.line(layer, pts[0], pts[-1], color, thick)
    elif shape == "circle":
        arr = np.array(pts, dtype=np.float32)
        (cx, cy), radius = cv2.minEnclosingCircle(arr)
        cv2.circle(layer, (int(cx), int(cy)), int(radius), color, thick)
    elif shape == "rectangle":
        arr = np.array(pts, dtype=np.float32)
        rect = cv2.minAreaRect(arr)
        box = cv2.boxPoints(rect).astype(np.int32)
        cv2.drawContours(layer, [box], 0, color, thick)
    elif shape == "triangle":
        arr = np.array(pts, dtype=np.float32)
        hull = cv2.convexHull(arr.astype(np.int32))
        perimeter = cv2.arcLength(hull, True)
        approx = cv2.approxPolyDP(hull, 0.04 * perimeter, True)
        if len(approx) >= 3:
            cv2.polylines(layer, [approx], True, color, thick)
    elif shape == "arrow":
        cv2.arrowedLine(layer, pts[0], pts[-1], color, thick, tipLength=0.25)
    else:
        for i in range(1, len(pts)):
            cv2.line(layer, pts[i-1], pts[i], color, thick)

    return shape

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    if canvas is None:
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

    box_w = w // len(bar_colors)
    for i, (c, lbl) in enumerate(zip(bar_colors, bar_labels)):
        cv2.rectangle(frame, (i * box_w, 0), ((i+1)*box_w, 55), c, -1)
        txt_c = (0, 0, 0) if c != (0, 0, 0) else (200, 200, 200)
        cv2.putText(frame, lbl, (i*box_w+6, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, txt_c, 1)

    sm_w = w // len(SHAPE_MODES)
    for i, sm in enumerate(SHAPE_MODES):
        active = (i == shape_mode_idx)
        bg = (60, 60, 60) if not active else (220, 220, 220)
        tc = (220, 220, 220) if not active else (0, 0, 0)
        cv2.rectangle(frame, (i*sm_w, 56), ((i+1)*sm_w, 105), bg, -1)
        cv2.rectangle(frame, (i*sm_w, 56), ((i+1)*sm_w, 105), (100, 100, 100), 1)
        cv2.putText(frame, sm, (i*sm_w+6, 87),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, tc, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_img)

    if result.hand_landmarks:
        landmarks = result.hand_landmarks[0]

        try:
            connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
            for conn in connections:
                x1, y1 = get_px(landmarks, conn.start, w, h)
                x2, y2 = get_px(landmarks, conn.end, w, h)
                cv2.line(frame, (x1, y1), (x2, y2), (150, 150, 150), 1)
        except:
            pass
        for i in range(len(landmarks)):
            cx, cy = get_px(landmarks, i, w, h)
            cv2.circle(frame, (cx, cy), 3, (255, 255, 255), -1)

        fx, fy = get_px(landmarks, 8, w, h)
        state = fingers_up(landmarks)

        if fy < 55:
            zone = fx // box_w
            if zone < len(bar_colors):
                current_color = bar_colors[zone]
            stroke_points.clear()
            prev_x, prev_y = fx, fy

        elif fy < 105:
            zone = fx // sm_w
            if zone < len(SHAPE_MODES):
                shape_mode_idx = zone
            stroke_points.clear()
            prev_x, prev_y = fx, fy

        elif state[0] == 1 and state[1] == 0:
            draw_mode = True
            if prev_x == 0 and prev_y == 0:
                prev_x, prev_y = fx, fy
            stroke_points.append((fx, fy))
            if SHAPE_MODES[shape_mode_idx] == "Freehand":
                if current_color == (0, 0, 0):
                    cv2.circle(canvas, (fx, fy), 18, (0, 0, 0), -1)
                else:
                    cv2.line(canvas, (prev_x, prev_y), (fx, fy), current_color, 3)
            prev_x, prev_y = fx, fy

        elif state[0] == 1 and state[1] == 1:
            if draw_mode and len(stroke_points) > 4:
                forced = None if SHAPE_MODES[shape_mode_idx] == "Freehand" else SHAPE_MODES[shape_mode_idx].lower()
                detected = draw_perfect_shape(canvas, stroke_points, current_color, forced)
                all_strokes.append((list(stroke_points), current_color, detected))
                stroke_points.clear()
            draw_mode = False
            prev_x, prev_y = 0, 0

        else:
            if draw_mode and len(stroke_points) > 4 and SHAPE_MODES[shape_mode_idx] != "Freehand":
                forced = SHAPE_MODES[shape_mode_idx].lower()
                draw_perfect_shape(canvas, stroke_points, current_color, forced)
                stroke_points.clear()
            draw_mode = False
            prev_x, prev_y = 0, 0

        cv2.circle(frame, (fx, fy), 10, current_color, -1)
        cv2.circle(frame, (fx, fy), 10, (255, 255, 255), 1)

    else:
        if draw_mode and len(stroke_points) > 4 and SHAPE_MODES[shape_mode_idx] != "Freehand":
            forced = SHAPE_MODES[shape_mode_idx].lower()
            draw_perfect_shape(canvas, stroke_points, current_color, forced)
            stroke_points.clear()
        draw_mode = False
        prev_x, prev_y = 0, 0

    preview = frame.copy()
    if draw_mode and len(stroke_points) > 3 and SHAPE_MODES[shape_mode_idx] != "Freehand":
        forced = SHAPE_MODES[shape_mode_idx].lower()
        temp = canvas.copy()
        draw_perfect_shape(temp, stroke_points, current_color, forced)
        gray2 = cv2.cvtColor(temp, cv2.COLOR_BGR2GRAY)
        _, mask2 = cv2.threshold(gray2, 20, 255, cv2.THRESH_BINARY)
        mask2_inv = cv2.bitwise_not(mask2)
        bg2 = cv2.bitwise_and(preview, preview, mask=mask2_inv)
        fg2 = cv2.bitwise_and(temp, temp, mask=mask2)
        preview = cv2.add(bg2, fg2)

    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)
    mask_inv = cv2.bitwise_not(mask)
    bg = cv2.bitwise_and(frame, frame, mask=mask_inv)
    fg = cv2.bitwise_and(canvas, canvas, mask=mask)
    preview = cv2.add(bg, fg)

    mode_txt = f"Mode: {SHAPE_MODES[shape_mode_idx]}  |  {'Drawing' if draw_mode else 'Paused'}"
    cv2.putText(preview, mode_txt, (10, h - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    cv2.putText(preview, "Q=quit  C=clear  Z=undo  2fingers=commit shape",
                (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (150, 150, 150), 1)

    cv2.rectangle(preview, (w-60, h-50), (w-10, h-10), current_color, -1)
    cv2.rectangle(preview, (w-60, h-50), (w-10, h-10), (255, 255, 255), 1)

    cv2.imshow("Air Drawing", preview)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        stroke_points.clear()
        all_strokes.clear()
    elif key == ord('z') and all_strokes:
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        all_strokes.pop()
        for pts, col, shp in all_strokes:
            draw_perfect_shape(canvas, pts, col, shp)

cap.release()
cv2.destroyAllWindows()