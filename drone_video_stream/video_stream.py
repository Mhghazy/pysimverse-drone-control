"""
video_stream.py
───────────────
Standalone webcam stream using OpenCV + Mediapipe.

Features:
  • Detects BOTH hands simultaneously (Left / Right)
  • Divides the screen into 3 vertical zones:
      ┌──────────┬──────────┬──────────┐
      │   LEFT   │  CENTER  │  RIGHT   │
      │   SAFE   │   DEAD   │  SAFE    │
      │          │   ZONE   │          │
      └──────────┴──────────┴──────────┘
  • CENTER zone is a DEAD ZONE — hands are tracked & displayed but
    NO actions/commands are triggered while a hand is in this area.
  • LEFT / RIGHT zones are ACTIVE — gestures register normally.
  • Finger count (including thumb) is displayed per hand — max 5 per hand.
  • Press  ESC  to quit.
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import threading
from pysimverse import Drone

# ─── Drone Setup ─────────────────────────────────────────────────────────────
drone = Drone()
drone.connect()
time.sleep(1)
drone.streamon()
threading.Thread(target=drone.take_off, daemon=True).start()

_drone_lock = threading.Lock()
_drone_frame = None
_drone_success = False

def _drone_reader():
    global _drone_frame, _drone_success
    while True:
        try:
            frame, ok = drone.get_frame()
            with _drone_lock:
                _drone_frame = frame
                _drone_success = ok
        except BaseException:
            pass
        time.sleep(0.015)  # Cap at ~66 FPS to save CPU

threading.Thread(target=_drone_reader, daemon=True).start()

# ─── Constants ───────────────────────────────────────────────────────────────
ZONE_RATIO   = 1 / 3          # each zone takes 1/3 of the width
ALPHA        = 0.20           # zone overlay transparency (0 = invisible, 1 = solid)

# Zone colours  (BGR)
COL_LEFT     = (50,  200,  50)   # green  – left  active zone
COL_CENTER   = (60,  60,   60)   # dark grey – CENTER dead zone (no actions)
COL_RIGHT    = (200, 50,   50)   # red    – right active zone
COL_DEAD_BADGE = (30, 30, 180)   # deep red badge shown on hand in dead zone

# Zone names
DEAD_ZONE = "CENTER"             # change this string to remap which zone is dead

# Hand-label colours (BGR)
COL_LEFT_HAND  = (0,   230, 100)   # mint green
COL_RIGHT_HAND = (0,   150, 255)   # orange

FONT = cv2.FONT_HERSHEY_SIMPLEX


# ─── Helper: determine which zone a pixel x falls in ─────────────────────────
def get_zone(x: int, width: int) -> str:
    """Return 'LEFT', 'CENTER', or 'RIGHT' based on x position."""
    third = width // 3
    if x < third:
        return "LEFT"
    elif x < 2 * third:
        return "CENTER"
    else:
        return "RIGHT"


# ─── Helper: count extended fingers (ignores thumb) ──────────────────────────
def count_fingers(lm_list, handedness_label: str) -> int:
    """
    Count raised fingers (including thumb) from a list of (id, x, y) tuples.

    Thumb (landmark 4) uses x-axis comparison because it extends sideways:
      - Right hand (mirrored): tip.x < ip.x  → thumb extended
      - Left  hand (mirrored): tip.x > ip.x  → thumb extended
    Fingers 2-5 (index→pinky) use y-axis: tip.y < pip.y → extended.
    """
    # --- Fingers: Index(8), Middle(12), Ring(16), Pinky(20) ---
    tips = [8, 12, 16, 20]
    count = sum(1 for t in tips if lm_list[t][2] < lm_list[t - 2][2])

    # --- Thumb (landmark 4 vs 3, x-axis) ---
    tip_x = lm_list[4][1]
    ip_x  = lm_list[3][1]
    if handedness_label == "Right":
        # After horizontal flip, right-hand thumb extends toward smaller x
        if tip_x < ip_x:
            count += 1
    else:  # Left hand
        # Left-hand thumb extends toward larger x
        if tip_x > ip_x:
            count += 1

    return count


# ─── Helper: draw semi-transparent zone overlays ─────────────────────────────
def draw_zones(frame, w: int, h: int, active_zones: set):
    """
    Draw three vertical zone overlays efficiently using NumPy slicing to avoid
    full image copies and overlapping alpha blends.
    """
    thirds = [0, w // 3, 2 * (w // 3), w]
    zone_names   = ["LEFT", "CENTER", "RIGHT"]
    zone_colours = [COL_LEFT, COL_CENTER, COL_RIGHT]
    zone_labels  = ["◀ LEFT\n  SAFE", "⊘ DEAD\n  ZONE", "RIGHT ▶\n  SAFE"]

    for i, (name, colour, label) in enumerate(zip(zone_names, zone_colours, zone_labels)):
        x1, x2 = thirds[i], thirds[i + 1]
        is_dead = (name == DEAD_ZONE)

        # 1. Fast sliced alpha blending
        alpha = 0.40 if name in active_zones else (0.30 if is_dead else ALPHA)
        roi = frame[:, x1:x2]
        color_rect = np.full_like(roi, colour, dtype=np.uint8)
        cv2.addWeighted(color_rect, alpha, roi, 1 - alpha, 0, roi)

        # 2. Zone border
        if is_dead:
            border_col = (110, 110, 110)
            dash, gap = 18, 10
            for y in range(0, h, dash + gap):
                cv2.line(frame, (x1, y), (x1, min(y + dash, h)), border_col, 2)
                cv2.line(frame, (x2, y), (x2, min(y + dash, h)), border_col, 2)
        else:
            border_col = tuple(min(255, int(c * 1.8)) for c in colour)
            cv2.rectangle(frame, (x1, 0), (x2, h), border_col, 2)

        # 3. Zone label
        if is_dead:
            txt_col = (130, 130, 220) if name in active_zones else (90, 90, 90)
        else:
            txt_col = (255, 255, 255) if name in active_zones else (180, 180, 180)

        for li, part in enumerate(label.split("\n")):
            cv2.putText(frame, part.strip(), (x1 + 10, 45 + li * 30),
                        FONT, 0.75, txt_col, 2, cv2.LINE_AA)


# ─── Helper: draw hand landmarks + HUD ───────────────────────────────────────
def draw_hand(frame, hand_lm, handedness_label: str, w: int, h: int,
              mp_hands, mp_draw, y_offset: int):
    """
    Draw landmarks, wrist zone indicator, finger count, and hand label.
    Returns (zone: str, is_active: bool).
      is_active = False when the hand is in the DEAD_ZONE (center) — caller
      should suppress any drone commands in that case.
    y_offset: vertical position of the HUD text (to avoid overlap).
    """
    is_left = (handedness_label == "Left")

    # Landmark list: (id, pixel_x, pixel_y)
    lm = [(i, int(p.x * w), int(p.y * h)) for i, p in enumerate(hand_lm.landmark)]

    # Wrist position (landmark 0) → determine zone
    wx, wy = lm[0][1], lm[0][2]
    zone      = get_zone(wx, w)
    is_active = (zone != DEAD_ZONE)   # False when hand is in center dead zone

    # ── Visual style: grey out hand when in dead zone ──────────────────────
    if is_active:
        col          = COL_LEFT_HAND if is_left else COL_RIGHT_HAND
        conn_col     = (220, 220, 220)
        wrist_ring   = (255, 255, 255)
    else:
        col          = (90, 90, 90)    # greyed-out skeleton
        conn_col     = (70, 70, 70)
        wrist_ring   = (140, 140, 140)

    # Draw skeleton
    mp_draw.draw_landmarks(frame, hand_lm, mp_hands.HAND_CONNECTIONS,
                           mp_draw.DrawingSpec(color=col, thickness=2, circle_radius=4),
                           mp_draw.DrawingSpec(color=conn_col, thickness=2))

    # Wrist circle
    cv2.circle(frame, (wx, wy), 14, col, cv2.FILLED)
    cv2.circle(frame, (wx, wy), 14, wrist_ring, 2)

    # Zone tag near wrist
    zone_tag = f"{zone} ⊘" if not is_active else zone
    cv2.putText(frame, zone_tag, (wx + 16, wy + 6),
                FONT, 0.6, col, 2, cv2.LINE_AA)

    # DEAD ZONE badge (drawn above wrist)
    if not is_active:
        badge_x, badge_y = wx - 55, wy - 22
        cv2.rectangle(frame, (badge_x - 4, badge_y - 18),
                      (badge_x + 110, badge_y + 6), (20, 20, 20), -1)
        cv2.rectangle(frame, (badge_x - 4, badge_y - 18),
                      (badge_x + 110, badge_y + 6), (80, 80, 200), 1)
        cv2.putText(frame, "⊘ DEAD ZONE", (badge_x, badge_y),
                    FONT, 0.55, (100, 100, 230), 2, cv2.LINE_AA)

    # Finger count (thumb included)
    fingers = count_fingers(lm, handedness_label)

    # HUD bar text
    side       = 'L' if is_left else 'R'
    status_tag = "[DEAD]" if not is_active else "[ACTIVE]"
    label_text = f"{side}-Hand {status_tag} | Zone: {zone} | Fingers: {fingers}"
    text_y = y_offset
    hud_col = (90, 90, 90) if not is_active else col
    # Shadow
    cv2.putText(frame, label_text, (12, text_y + 2),
                FONT, 0.68, (0, 0, 0), 3, cv2.LINE_AA)
    # Foreground
    cv2.putText(frame, label_text, (12, text_y),
                FONT, 0.68, hud_col, 2, cv2.LINE_AA)

    return zone, is_active


# ─── Mediapipe setup ──────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,               # Only 1 hand needed for basic control, reduces processing time
    min_detection_confidence=0.70,
    min_tracking_confidence=0.70,
)

# ─── Webcam ───────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  960)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
cap.set(cv2.CAP_PROP_FPS, 30)

print("\n=== Zone-Based Hand Tracker (Drone Connected) ===")
print("  LEFT   zone → MOVE DRONE LEFT (Strafe)")
print("  CENTER zone → DEAD ZONE (Hover in place)")
print("  RIGHT  zone → MOVE DRONE RIGHT (Strafe)")
print("  X      → Land")
print("  ESC to quit\n")

# ─── Main loop ────────────────────────────────────────────────────────────────
while True:
    ok, frame = cap.read()
    if not ok:
        continue

    frame = cv2.flip(frame, 1)          # mirror so left = left
    h, w, _ = frame.shape

    # --- Hand detection -------------------------------------------------------
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    active_zones: set = set()
    hand_info: list   = []          # list of (handedness_label, hand_lm)

    multi_lm = getattr(results, 'multi_hand_landmarks', None)
    multi_hd = getattr(results, 'multi_handedness', None)
    if multi_lm and multi_hd:
        for hand_lm, handedness in zip(multi_lm, multi_hd):
            label = handedness.classification[0].label   # "Left" or "Right"
            hand_info.append((label, hand_lm))

            # Quick wrist zone for overlay highlight
            wx = int(hand_lm.landmark[0].x * w)
            active_zones.add(get_zone(wx, w))

    # --- Draw zones (before hands so hands render on top) --------------------
    draw_zones(frame, w, h, active_zones)

    # --- Draw hands + HUD ----------------------------------------------------
    # zone_results: list of (zone, is_active) — use is_active to gate commands
    zone_results = []
    hud_y = 110     # start HUD text below zone labels
    for label, hand_lm in hand_info:
        zone, is_active = draw_hand(frame, hand_lm, label, w, h,
                                    mp_hands, mp_draw, hud_y)
        zone_results.append((zone, is_active))
        hud_y += 38

    # ── Control Drone based on Zone ──────────────────────────────────────────
    lr_target = 0
    for (zone, is_active) in zone_results:
        if is_active:
            if zone == "LEFT":
                lr_target = -50
            elif zone == "RIGHT":
                lr_target = 50

    drone.send_rc_control(lr_target, 0, 0, 0)

    # --- Status bar ----------------------------------------------------------
    if not hand_info:
        cv2.putText(frame, "No hands detected", (12, 110),
                    FONT, 0.75, (120, 120, 120), 2, cv2.LINE_AA)

    # On-screen feedback for Drone Commands
    cv2.putText(frame, f"CMD MOVE L/R: {lr_target}", (12, h - 20),
                FONT, 0.8, (0, 255, 0) if lr_target != 0 else (200, 200, 200), 2, cv2.LINE_AA)

    # Divider lines (sharp zone borders on top of everything)
    cv2.line(frame, (w // 3,     0), (w // 3,     h), (255, 255, 255), 1)
    cv2.line(frame, (2 * w // 3, 0), (2 * w // 3, h), (255, 255, 255), 1)

    # Title bar
    cv2.rectangle(frame, (0, 0), (w, 32), (20, 20, 20), -1)
    cv2.putText(frame, "Zone-Based Hand Tracker  |  ESC = quit",
                (10, 22), FONT, 0.65, (200, 200, 200), 1, cv2.LINE_AA)

    # --- Display -------------------------------------------------------------
    cv2.imshow("Hand Zone Tracker", frame)

    with _drone_lock:
        d_frame = _drone_frame
        d_success = _drone_success

    if d_success and d_frame is not None:
        cv2.imshow("Drone Feed", d_frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:   # ESC
        break
    elif key == ord('x'):
        drone.send_rc_control(0, 0, 0, 0)
        threading.Thread(target=drone.land, daemon=True).start()
        print("Landing!")

# ─── Cleanup ─────────────────────────────────────────────────────────────────
drone.land()
cap.release()
cv2.destroyAllWindows()
print("Stream closed.")
