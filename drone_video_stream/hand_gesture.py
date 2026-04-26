import time
import threading
import cv2
import mediapipe as mp
from pysimverse import Drone

# ─── Drone Setup ─────────────────────────────────────────────────────────────
drone = Drone()
drone.connect()
time.sleep(1)
drone.streamon()

SPEED = 100
is_running = True
is_flying = False

# ─── Shared drone frame (written by drone thread, read by main) ───────────────
_drone_lock = threading.Lock()
_drone_frame = None
_drone_success = False

def _drone_reader():
    global _drone_frame, _drone_success
    while is_running:
        try:
            frame, ok = drone.get_frame()
            with _drone_lock:
                _drone_frame = frame
                _drone_success = ok
        except BaseException:
            pass
        time.sleep(0.005)

threading.Thread(target=_drone_reader, daemon=True).start()

# ─── Mediapipe ────────────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)

# ─── Webcam ───────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

print("\n--- Hand Gesture Drone Controller ---")
print("  FIST (0 fingers)        : Land")
print("  OPEN PALM (4+ fingers)  : TakeOff / Hover")
print("  1 FINGER (Index)        : Yaw L/R  &  Altitude U/D")
print("  2 FINGERS (Peace)       : Forward / Backward")
print("\n  Keyboard: SPACE=Takeoff  X=Land  ESC=Quit\n")


def count_fingers(lm):
    """Count extended fingers (Index, Middle, Ring, Pinky) — ignores thumb."""
    tips = [8, 12, 16, 20]
    return sum(1 for t in tips if lm[t][2] < lm[t - 2][2])


# ─── Exponential smoother ─────────────────────────────────────────────────────
class Smoother:
    def __init__(self, alpha=0.25):
        self.alpha = alpha
        self.val = 0.0
    def update(self, target):
        self.val += self.alpha * (target - self.val)
        return int(self.val)

sm_yv = Smoother()
sm_ud = Smoother()
sm_fb = Smoother()
sm_lr = Smoother()

# ─── Gesture constants ────────────────────────────────────────────────────────
GESTURE_NONE = -1
GESTURE_FIST = 0
GESTURE_ONE  = 1
GESTURE_TWO  = 2
GESTURE_PALM = 4

prev_gesture = GESTURE_NONE
smooth_hx, smooth_hy = 320, 240

# ─── Main Loop ────────────────────────────────────────────────────────────────
while is_running:
    try:
        # --- Webcam frame ----------------------------------------------------
        ok = False
        img = None
        try:
            ok, img = cap.read()
        except BaseException:
            ok = False

        if not ok or img is None:
            time.sleep(0.02)
            continue

        img = cv2.flip(img, 1)
        h, w, _ = img.shape
        cx, cy = w // 2, h // 2

        # Draw crosshair + deadzone guide
        cv2.rectangle(img, (cx-50, cy-50), (cx+50, cy+50), (0, 255, 255), 1)
        cv2.line(img, (cx, 0), (cx, h), (50, 50, 50), 1)
        cv2.line(img, (0, cy), (w, cy), (50, 50, 50), 1)

        # --- Hand detection --------------------------------------------------
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        try:
            results = hands.process(imgRGB)
        except BaseException:
            results = None

        lr_target, fb_target, ud_target, yv_target = 0, 0, 0, 0
        current_gesture = GESTURE_NONE

        multi_lm = getattr(results, 'multi_hand_landmarks', None)
        if results and multi_lm:
            for hand_lm in multi_lm:
                mp_draw.draw_landmarks(img, hand_lm, list(mp_hands.HAND_CONNECTIONS))

                lm = [[i, int(p.x * w), int(p.y * h)]
                      for i, p in enumerate(hand_lm.landmark)]

                fc = count_fingers(lm)
                current_gesture = fc if fc <= 2 else GESTURE_PALM

                # FIST → Land (one-shot on gesture change)
                if current_gesture == GESTURE_FIST:
                    cv2.putText(img, "FIST - LANDING", (20, 55),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                    if prev_gesture != GESTURE_FIST and is_flying:
                        drone.send_rc_control(0, 0, 0, 0)
                        threading.Thread(target=drone.land, daemon=True).start()
                        is_flying = False
                        print("Gesture: Landing!")

                # PALM → TakeOff (one-shot on gesture change)
                elif current_gesture == GESTURE_PALM:
                    cv2.putText(img, "PALM - HOVER / TAKEOFF", (20, 55),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                    if prev_gesture != GESTURE_PALM and not is_flying:
                        threading.Thread(target=drone.take_off, daemon=True).start()
                        is_flying = True
                        print("Gesture: Taking off!")

                # 1 FINGER → Yaw + Altitude virtual joystick
                elif current_gesture == GESTURE_ONE:
                    ix, iy = lm[8][1], lm[8][2]
                    smooth_hx = int(smooth_hx + 0.35 * (ix - smooth_hx))
                    smooth_hy = int(smooth_hy + 0.35 * (iy - smooth_hy))
                    cv2.circle(img, (smooth_hx, smooth_hy), 14, (255, 140, 0), cv2.FILLED)

                    dx = smooth_hx - cx
                    dy = cy - smooth_hy
                    DZ = 50

                    if abs(dx) > DZ:
                        yv_target = int((dx - (DZ if dx > 0 else -DZ)) / (cx - DZ) * SPEED)
                    if abs(dy) > DZ:
                        ud_target = int((dy - (DZ if dy > 0 else -DZ)) / (cy - DZ) * SPEED)

                    cv2.putText(img, f"1F  YAW {yv_target:+d}  UP {ud_target:+d}", (20, 55),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 180, 0), 2)

                # 2 FINGERS → Forward / Backward
                elif current_gesture == GESTURE_TWO:
                    ix, iy = lm[8][1], lm[8][2]
                    smooth_hx = int(smooth_hx + 0.35 * (ix - smooth_hx))
                    smooth_hy = int(smooth_hy + 0.35 * (iy - smooth_hy))
                    cv2.circle(img, (smooth_hx, smooth_hy), 14, (80, 80, 255), cv2.FILLED)

                    dy = cy - smooth_hy
                    DZ = 50
                    if abs(dy) > DZ:
                        fb_target = int((dy - (DZ if dy > 0 else -DZ)) / (cy - DZ) * SPEED)

                    cv2.putText(img, f"2F  FWD {fb_target:+d}", (20, 55),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (120, 120, 255), 2)

                prev_gesture = current_gesture

        else:
            prev_gesture = GESTURE_NONE
            cv2.putText(img, "No Hand", (20, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (100, 100, 100), 2)

        # --- Keyboard fallback -----------------------------------------------
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            is_running = False
            break
        elif key == ord(' ') and not is_flying:
            threading.Thread(target=drone.take_off, daemon=True).start()
            is_flying = True
            print("Keyboard: Taking off!")
        elif key == ord('x') and is_flying:
            drone.send_rc_control(0, 0, 0, 0)
            threading.Thread(target=drone.land, daemon=True).start()
            is_flying = False
            print("Keyboard: Landing!")

        # --- Smooth RC values and send ---------------------------------------
        yv = sm_yv.update(yv_target)
        ud = sm_ud.update(ud_target)
        fb = sm_fb.update(fb_target)
        lr = sm_lr.update(lr_target)

        if is_flying:
            drone.send_rc_control(
                max(-100, min(100, lr)),
                max(-100, min(100, fb)),
                max(-100, min(100, ud)),
                max(-100, min(100, yv)),
            )

        # --- Show windows ----------------------------------------------------
        cv2.imshow("Command Center (Hand Control)", img)

        with _drone_lock:
            frame   = _drone_frame
            success = _drone_success

        if success and frame is not None:
            dh, dw, _ = frame.shape
            cv2.line(frame, (dw//2-12, dh//2), (dw//2+12, dh//2), (0, 255, 0), 2)
            cv2.line(frame, (dw//2, dh//2-12), (dw//2, dh//2+12), (0, 255, 0), 2)
            cv2.imshow("Drone Feed", frame)

    except BaseException:
        # Absorb any leaked ZMQ/mediapipe KeyboardInterrupt so loop never dies
        pass

# ─── Cleanup ─────────────────────────────────────────────────────────────────
is_running = False
if is_flying:
    drone.land()
cap.release()
cv2.destroyAllWindows()
