import time
import cv2
from pysimverse import Drone

drone = Drone()
drone.connect()
time.sleep(1)
drone.streamon()

print("\n--- NEW Drone Control Instructions ---")
print("Flight Translation:")
print(" W / S : Move Forward / Backward")
print(" A / D : Move Left / Right")
print(" Q / E : Move Up / Down (Throttle / Height)")
print(" SPACE : Take off (Hold/Press)")
print(" X     : Land (Hold/Press)")
print(" ESC   : Quit Simulation")
print(" Z / P : Take Snapshot")
print("\nMouse (Aim & Look - Standard FPS Style):")
print(" Move Mouse Left / Right : Rotate Left / Right (Yaw)")
print(" Move Mouse Up / Down    : Hover Up / Down (Altitude)")
print("--------------------------------------\n")

speed = 100
is_running = True
is_flying = False
snapshot_msg_time = 0

# Variables to track mouse movement (delta)
mouse_x, mouse_y = 320, 240
prev_mouse_x, prev_mouse_y = 320, 240

def mouse_callback(event, x, y, flags, param):
    global mouse_x, mouse_y
    if event == cv2.EVENT_MOUSEMOVE:
        mouse_x = x
        mouse_y = y

cv2.namedWindow('Drone feed')
cv2.setMouseCallback('Drone feed', mouse_callback)

while is_running:
    frame, is_success = drone.get_frame()
    
    # Calculate mouse movement since last frame (Delta)
    # This prevents the drone from spinning uncontrollably when the mouse stops!
    diff_x = mouse_x - prev_mouse_x
    diff_y = prev_mouse_y - mouse_y  # Inverted so moving mouse Up rotates view Up
    
    prev_mouse_x = mouse_x
    prev_mouse_y = mouse_y
    
    if is_success:
        assert frame is not None
        h, w, _ = frame.shape
        center_x, center_y = w // 2, h // 2
        # Draw a static crosshair exactly in the center to help aiming
        cv2.line(frame, (center_x - 10, center_y), (center_x + 10, center_y), (0, 255, 0), 2)
        cv2.line(frame, (center_x, center_y - 10), (center_x, center_y + 10), (0, 255, 0), 2)
        # On-screen feedback for snapshot
        if time.time() - snapshot_msg_time < 2:
            cv2.putText(frame, "Snapshot Saved!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            
        cv2.imshow("Drone feed", frame)
    
    key = cv2.waitKey(1) & 0xFF
    
    # Takeoff and Land bindings
    if key == ord(' '):  # SPACE
        if not is_flying:
            print("Taking off...")
            drone.take_off()
            is_flying = True
    elif key == ord('x'):  # X
        if is_flying:
            print("Landing...")
            drone.land()
            is_flying = False
            
    # Utilities
    if key == 27:  # ESC key
        print("Quitting...")
        is_running = False
        break
    elif key in [ord('z'), ord('Z'), ord('p'), ord('P')]:
        if is_success:
            import os
            assert frame is not None
            filepath = os.path.abspath("snapshot.jpg")
            success = cv2.imwrite(filepath, frame)
            if success:
                print("\n==================================")
                print(f"SNAPSHOT SAVED AT:\n{filepath}")
                print("==================================\n")
                snapshot_msg_time = time.time()
            else:
                print("\nError: OpenCV failed to write the image file!")
        else:
            print("Failed to save snapshot: no video frame!")

    # Movement Commands
    lr, fb, ud = 0, 0, 0
    if is_flying:
        if key == ord('w'):
            fb = speed
        elif key == ord('s'):
            fb = -speed
        elif key == ord('a'):
            lr = -speed
        elif key == ord('d'):
            lr = speed
        elif key == ord('q'):
            ud = speed
        elif key == ord('e'):
            ud = -speed

    # Mouse Rotation (Velocity)
    sensitivity = 4
    yv = int(diff_x * sensitivity)
    cam_v = int(diff_y * sensitivity)
    
    # Map mouse Y to Hover Up/Down
    if diff_y != 0:
        ud = int(diff_y * sensitivity)

    # Clamp values to valid RC ranges (-100 to 100)
    lr = max(-100, min(100, lr))
    fb = max(-100, min(100, fb))
    ud = max(-100, min(100, ud))
    yv = max(-100, min(100, yv))
    
    # Apply controls to drone
    if is_flying:
        drone.send_rc_control(lr, fb, ud, yv, cam_v)

if is_flying:
    drone.land()
cv2.destroyAllWindows()
