from pysimverse import Drone

import time
import cv2

drone = Drone()
drone.connect()
time.sleep(1)
drone.streamon()
drone.take_off()


while True:
    frame, is_success = drone.get_frame()

    if is_success:
        assert frame is not None
        cv2.imshow("Drone feed", frame)
    
    # Check for key presses
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):  # Press 'q' to exit
        break
    elif key == ord('s'):  # Press 's' to save image
        if is_success:
            assert frame is not None
            cv2.imwrite("captured_image.jpg", frame)
            print("Image saved as 'captured_image.jpg'")

drone.land()


