from pysimverse import Drone

import time

drone = Drone()
drone.connect()
drone.take_off()


left_right = 0 
forward_backward = 50
up_down = 0
yaw = 0


while True:
    drone.send_rc_control(left_right, forward_backward, up_down, yaw)
    time.sleep(0.05)
    

drone.land()
time.sleep(1)