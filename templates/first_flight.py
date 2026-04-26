from pysimverse import Drone

import time

drone = Drone()
drone.connect()

drone.take_off()
time.sleep(2)

# Move forward
drone.move_forward(100)
time.sleep(2)

# Swing left and right
drone.move_left(50)
time.sleep(2)
drone.move_right(100)
time.sleep(2)
drone.move_left(50)
time.sleep(2)

drone.land()