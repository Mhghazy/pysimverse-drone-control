from pysimverse import Drone

import time

drone = Drone()
drone.connect()
drone.take_off()

drone.set_speed(120)
drone.move_forward(240)
drone.move_right(250)

time.sleep(2)


drone.land()
