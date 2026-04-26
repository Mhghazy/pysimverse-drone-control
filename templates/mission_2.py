from pysimverse import Drone

import time

drone = Drone()
drone.connect()
drone.take_off()

drone.set_speed(100)
drone.move_forward(90)
drone.move_left(230)



drone.move_forward(90)
drone.move_right(230)



drone.take_off()
drone.set_speed(100)

drone.move_forward(90)
drone.move_right(230)


drone.take_off()
drone.set_speed(100)


time.sleep(2)


drone.land()
