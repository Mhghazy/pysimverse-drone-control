from pysimverse import Drone

import time

drone = Drone()
drone.connect()
drone.take_off(takeoff_height=30)

drone.set_speed(400)
drone.move_forward(330)

drone.move_left(200)
#drone.land()
#time.sleep(0.01)
#drone.take_off(takeoff_height=30)



drone.move_backward(160)
drone.move_right(480)




drone.land()






