from gpiozero import Servo
from time import sleep

servo = Servo(5, min_pulse_width=0.5/1000, max_pulse_width=2.5/1000)

def mvtServo(consigne):
    if consigne > 0:
        servo.value -= 1
        sleep(0.1)
    elif consigne < 0: 
        servo.value += 1
        sleep(0.1)
    else: 
        servo.value = servo.value
            
