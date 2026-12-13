from gpiozero import Servo
from time import sleep

servo = Servo(6, min_pulse_width=0.5/1000, max_pulse_width=2.5/1000)

print("Début du test du servomoteur (Ctrl+C pour arrêter)...")
def mvtPele(position):
    if position == 0:
        servo.mid()
    elif position < 0:
        servo.max()
    else:
        servo.min()
    