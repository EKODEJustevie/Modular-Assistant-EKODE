from gpiozero import PWMOutputDevice, DigitalOutputDevice
from time import sleep

# Configuration des broches GPIO (GPIO numéros, pas les numéros physiques des broches)
ENA = PWMOutputDevice(12)  # Contrôle de la vitesse (PWM)
IN1 = DigitalOutputDevice(24) # Direction 1
IN2 = DigitalOutputDevice(23) # Direction 2
ENA = PWMOutputDevice(13)  # Contrôle de la vitesse (PWM)
IN3 = DigitalOutputDevice(25) # Direction 1
IN4 = DigitalOutputDevice(26) # Direction 2

def moteur1_avant(vitesse):
    """Fait tourner le moteur vers l'avant à une vitesse donnée (0.0 à 1.0)"""
    IN1.on()
    IN2.off()
    ENA.value = vitesse

def moteur1_arriere(vitesse):
    """Fait tourner le moteur vers l'arrière"""
    IN1.off()
    IN2.on()
    ENA.value = vitesse

def stopper_moteur():
    """Arrête le moteur"""
    IN1.off()
    IN2.off() 
    IN3.off()
    IN4.off()    
    ENA.value = 0

def moteur2_avant(vitesse):
    """Fait tourner le moteur vers l'avant à une vitesse donnée (0.0 à 1.0)"""
    IN3.on()
    IN4.off()
    ENA.value = vitesse

def moteur2_arriere(vitesse):
    """Fait tourner le moteur vers l'arrière"""
    IN3.off()
    IN4.on()
    ENA.value = vitesse


def mvtMotor(consigne):
    if consigne > 0:
        moteur1_avant(0.5)
        moteur2_arriere(0.5)
    elif consigne < 0: 
        moteur2_avant(0.5)
        moteur1_arriere(0.5)
    else: 
        stopper_moteur()
            