import time
from servomotor import mvtServo
LARGEUR_IMAGE = 640
HAUTEUR_IMAGE = 480
CENTRE_IMAGE_X = int(LARGEUR_IMAGE / 2) 



class PID:
    def __init__(self, kp, ki, kd, limite_output=None):
        self.kp = kp  # Gain Proportionnel
        self.ki = ki  # Gain Intégral
        self.kd = kd  # Gain Dérivé
        self.limite_output = limite_output # Limite max des moteurs (ex: 100 pour 100% PWM)
        
        self.erreur_precedente = 0
        self.somme_erreurs = 0
        self.temps_precedent = time.time()

    def calculer(self, consigne, valeur_actuelle):
        temps_actuel = time.time()
        dt = temps_actuel - self.temps_precedent
        
        # Éviter la division par zéro si la fonction est appelée trop vite
        if dt <= 0:
            dt = 0.001
            
        # 1. Calcul de l'erreur
        erreur = consigne - valeur_actuelle
        
        # 2. Terme Proportionnel
        P = self.kp * erreur
        
        # 3. Terme Intégral
        self.somme_erreurs += erreur * dt
        I = self.ki * self.somme_erreurs
        
        # 4. Terme Dérivé
        derivee = (erreur - self.erreur_precedente) / dt
        D = self.kd * derivee
        
        # 5. Calcul de la commande globale
        commande = P + I + D
        
        # Sauvegarde pour le prochain cycle
        self.erreur_precedente = erreur
        self.temps_precedent = temps_actuel
        
        # Saturation de la commande si nécessaire
        if self.limite_output:
            commande = max(min(commande, self.limite_output), -self.limite_output)
            
        return commande

    def reset(self):
        """À appeler si l'objet est perdu pour éviter que l'intégrale s'emballe"""
        self.erreur_precedente = 0
        self.somme_erreurs = 0


pid_x = PID(kp=0.2, ki=0.01, kd=0.05, limite_output=100)



objet_trouve = False
for contour in contours:
    aire = cv2.contourArea(contour)
    if aire > 500:
        x, y, w, h = cv2.boundingRect(contour)
        centre_x = int(x + w / 2)
        objet_trouve = True
            
        commande_x = pid_x.calculer(consigne=CENTRE_IMAGE_X, valeur_actuelle=centre_x)
            
        print(f"Objet en X: {centre_x} | Erreur X: {CENTRE_IMAGE_X - centre_x} | Commande Moteur X: {commande_x:.2f}")          
        break 

if not objet_trouve:
    pid_x.reset() # Évite l'effet cumulatif de l'intégrale quand l'objet disparaît
