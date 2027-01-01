import cv2
import numpy as np
from picamera2 import Picamera2
from PIDColor import Tracker

# 1. Initialisation de la caméra du Raspberry Pi 5
picam2 = Picamera2()
picam2.preview_configuration.main.size = (640, 480)
picam2.preview_configuration.main.format = "RGB888"
picam2.preview_configuration.align()
picam2.start()

def detection_color(Color_bas, Color_haut, tracking):
    try:
        while True:
            frame = picam2.capture_array()
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            hsv_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

            # Créer le masque pour isoler uniquement les pixels de la couleur choisie
            masque = cv2.inRange(hsv_frame, Color_bas, Color_haut)

            # Nettoyer le masque (éliminer le bruit de fond)
            kernel = np.ones((5, 5), np.uint8)
            masque = cv2.morphologyEx(masque, cv2.MORPH_OPEN, kernel)
            masque = cv2.morphologyEx(masque, cv2.MORPH_CLOSE, kernel)

            # Trouver les contours de l'objet détecté
            contours, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if tracking:
                Tracker()

            else:
                NoTracker()



            # Affichage des fenêtres
            cv2.imshow("Flux Principal (RPi 5)", frame_bgr)
            cv2.imshow("Masque de Couleur", masque)

            # Quitter si on appuie sur la touche 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        # Nettoyer proprement les ressources à la fermeture
        picam2.stop()
        cv2.destroyAllWindows()

# =====================================================================
# EXEMPLE D'UTILISATION
# =====================================================================
if __name__ == "__main__":
    # Définir les seuils ici (Exemple pour le Vert)
    vert_bas = np.array([35, 50, 50], dtype="uint8")
    vert_haut = np.array([85, 255, 255], dtype="uint8")
    
    # Lancement de la fonction avec les paramètres définis
    detection_color(vert_bas, vert_haut)


def NoTracker():
    for contour in contours:
                aire = cv2.contourArea(contour)
                if aire > 500: # Filtrer le bruit
                    
                    # 1. Récupération des coordonnées du rectangle
                    x, y, w, h = cv2.boundingRect(contour)
                    
                    # 2. Calcul du centre de l'objet
                    centre_x = int(x + w / 2)
                    centre_y = int(y + h / 2)
                    
                    # 3. Affichage des coordonnées dans le terminal
                    print(f"Objet détecté -> Coin Sup. Gauche: ({x}, {y}) | Largeur: {w}px, Hauteur: {h}px | Centre: ({centre_x}, {centre_y})")

                    # 4. Dessiner le rectangle autour de l'objet
                    cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    
                    # 5. Dessiner un petit cercle rouge au centre de l'objet
                    cv2.circle(frame_bgr, (centre_x, centre_y), 5, (0, 0, 255), -1)
                    
                    # Écrire les coordonnées directement sur l'image textuellement
                    cv2.putText(frame_bgr, f"X:{centre_x} Y:{centre_y}", (x, y - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
