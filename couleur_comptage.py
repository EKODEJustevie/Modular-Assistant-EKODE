import cv2
import numpy as np

def obtenir_seuils_hsv(couleur):
    """Renvoie les limites basse et haute HSV pour OpenCV selon la couleur."""
    couleur = couleur.lower().strip()
    seuils = {
        "vert": (np.array([35, 50, 50], dtype="uint8"), np.array([85, 255, 255], dtype="uint8")),
        "bleu": (np.array([90, 50, 50], dtype="uint8"), np.array([130, 255, 255], dtype="uint8")),
        "rouge": (np.array([0, 70, 50], dtype="uint8"), np.array([10, 255, 255], dtype="uint8")) 
    }
    return seuils.get(couleur, seuils["vert"])

def compter_objets_couleur(picam2, couleur_recherche="vert", aire_minimale=500):
    """
    Capture une image, isole la couleur et renvoie le nombre d'objets détectés.
    
    Arguments:
    - picam2 : L'objet caméra Picamera2 initialisé.
    - couleur_recherche : "vert", "bleu" ou "rouge".
    - aire_minimale : Taille en pixels pour filtrer le bruit.
    
    Retourne:
    - Le nombre (entier) d'objets de cette couleur trouvés.
    - Une liste de dictionnaires avec les détails (centre, dimensions).
    """
    # Capture et conversion des espaces colorimétriques
    frame = picam2.capture_array()
    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    hsv_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    # Application du masque
    bas, haut = obtenir_seuils_hsv(couleur_recherche)
    masque = cv2.inRange(hsv_frame, bas, haut)

    # Nettoyage morphologique
    kernel = np.ones((5, 5), np.uint8)
    masque = cv2.morphologyEx(masque, cv2.MORPH_OPEN, kernel)
    masque = cv2.morphologyEx(masque, cv2.MORPH_CLOSE, kernel)

    # Recherche des contours
    contours, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    objets_detectes = []
    
    for contour in contours:
        if cv2.contourArea(contour) > aire_minimale:
            x, y, w, h = cv2.boundingRect(contour)
            objets_detectes.append({
                "couleur": couleur_recherche,
                "centre": (int(x + (w / 2)), int(y + (h / 2))),
                "largeur": int(w),
                "hauteur": int(h)
            })
            
    # Le nombre d'objets est simplement la taille de notre liste filtrée
    nombre_objets = len(objets_detectes)
            
    return nombre_objets, objets_detectes

# --- TEST LOCAL (Ignoré si importé dans un autre script) ---
if __name__ == "__main__":
    from picamera2 import Picamera2
    
    # Initialisation rapide pour tester
    cam = Picamera2()
    cam.preview_configuration.main.size = (640, 480)
    cam.preview_configuration.main.format = "RGB888"
    cam.start()
    
    couleur = "rouge"
    nombre, details = compter_objets_couleur(cam, couleur_recherche=couleur)
    
    print(f"J'ai trouvé {nombre} objet(s) de couleur {couleur}.")
    
    cam.stop()