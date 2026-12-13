import cv2
import numpy as np
from picamera2 import Picamera2

def initialiser_camera_couleur(largeur=640, hauteur=480):
    """Initialise la caméra si elle n'est pas déjà lancée dans le script principal."""
    print("Initialisation de la caméra pour la détection de couleur...")
    picam2 = Picamera2()
    picam2.preview_configuration.main.size = (largeur, hauteur)
    picam2.preview_configuration.main.format = "RGB888"
    picam2.preview_configuration.align()
    picam2.start()
    return picam2

def obtenir_seuils_hsv(couleur):
    """Renvoie les limites basse et haute HSV selon la couleur demandée."""
    couleur = couleur.lower().strip()
    
    # Dictionnaire des couleurs (Hue, Saturation, Value)
    # OpenCV : H [0-179], S [0-255], V [0-255]
    seuils = {
        "vert": (np.array([35, 50, 50], dtype="uint8"), np.array([85, 255, 255], dtype="uint8")),
        "bleu": (np.array([90, 50, 50], dtype="uint8"), np.array([130, 255, 255], dtype="uint8")),
        # Le rouge chevauchant le 0 et le 170, on prend une plage standard simplifiée
        "rouge": (np.array([0, 70, 50], dtype="uint8"), np.array([10, 255, 255], dtype="uint8")) 
    }
    
    # Par défaut, si la couleur n'est pas connue, on cherche du vert
    return seuils.get(couleur, seuils["vert"])

def analyser_couleurs(picam2, couleur_recherche="vert", aire_minimale=500):
    """
    Capture une image, isole la couleur demandée et renvoie :
    1. L'image brute convertie en BGR pour l'affichage OpenCV.
    2. Une liste de dictionnaires contenant l'index, le centre, la largeur et la hauteur.
    """
    # Capturer l'image (Format RGB natif de Picamera2)
    frame = picam2.capture_array()
    
    # Convertir en BGR pour OpenCV
    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    # Convertir en espace HSV pour faciliter la détection de couleur
    hsv_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    # Récupérer les seuils et appliquer le masque
    bas, haut = obtenir_seuils_hsv(couleur_recherche)
    masque = cv2.inRange(hsv_frame, bas, haut)

    # Nettoyage morphologique du bruit de fond
    kernel = np.ones((5, 5), np.uint8)
    masque = cv2.morphologyEx(masque, cv2.MORPH_OPEN, kernel)
    masque = cv2.morphologyEx(masque, cv2.MORPH_CLOSE, kernel)

    # Trouver les contours des formes de cette couleur
    contours, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    objets_couleur_detectes = []
    index_objet = 0

    for contour in contours:
        aire = cv2.contourArea(contour)
        if aire > aire_minimale: # Supprime les faux positifs trop petits
            
            # Récupérer la boîte englobante OpenCV
            x, y, w, h = cv2.boundingRect(contour)
            
            # --- CALCULS DEMANDÉS ---
            largeur = int(w)
            hauteur = int(h)
            centre_x = int(x + (w / 2))
            centre_y = int(y + (h / 2))
            
            # Stockage des données structurées avec l'index demandé
            objets_couleur_detectes.append({
                "index": index_objet,
                "couleur": couleur_recherche,
                "centre": (centre_x, centre_y),
                "largeur": largeur,
                "hauteur": hauteur
            })
            
            # Optionnel : Dessiner les informations sur le flux vidéo (pour debug visuel)
            cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.circle(frame_bgr, (centre_x, centre_y), 5, (0, 0, 255), -1)
            cv2.putText(frame_bgr, f"ID:{index_objet} {couleur_recherche}", (x, y - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            index_objet += 1 # Incrémentation de l'index pour le prochain objet trouvé
            
    return frame_bgr, objets_couleur_detectes


# --- BLOC DE TEST DE FONCTIONNEMENT ---
if __name__ == "__main__":
    # Initialisation locale de la caméra
    camera = initialiser_camera_couleur()
    
    # Choix de la couleur à tester en argument (ex: "vert", "bleu", "rouge")
    couleur_cible = "vert"
    
    print(f"\n>>> Détection de la couleur '{couleur_cible}' démarrée. Appuyez sur 'q' pour quitter.")
    
    try:
        while True:
            # Appel de notre fonction réutilisable
            image_bgr, liste_objets = analyser_couleurs(camera, couleur_recherche=couleur_cible)
            
            # Affichage des coordonnées dans le terminal
            if liste_objets:
                print(f"\n📢 [{len(liste_objets)} OBJET(S) TROUVÉ(S)]")
                for obj in liste_objets:
                    print(f" └─> Index: {obj['index']} | Centre: {obj['centre']} | Largeur: {obj['largeur']}px | Hauteur: {obj['hauteur']}px")
            else:
                print(f"Aucun objet {couleur_cible} en vue...")

            # Affichage visuel à l'écran
            cv2.imshow("Flux Principal (RPi 5)", image_bgr)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    finally:
        camera.stop()
        cv2.destroyAllWindows()