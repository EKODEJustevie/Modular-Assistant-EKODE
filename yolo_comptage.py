import cv2
from ultralytics import YOLO

def initialiser_yolo(chemin_modele="yolov8n.pt"):
    """Charge et renvoie le modèle YOLO."""
    print(f"Chargement du modèle YOLO ({chemin_modele})...")
    return YOLO(chemin_modele, task='detect')

def compter_objets_yolo(picam2, modele, cibles=["person", "cell phone"]):
    """
    Capture une image, analyse avec YOLO, et compte les objets spécifiques.
    
    Arguments:
    - picam2 : L'objet caméra Picamera2 initialisé.
    - modele : Le modèle YOLO chargé.
    - cibles : Liste des noms d'objets (en anglais selon YOLO) à compter.
    
    Retourne:
    - Un dictionnaire avec le compte de chaque cible (ex: {'person': 2, 'cell phone': 1})
    - Une liste de dictionnaires avec les détails (centre, taille) de TOUS les objets trouvés.
    """
    frame = picam2.capture_array()
    results = modele(frame, stream=True)
    
    # Initialisation du compteur à 0 pour chaque cible demandée
    compteurs = {cible: 0 for cible in cibles}
    details_objets = []

    for r in results:
        for box in r.boxes:
            # Récupération du nom de l'objet
            class_id = int(box.cls[0])
            nom_objet = modele.names[class_id]
            confiance = float(box.conf[0])
            
            # Calcul des coordonnées et dimensions
            coords = box.xyxy[0].tolist()
            x1, y1, x2, y2 = coords[0], coords[1], coords[2], coords[3]
            centre_x, centre_y = int((x1 + x2) / 2), int((y1 + y2) / 2)
            
            # Stockage des détails de l'objet
            details_objets.append({
                "type": nom_objet,
                "confiance": confiance,
                "centre": (centre_x, centre_y),
                "largeur": int(x2 - x1),
                "hauteur": int(y2 - y1)
            })
            
            # Si l'objet détecté fait partie de nos cibles, on incrémente son compteur
            if nom_objet in compteurs:
                compteurs[nom_objet] += 1
                
    return compteurs, details_objets

# --- TEST LOCAL (Ignoré si importé dans un autre script) ---
if __name__ == "__main__":
    from picamera2 import Picamera2
    
    # Initialisation rapide pour tester
    cam = Picamera2()
    cam.preview_configuration.main.size = (640, 480)
    cam.preview_configuration.main.format = "RGB888"
    cam.start()
    
    mod = initialiser_yolo()
    
    # On teste en cherchant des personnes et des téléphones
    resultats_comptage, _ = compter_objets_yolo(cam, mod, cibles=["person", "cell phone"])
    print(f"Résultats du comptage : {resultats_comptage}")
    
    cam.stop()