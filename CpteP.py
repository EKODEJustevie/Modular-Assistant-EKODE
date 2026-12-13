import cv2
from detect import initialiser_camera, charger_modele_yolo

def compter_objets_par_type(objets_detectes, type_recherche):
    """
    Prend en argument la liste des objets détectés et le type d'objet recherché.
    Renvoie le nombre (entier) de cet objet spécifique présent dans la pièce.
    """
    # Liste des traductions courantes pour simplifier la vie de l'utilisateur ou du LLM
    traductions = {
        "personne": "person",
        "personnes": "person",
        "telephone": "cell phone",
        "téléphone": "cell phone",
        "portable": "cell phone"
    }
    
    # Nettoyage et normalisation de l'argument d'entrée
    type_normalise = type_recherche.lower().strip()
    if type_normalise in traductions:
        type_normalise = traductions[type_normalise]

    compteur = 0
    for obj in objets_detectes:
        # CORRECTION ICI : On utilise bien 'type' à la place de 'nom'
        if obj["type"] == type_normalise:
            compteur += 1
            
    return compteur


def extraire_details_objets(picam2, model):
    """
    Capture une image avec YOLO et renvoie chaque objet détecté sous forme de 
    dictionnaire enrichi contenant son type, sa confiance, sa taille et son centre.
    """
    frame = picam2.capture_array()
    results = model(frame, stream=True)
    
    details_objets = []

    for r in results:
        boxes = r.boxes
        for box in boxes:
            # Récupérer les coordonnées de la boîte [x1, y1, x2, y2]
            coords = box.xyxy[0].tolist()
            x1, y1, x2, y2 = coords[0], coords[1], coords[2], coords[3]
            
            # --- CALCULS GÉOMÉTRIQUES ---
            largeur = int(x2 - x1)
            hauteur = int(y2 - y1)
            centre_x = int((x1 + x2) / 2)
            centre_y = int((y1 + y2) / 2)
            
            # Récupérer les métadonnées de la détection
            class_id = int(box.cls[0])
            nom_objet = model.names[class_id]
            confiance = float(box.conf[0])

            # Ajout complet dans notre liste de dictionnaires
            details_objets.append({
                "type": nom_objet,
                "confiance": confiance,
                "centre": (centre_x, centre_y),
                "largeur": largeur,
                "hauteur": hauteur
            })
            
    return details_objets


# --- BLOC DE TEST PRINCIPAL ---
if __name__ == "__main__":
    # Réutilisation des fonctions du fichier detect.py
    camera = initialiser_camera()
    modele = charger_modele_yolo("yolov8n.pt")
    
    print("\n>>> Module de comptage prêt. Appuyez sur 'q' pour quitter.")
    
    try:
        while True:
            # 1. Obtenir les détails complets (Type, Centre, Largeur, Hauteur)
            liste_complete = extraire_details_objets(camera, modele)
            
            # 2. Utilisation de la fonction n°1 : Affichage détaillé
            if liste_complete:
                print("\n================ ANALYSE DE LA PIÈCE ================")
                for item in liste_complete:
                    print(f"[{item['type'].upper()}] :")
                    print(f"  -> Position du Centre : {item['centre']}")
                    print(f"  -> Dimensions : {item['largeur']}px de large x {item['hauteur']}px de haut")
                    print(f"  -> Fiabilité de détection : {item['confiance']:.2f}")
                
                # 3. Utilisation de la fonction n°2 : Exemples de Comptages ciblés
                nb_personnes = compter_objets_par_type(liste_complete, "person")
                nb_telephones = compter_objets_par_type(liste_complete, "cell phone")
                
                print("\n--- RÉSULTATS DES COMPTAGES ---")
                print(f"👤 Nombre de personnes détectées : {nb_personnes}")
                print(f"📱 Nombre de téléphones détectés : {nb_telephones}")
                print("=====================================================")
            else:
                print("Rien n'est détecté dans la pièce actuellement.")

            # Petite pause pour ne pas surcharger le terminal
            import time
            time.sleep(1)

    except KeyboardInterrupt:
        print("\nArrêt du script de comptage...")
    finally:
        camera.stop()