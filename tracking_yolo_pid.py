import time
import cv2
import detect  # Ton module qui charge YOLO
import moteur  # Ton module de contrôle des moteurs

# --- CONFIGURATION DU PID ---
KP = 0.0018  # Légèrement augmenté car YOLO a une latence de calcul un peu plus haute que la couleur
KD = 0.0002  
KI = 0.0000  

LARGEUR_ECRAN = 640
CENTRE_CIBLE_X = LARGEUR_ECRAN // 2  # 320
ZONE_TOLERANCE = 20  # Marge d'erreur en pixels (légèrement plus grande pour éviter les micro-oscillations avec YOLO)

def calculer_pid(erreur, derniere_erreur, somme_erreurs, dt):
    """Calcule la commande de vitesse en fonction de l'erreur en X."""
    somme_erreurs += erreur * dt
    variation_erreur = (erreur - derniere_erreur) / dt if dt > 0 else 0
    commande = (KP * erreur) + (KI * somme_erreurs) + (KD * variation_erreur)
    return commande, somme_erreurs

def asservir_robot_x(vitesse_pivot):
    """Oriente le robot en faisant tourner les roues de manière opposée."""
    vitesse_pivot = max(min(vitesse_pivot, 1.0), -1.0)
    vitesse_absolue = abs(vitesse_pivot)

    # Vitesse minimale pour faire bouger le robot physiquement
    if vitesse_absolue < 0.25:
        vitesse_absolue = 0.25

    if vitesse_pivot > 0:
        # L'objet est à droite -> pivoter à droite
        moteur.controler_moteur_gauche(sens='avant', vitesse=vitesse_absolue)
        moteur.controler_moteur_droit(sens='arriere', vitesse=vitesse_absolue)
    else:
        # L'objet est à gauche -> pivoter à gauche
        moteur.controler_moteur_gauche(sens='arriere', vitesse=vitesse_absolue)
        moteur.controler_moteur_droit(sens='avant', vitesse=vitesse_absolue)

def tracker_objet_yolo_pid(objet_recherche="person"):
    """
    Fonction principale de tracking utilisant YOLOv8 et un PID sur l'axe X.
    objet_recherche: nom en anglais de la classe YOLO (ex: 'person', 'cup', 'chair', 'cell phone')
    """
    # 1. Initialisation de la caméra globale et chargement de YOLO via ton script detect.py
    cam = detect.initialiser_camera()
    modele_yolo = detect.charger_modele_yolo("yolov8n.pt")
    
    # Variables du PID
    derniere_erreur = 0
    somme_erreurs = 0
    dernier_temps = time.time()
    
    # Variables de stabilisation (Condition de sortie : 1 seconde)
    debut_stabilisation = None
    stabilise = False

    print(f"\n🚀 Début du tracking YOLO PID pour l'objet : '{objet_recherche}'")

    try:
        while not stabilise:
            temps_actuel = time.time()
            dt = temps_actuel - dernier_temps
            if dt <= 0:
                dt = 0.05  # YOLO prend un peu plus de temps sur RPi (~15-20 FPS)
            dernier_temps = temps_actuel

            # 2. Capture de l'image et prédiction YOLO
            # Note : J'adapte ici selon l'utilisation standard d'un modèle Ultralytics
            frame = cam.capture_array()
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            
            # Exécution de l'inférence YOLO
            resultats = modele_yolo(frame_bgr, verbose=False)
            
            cible_trouvee = None
            
            # 3. Extraction des coordonnées de l'objet recherché
            for r in resultats:
                for box in r.boxes:
                    # Récupérer le nom de la classe détectée
                    classe_id = int(box.cls[0])
                    nom_classe = modele_yolo.names[classe_id]
                    
                    if nom_classe == objet_recherche:
                        # Récupérer les coordonnées de la boîte [xmin, ymin, xmax, ymax]
                        coords = box.xyxy[0].cpu().numpy()
                        xmin, ymin, xmax, ymax = map(int, coords)
                        
                        # CALCUL DU CENTRE DE L'OBJET EN X
                        centre_x = int(xmin + (xmax - xmin) / 2)
                        centre_y = int(ymin + (ymax - ymin) / 2)
                        
                        cible_trouvee = (centre_x, centre_y, xmin, ymin, xmax, ymax)
                        break # On prend le premier de la liste qui correspond à notre recherche
                if cible_trouvee:
                    break

            # 4. Traitement des données par le PID
            if cible_trouvee:
                x_objet, y_objet, xmin, ymin, xmax, ymax = cible_trouvee
                erreur_x = x_objet - CENTRE_CIBLE_X
                
                print(f"🎯 [{objet_recherche.upper()}] détecté ! X: {x_objet}px | Erreur X: {erreur_x}px")

                # Dessin pour le débug visuel
                cv2.rectangle(frame_bgr, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
                cv2.circle(frame_bgr, (x_objet, y_objet), 5, (0, 0, 255), -1)
                cv2.putText(frame_bgr, f"{objet_recherche} err:{erreur_x}", (xmin, ymin - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                # Condition de stabilisation (Erreur proche de zéro)
                if abs(erreur_x) <= ZONE_TOLERANCE:
                    moteur.stopper()
                    print("⏱️ Cible centrée, vérification de la stabilité...")
                    
                    if debut_stabilisation is None:
                        debut_stabilisation = time.time()
                    elif time.time() - debut_stabilisation >= 1.0:
                        print(f"✅ Robot parfaitement aligné sur '{objet_recherche}' pendant 1s !")
                        stabilise = True
                else:
                    # L'objet bouge, on reset le timer
                    debut_stabilisation = None
                    
                    # Calcul PID et mouvement des roues
                    commande, somme_erreurs = calculer_pid(erreur_x, derniere_erreur, somme_erreurs, dt)
                    asservir_robot_x(commande)
                    derniere_erreur = erreur_x
            else:
                # Si l'objet sort du champ de vision, on stoppe immédiatement pour sécurité
                print(f"⚠️ Recherche de '{objet_recherche}' en cours...")
                moteur.stopper()
                debut_stabilisation = None

            # Affichage écran (si connecté)
            cv2.imshow("YOLO PID Tracking", frame_bgr)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        # Nettoyage à la sortie
        moteur.stopper()
        cam.stop()
        cv2.destroyAllWindows()
        
    print("✨ [STATUT] : Envoi du signal de stabilisation : 'S'")
    return "S"

# --- ZONE DE TEST ---
if __name__ == "__main__":
    # Testons le tracking sur une personne ('person')
    # Tu peux aussi essayer avec 'cup' (tasse), 'chair' (chaise), etc.
    caractere_statut = tracker_objet_yolo_pid(objet_recherche="person")
    print(f"Code retourné au système principal : {caractere_statut}")