import time
import cv2
import moteur # Ton module de contrôle des moteurs
from picamera2 import Picamera2
from ultralytics import YOLO

# --- CONFIGURATION DE L'ÉCRAN ---
LARGEUR_ECRAN = 640
HAUTEUR_ECRAN = 480
SURFACE_TOTALE = LARGEUR_ECRAN * HAUTEUR_ECRAN
SEUIL_OCCUPATION = 0.70  # Condition d'arrêt à 70%
SURFACE_CIBLE_PIXELS = SURFACE_TOTALE * SEUIL_OCCUPATION

def initialiser_camera(largeur=LARGEUR_ECRAN, hauteur=HAUTEUR_ECRAN):
    """Initialise la Picamera2 au bon format."""
    print("Initialisation de la caméra pour YOLO...")
    picam2 = Picamera2()
    picam2.preview_configuration.main.size = (largeur, hauteur)
    picam2.preview_configuration.main.format = "RGB888"
    picam2.preview_configuration.align()
    picam2.start()
    return picam2

def tracker_et_foncer_yolo(classe_cible="person"):
    """
    Fait avancer les deux moteurs simultanément vers un objet YOLO (ex: 'person', 'cup', 'bottle').
    Sortie si l'objet occupe >= 70% pendant 2s OU s'il disparaît pendant 10s.
    """
    # 1. Chargement du modèle YOLO (YOLOv8 Nano est idéal pour la RPi 5)
    print("Chargement du modèle YOLOv8...")
    model = YOLO("yolov8n.pt") 
    
    # 2. Initialisation caméra
    cam = initialiser_camera()
    
    # Chronomètres pour les conditions de sortie
    debut_gros_objet = None
    debut_perte_cible = None
    
    termine = False
    VITESSE_AVANCE = 1.0  # Puissance maximale pour garantir le départ synchrone

    print(f"\n🚀 Mode 'Approche Simultanée YOLO' activé pour l'objet : {classe_cible}")

    try:
        while not termine:
            # Capture de la frame (Format RGB natif)
            frame = cam.capture_array()
            # Conversion BGR uniquement si besoin de traitement d'image OpenCV
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            # Exécution de l'inférence YOLO (verbose=False pour ne pas polluer le terminal)
            results = model(frame_bgr, verbose=False)
            
            # Extraction des objets correspondant à notre classe cible
            liste_objets = []
            for r in results:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    nom_classe = model.names[cls_id]
                    
                    if nom_classe == classe_cible:
                        # Coordonnées de la boîte englobante [x1, y1, x2, y2]
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        largeur_obj = x2 - x1
                        hauteur_obj = y2 - y1
                        
                        liste_objets.append({
                            "largeur": largeur_obj,
                            "hauteur": hauteur_obj
                        })

            # --- LOGIQUE DE SUIVI ET DE MOUVEMENT ---
            if liste_objets:
                # On prend le premier objet de cette classe trouvé
                debut_perte_cible = None
                objet = liste_objets[0]
                
                surface_objet = objet["largeur"] * objet["hauteur"]
                pourcentage_occupation = (surface_objet / SURFACE_TOTALE) * 100
                
                print(f"Cible YOLO '{classe_cible}' détectée ! Remplissage : {pourcentage_occupation:.1f}% / 70%")

                # --- CONDITION A : L'OBJET EST ASSEZ PROCHE (>= 70%) ---
                if surface_objet >= SURFACE_CIBLE_PIXELS:
                    moteur.stopper()  # Arrêt instantané
                    
                    if debut_gros_objet is None:
                        print("⏱️ Taille cible atteinte (> 70%). Début du chrono de 2 secondes...")
                        debut_gros_objet = time.time()
                    
                    temps_au_contact = time.time() - debut_gros_objet
                    print(f"⏳ Maintien au contact : {temps_au_contact:.1f}s / 2.0s")
                    
                    if temps_au_contact >= 2.0:
                        print("✅ Objectif YOLO validé ! Fin du programme.")
                        termine = True
                else:
                    # L'objet est encore trop petit : on avance
                    debut_gros_objet = None
                    
                    # APPEL DE TA FONCTION SIMULTANÉE
                    moteur.avancer_simultane(vitesse=VITESSE_AVANCE)

            else:
                # --- CONDITION B : L'OBJET A DISPARU ---
                moteur.stopper()  # Arrêt de sécurité
                debut_gros_objet = None
                
                if debut_perte_cible is None:
                    print(f"⚠️ Cible '{classe_cible}' perdue ! Décompte de 10 secondes...")
                    debut_perte_cible = time.time()
                
                temps_perdu = time.time() - debut_perte_cible
                print(f"❌ En attente de la cible... ({temps_perdu:.1f}s / 10s)")

                if temps_perdu >= 10.0:
                    print("⏱️ Échéance des 10 secondes atteinte. Arrêt et abandon.")
                    termine = True

            # Micro-pause pour le CPU
            time.sleep(0.01)

    except Exception as e:
        print(f"❌ Une erreur est survenue : {e}")

    finally:
        # Sécurité matérielle absolue
        print("\nArrêt propre du système de tracking YOLO...")
        moteur.stopper()
        try:
            cam.stop()
        except:
            pass
        cv2.destroyAllWindows()
        
    print("✨ [ENDING] : Envoi du caractère de fin : 'S'")
    return "S"

if __name__ == "__main__":
    # Lance le suivi YOLO. Tu peux changer "person" par "cup", "bottle", etc.
    # Assure-toi d'avoir installé ultralytics : pip install ultralytics
    tracker_et_foncer_yolo(classe_cible="person")