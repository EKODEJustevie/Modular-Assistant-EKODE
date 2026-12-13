import time
import cv2
import color  # Ton module de vision
import moteur # Ton module de contrôle des moteurs modifié

# --- CONFIGURATION DE L'ÉCRAN ---
LARGEUR_ECRAN = 640
HAUTEUR_ECRAN = 480
SURFACE_TOTALE = LARGEUR_ECRAN * HAUTEUR_ECRAN
SEUIL_OCCUPATION = 0.70  # 70% d'occupation de l'écran
SURFACE_CIBLE_PIXELS = SURFACE_TOTALE * SEUIL_OCCUPATION

def tracker_et_foncer(couleur_cible="vert"):
    """
    Fait avancer les deux moteurs de façon simultanée vers la cible en utilisant avancer_simultane.
    Sortie si la cible occupe >= 70% pendant 2s OU si elle est perdue pendant 10s.
    """
    # Initialisation de la caméra via picamera2 (une seule fois avant la boucle)
    cam = color.initialiser_camera_couleur(largeur=LARGEUR_ECRAN, hauteur=HAUTEUR_ECRAN)
    
    # Chronomètres pour les conditions temporelles de sortie
    debut_gros_objet = None
    debut_perte_cible = None
    
    termine = False
    
    # Vitesse réglée à 1.0 (100%) pour assurer la poussée simultanée maximale des deux moteurs
    VITESSE_AVANCE = 1.0  

    print(f"\n🚀 Mode 'Approche simultanée' activé pour la couleur : {couleur_cible}")

    try:
        while not termine:
            # Capture et analyse de l'image (OpenCV)
            image_bgr, liste_objets = color.analyser_couleurs(cam, couleur_recherche=couleur_cible)

            if liste_objets:
                # La cible est vue : on réinitialise immédiatement le chrono de perte
                debut_perte_cible = None
                
                objet = liste_objets[0]
                surface_objet = objet["largeur"] * objet["hauteur"]
                pourcentage_occupation = (surface_objet / SURFACE_TOTALE) * 100
                
                print(f"Cible détectée ! Remplissage : {pourcentage_occupation:.1f}% / 70%")

                # --- CONDITION A : L'OBJET EST ASSEZ PROCHE (>= 70%) ---
                if surface_objet >= SURFACE_CIBLE_PIXELS:
                    moteur.stopper()  # On coupe instantanément les deux moteurs
                    
                    if debut_gros_objet is None:
                        print("⏱️ Taille cible atteinte (> 70%). Début du chrono de 2 secondes...")
                        debut_gros_objet = time.time()
                    
                    # Calcul précis du temps écoulé au contact
                    temps_au_contact = time.time() - debut_gros_objet
                    print(f"⏳ Temps de maintien au contact : {temps_au_contact:.1f}s / 2.0s")
                    
                    if temps_au_contact >= 1.0:
                        print("✅ Cible validée ! Le robot est resté稳定 au contact pendant 2 secondes.")
                        termine = True
                else:
                    # L'objet est encore trop petit : on réinitialise le chrono de proximité
                    debut_gros_objet = None
                    
                    # --- MODIFICATION ICI : UTILISATION DE TON NOUVEL APPEL SIMULTANÉ ---
                    moteur.avancer_simultane(vitesse=VITESSE_AVANCE)

            else:
                # --- CIBLE INVISIBLE : ARRÊT DE SÉCURITÉ ---
                moteur.stopper()
                debut_gros_objet = None
                
                if debut_perte_cible is None:
                    print("⚠️ Cible perdue de vue ! Lancement du décompte de 10 secondes...")
                    debut_perte_cible = time.time()
                
                temps_perdu = time.time() - debut_perte_cible
                print(f"❌ En attente de la cible... ({temps_perdu:.1f}s / 10s)")

                # --- CONDITION B : ABSENCE DEPUIS PLUS DE 10 SECONDES ---
                if temps_perdu >= 10.0:
                    print("⏱️ Cible introuvable depuis 10 secondes. Arrêt et abandon du programme.")
                    termine = True

            # Micro-pause de 10ms pour laisser respirer le processeur de la Pi 5
            time.sleep(0.01)

    except Exception as e:
        print(f"❌ Une erreur système est survenue dans la boucle : {e}")

    finally:
        # Sécurité matérielle absolue lors de la coupure (Ctrl+C ou fin de script)
        print("\nFermeture propre du système de tracking...")
        moteur.stopper()
        try:
            cam.stop()
        except:
            pass
        cv2.destroyAllWindows()
        
    print("✨ [ENDING] : Envoi du caractère de fin : 'S'")
    return "S"

if __name__ == "__main__":
    tracker_et_foncer(couleur_cible="vert")