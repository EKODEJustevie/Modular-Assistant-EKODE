import time
import cv2
import color  # Ton module de vision
import moteur # Ton module de contrôle des moteurs

# --- CONFIGURATION DU PID ---
KP = 0.0015  # Gain Proportionnel (ajuste si le robot oscille ou tourne trop lentement)
KD = 0.0002  # Gain Dérivé (amortit les oscillations)
KI = 0.0000  # Gain Intégral (souvent inutile pour un simple pivot, laissé à 0)

LARGEUR_ECRAN = 640
CENTRE_CIBLE_X = LARGEUR_ECRAN // 2  # 320
ZONE_TOLERANCE = 15  # Marge d'erreur en pixels où le robot est considéré comme centré

def calculer_pid(erreur, derniere_erreur, somme_erreurs, dt):
    """Calcule la commande de vitesse en fonction de l'erreur en X."""
    somme_erreurs += erreur * dt
    variation_erreur = (erreur - derniere_erreur) / dt if dt > 0 else 0
    
    # Formule standard du PID
    commande = (KP * erreur) + (KI * somme_erreurs) + (KD * variation_erreur)
    return commande, somme_erreurs

def asservir_robot_x(vitesse_pivot):
    """
    Oriente les roues en fonction de la commande PID.
    Si vitesse_pivot > 0  -> L'objectif est à droite -> Le robot pivote à droite
    Si vitesse_pivot < 0  -> L'objectif est à gauche -> Le robot pivote à gauche
    """
    # On limite la vitesse entre -1.0 et 1.0 pour gpiozero
    vitesse_pivot = max(min(vitesse_pivot, 1.0), -1.0)
    vitesse_absolue = abs(vitesse_pivot)

    # Sécurité : On applique une vitesse minimale pour vaincre le frottement des moteurs
    if vitesse_absolue < 0.25:
        vitesse_absolue = 0.25

    if vitesse_pivot > 0:
        # Tourner à droite : roue gauche avance, roue droite recule (ou s'arrête)
        moteur.controler_moteur_gauche(sens='avant', vitesse=vitesse_absolue)
        moteur.controler_moteur_droit(sens='arriere', vitesse=vitesse_absolue)
    else:
        # Tourner à gauche : roue droite avance, roue gauche recule
        moteur.controler_moteur_gauche(sens='arriere', vitesse=vitesse_absolue)
        moteur.controler_moteur_droit(sens='avant', vitesse=vitesse_absolue)

def tracker_couleur_pid(couleur_cible="vert"):
    """Fonction principale de tracking utilisant le PID sur l'axe X."""
    # 1. Initialisation de la caméra Picamera2 via ton module
    cam = color.initialiser_camera_couleur(largeur=LARGEUR_ECRAN, hauteur=480)
    
    # Variables du PID
    derniere_erreur = 0
    somme_erreurs = 0
    dernier_temps = time.time()
    
    # Variables pour la condition de sortie (1 seconde stabilisé)
    debut_stabilisation = None
    stabilise = False

    print(f"\n🎯 Début du tracking PID pour la couleur : {couleur_cible}")

    try:
        while not stabilise:
            temps_actuel = time.time()
            dt = temps_actuel - - dernier_temps
            if dt <= 0:
                dt = 0.03  # Évite la division par zéro (~30 FPS)
            dernier_temps = temps_actuel

            # 2. Analyse de l'image via ton module color.py
            image_bgr, liste_objets = color.analyser_couleurs(cam, couleur_recherche=couleur_cible)

            if liste_objets:
                # On prend le premier objet détecté (le plus grand ou index 0)
                objet = liste_objets[0]
                x_objet, y_objet = objet["centre"]

                # 3. Calcul de l'erreur par rapport au centre de l'image (320)
                erreur_x = x_objet - CENTRE_CIBLE_X
                
                print(f"Objet détecté à X: {x_objet}px | Erreur X: {erreur_x}px")

                # Vérification si l'objet est dans la zone centrale (proche de zéro)
                if abs(erreur_x) <= ZONE_TOLERANCE:
                    moteur.stopper()
                    print("⏱️ Robot dans la zone cible, vérification de la stabilisation...")
                    
                    if debut_stabilisation is None:
                        debut_stabilisation = time.time()
                    elif time.time() - debut_stabilisation >= 1.0:
                        print("✅ Robot stabilisé au centre pendant 1 seconde !")
                        stabilise = True
                else:
                    # L'objet a bougé, on réinitialise le chronomètre de stabilisation
                    debut_stabilisation = None
                    
                    # 4. Calcul de la commande PID et actionnement des moteurs
                    commande, somme_erreurs = calculer_pid(erreur_x, derniere_erreur, somme_erreurs, dt)
                    asservir_robot_x(commande)
                    derniere_erreur = erreur_x
            else:
                # Si aucun objet n'est visible, on arrête le robot par sécurité
                print(f"⚠️ Aucun objet {couleur_cible} visible...")
                moteur.stopper()
                debut_stabilisation = None

            # Optionnel : Affichage de la fenêtre de Debug OpenCV si tu as un écran
            cv2.imshow("Tracking PID - Debug", image_bgr)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        # Nettoyage à la sortie de la fonction
        moteur.stopper()
        cam.stop()
        cv2.destroyAllWindows()
        
    # Envoi du caractère de stabilisation demandé
    print("✨ [STATUT] : Envoi du signal de stabilisation : 'S'")
    return "S"

# --- ZONE DE TEST ---
if __name__ == "__main__":
    # Lance le tracking sur la couleur "rouge" (tu peux changer par "vert" ou "bleu")
    caractere_statut = tracker_couleur_pid(couleur_cible="rouge")
    print(f"Code retourné au système principal : {caractere_statut}")