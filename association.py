import math
import cv2
# Importation des fonctions de tes deux scripts précédents
from CpteP import extraire_details_objets, initialiser_camera, charger_modele_yolo
from color import analyser_couleurs

def calculer_distance(centre1, centre2):
    """Calcule la distance euclidienne entre deux points (x1, y1) et (x2, y2)."""
    return math.sqrt((centre1[0] - centre2[0])**2 + (centre1[1] - centre2[1])**2)

def associer_objets_et_couleurs(picam2, model_yolo, couleur_cible, seuil_proximite=50):
    """
    Analyse la scène avec YOLO et le filtre de couleur, puis associe les objets proches.
    Renvoie :
    - L'image OpenCV annotée avec les fusions.
    - Une liste d'objets fusionnés avec leur nouveau type et leurs coordonnées moyennes.
    """
    # 1. Récupérer les détections YOLO (en utilisant la fonction de CpteP)
    # Note : extraire_details_objets capture une image en interne
    objets_yolo = extraire_details_objets(picam2, model_yolo)
    
    # 2. Récupérer les détections de Couleur (en utilisant la fonction de color)
    # Note : analyser_couleurs capture aussi une image. Pour une parfaite simultanéité sur un vrai robot,
    # on capture généralement une seule image qu'on passe aux deux algorithmes.
    image_bgr, objets_couleur = analyser_couleurs(picam2, couleur_recherche=couleur_cible)

    objets_fusionnes = []
    
    # Listes pour garder une trace de ce qui a déjà été associé
    yolo_associes = set()
    couleur_associees = set()

    # 3. Algorithme de rapprochement par coordonnées (Distance entre les centres)
    for i, obj_yolo in enumerate(objets_yolo):
        centre_yolo = obj_yolo["centre"]
        
        for j, obj_couleur in enumerate(objets_couleur):
            if j in couleur_associees:
                continue
                
            centre_couleur = obj_couleur["centre"]
            
            # Calcul de la distance en pixels entre le centre YOLO et le centre Couleur
            distance = calculer_distance(centre_yolo, centre_couleur)
            
            # Si la distance est inférieure au seuil, on fusionne !
            if distance <= seuil_proximite:
                # Création du nouveau type fusionné (ex: "cell phone rouge")
                nouveau_type = f"{obj_yolo['type']} {obj_couleur['couleur']}"
                
                # Calcul des coordonnées moyennes
                moyen_x = int((centre_yolo[0] + centre_couleur[0]) / 2)
                moyen_y = int((centre_yolo[1] + centre_couleur[1]) / 2)
                
                # Calcul des dimensions moyennes (optionnel mais utile)
                largeur_moyenne = int((obj_yolo["largeur"] + obj_couleur["largeur"]) / 2)
                hauteur_moyenne = int((obj_yolo["hauteur"] + obj_couleur["hauteur"]) / 2)

                objets_fusionnes.append({
                    "nouveau_type": nouveau_type,
                    "centre_moyen": (moyen_x, moyen_y),
                    "largeur": largeur_moyenne,
                    "hauteur": hauteur_moyenne,
                    "confiance_yolo": obj_yolo["confiance"]
                })
                
                # Marquer comme associé pour éviter les doublons
                yolo_associes.add(i)
                couleur_associees.add(j)
                
                # Dessiner l'association sur l'image pour le débug visuel
                cv2.circle(image_bgr, (moyen_x, moyen_y), 8, (255, 0, 255), -1) # Point rose au centre moyen
                cv2.putText(image_bgr, f"FUSION: {nouveau_type}", (moyen_x - 50, moyen_y - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
                break # On passe à l'objet YOLO suivant dès qu'on a trouvé sa couleur

    return image_bgr, objets_fusionnes


# --- BLOC DE TEST PRINCIPAL ---
if __name__ == "__main__":
    # Initialisation de la caméra et de YOLO (réutilisation propre)
    camera = initialiser_camera()
    modele = charger_modele_yolo("yolov8n.pt")
    
    # On choisit la couleur que l'on veut coupler avec YOLO (ex: "rouge", "vert", "bleu")
    couleur_a_traquer = "rouge"
    
    print(f"\n>>> Script d'association démarré [YOLO + Couleur: {couleur_a_traquer}].")
    print(">>> Appuyez sur 'q' pour quitter.")

    try:
        while True:
            # Appel de la fonction d'association (Seuil fixé à 60 pixels de distance max)
            image_rendu, liste_fusions = associer_objets_et_couleurs(
                camera, modele, couleur_cible=couleur_a_traquer, seuil_proximite=60
            )
            
            # Affichage des résultats fusionnés dans le terminal
            if liste_fusions:
                print("\n✨ [OBJET FUSIONNÉ DETECTÉ] ✨")
                for fusion in liste_fusions:
                    print(f" ➔ Type unique : {fusion['nouveau_type'].upper()}")
                    print(f" ➔ Centre calculé (Moyenne) : {fusion['centre_moyen']}")
                    print(f" ➔ Taille estimée : {fusion['largeur']}x{fusion['hauteur']} px")
                    print("-" * 40)
            
            # Affichage de la fenêtre OpenCV
            cv2.imshow("Ekode Willow - Association YOLO & Couleur", image_rendu)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("\nArrêt du script d'association...")
    finally:
        camera.stop()
        cv2.destroyAllWindows()