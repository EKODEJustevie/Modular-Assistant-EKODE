from picamera2 import Picamera2
import cv2
from ultralytics import YOLO

def initialiser_camera(largeur=640, hauteur=480):
    """Initialise la caméra IMX708 avec la bonne configuration."""
    print("Initialisation du module Caméra 3 (IMX708)...")
    picam2 = Picamera2()
    config = picam2.create_preview_configuration(
        main={"size": (largeur, hauteur), "format": "RGB888"}
    )
    picam2.configure(config)
    picam2.start()
    return picam2

def charger_modele_yolo(chemin_modele="yolov8n.pt"):
    """
    Charge le modèle YOLO. 
    Utilise 'yolov8n.pt' par défaut (se télécharge automatiquement).
    Peut être remplacé par le chemin d'un fichier '.onnx'.
    """
    print(f"Chargement du modèle YOLO : {chemin_modele}...")
    return YOLO(chemin_modele, task='detect')

def analyser_scene(picam2, model):
    """
    Capture une image, l'analyse avec YOLO et renvoie :
    1. L'image annotée au format BGR (prête pour OpenCV)
    2. Une liste de dictionnaires avec les infos des objets détectés (nom, centre_x, centre_y)
    """
    frame = picam2.capture_array()
    results = model(frame, stream=True)
    
    objets_detectes = []
    annotated_frame_bgr = None

    for r in results:
        # Récupération de l'image annotée par YOLO
        annotated_frame = r.plot()
        # Conversion RGB -> BGR pour l'affichage correct des couleurs avec OpenCV
        annotated_frame_bgr = cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR)
        
        # Extraction des coordonnées des boîtes de détection
        boxes = r.boxes
        for box in boxes:
            # Coordonnées de la boîte : [x1, y1, x2, y2]
            coords = box.xyxy[0].tolist()
            x1, y1, x2, y2 = coords[0], coords[1], coords[2], coords[3]
            
            # Calcul des coordonnées du centre de l'objet
            centre_x = int((x1 + x2) / 2)
            centre_y = int((y1 + y2) / 2)
            
            # Récupération du nom de la classe (ex: 'person', 'cup'...) et de la confiance
            class_id = int(box.cls[0])
            nom_objet = model.names[class_id]
            confiance = float(box.conf[0])

            # Structuration des données pour le reste du robot
            objets_detectes.append({
                "nom": nom_objet,
                "confiance": confiance,
                "centre": (centre_x, centre_y)
            })
            
    return annotated_frame_bgr, objets_detectes

# --- BLOC DE TEST PRINCIPAL ---
if __name__ == "__main__":
    # 1. Initialisation de la caméra IMX708
    camera = initialiser_camera()
    
    # 2. Chargement du modèle (Téléchargement automatique au premier lancement)
    modele = charger_modele_yolo("yolov8n.pt")
    
    print("\n>>> Analyse démarrée. Appuyez sur 'q' dans la fenêtre vidéo pour quitter.")
    
    try:
        while True:
            # 3. Exécution de la fonction réutilisable d'analyse
            image_visualisation, objets = analyser_scene(camera, modele)
            
            # 4. Affichage des données détectées dans le terminal
            if objets:
                print("\n--- Objets repérés ---")
                for obj in objets:
                    print(f"Type: {obj['nom']} | Centre: {obj['centre']} | Confiance: {obj['confiance']:.2f}")
            
            # 5. Affichage visuel (Fenêtre OpenCV)
            if image_visualisation is not None:
                cv2.imshow("Vision Willow - RPI 5", image_visualisation)
                
            # Quitter si l'utilisateur appuie sur 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    finally:
        print("\nArrêt propre de la caméra et fermeture des fenêtres...")
        camera.stop()
        cv2.destroyAllWindows()