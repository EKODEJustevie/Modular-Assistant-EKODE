import cv2
from ultralytics import YOLO

# 1. Chargement du modèle pré-entraîné COCO (80 objets)
# Au premier lancement, Internet est requis : YOLO va télécharger automatiquement le fichier 'yolov8n.pt'
print("[VISION] Chargement du modèle YOLOv8 Nano (80 classes)...")
model = YOLO("yolov8n.pt")

# 2. Initialisation de la caméra du Raspberry Pi (0 pour la webcam USB par défaut)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("[ERREUR] Impossible d'ouvrir la caméra.")
    exit()

print("\n>>> Module de vision activé. Appuyez sur 'q' dans la fenêtre pour quitter. <<<\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 3. Exécution de la détection YOLO sur l'image de la caméra
    # persist=True aide à suivre le même objet d'une frame à l'autre (Object Tracking)
    results = model.track(frame, persist=True, verbose=False)

    # 4. Extraction des informations et de la CLASSE de l'objet
    for result in results:
        boxes = result.boxes
        for box in boxes:
            # Récupération des coordonnées de la boîte englobante
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            # Récupération du score de confiance (ex: 0.85 pour 85%)
            confidence = float(box.conf[0])
            
            # --- LA CLÉ DE VOTRE QUESTION : RÉCUPÉRER LA CLASSE ---
            class_id = int(box.cls[0])          # ID numérique de la classe (ex: 0)
            class_name = model.names[class_id]  # Nom textuel de la classe (ex: 'person', 'chair')

            # Seuil de filtrage : on n'agit que si YOLO est sûr à plus de 50%
            if confidence > 0.5:
                print(f"[DETECT] Type: {class_name.upper()} | Confiance: {confidence:.2f} | Positions: X1={x1} Y1={y1}")

                # =============================================================
                # ICI : ZONE D'AIDE À LA DÉCISION POUR VOTRE ARCHITECTURE
                # =============================================================
                # Vous pouvez envoyer 'class_name' à votre dictionnaire d'actions
                # Exemple : 
                # if class_name == "person":
                #     await tts_queue.put("Bonjour humain, je m'arrête.")
                #     await movement_queue.put("stop")
                # =============================================================

                # Dessiner la boîte et le nom de l'objet sur l'image pour le retour visuel
                label = f"{class_name} {confidence:.2f}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Affichage de la caméra à l'écran (si vous êtes sur le bureau graphique du Pi)
    cv2.imshow("Vision Robot - YOLOv8", frame)

    # Quitter si on appuie sur la touche 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Nettoyage
cap.release()
cv2.destroyAllWindows()

# Au lieu de yolov8n.pt, utilisez la version Objects365 :
#model = YOLO("yolov8n-o365.pt")