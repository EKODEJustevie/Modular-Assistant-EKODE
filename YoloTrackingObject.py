import cv2
from ultralytics import YOLO

# 1. Chargement du modèle (ici le modèle standard, mais fonctionne aussi avec yolov8n-o365.pt)
print("[VISION] Initialisation du Tracker YOLOv8...")
model = YOLO("yolov8n.pt")

# Liste pour mémoriser les objets déjà traités par le robot pendant cette session
objets_deja_traites = set()

cap = cv2.VideoCapture(0)

print("\n>>> Tracking activé. Regardez la console pour voir les ID uniques ! <<<\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 2. Utilisation de .track() au lieu de .predict() ou .predict()
    # tracker="bytetrack.yaml" est souvent plus fluide sur Raspberry Pi
    results = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)

    for result in results:
        boxes = result.boxes
        
        # On vérifie si YOLO a réussi à attribuer des ID de tracking sur cette frame
        if boxes.id is not None:
            # Récupération des données converties en listes Python
            track_ids = boxes.id.int().tolist()
            class_ids = boxes.cls.int().tolist()
            confidences = boxes.conf.tolist()
            xyxy_boxes = boxes.xyxy.int().tolist()

            # Boucle sur chaque objet détecté et suivi
            for box, track_id, class_id, conf in zip(xyxy_boxes, track_ids, class_ids, confidences):
                
                if conf > 0.5:  # Seuil de confiance
                    class_name = model.names[class_id]
                    x1, y1, x2, y2 = box

                    # --- GESTION DE L'UNICITÉ POUR LE ROBOT ---
                    # On crée une clé unique combinant le type et son ID (ex: "book_1")
                    object_key = f"{class_name}_{track_id}"

                    if object_key not in objets_deja_traites:
                        print(f"[NOUVEAU] {class_name.upper()} détecté avec l'ID #{track_id} !")
                        
                        # =======================================================
                        # ICI : ENVOI UNIQUE A VOTRE ARCHITECTURE / GEMINI
                        # =======================================================
                        # Vous envoyez l'ordre une seule fois.
                        # Exemple : tts_queue.put(f"Je vois un {class_name}")
                        # =======================================================
                        
                        # On l'ajoute au set pour ne plus répéter l'action au prochain frame
                        objets_deja_traites.add(object_key)
                    else:
                        # L'objet est toujours là, on suit simplement sa position sans spammer le robot
                        print(f"[SUIVI] {class_name.upper()} #{track_id} est en position X:{x1} Y:{y1}", end="\r")

                    # Dessiner l'ID de tracking sur l'écran
                    label = f"{class_name} #{track_id} ({conf:.2f})"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    cv2.imshow("YOLOv8 Object Tracking", frame)
    
    # Réinitialiser la mémoire des objets si on appuie sur 'r'
    key = cv2.waitKey(1) & 0xFF
    if key == ord('r'):
        objets_deja_traites.clear()
        print("\n[VISION] Mémoire des objets réinitialisée.\n")
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()