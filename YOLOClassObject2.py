import cv2
from ultralytics import YOLOWorld

# 1. Chargement du modèle YOLO-World (version nano pour le Pi 5)
print("[VISION] Chargement du modèle à vocabulaire ouvert...")
model = YOLOWorld("yolov8n-worldv2.pt")

# 2. DEFINISSEZ VOTRE DICTIONNAIRE SUR-MESURE ICI !
# Vous pouvez écrire exactement ce que vous cherchez (en anglais de préférence pour une meilleure précision)
my_custom_classes = ["box", "bag", "book", "bottle", "key", "wallet"]
model.set_classes(my_custom_classes)

# À partir d'ici, le modèle ne cherchera PLUS QUE vos objets personnalisés
print(f"[VISION] Le robot cherche maintenant uniquement : {my_custom_classes}")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.predict(frame, conf=0.3, verbose=False)

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confidence = float(box.conf[0])
            class_id = int(box.cls[0])
            
            # Récupère le nom depuis VOTRE liste personnalisée
            class_name = my_custom_classes[class_id] 

            # Affichage console
            print(f"[TROUVÉ] {class_name.upper()} ({confidence:.2f})")

            # Dessin sur l'image
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(frame, f"{class_name}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

    cv2.imshow("YOLO-World Custom Vocabulary", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()