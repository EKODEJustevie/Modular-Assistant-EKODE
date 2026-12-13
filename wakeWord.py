import os
import sys
import pyaudio
import json
from vosk import Model, KaldiRecognizer

# 1. Vérification de la présence du modèle
if not os.path.exists("model"):
    print("Erreur : Le dossier 'model' est introuvable. Veuillez télécharger le modèle Vosk.")
    sys.exit(1)

# 2. Initialisation du modèle Vosk
print("Chargement du modèle de reconnaissance vocale...")
model = Model("model")
# L'INMP441 fonctionne très bien à une fréquence d'échantillonnage de 16000 Hz
rec = KaldiRecognizer(model, 16000)

# 3. Configuration de PyAudio pour l'INMP441
p = pyaudio.PyAudio()

# Configuration du flux audio
# L'INMP441 capture en 24-bit mais PyAudio le gère souvent en Int16 (paInt16)
stream = p.open(
    format=pyaudio.paInt16,
    channels=1,
    rate=16000,
    input=True,
    frames_per_buffer=8000
)

stream.start_stream()
print("\n>>> Microphone activé. Vous pouvez parler ! (Ctrl+C pour quitter) <<<\n")

try:
    while True:
        # Lecture des données du microphone
        data = stream.read(4000, exception_on_overflow=False)
        
        if len(data) == 0:
            continue

        # Envoi des données au reconnaisseur Vosk
        if rec.AcceptWaveform(data):
            # Résultat quand une phrase complète est détectée (silence détecté)
            result_json = json.loads(rec.Result())
            texte = result_json.get("text", "")
            if texte:
                print(f"Résultat final : {texte}")
        else:
            # Résultat partiel en temps réel pendant que vous parlez
            partial_json = json.loads(rec.PartialResult())
            partial_texte = partial_json.get("partial", "")
            if partial_texte:
                print(f"En cours : {partial_texte}", end="\r")

except KeyboardInterrupt:
    print("\nArrêt du programme...")

finally:
    # Nettoyage des flux
    stream.stop_stream()
    stream.close()
    p.terminate()