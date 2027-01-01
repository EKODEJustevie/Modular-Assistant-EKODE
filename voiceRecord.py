import os
import sys
import pyaudio
import json
import numpy as np
from vosk import Model, KaldiRecognizer

WAKE_WORD = "ordinateur"

# --- CONFIGURATION DU CHEMIN ABSOLU ---
MODEL_PATH = "/opt/vosk-model/model"

if not os.path.exists(MODEL_PATH):
    print(f"Erreur : Le dossier {MODEL_PATH} est introuvable.")
    sys.exit(1)

print("Chargement du modèle Vosk...")
model = Model(MODEL_PATH)  # <-- C'est cette ligne qu'il fallait mettre à jour !
p = pyaudio.PyAudio()

# 1. Identification de la carte
device_index = None
for i in range(p.get_device_count()):
    dev_info = p.get_device_info_by_index(i)
    if "googlevoi" in dev_info['name'].lower() or "voicehat" in dev_info['name'].lower():
        device_index = i
        print(f"\n[INFO] Carte INMP441 détectée à l'index {i}")
        break

# 2. Configuration stricte d'après le retour hardware : 48000Hz ou 44100Hz en Stéréo
# L'I2S sur Pi 5 en S32_LE nécessite généralement d'ouvrir en 2 canaux (Stéréo)
SAMPLE_RATE = 48000
CHANNELS = 2

try:
    print(f"Ouverture du flux matériel en 32-bits (paInt32), {SAMPLE_RATE}Hz...")
    stream = p.open(
        format=pyaudio.paInt32,  # REQUIS par votre matériel (S32_LE)
        channels=CHANNELS,
        rate=SAMPLE_RATE,
        input=True,
        input_device_index=device_index,
        frames_per_buffer=4000
    )
    print("-> Flux matériel ouvert avec succès !")
except Exception as e:
    print(f"\n[ERREUR] Impossible d'ouvrir le flux audio : {e}")
    p.terminate()
    sys.exit(1)

# Vosk a besoin de la fréquence finale qu'on va lui envoyer (on va diviser par 3 pour passer de 48kHz à 16kHz)
TARGET_RATE = 16000
rec = KaldiRecognizer(model, TARGET_RATE, f'["{WAKE_WORD}", "[unk]"]')

print(f"\n>>> En écoute du mot de réveil : '{WAKE_WORD}' ... <<<\n")

try:
    while True:
        # Lire les données brutes 32-bits stéréo
        raw_data = stream.read(3000, exception_on_overflow=False)
        if len(raw_data) == 0:
            continue

        # --- CONVERSION CONJOINTE : 32-bit Stéréo vers 16-bit Mono ---
        # 1. Convertir les octets bruts en tableau d'entiers 32-bits
        audio_data = np.frombuffer(raw_data, dtype=np.int32)
        
        # 2. Isoler le canal gauche (l'INMP441) si l'ouverture est en stéréo
        if CHANNELS == 2:
            audio_data = audio_data[0::2]
            
        # 3. Sous-échantillonner de 48 000 Hz à 16 000 Hz (Prendre 1 échantillon sur 3)
        audio_data = audio_data[0::3]
        
        # 4. Convertir le signal de 32-bits à 16-bits (requis par Vosk)
        # On normalise pour éviter la saturation du signal
        audio_data_16 = (audio_data / 65536).astype(np.int16)
        
        # 5. Re-transformer en octets exploitables par Vosk
        data = audio_data_16.tobytes()

        # Envoi à Vosk
        if rec.AcceptWaveform(data):
            result = json.loads(rec.Result())
            texte = result.get("text", "")
            if WAKE_WORD in texte:
                print(f"\n[BEEP] Wake word '{WAKE_WORD}' détecté avec succès !")
        else:
            # Affiche en temps réel ce que le micro capte après conversion
            partial = json.loads(rec.PartialResult()).get("partial", "")
            if partial:
                print(f"Entendu : {partial}       ", end="\r")

except KeyboardInterrupt:
    print("\nArrêt...")
finally:
    stream.stop_stream()
    stream.close()
    p.terminate()