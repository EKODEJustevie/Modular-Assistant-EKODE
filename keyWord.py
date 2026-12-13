import os
import sys
import pyaudio
import json
import numpy as np
from vosk import Model, KaldiRecognizer

MODEL_PATH = "/opt/vosk-model/model"
TARGET_RATE = 16000  # Ce qu'attend Vosk
RATE_MICRO = 48000   # Configuration native INMP441
CHANNELS = 2         # Configuration native INMP441

def initialiser_modele(model_path):
    if not os.path.exists(model_path):
        print(f"Erreur : Le dossier {model_path} est introuvable.")
        sys.exit(1)
    print("Chargement du modèle Vosk...")
    return Model(model_path)

def trouver_carte_audio(pyaudio_instance):
    index_micro = None
    for i in range(pyaudio_instance.get_device_count()):
        dev = pyaudio_instance.get_device_info_by_index(i)
        name = dev['name'].lower()
        if "googlevoi" in name or "voicehat" in name or "snd" in name:
            print(f"Périphérique matériel INMP441 détecté : [{i}] {dev['name']}")
            index_micro = i
            break
    if index_micro is None:
        index_micro = pyaudio_instance.get_default_input_device_info()['index']
    return index_micro

def ouvrir_flux_audio(pyaudio_instance, device_index):
    try:
        # Ouverture native indispensable pour l'I2S INMP441 (32-bits, 48kHz, Stéréo)
        stream = pyaudio_instance.open(
            format=pyaudio.paInt32,
            channels=CHANNELS,
            rate=RATE_MICRO,
            input=True,
            input_device_index=device_index,
            frames_per_buffer=4000
        )
        return stream
    except Exception as e:
        print(f"\n[ERREUR] Impossible d'ouvrir le flux audio de l'INMP441 : {e}")
        pyaudio_instance.terminate()
        sys.exit(1)

def ecouter_vocal(pyaudio_instance, device_index, recognizer):
    """Écoute l'utilisateur via l'INMP441, convertit le flux et retourne le texte."""
    stream = ouvrir_flux_audio(pyaudio_instance, device_index)
    stream.start_stream()
    
    print("\n[🎙️] À vous de parler...")
    texte_final = ""
    
    try:
        while True:
            # Capture des paquets natifs du micro
            raw_data = stream.read(3000, exception_on_overflow=False)
            if len(raw_data) == 0:
                continue

            # --- CONVERSION MATHÉMATIQUE MATÉRIELLE (Depuis sTT.py) ---
            audio_data = np.frombuffer(raw_data, dtype=np.int32)
            if CHANNELS == 2:
                audio_data = audio_data[0::2]  # Stéréo -> Mono
                
            audio_data_resampled = audio_data[0::3]  # 48kHz -> 16kHz
            audio_data_16 = (audio_data_resampled / 65536).astype(np.int16) # 32-bits -> 16-bits
            data_pour_vosk = audio_data_16.tobytes()

            # Envoi du flux converti au décodeur Vosk
            if recognizer.AcceptWaveform(data_pour_vosk):
                result = json.loads(recognizer.Result())
                texte_final = result.get("text", "")
                if texte_final.strip():
                    break 
            else:
                partial = json.loads(recognizer.PartialResult()).get("partial", "")
                if partial:
                    print(f"En train de parler : {partial}       ", end="\r")
                    
    finally:
        stream.stop_stream()
        stream.close()
        
    return texte_final