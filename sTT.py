import os
import json
import pyaudio
import numpy as np
from vosk import Model, KaldiRecognizer

def trouver_index_inmp441():
    p = pyaudio.PyAudio()
    index_micro = None
    for i in range(p.get_device_count()):
        dev = p.get_device_info_by_index(i)
        name = dev['name'].lower()
        if "googlevoi" in name or "voicehat" in name or "snd" in name:
            print(f"Périphérique matériel détecté : [{i}] {dev['name']}")
            index_micro = i
            break
    if index_micro is None:
        try:
            index_micro = p.get_default_input_device_info()['index']
        except:
            index_micro = 0
    p.terminate()
    return index_micro

def demarrer_stt():
    # Chemin du modèle Vosk
    model_path = os.path.expanduser("~/vosk_models/vosk-model-small-fr-0.22")
    if not os.path.exists(model_path):
        print(f"Erreur : Le modèle Vosk est introuvable au chemin : {model_path}")
        return

    # Récupération dynamique de l'index du micro
    input_device_index = trouver_index_inmp441()

    print("Chargement du modèle Vosk...")
    model = Model(model_path)
    
    # Vosk attend impérativement du 16000 Hz Mono
    RATE_VOSK = 16000
    recognizer = KaldiRecognizer(model, RATE_VOSK)

    # Configuration MATÉRIELLE stricte de l'INMP441 (I2S sur Raspberry Pi)
    RATE_MICRO = 48000  
    CHANNELS = 2
    FORMAT_MICRO = pyaudio.paInt32  # L'INMP441 sort du 24/32 bits natif

    p = pyaudio.PyAudio()
    
    try:
        # Ouverture du flux aux capacités réelles du matériel
        stream = p.open(
            format=FORMAT_MICRO,
            channels=CHANNELS,
            rate=RATE_MICRO,
            input=True,
            input_device_index=input_device_index, # Utilisation de l'index détecté
            frames_per_buffer=4000
        )
        stream.start_stream()
    except Exception as e:
        print(f"\n[ERREUR] Impossible d'ouvrir le flux audio : {e}")
        p.terminate()
        return

    print("\n>>> L'INMP441 t'écoute... Parle naturellement ! (Ctrl+C pour arrêter) <<<\n")

    try:
        while True:
            # On lit une taille de buffer adaptée (4000 frames en 32-bit * 2 canaux = beaucoup d'octets)
            raw_data = stream.read(4000, exception_on_overflow=False)
            if len(raw_data) == 0:
                continue
            
            # --- CONVERSION EN TEMPS RÉEL POUR VOSK ---
            # 1. Interprétation des données en Int32 (puisqu'on a ouvert en paInt32)
            audio_data = np.frombuffer(raw_data, dtype=np.int32)
            
            # 2. Isolation du canal gauche (Stéréo [G, D, G, D...] -> Mono [G, G...])
            audio_data = audio_data[0::2]
                
            # 3. Sous-échantillonner de 48kHz à 16kHz (on prend 1 échantillon sur 3)
            audio_data_resampled = audio_data[0::3]
            
            # 4. Normalisation : conversion de Int32 à Int16 pour Vosk
            # Le décalage de bits (>> 16) est plus rapide et propre qu'une division sur Raspberry Pi
            audio_data_16 = (audio_data_resampled >> 16).astype(np.int16)
            
            # 5. Conversion en bytes pour l'API Vosk
            data_pour_vosk = audio_data_16.tobytes()
                
            # Envoi à Vosk
            if recognizer.AcceptWaveform(data_pour_vosk):
                resultat = json.loads(recognizer.Result())
                texte = resultat.get("text", "")
                if texte:
                    print(f"\nCompris : {texte}")
            else:
                partiel = json.loads(recognizer.PartialResult())
                texte_partiel = partiel.get("partial", "")
                if texte_partiel:
                    print(f"En cours... : {texte_partiel}       ", end="\r")

    except KeyboardInterrupt:
        print("\nArrêt du STT.")
    finally:
        stream.stop_stream()
        stream.close()
        p.terminate()

if __name__ == "__main__":
    demarrer_stt()