#bash export GEMINI_API_KEY="VOTRE_CLE_API_ICI"
import os
import sys
import pyaudio
import numpy as np
import asyncio
import json
from google import genai
from google.genai import types

# Vérification de la clé API
if "GEMINI_API_KEY" not in os.environ:
    print("Erreur : La variable d'environnement GEMINI_API_KEY n'est pas définie.")
    sys.exit(1)

# Configuration Audio (Identique à votre setup fonctionnel)
SAMPLE_RATE = 48000
CHANNELS = 2
TARGET_RATE = 16000  # Gemini préfère le 16kHz pour la voix

p = pyaudio.PyAudio()

# Identification de la carte INMP441
device_index = None
for i in range(p.get_device_count()):
    dev_info = p.get_device_info_by_index(i)
    if "googlevoi" in dev_info['name'].lower() or "voicehat" in dev_info['name'].lower():
        device_index = i
        print(f"[INFO] Entrée INMP441 configurée (Index {i})")
        break

# Ouverture du flux matériel
stream = p.open(
    format=pyaudio.paInt32,
    channels=CHANNELS,
    rate=SAMPLE_RATE,
    input=True,
    input_device_index=device_index,
    frames_per_buffer=2000
)

# Initialisation du client Gemini (Modèle Flash idéal pour le temps réel)
client = genai.Client()
MODEL_ID = "gemini-2.5-flash" 

async def audio_streamer(session):
    """Lit le microphone et envoie l'audio converti à Gemini à la volée"""
    print("\n>>> Micro branché sur Gemini. Parlez librement ! (Ctrl+C pour couper) <<<\n")
    try:
        while True:
            # Lire les données du micro (non-bloquant autant que possible)
            raw_data = stream.read(1024, exception_on_overflow=False)
            if not raw_data:
                await asyncio.sleep(0.01)
                continue

            # --- Votre chaîne de traitement audio fonctionnelle ---
            audio_data = np.frombuffer(raw_data, dtype=np.int32)
            if CHANNELS == 2:
                audio_data = audio_data[0::2] # Isoler canal gauche
            audio_data = audio_data[0::3]     # Downsample 48kHz -> 16kHz
            audio_data_16 = (audio_data / 65536).astype(np.int16)
            data_16_bytes = audio_data_16.tobytes()

            # Envoi du bloc audio à l'API Live de Gemini
            await session.send(
                input={"data": data_16_bytes, "mime_type": "audio/pcm"},
                end_of_turn=False
            )
            # Petite pause asynchrone pour laisser le processeur respirer
            await asyncio.sleep(0.001)

    except asyncio.CancelledError:
        pass

async def response_listener(session):
    """Écoute les réponses textuelles renvoyées en continu par Gemini"""
    try:
        async for response in session.receive():
            server_content = response.server_content
            if server_content is not None:
                model_turn = server_content.model_turn
                if model_turn is not None:
                    for part in model_turn.parts:
                        # Si Gemini répond par du texte
                        if part.text is not None:
                            print(part.text, end="", flush=True)

                # Si Gemini a détecté que vous avez fini de parler
                if server_content.turn_complete:
                    print("\n\n--- (Fin de la réponse) ---\n")

    except asyncio.CancelledError:
        pass

async def main():
    # Configuration de la session Live (On demande une réponse sous forme de texte)
    config = types.LiveConnectConfig(
        response_modalities=[types.LiveModality.TEXT]
    )

    # Connexion persistante au serveur WebSocket de Gemini
    async with client.aio.live.connect(model=MODEL_ID, config=config) as session:
        # Lancement simultané de l'envoi audio et de la réception du texte
        streamer_task = asyncio.create_task(audio_streamer(session))
        listener_task = asyncio.create_task(response_listener(session))
        
        await asyncio.gather(streamer_task, listener_task)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nDéconnexion et arrêt du flux...")
    finally:
        stream.stop_stream()
        stream.close()
        p.terminate()