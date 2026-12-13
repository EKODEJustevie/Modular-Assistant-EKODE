#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import json
import asyncio
import pyaudio
import numpy as np
from vosk import Model, KaldiRecognizer
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from typing import Literal, Dict, Any

# Importation de vos modules locaux matériels
import Moteurs
import servomotor
import servopele

# =====================================================================
# CONFIGURATION INITIALE
# =====================================================================
if "GEMINI_API_KEY" not in os.environ:
    print("[ERREUR] La variable d'environnement GEMINI_API_KEY est absente.")
    sys.exit(1)

client = genai.Client()

# Configuration Audio (INMP441)
SAMPLE_RATE = 48000
CHANNELS = 2
TARGET_RATE = 16000
MODEL_PATH = "/opt/vosk-model/model"
WAKE_WORD = "ordinateur"

# Files d'attente (Queues) pour la communication inter-tâches
tts_queue = asyncio.Queue()
action_queue = asyncio.Queue()

# =====================================================================
# STRUCTURE DE LA DÉCISION IA (Pydantic)
# =====================================================================
ActionType = Literal[
    "avancer", "reculer", "tourner_gauche", "tourner_droite", "stop", "allumer_led", "action_inconnue"
]

class RobotDecision(BaseModel):
    speech: str = Field(description="La phrase que le robot doit prononcer pour répondre à l'humain.")
    action: ActionType = Field(description="L'identifiant exact de l'action physique à exécuter.")
    parameters: Dict[str, Any] = Field(default={}, description="Arguments numériques ou textuels (ex: vitesse, angle).")

# Dictionnaire pour guider le raisonnement de Gemini
ACTIONS_DICTIONARY = {
    "avancer": "Déplacer le robot vers l'avant. Paramètre: 'vitesse' (1-100).",
    "reculer": "Déplacer le robot vers l'arrière. Paramètre: 'vitesse' (1-100).",
    "tourner_gauche": "Pivoter vers la gauche. Paramètre: 'angle' (en degrés).",
    "tourner_droite": "Pivoter vers la droite. Paramètre: 'angle' (en degrés).",
    "stop": "Arrêter immédiatement tous les moteurs. Aucun paramètre.",
    "action_inconnue": "À utiliser si la demande ne correspond à aucune action physique."
}

# =====================================================================
# TÂCHE 1 : ÉCOUTE ET RECONNAISSANCE VOCALE (STT via Vosk)
# =====================================================================
def capture_audio_blocking(stream, rec):
    """Fonction bloquante exécutée dans un thread séparé pour ne pas figer le Pi 5"""
    raw_data = stream.read(3000, exception_on_overflow=False)
    if len(raw_data) == 0:
        return None
    
    # Traitement du signal (32-bit Stéréo 48kHz -> 16-bit Mono 16kHz)
    audio_data = np.frombuffer(raw_data, dtype=np.int32)
    if CHANNELS == 2:
        audio_data = audio_data[0::2]
    audio_data = audio_data[0::3]
    audio_data_16 = (audio_data / 65536).astype(np.int16)
    data_bytes = audio_data_16.tobytes()
    
    if rec.AcceptWaveform(data_bytes):
        return json.loads(rec.Result()).get("text", "")
    return None

async def task_audio_stt():
    """Tâche de fond qui surveille le micro et détecte les commandes"""
    print("[STT] Initialisation du modèle Vosk...")
    if not os.path.exists(MODEL_PATH):
        print(f"[ERREUR] Dossier {MODEL_PATH} introuvable.")
        return

    model = Model(MODEL_PATH)
    # On laisse le dictionnaire Vosk ouvert pour capter le mot-clé ET la commande associée
    rec = KaldiRecognizer(model, TARGET_RATE)
    
    p = pyaudio.PyAudio()
    device_index = None
    for i in range(p.get_device_count()):
        dev_info = p.get_device_info_by_index(i)
        if "googlevoi" in dev_info['name'].lower() or "voicehat" in dev_info['name'].lower():
            device_index = i
            break

    stream = p.open(
        format=pyaudio.paInt32,
        channels=CHANNELS,
        rate=SAMPLE_RATE,
        input=True,
        input_device_index=device_index,
        frames_per_buffer=4000
    )
    
    print(f"\n>>> Robot prêt ! Dites '{WAKE_WORD}' suivi d'un ordre... <<<")
    
    try:
        while True:
            # Appel non-bloquant de la capture audio matérielle
            text_entendu = await asyncio.to_thread(capture_audio_blocking, stream, rec)
            
            if text_entendu and WAKE_WORD in text_entendu:
                print(f"[STT] Commande détectée : '{text_entendu}'")
                # Nettoyage de la commande pour enlever le mot de réveil
                commande_pure = text_entendu.replace(WAKE_WORD, "").strip()
                if commande_pure:
                    await process_gemini_brain(commande_pure)
            
            await asyncio.sleep(0.05)
    except asyncio.CancelledError:
        stream.stop_stream()
        stream.close()
        p.terminate()

# =====================================================================
# TÂCHE 2 : INTERPRÈTE IA (Gemini Structured Output)
# =====================================================================
async def process_gemini_brain(user_prompt: str):
    """Envoie l'ordre à Gemini et distribue les résultats dans les queues"""
    print(f"[IA] Analyse de l'ordre : '{user_prompt}'")
    
    system_instruction = (
        "Tu es le cerveau d'un robot mobile autonome.\n"
        "Analyse la consigne et choisis l'action la plus adaptée selon ce dictionnaire :\n"
        f"{json.dumps(ACTIONS_DICTIONARY, indent=2)}\n\n"
        "Règles :\n"
        "1. Formule une réponse courte et polie dans 'speech' (en français).\n"
        "2. Sélectionne l'action adéquate dans 'action'.\n"
        "3. Extrait les paramètres numériques s'ils existent."
    )
    
    try:
        response = await asyncio.to_thread(
            client.models.generate_content,
            model='gemini-2.5-flash',
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                response_mime_type="application/json",
                response_schema=RobotDecision,
                temperature=0.2
            )
        )
        
        decision = RobotDecision.model_validate_json(response.text)
        
        # Envoi immédiat des données vers les consommateurs asynchrones
        await tts_queue.put(decision.speech)
        await action_queue.put((decision.action, decision.parameters))
        
    except Exception as e:
        print(f"[IA] Erreur d'interprétation : {e}")

# =====================================================================
# TÂCHE 3 : PAROLE (Consommateur TTS)
# =====================================================================
async def task_tts_worker():
    """Gère la file d'attente de parole en tâche de fond"""
    print("[TTS] Module de parole initialisé.")
    try:
        while True:
            text_to_speak = await tts_queue.get()
            print(f"[TTS] Le robot dit : \"{text_to_speak}\"")
            
            # --- ZONE INTEGRATION DE VOTRE TTS ---
            # Exemple avec espeak ou gTTS en mode non-bloquant :
            # os.system(f"espeak -v fr '{text_to_speak}'")
            # -------------------------------------
            
            await asyncio.sleep(2.5) # Temps fictif de parole
            tts_queue.task_done()
    except asyncio.CancelledError:
        pass

# =====================================================================
# TÂCHE 4 : TRADUCTION MATÉRIELLE (Consommateur Moteurs)
# =====================================================================
async def task_hardware_movement():
    """Consomme les ordres de mouvement et manipule le fichier Moteurs.py"""
    print("[MATÉRIEL] Module de pilotage des actionneurs opérationnel.")
    try:
        while True:
            action, params = await action_queue.get()
            vitesse_brute = params.get("vitesse", 50)
            # Conversion 1-100 vers l'échelle 0.0-1.0 requise par gpiozero
            vitesse = max(0.0, min(vitesse_brute / 100.0, 1.0)) 
            
            print(f"[MATÉRIEL] Exécution : {action} (Vitesse calculée : {vitesse})")
            
            if action == "avancer":
                Moteurs.moteur1_avant(vitesse)
                Moteurs.moteur2_avant(vitesse)
                await asyncio.sleep(1.5) # Durée par défaut de l'action
                Moteurs.stopper_moteur()
                
            elif action == "reculer":
                Moteurs.moteur1_arriere(vitesse)
                Moteurs.moteur2_arriere(vitesse)
                await asyncio.sleep(1.5)
                Moteurs.stopper_moteur()
                
            elif action == "tourner_gauche":
                Moteurs.moteur1_arriere(vitesse)
                Moteurs.moteur2_avant(vitesse)
                await asyncio.sleep(0.6) # Pivot court
                Moteurs.stopper_moteur()
                
            elif action == "tourner_droite":
                Moteurs.moteur1_avant(vitesse)
                Moteurs.moteur2_arriere(vitesse)
                await asyncio.sleep(0.6)
                Moteurs.stopper_moteur()
                
            elif action == "stop":
                Moteurs.stopper_moteur()
                
            action_queue.task_done()
    except asyncio.CancelledError:
        Moteurs.stopper_moteur()

# =====================================================================
# BOUCLE PRINCIPALE (Lancement des services)
# =====================================================================
async def main():
    tasks = [
        asyncio.create_task(task_audio_stt()),
        asyncio.create_task(task_tts_worker()),
        asyncio.create_task(task_hardware_movement())
    ]
    await asyncio.gather(*tasks)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[SYSTEM] Extinction du cerveau et arrêt des moteurs...")
        Moteurs.stopper_moteur()