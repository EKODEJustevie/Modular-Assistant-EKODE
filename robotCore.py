import asyncio
import json
import os
import sys

# Files d'attente (Queues) pour la communication entre les tâches
tts_queue = asyncio.Queue()
movement_queue = asyncio.Queue()

# Simuler la configuration Gemini (Remplacez par votre logique Live/WebSocket)
# Pour cet exemple d'architecture, on utilise l'API texte classique pour la structure
from google import genai
if "GEMINI_API_KEY" not in os.environ:
    print("Erreur : Spécifiez GEMINI_API_KEY")
    sys.exit(1)
client = genai.Client()

# =====================================================================
# TÂCHE 1 : ÉCOUTE ET CAPTURE (Producteur principal)
# =====================================================================
async def task_audio_listen():
    """ Écoute en continu le micro (Wake Word / STT) """
    print("[AUDIO] Module d'écoute initialisé.")
    try:
        while True:
            # ICI : Insérez votre code Vosk ou détection de Wake Word.
            # Pour l'exemple, on simule une saisie texte dans le terminal pour imiter le STT.
            user_input = await asyncio.to_thread(input, "\n(Simuler commande vocale) -> ")
            
            if user_input.strip():
                print(f"[AUDIO] Commande interceptée : '{user_input}'")
                # On passe la commande au gestionnaire Gemini via une fonction ou variable
                asyncio.create_task(process_gemini_command(user_input))
                
    except asyncio.CancelledError:
        print("[AUDIO] Arrêt de l'écoute.")

# =====================================================================
# TÂCHE 2 : INTELLIGENCE (Le Dispatcher)
# =====================================================================
async def process_gemini_command(prompt):
    """ Envoie la requête à Gemini et distribue les ordres reçus """
    print(f"[GEMINI] Traitement de l'ordre...")
    
    # On force Gemini à répondre sous un format strict (Structured Outputs)
    system_instruction = (
        "Tu es le cerveau d'un robot. Tu dois TOUJOURS répondre sous forme d'un objet JSON "
        "contenant deux clés : 'speech' (ce que tu dis) et 'move' (l'action physique à faire). "
        "Exemple : {'speech': 'Je recule', 'move': 'reculer'}. "
        "Si aucun mouvement n'est requis, mets 'move': 'stop'."
    )
    
    try:
        # Utilisation de l'appel asynchrone pour ne pas bloquer le Pi
        response = await asyncio.to_thread(
            client.models.generate_content,
            model='gemini-2.5-flash',
            contents=prompt,
            config={"system_instruction": system_instruction, "response_mime_type": "application/json"}
        )
        
        # Analyse de la réponse JSON
        data = json.loads(response.text)
        speech_text = data.get("speech", "")
        move_action = data.get("move", "stop")
        
        # DISTRIBUTION EN PARALLÈLE DANS LES QUEUES
        if speech_text:
            await tts_queue.put(speech_text)
        if move_action:
            await movement_queue.put(move_action)
            
    except Exception as e:
        print(f"[GEMINI] Erreur lors de la génération ou du parsing : {e}")

# =====================================================================
# TÂCHE 3 : PAROLE (Consommateur TTS)
# =====================================================================
async def task_tts_worker():
    """ Consomme la file d'attente TTS et synthétise la voix """
    print("[TTS] Module de synthèse vocale prêt.")
    try:
        while True:
            # Attend qu'un texte arrive dans la queue (bloquant mais asynchrone)
            text_to_speak = await tts_queue.get()
            print(f"[TTS] En train de dire : \"{text_to_speak}\"")
            
            # ICI : Intégrez votre moteur TTS (ex: pyttsx3, Piper, gTTS)
            # On simule le temps de parole (3 secondes) sans bloquer le reste
            await asyncio.sleep(3)
            
            print("[TTS] Fin de la parole.")
            tts_queue.task_done()
            
    except asyncio.CancelledError:
        print("[TTS] Arrêt du module vocale.")

# =====================================================================
# TÂCHE 4 : MOUVEMENT ROBOT (Consommateur Moteurs)
# =====================================================================
async def task_robot_movement():
    """ Consomme la file d'attente de mouvement et pilote les moteurs """
    print("[ROBOT] Module de commande des moteurs prêt.")
    try:
        while True:
            # Attend qu'un ordre de mouvement arrive
            action = await movement_queue.get()
            
            if action != "stop":
                print(f"[ROBOT] !!! EXÉCUTION DU MOUVEMENT : {action.upper()} !!!")
                # ICI : Mettre le code GPIO / I2C pour vos servomoteurs ou moteurs
                # Exemple : robot.avancer()
                await asyncio.sleep(2)  # Le robot s'exécute pendant 2 secondes
                print(f"[ROBOT] Mouvement {action} terminé (Retour au neutre).")
            else:
                print("[ROBOT] Statu quo : aucun mouvement demandé.")
                
            movement_queue.task_done()
            
    except asyncio.CancelledError:
        print("[ROBOT] Arrêt du contrôle moteur.")

# =====================================================================
# BOUCLE PRINCIPALE (Lancement des tâches en parallèle)
# =====================================================================
async def main():
    # Lancement simultané de toutes les tâches de fond (Background Tasks)
    tasks = [
        asyncio.create_task(task_audio_listen()),
        asyncio.create_task(task_tts_worker()),
        asyncio.create_task(task_robot_movement())
    ]
    
    print("\n>>> Architecture Robot en cours d'exécution. <<<")
    # Maintient le script en vie tant que les tâches tournent
    await asyncio.gather(*tasks)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[SYSTEM] Extinction globale du robot demandée.")