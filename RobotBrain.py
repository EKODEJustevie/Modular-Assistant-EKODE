import os
import sys
import json
import asyncio
from typing import Literal, Dict, Any
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# Vérification de la clé API
if "GEMINI_API_KEY" not in os.environ:
    print("Erreur : La variable d'environnement GEMINI_API_KEY est absente.")
    sys.exit(1)

client = genai.Client()

# =====================================================================
# 1. LE DICTIONNAIRE D'ACTIONS (Votre configuration JSON)
# =====================================================================
# Ce dictionnaire sert de guide à Gemini pour l'aide à la décision.
ACTIONS_DICTIONARY = {
    "avancer": "Déplacer le robot vers l'avant. Paramètre requis: 'vitesse' (1-100).",
    "reculer": "Déplacer le robot vers l'arrière. Paramètre requis: 'vitesse' (1-100).",
    "tourner_gauche": "Pivoter vers la gauche. Paramètre requis: 'angle' (en degrés).",
    "tourner_droite": "Pivoter vers la droite. Paramètre requis: 'angle' (en degrés).",
    "stop": "Arrêter immédiatement tous les moteurs. Aucun paramètre.",
    "allumer_led": "Allumer les lumières ou les yeux du robot. Paramètre: 'couleur' (ex: rouge, bleu).",
    "action_inconnue": "À utiliser si la demande de l'utilisateur ne correspond à aucune action physique."
}

# =====================================================================
# 2. DÉFINITION DES FONCTIONS MATÉRIELLES (Les Actionneurs)
# =====================================================================
# Ces fonctions seront appelées automatiquement selon le choix de Gemini.

async def robot_move_forward(params: Dict[str, Any]):
    vitesse = params.get("vitesse", 50)
    print(f"[MATÉRIEL] Actionneurs activés : Avancer à la vitesse {vitesse}%")
    # Mettre votre code GPIO / I2C ici (ex: kit moteurs)
    await asyncio.sleep(1)

async def robot_move_backward(params: Dict[str, Any]):
    vitesse = params.get("vitesse", 50)
    print(f"[MATÉRIEL] Actionneurs activés : Reculer à la vitesse {vitesse}%")
    await asyncio.sleep(1)

async def robot_turn(direction: str, params: Dict[str, Any]):
    angle = params.get("angle", 90)
    print(f"[MATÉRIEL] Actionneurs activés : Rotation à {direction} de {angle}°")
    await asyncio.sleep(1)

async def robot_stop(params: Dict[str, Any]):
    print("[MATÉRIEL] Actionneurs activés : ARRÊT D'URGENCE / STOP MOTEURS")

async def robot_led(params: Dict[str, Any]):
    couleur = params.get("couleur", "blanc")
    print(f"[MATÉRIEL] Actionneurs activés : Allumage des LED en {couleur.upper()}")

# Table de correspondance (Mapping) entre la décision Gemini et la fonction Python
FUNCTIONS_MAPPING = {
    "avancer": robot_move_forward,
    "reculer": robot_move_backward,
    "tourner_gauche": lambda p: robot_turn("gauche", p),
    "tourner_droite": lambda p: robot_turn("droite", p),
    "stop": robot_stop,
    "allumer_led": robot_led,
    "action_inconnue": lambda p: asyncio.sleep(0) # Ne fait rien physiquement
}

# =====================================================================
# 3. STRUCTURE STRICTE DE LA RÉPONSE GEMINI (Pydantic)
# =====================================================================
# On utilise Literal pour forcer Gemini à choisir UNIQUEMENT un mot-clé du dictionnaire
ActionType = Literal[
    "avancer", "reculer", "tourner_gauche", "tourner_droite", "stop", "allumer_led", "action_inconnue"
]

class RobotDecision(BaseModel):
    speech: str = Field(
        description="La phrase textuelle que le robot doit prononcer à voix haute via son TTS pour répondre à l'humain."
    )
    action: ActionType = Field(
        description="L'identifiant exact de l'action à exécuter, choisi d'après le dictionnaire fourni."
    )
    parameters: Dict[str, Any] = Field(
        default={},
        description="Les arguments nécessaires à l'action (ex: {'vitesse': 80}, {'angle': 45}, {'couleur': 'rouge'}). Laisser vide si aucun paramètre n'est requis."
    )

# =====================================================================
# 4. LE MOTEUR D'INTELLIGENCE ET D'EXÉCUTION
# =====================================================================
async def ask_gemini_brain(user_prompt: str):
    print(f"\n[USER]: {user_prompt}")
    print("[BRAIN]: Analyse de la requête et aide à la décision...")

    # Instructions système incluant votre dictionnaire d'actions formaté en JSON
    system_instruction = (
        "Tu es le système d'aide à la décision et le cerveau d'un robot mobile.\n"
        "Tu reçois une consigne d'un humain. Tu dois analyser cette consigne et choisir "
        "l'action physique la plus adaptée en te basant STRICTEMENT sur le dictionnaire d'actions "
        "autorisées ci-dessous.\n\n"
        f"DICTIONNAIRE DES ACTIONS AUTORISÉES (JSON) :\n{json.dumps(ACTIONS_DICTIONARY, indent=2)}\n\n"
        "Règles impératives :\n"
        "1. Formule une réponse polie et naturelle pour la clé 'speech' (en français).\n"
        "2. Sélectionne l'action correspondante dans la clé 'action'.\n"
        "3. Extrait les paramètres numériques ou textuels (vitesse, angle, couleur) depuis la demande de l'utilisateur."
    )

    try:
        # Appel asynchrone à l'API Gemini avec contrainte de schéma (Structured Output)
        response = await asyncio.to_thread(
            client.models.generate_content,
            model='gemini-2.5-flash',
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                response_mime_type="application/json",
                response_schema=RobotDecision, # Force le respect du modèle Pydantic
                temperature=0.2 # Basse température pour maximiser la rigueur logique
            )
        )

        # Extraction automatique et sécurisée des données typées
        decision = RobotDecision.model_validate_json(response.text)
        
        # --- 1. TRAITEMENT DE LA PAROLE (TTS) ---
        print(f"[TTS] Le robot dit : \"{decision.speech}\"")
        # (Ici vous pousseriez 'decision.speech' dans votre tts_queue)

        # --- 2. TRAITEMENT DE L'ACTION (Actionneurs) ---
        print(f"[DECISION] Action retenue : {decision.action} (Paramètres: {decision.parameters})")
        
        if decision.action in FUNCTIONS_MAPPING:
            # Appel dynamique de la fonction associée
            await FUNCTIONS_MAPPING[decision.action](decision.parameters)
        else:
            print(f"[WARN] L'action {decision.action} n'a pas de fonction matérielle associée.")

    except Exception as e:
        print(f"[ERROR] Échec de la prise de décision : {e}")

# =====================================================================
# TEST DU SCRIPT
# =====================================================================
async def main():
    # Test 1 : Demande de mouvement avec paramètre implicite
    await ask_gemini_brain("Fonce en avant très vite s'il te plaît")
    
    # Test 2 : Demande de rotation avec angle précis
    await ask_gemini_brain("Tourne à gauche de 45 degrés pour esquiver le mur")
    
    # Test 3 : Demande d'action sur les accessoires
    await ask_gemini_brain("Allume tes yeux en bleu")

    # Test 4 : Demande hors d'ordre (Doit déclencher l'action inconnue)
    await ask_gemini_brain("Quel est le sens de la vie ?")

if __name__ == "__main__":
    asyncio.run(main())