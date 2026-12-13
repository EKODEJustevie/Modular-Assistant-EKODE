import pyaudio
import json
import random
import os
import ollama
from vosk import KaldiRecognizer

from keyWord import initialiser_modele, trouver_carte_audio, ecouter_vocal, MODEL_PATH, TARGET_RATE
from tTS import parler_direct

# --- CONSIGNE STRICTE POUR LLAMA-3.2 ---
CONSIGNE_SYSTEME = (
    "Tu es le cerveau d'un assistant robotique nommé Ekode. "
    "Tu dois analyser la phrase de l'utilisateur et répondre UNIQUEMENT sous la forme d'un objet JSON strict avec deux clés :\n"
    "1. 'code_action': un nombre entier qui vaut 1 (si l'utilisateur veut allumer quelque chose), "
    "2 (si l'utilisateur veut éteindre quelque chose), 3 (s'il demande un statut/état du système), ou 0 (s'il s'agit d'une simple discussion, d'une question, d'une salutation ou d'une demande d'explication).\n"
    "2. 'reponse_vocale': ta réponse parlée à l'utilisateur en français chaleureux, concis (maximum 2-3 phrases) et naturel.\n"
    "Ne génère aucun texte avant ou après le JSON, pas de balises ```json, renvoie uniquement l'objet."
)

phrases_bienvenue = [
    "Bonjour Ekode ! Ravi de te revoir. Que faisons-nous aujourd'hui ?",
    "Système initialisé. Tous les voyants de la Raspberry Pi 5 sont au vert.",
    "Bonjour. Je suis ton assistant local prêt à s'interfacer avec Llama 3.2."
]

def phraseBvn():
    phrase_choisie = random.choice(phrases_bienvenue) 
    print(f"Assistant : '{phrase_choisie}'")  
    parler_direct(phrase_choisie)

if __name__ == "__main__":
    # Initialisation de Vosk et PyAudio
    model = initialiser_modele(MODEL_PATH)
    p = pyaudio.PyAudio()
    idx_carte = trouver_carte_audio(p)
    
    # Pour Vosk, on passe None en grammaire pour qu'il puisse TOUT comprendre (dictée libre)
    rec = KaldiRecognizer(model, TARGET_RATE)

    print("\n>>> Système prêt...")
    phraseBvn()

    try:
        while True:
            # 1. Écoute de l'utilisateur via Vosk
            texte_utilisateur = ecouter_vocal(p, idx_carte, rec)
            print(f"\n[Moi] : {texte_utilisateur}")
            
            if not texte_utilisateur.strip():
                continue
                
            print("[🧠] Réflexion de Llama-3.2...")
            
            # 2. Envoi du texte à Llama-3.2
            print("[🧠] Réflexion de Llama-3.2...")
            
            # 2. Envoi du texte à Llama-3.2 (Syntaxe mise à jour)
            print("[🧠] Réflexion de Llama-3.2...")
            
            # 2. Envoi du texte à Llama-3.2 (Syntaxe blindée via Client)
            try:
                # On instancie explicitement le client Ollama
                client = ollama.Client()
                
                reponse = client.chat(
                    model='llama3.2', 
                    messages=[
                        {'role': 'system', 'content': CONSIGNE_SYSTEME},
                        {'role': 'user', 'content': texte_utilisateur},
                    ]
                )
                
                # Extraction sécurisée du contenu textuel (gère les objets et les dicts)
                if hasattr(reponse, 'message'):
                    texte_ia = reponse.message.content
                elif isinstance(reponse, dict) and 'message' in reponse:
                    texte_ia = reponse['message']['content']
                else:
                    texte_ia = str(reponse)

                # Décodage de la réponse JSON de l'IA
                donnees_ia = json.loads(texte_ia.strip())
                code_action = donnees_ia.get("code_action", 0)
                reponse_vocale = donnees_ia.get("reponse_vocale", "Je n'ai pas compris.")
                
                # 3. Traitement de l'action matérielle
                if code_action == 1:
                    print("⚙️ [MATÉRIEL] -> Déclenchement de l'allumage...")
                elif code_action == 2:
                    print("⚙️ [MATÉRIEL] -> Déclenchement de l'extinction...")
                elif code_action == 3:
                    print("⚙️ [MATÉRIEL] -> Vérification des statuts système...")
                
                # 4. Le robot parle (TTS)
                print(f"[Robot] : {reponse_vocale}")
                parler_direct(reponse_vocale)
                
            except json.JSONDecodeError:
                print("❌ L'IA n'a pas renvoyé un format JSON valide cette fois-ci.")
                # Récupération de secours du texte brut
                if 'texte_ia' in locals():
                    parler_direct(texte_ia)
                else:
                    print("Impossible de récupérer la réponse brute.")
            except Exception as e:
                print(f"❌ Erreur lors de l'appel à Ollama : {e}")

            print("-" * 50)

    except KeyboardInterrupt:
        print("\nArrêt de l'assistant...")
    finally:
        p.terminate()