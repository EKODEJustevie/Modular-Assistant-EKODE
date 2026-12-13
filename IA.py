import pyaudio
import json
import random
import os
import ollama
import time
from vosk import KaldiRecognizer

# Imports de tes modules audio de base
from keyWord import initialiser_modele, trouver_carte_audio, ecouter_vocal, MODEL_PATH
from tTS import parler_direct

# Imports de tes modules de vision (YOLO, Couleur, Association)
import detect
import CpteP
import color
import association

# --- NOUVELLES FONCTIONS (À COMPLÉTER) ---

def traquer_couleur(couleur_cible):
    print(f"🔍 [VISION] Initialisation du tracking de la couleur : {couleur_cible}...")
    # TODO: Logique de tracking couleur (OpenCV)
    time.sleep(2) # Simule le temps d'action
    return True

def traquer_objet(objet_cible):
    print(f"🔍 [VISION] Initialisation du tracking de l'objet : {objet_cible}...")
    # TODO: Logique de tracking objet (YOLO)
    time.sleep(2) # Simule le temps d'action
    return True

def compter_elements(cible):
    print(f"🔢 [VISION] Comptage en cours pour : {cible}...")
    # TODO: Logique de comptage (YOLO / OpenCV)
    time.sleep(2) # Simule le temps d'action
    return True

def avancer_robot():
    print("🤖 [MOTEUR] Activation des moteurs : Le robot AVANCE tout droit.")
    # TODO: Activer les broches GPIO pour les moteurs
    time.sleep(2) # Simule le déplacement
    return True

def avancer_vers_cible(cible):
    print(f"🤖 [MOTEUR + VISION] Le robot s'oriente et AVANCE vers : {cible}...")
    # TODO: Coupler détection et moteurs pour avancer vers la cible
    time.sleep(3) # Simule le déplacement ciblé
    return True

# --- CONSIGNE STRICTE ET AMÉLIORÉE POUR LLAMA-3.2 ---
CONSIGNE_SYSTEME = (
    "Tu es le cerveau d'un assistant robotique nommé Ekode Willow.\n"
    "Tu dois analyser la phrase de l'utilisateur et répondre UNIQUEMENT sous la forme d'un objet JSON strict avec trois clés :\n"
    "1. 'code_action': un nombre entier qui vaut :\n"
    "   - 1 : si l'utilisateur demande d'avancer ou de se déplacer de manière générale.\n"
    "   - 2 : si l'utilisateur demande de jouer sa musique préférée.\n"
    "   - 3 : si l'utilisateur demande de tracker/suivre un objet précis ou une couleur spécifique (sans forcément avancer).\n"
    "   - 4 : si l'utilisateur demande de compter un type d'objet ou une couleur.\n"
    "   - 5 : si l'utilisateur demande d'avancer VERS un objet précis ou une couleur spécifique.\n"
    "   - 0 : s'il s'agit d'une simple discussion, d'une salutation ou d'une question générale.\n"
    "2. 'cible_recherche': Si code_action vaut 3, 4 ou 5, écris ici le nom de l'objet ou de la couleur en ANGLAIS (ex: 'person', 'cell phone', 'cup', 'red', 'green'). Sinon, mets une chaîne vide \"\".\n"
    "3. 'reponse_vocale': ta réponse parlée en français chaleureux, concis (maximum 2 phrases) indiquant que tu vas lancer l'action demandée.\n"
    "Ne génère aucun texte avant ou après le JSON, renvoie uniquement l'objet."
)

phrases_bienvenue = [
    "Bonjour Ekode ! Ravi de te revoir. Que faisons-nous aujourd'hui ?",
    "Système initialisé. Tous les voyants de la Raspberry Pi 5 sont au vert.",
    "Bonjour. Je suis ton assistant local prêt à s'interfacer avec Llama 3.2.",
    "Hello moi c'est Willow, que faisons-nous aujourd'hui ?"
]

def phraseBvn():
    phrase_choisie = random.choice(phrases_bienvenue) 
    print(f"Assistant : '{phrase_choisie}'")  
    parler_direct(phrase_choisie)
    time.sleep(1)

if __name__ == "__main__":
    # 1. Initialisation de l'audio (Vosk)
    model_vosk = initialiser_modele(MODEL_PATH)
    p = pyaudio.PyAudio()
    idx_carte = trouver_carte_audio(p)
    rec = KaldiRecognizer(model_vosk, 16000)

    # 2. Initialisation de YOLO
    modele_yolo = detect.charger_modele_yolo("yolov8n.pt")

    # 3. Initialisation Ollama
    print("Connexion au serveur Ollama local...")
    client_ollama = ollama.Client()

    print("\n>>> Système Willow complet et prêt...")
    phraseBvn()

    try:
        while True:
            texte_utilisateur = ecouter_vocal(p, idx_carte, rec)
            print(f"\n[Moi] : {texte_utilisateur}")
            
            if not texte_utilisateur.strip():
                continue
                
            print("[🧠] Réflexion de Llama-3.2...")
            start_time = time.time()
            
            try:
                reponse = client_ollama.chat(
                    model='llama3.2', 
                    format='json', 
                    messages=[
                        {'role': 'system', 'content': CONSIGNE_SYSTEME},
                        {'role': 'user', 'content': texte_utilisateur},
                    ]
                )
                
                print(f"[⌛] Temps de réponse LLM : {time.time() - start_time:.2f} secondes")

                if hasattr(reponse, 'message'):
                    texte_ia = reponse.message.content
                elif isinstance(reponse, dict) and 'message' in reponse:
                    texte_ia = reponse['message']['content']
                else:
                    texte_ia = str(reponse)

                donnees_ia = json.loads(texte_ia.strip())
                code_action = donnees_ia.get("code_action", 0)
                cible_recherche = donnees_ia.get("cible_recherche", "").lower().strip()
                reponse_vocale = donnees_ia.get("reponse_vocale", "Je n'ai pas compris.")
                
                # Le robot énonce d'abord sa réponse naturelle (ex: "Je m'occupe de compter les pommes.")
                print(f"[Robot] : {reponse_vocale}")
                parler_direct(reponse_vocale)
                time.sleep(0.5)

                # Variable pour savoir si on doit annoncer une fin d'action
                action_terminee = False
                
                # --- EXÉCUTION DES ACTIONS ---
                if code_action == 1:
                    print("⚙️ [MATÉRIEL] -> Ordre reçu : AVANCER.")
                    avancer_robot()
                    action_terminee = True
                    
                elif code_action == 2:
                    print("🎵 [MULTIMÉDIA] -> Ordre reçu : JOUER MUSIQUE.")
                    # TODO: Ajouter fonction musique
                    action_terminee = True
                    
                elif code_action == 3:
                    print(f"⚙️ [VISION] -> Mode TRACKING activé pour la cible : '{cible_recherche}'")
                    if cible_recherche in ["red", "green", "blue", "rouge", "vert", "bleu"]:
                        trad_couleurs = {"red": "rouge", "green": "vert", "blue": "bleu"}
                        color_fr = trad_couleurs.get(cible_recherche, cible_recherche)
                        traquer_couleur(color_fr)
                    else:
                        traquer_objet(cible_recherche)
                    action_terminee = True

                elif code_action == 4:
                    print(f"⚙️ [VISION] -> Mode COMPTAGE activé pour le type : '{cible_recherche}'")
                    compter_elements(cible_recherche)
                    action_terminee = True
                
                elif code_action == 5:
                    print(f"⚙️ [MOTEUR+VISION] -> Mode AVANCER VERS activé pour : '{cible_recherche}'")
                    avancer_vers_cible(cible_recherche)
                    action_terminee = True

                else:
                    print("🗣️ [DISCUSSION] -> Mode discussion simple (Aucune action matérielle requise).")
                
                # --- CONFIRMATION VOCALE DE FIN D'ACTION ---
                if action_terminee:
                    message_fin = "Voilà, j'ai terminé l'action demandée."
                    print(f"[Robot] : {message_fin}")
                    parler_direct(message_fin)
                
            except json.JSONDecodeError:
                print("❌ L'IA n'a pas renvoyé un format JSON valide cette fois-ci.")
                if 'texte_ia' in locals():
                    parler_direct("Il y a eu un souci avec ma logique interne. Peux-tu répéter ?")
                    time.sleep(1)
            except Exception as e:
                print(f"❌ Erreur générale système : {e}")

            print("-" * 50)

    except KeyboardInterrupt:
        print("\nArrêt de l'assistant robotique...")
    finally:
        p.terminate()