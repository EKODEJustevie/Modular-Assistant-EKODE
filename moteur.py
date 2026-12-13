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

# -- IMPORTS DE TES SCRIPTS DE VISION ET DE MOTEURS --
import moteur 
import tracking_pid
import tracking_couleur_avance
import tracking_yolo_pid
import tracking_yolo_avance
import couleur_comptage

# --- CONSIGNE STRICTE ET AMÉLIORÉE POUR LLAMA ---
CONSIGNE_SYSTEME = (
    "Tu es le cerveau d'un assistant robotique nommé Ekode Willow.\n"
    "Tu dois analyser la phrase de l'utilisateur et répondre UNIQUEMENT sous la forme d'un objet JSON strict avec trois clés :\n"
    "1. 'code_action': un nombre entier qui vaut :\n"
    "   - 1 : si l'utilisateur demande d'avancer ou de se déplacer (sans cible).\n"
    "   - 2 : si l'utilisateur demande de jouer de la musique.\n"
    "   - 3 : si l'utilisateur demande de tracker/suivre un objet précis ou une couleur spécifique sur place (sans forcément avancer).\n"
    "   - 4 : si l'utilisateur demande de compter un type d'objet ou une couleur.\n"
    "   - 5 : si l'utilisateur demande d'avancer VERS un objet précis ou une couleur spécifique.\n"
    "   - 0 : s'il s'agit d'une simple discussion.\n"
    "2. 'cible_recherche': Si code_action vaut 3, 4 ou 5, traduis l'objet ou la couleur en ANGLAIS (ex: 'person', 'cup', 'red', 'green'). Sinon \"\".\n"
    "3. 'reponse_vocale': ta réponse parlée en français (ex: 'Je m'en occupe').\n"
)

phrases_bienvenue = [
    "Bonjour Ekode ! Ravi de te revoir.",
    "Hello, moi c'est Willow, tous mes systèmes sont prêts."
]

def phraseBvn():
    phrase_choisie = random.choice(phrases_bienvenue) 
    print(f"Assistant : '{phrase_choisie}'")  
    parler_direct(phrase_choisie)
    time.sleep(1)

if __name__ == "__main__":
    model_vosk = initialiser_modele(MODEL_PATH)
    p = pyaudio.PyAudio()
    idx_carte = trouver_carte_audio(p)
    rec = KaldiRecognizer(model_vosk, 16000)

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
                
            print("[🧠] Réflexion de Llama...")
            start_time = time.time()
            
            try:
                # Utilise Llama 1b pour plus de rapidité
                reponse = client_ollama.chat(
                    model='llama3.2:1b', 
                    format='json', 
                    messages=[
                        {'role': 'system', 'content': CONSIGNE_SYSTEME},
                        {'role': 'user', 'content': texte_utilisateur},
                    ]
                )
                print(f"[⌛] Temps de réponse LLM : {time.time() - start_time:.2f} secondes")

                # Extraction du JSON
                texte_ia = reponse['message']['content'] if isinstance(reponse, dict) else reponse.message.content
                donnees_ia = json.loads(texte_ia.strip())
                
                code_action = donnees_ia.get("code_action", 0)
                cible_recherche = donnees_ia.get("cible_recherche", "").lower().strip()
                reponse_vocale = donnees_ia.get("reponse_vocale", "D'accord, je le fais.")
                
                print(f"[Robot] : {reponse_vocale}")
                parler_direct(reponse_vocale)
                time.sleep(0.5)

                action_terminee = False
                
                # --- APPEL DIRECT À TES FICHIERS ---
                if code_action == 1:
                    print("⚙️ [MATÉRIEL] -> Appel de moteur.avancer_simultane()")
                    moteur.avancer_simultane(vitesse=1.0, duree=5) # Avance 5 secondes
                    moteur.stopper()
                    action_terminee = True
                    
                elif code_action == 2:
                    print("🎵 [MULTIMÉDIA] -> Lecture musique.")
                    action_terminee = True
                    
                elif code_action == 3:
                    print(f"⚙️ [VISION] -> TRACKING PID SUR PLACE pour : '{cible_recherche}'")
                    if cible_recherche in ["red", "green", "blue", "rouge", "vert", "bleu"]:
                        trad = {"red": "rouge", "green": "vert", "blue": "bleu"}
                        color_fr = trad.get(cible_recherche, cible_recherche)
                        # Utilise ton script de tracking couleur (qui gère l'ouverture caméra lui-même)
                        tracking_pid.tracker_couleur_pid(couleur_cible=color_fr)
                    else:
                        # Utilise ton script de tracking YOLO
                        tracking_yolo_pid.tracker_objet_yolo_pid(objet_recherche=cible_recherche)
                    action_terminee = True

                elif code_action == 4:
                    print(f"⚙️ [VISION] -> COMPTAGE activé pour : '{cible_recherche}'")
                    if cible_recherche in ["red", "green", "blue", "rouge", "vert", "bleu"]:
                        trad = {"red": "rouge", "green": "vert", "blue": "bleu"}
                        color_fr = trad.get(cible_recherche, cible_recherche)
                        
                        import color # Nécessaire pour instancier la caméra selon ta logique
                        cam = color.initialiser_camera_couleur()
                        nombre, _ = couleur_comptage.compter_objets_couleur(cam, couleur_recherche=color_fr)
                        cam.stop()
                        
                        phrase_comptage = f"J'ai compté {nombre} objets de couleur {color_fr}."
                        print(f"✅ {phrase_comptage}")
                        parler_direct(phrase_comptage)
                    else:
                        print("Compter des objets YOLO n'est pas encore assigné.")
                    action_terminee = True
                
                elif code_action == 5:
                    print(f"⚙️ [MOTEUR+VISION] -> AVANCER VERS activé pour : '{cible_recherche}'")
                    if cible_recherche in ["red", "green", "blue", "rouge", "vert", "bleu"]:
                        trad = {"red": "rouge", "green": "vert", "blue": "bleu"}
                        color_fr = trad.get(cible_recherche, cible_recherche)
                        tracking_couleur_avance.tracker_et_foncer(couleur_cible=color_fr)
                    else:
                        tracking_yolo_avance.tracker_et_foncer_yolo(classe_cible=cible_recherche)
                    action_terminee = True

                # --- ANNONCE VOCALE DE FIN ---
                if action_terminee:
                    msg_fin = "J'ai terminé l'action demandée."
                    print(f"[Robot] : {msg_fin}")
                    parler_direct(msg_fin)
                
            except json.JSONDecodeError:
                print("❌ L'IA n'a pas renvoyé un JSON valide.")
            except Exception as e:
                print(f"❌ Erreur générale système : {e}")

    except KeyboardInterrupt:
        print("\nArrêt de l'assistant robotique...")
    finally:
        p.terminate()