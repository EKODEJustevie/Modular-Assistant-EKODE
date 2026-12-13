import pyaudio
import json
from vosk import KaldiRecognizer
import os
import random
import time

from keyWord import (
    initialiser_modele, trouver_carte_audio, 
    ecouter_mots_cles, MODEL_PATH, TARGET_RATE
)
from tTS import parler_direct

# 1. Tes actions qui retournent simplement 1, 2 ou 3
def action_allumer(): return 1
def action_eteindre(): return 2
def action_statut(): return 3

MES_ACTIONS = {
    "allumer": action_allumer,
    "éteindre": action_eteindre,
    "statut": action_statut
}

phrases_bienvenue = [
    "Bonjour Ekode ! Ravi de te revoir. Que faisons-nous aujourd'hui ?",
    "Système initialisé. Tous les voyants de la Raspberry Pi 5 sont au vert.",
    "Alerte ! Niveau de café trop bas dans l'organisme de l'utilisateur.",
    "Bonjour. Je suis ton assistant local, prêt à exécuter tes ordres."
]

def phraseBvn():
    phrase_choisie = random.choice(phrases_bienvenue) 
    print(f"Assistant dit : '{phrase_choisie}'")  
    parler_direct(phrase_choisie)


def parleAUser(phraseX):
    print(f"Assistant dit : '{phraseX}'")  
    parler_direct(phraseX)


# 2. Initialisation standard
model = initialiser_modele(MODEL_PATH)
p = pyaudio.PyAudio()

# MODIFICATION : On trouve juste l'index, on n'ouvre pas le flux tout de suite
idx_carte = trouver_carte_audio(p)

liste_grammaire = list(MES_ACTIONS.keys()) + ["[unk]"]
rec = KaldiRecognizer(model, TARGET_RATE, json.dumps(liste_grammaire))

# 3. La boucle principale
print("\n>>> Système prêt, parlez maintenant...")
phraseBvn()

time.sleep(0.5)

try:
    while True:
        parleAUser("que puis-je faire pour vous ?")
        time.sleep(0.5)
        code_action = ecouter_mots_cles(p, idx_carte, rec, MES_ACTIONS)
        
        # Si la fonction a renvoyé quelque chose (1, 2 ou 3)
        if code_action is not None:
            print(f"Code reçu par le script principal : {code_action}")
            
            if code_action == 1:
                print("-> Allumage en cours...")
            elif code_action == 2:
                print("-> Extinction en cours...")
            elif code_action == 3:
                print("-> Vérification du statut...")
                
            print("-" * 40)

except KeyboardInterrupt:
    print("\nArrêt...")
finally:
    # On nettoie uniquement l'instance PyAudio globale
    p.terminate()