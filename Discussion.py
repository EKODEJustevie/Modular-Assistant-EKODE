import os
import time
import speech_recognition as sr
from google import genai
from gtts import gTTS
import pygame

# Initialisation du client Gemini avec votre clé API
# Modèle recommandé pour la rapidité sur Raspberry Pi : gemini-2.5-flash
API_KEY = "AIzaSyAL5oV5rxMbYqaxGsYsx-I3N4PUdfvt7b8"
client = genai.Client(api_key=API_KEY)

def listen_to_user():
    """Écoute l'utilisateur via le micro et convertit la voix en texte (STT)"""
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("\n🎤 Je vous écoute... Posez votre question.")
        # Ajustement automatique au bruit ambiant de la pièce
        recognizer.adjust_for_ambient_noise(source, duration=1)
        try:
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=10)
            print("⏳ Traduction de votre voix...")
            text = recognizer.recognize_google(audio, language="fr-FR")
            print(f"🗣️ Vous : {text}")
            return text
        except sr.UnknownValueError:
            print("❌ Je n'ai pas compris l'audio.")
            return None
        except sr.RequestError:
            print("❌ Erreur de connexion au service de reconnaissance vocale.")
            return None
        except Exception as e:
            print(f"❌ Erreur : {e}")
            return None

def speak_response(text):
    """Convertit le texte de Gemini en parole et le joue (TTS)"""
    print(f"🤖 Gemini : {text}")
    
    # Génération du fichier audio en français avec gTTS
    tts = gTTS(text=text, lang='fr')
    filename = "response.mp3"
    tts.save(filename)
    
    # Initialisation de pygame pour lire le fichier audio
    pygame.mixer.init()
    pygame.mixer.music.load(filename)
    pygame.mixer.music.play()
    
    # Attendre la fin de la lecture audio avant de continuer
    while pygame.mixer.music.get_busy():
        time.sleep(0.1)
        
    pygame.mixer.quit()
    
    # Nettoyage du fichier temporaire
    if os.path.exists(filename):
        os.remove(filename)

def main():
    speak_response("Bonjour ! Votre assistant Gemini est prêt. Je vous écoute.")
    
    while True:
        user_input = listen_to_user()
        
        if user_input:
            # Commandes de sortie
            if "quitter" in user_input.lower() or "stop" in user_input.lower():
                speak_response("Au revoir !")
                break
                
            try:
                # Requête à l'API Gemini
                response = client.models.generate_content(
                    model='gemini-2.5-flash',
                    contents=user_input
                )
                
                # Récupération et lecture de la réponse
                reply_text = response.text
                speak_response(reply_text)
                
            except Exception as e:
                print(f"Erreur API Gemini : {e}")
                speak_response("Désolé, j'ai eu un problème pour contacter l'API Gemini.")

if __name__ == "__main__":
    main()