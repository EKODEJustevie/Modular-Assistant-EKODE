import subprocess
import os

def parler_direct(texte):
    model_path = os.path.expanduser("~/piper_voices/fr_FR-upmc-medium.onnx")
    if not os.path.exists(model_path):
        print(f"Erreur : Le modèle est introuvable à l'emplacement : {model_path}")
        return

    # Configuration des commandes pour PipeWire (flux WAV direct)
    commande_piper = f"piper --model {model_path} --output_file -"
    commande_aplay = "pw-play -"
    
    # On initialise les variables à None pour le bloc 'finally'
    process_piper = None
    process_aplay = None
    
    try:
        # On lance Piper
        process_piper = subprocess.Popen(
            commande_piper, shell=True, 
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, # Redirige les logs Piper pour ne pas polluer
            text=False
        )
        
        # On lance pw-play en lui injectant la sortie de Piper
        process_aplay = subprocess.Popen(
            commande_aplay, shell=True, 
            stdin=process_piper.stdout
        )
        
        # On envoie le texte à Piper
        process_piper.stdin.write(texte.encode('utf-8'))
        process_piper.stdin.close()
        
        # --- LA CORRECTION ULTRA-CRUCIALE ICI ---
        process_aplay.wait()  # On attend que l'enceinte finisse de jouer
        process_piper.wait()  # On attend que le moteur Piper s'arrête proprement
        
    except Exception as e:
        print(f"Une erreur est survenue lors de la synthèse vocale : {e}")
        
    finally:
        # Nettoyage de sécurité absolu pour restituer le matériel à PyAudio
        if process_aplay and process_aplay.poll() is None:
            process_aplay.terminate()
        if process_piper and process_piper.poll() is None:
            process_piper.terminate()

if __name__ == "__main__":
    phrase = "Configuration réussie ! Je parle maintenant en direct dans ton enceinte bluetooth, sans créer de fichier temporaire."
    print("Synthèse vocale en cours de diffusion...")
    parler_direct(phrase)