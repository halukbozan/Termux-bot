import logging
import os

def setup_logger():
    # Logs klasörü yoksa oluştur
    if not os.path.exists('logs'):
        os.makedirs('logs')
        
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler("logs/bot.log"),
            logging.StreamHandler() # Hem dosyaya hem terminale yazar
        ]
    )
    return logging.getLogger("OMNIPOTENT")

logger = setup_logger()

