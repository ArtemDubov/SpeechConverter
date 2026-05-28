import os
import tempfile
import time
import threading
from flask import Flask, render_template, request, jsonify, send_file
from faster_whisper import WhisperModel
from deep_translator import GoogleTranslator
from gtts import gTTS
import pygame

print("Загружаю модель распознавания...")
model = WhisperModel('large-v3', device='cpu', compute_type='int8')
print("Модель готова!")

# Инициализация pygame для воспроизведения
pygame.mixer.init()

app = Flask(__name__)

def play_audio_async(file_path):
    """Воспроизводит аудио в отдельном потоке"""
    def play():
        try:
            pygame.mixer.music.load(file_path)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                time.sleep(0.1)
        finally:
            # Удаляем файл после воспроизведения
            try:
                os.unlink(file_path)
            except:
                pass
    
    thread = threading.Thread(target=play)
    thread.daemon = True
    thread.start()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/transcribe', methods=['POST'])
def transcribe():
    audio_file = request.files['audio']
    
    with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp:
        audio_file.save(tmp.name)
        tmp_path = tmp.name
    
    try:
        segments, _ = model.transcribe(tmp_path)
        text = ' '.join([segment.text for segment in segments])
    finally:
        os.unlink(tmp_path)
    
    return jsonify({'text': text})

@app.route('/translate', methods=['POST'])
def translate():
    data = request.json
    text = data.get('text', '')
    target = data.get('target', 'ru')
    
    try:
        translator = GoogleTranslator(source='auto', target=target)
        translated = translator.translate(text)
        return jsonify({'translated': translated})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/speak', methods=['POST'])
def speak():
    data = request.json
    text = data.get('text', '')
    lang = data.get('lang', 'ru')
    
    if not text:
        return jsonify({'error': 'Нет текста'}), 400
    
    try:
        # Создаем временный файл с речью
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as tmp:
            tts = gTTS(text=text, lang=lang, slow=False)
            tts.save(tmp.name)
            tmp_path = tmp.name
        
        # Воспроизводим асинхронно
        play_audio_async(tmp_path)
        
        return jsonify({'status': 'playing'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5001, host='0.0.0.0')
