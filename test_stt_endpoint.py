import urllib.request
import io
import wave
import time

# Create a 2-second silent 16kHz WAV
wav_io = io.BytesIO()
with wave.open(wav_io, 'wb') as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(16000)
    wf.writeframes(b'\x00' * 32000 * 2)
raw_wav = wav_io.getvalue()

boundary = '----AIRABoundary12345'
part_header = (
    f'--{boundary}\r\n'
    'Content-Disposition: form-data; name="audio"; filename="speech.wav"\r\n'
    'Content-Type: audio/wav\r\n\r\n'
).encode('utf-8')
part_footer = f'\r\n--{boundary}--\r\n'.encode('utf-8')

body = part_header + raw_wav + part_footer

req = urllib.request.Request(
    'http://127.0.0.1:8000/api/stt',
    data=body,
    headers={
        'Content-Type': f'multipart/form-data; boundary={boundary}',
        'Origin': 'http://127.0.0.1:5503'
    }
)

t0 = time.time()
print('Sending audio to http://127.0.0.1:8000/api/stt...')
try:
    with urllib.request.urlopen(req, timeout=15) as resp:
        print('STT HTTP Status:', resp.getcode())
        print('STT Response:', resp.read().decode())
        print('Elapsed time:', round(time.time() - t0, 3), 's')
except Exception as e:
    print('STT Error:', e)
