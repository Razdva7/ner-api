"""Голос -> текст. Модель GigaAM-v3 (Сбер), запускается локально на CPU."""
import tarfile
import urllib.request
import wave
from pathlib import Path

import numpy as np

NAME = "sherpa-onnx-nemo-ctc-punct-giga-am-v3-russian-2025-12-16"
URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{NAME}.tar.bz2"
CACHE = Path.home() / ".cache" / "ner-api"
MAX_SECONDS = 25


def load_recognizer():
    import sherpa_onnx

    folder = CACHE / NAME
    if not (folder / "tokens.txt").exists() or not (folder / "model.int8.onnx").exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        archive, _ = urllib.request.urlretrieve(URL)
        with tarfile.open(archive) as tar:
            tar.extractall(CACHE, filter="data")
        Path(archive).unlink()
    return sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
        model=str(folder / "model.int8.onnx"), tokens=str(folder / "tokens.txt"), num_threads=2
    )


def read_wav(file):
    """WAV 16 бит -> (моно-сигнал от -1 до 1, частота)."""
    with wave.open(file) as w:
        rate, channels = w.getframerate(), w.getnchannels()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return data.reshape(-1, channels).mean(axis=1).astype(np.float32) / 32768, rate


def transcribe(recognizer, file):
    samples, rate = read_wav(file)
    if len(samples) > MAX_SECONDS * rate:
        raise ValueError(f"Запись длиннее {MAX_SECONDS} секунд, надиктуйте короче.")
    # Полсекунды тишины по краям: без неё модель хуже слышит первое и последнее слово.
    samples = np.pad(samples, rate // 2)
    stream = recognizer.create_stream()
    stream.accept_waveform(rate, samples)
    recognizer.decode_stream(stream)
    return stream.result.text.strip()
