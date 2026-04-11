#!/usr/bin/env python3
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torchaudio
from cached_path import cached_path
from f5_tts.infer.utils_infer import (
    chunk_text,
    infer_batch_process,
    load_model,
    load_vocoder,
    preprocess_ref_audio_text,
    target_sample_rate,
)
from f5_tts.model import DiT
from f5_tts.model.utils import seed_everything
from tqdm import tqdm

from prepare import prepare_file

try:
    os.add_dll_directory(r"C:\ffmpeg\bin")
except (AttributeError, FileNotFoundError):
    pass

DEVICE = "cuda"
WEIGHTS_PATH = "hf://Misha24-10/F5-TTS_RUSSIAN/F5TTS_v1_Base_v2/model_last_inference.safetensors"
VOCAB_PATH = "hf://Misha24-10/F5-TTS_RUSSIAN/F5TTS_v1_Base/vocab.txt"
AUDIO_DIR = Path("audio")
INPUT_DIR = Path("input")
OUTPUT_DIR = Path("output")


def read_text_file(path: Path) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1251"):
        try:
            return path.read_text(encoding=encoding).strip()
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("unknown", b"", 0, 1, f"Cannot decode {path}")


def discover_voices(audio_dir: Path) -> list[dict[str, Path | str]]:
    voices = []
    for wav_path in sorted(audio_dir.glob("*.wav")):
        txt_path = wav_path.with_suffix(".txt")
        if not txt_path.exists():
            continue
        ref_text = read_text_file(txt_path)
        if not ref_text:
            continue
        voices.append(
            {
                "name": wav_path.stem,
                "wav_path": wav_path,
                "txt_path": txt_path,
                "ref_text": ref_text,
            }
        )
    return voices


def prompt_voice_choice(voices: list[dict[str, Path | str]]) -> dict[str, Path | str]:
    print("Доступные голоса:")
    for index, voice in enumerate(voices, start=1):
        print(f"  {index}. {voice['name']}")

    while True:
        raw_choice = input("Выберите голос по номеру: ").strip()
        if not raw_choice.isdigit():
            print("Введите число из списка.")
            continue
        voice_index = int(raw_choice) - 1
        if 0 <= voice_index < len(voices):
            return voices[voice_index]
        print("Число вне диапазона.")


def discover_input_files(input_dir: Path) -> list[Path]:
    return sorted(path for path in input_dir.glob("*.txt") if path.is_file())


def load_inference_context() -> tuple[object, object]:
    print("Загрузка модели TTS...")
    seed_everything(4242)

    vocoder = load_vocoder(device=DEVICE)
    ckpt_path = str(cached_path(WEIGHTS_PATH))
    vocab_path = str(cached_path(VOCAB_PATH))

    model_cfg = dict(
        dim=1024,
        depth=22,
        heads=16,
        ff_mult=2,
        text_dim=512,
        conv_layers=4,
    )
    model_obj = load_model(DiT, model_cfg, ckpt_path, vocab_file=vocab_path)
    return model_obj, vocoder


def infer_process_sequential(
        ref_audio: str,
        ref_text: str,
        gen_text: str,
        model_obj,
        vocoder,
        cross_fade_duration: float = 0.15,
        nfe_step: int = 64,
        speed: float = 1.0,
        device: str = DEVICE,
):
    audio, sr = torchaudio.load(ref_audio)
    max_chars = int(len(ref_text.encode("utf-8")) / (audio.shape[-1] / sr) * (22 - audio.shape[-1] / sr) * speed)
    gen_text_batches = chunk_text(gen_text, max_chars=max_chars)

    print(f"Генерация аудио в {len(gen_text_batches)} батчах...")

    generated_waves = []
    spectrograms = []
    progress_bar = tqdm(gen_text_batches, desc="Генерация", unit="батч")

    for batch_index, gen_text_batch in enumerate(progress_bar, start=1):
        wav, sr_out, spec = next(
            infer_batch_process(
                (audio, sr),
                ref_text,
                [gen_text_batch],
                model_obj,
                vocoder,
                progress=None,
                cross_fade_duration=0.0,
                nfe_step=nfe_step,
                speed=speed,
                device=device,
            )
        )
        progress_bar.set_postfix_str(f"chunk={batch_index}/{len(gen_text_batches)}")
        if wav is not None:
            generated_waves.append(wav)
            spectrograms.append(spec)

    progress_bar.close()

    if not generated_waves:
        return None, target_sample_rate, None

    final_wave = generated_waves[0]
    for next_wave in generated_waves[1:]:
        cross_fade_samples = int(cross_fade_duration * target_sample_rate)
        cross_fade_samples = min(cross_fade_samples, len(final_wave), len(next_wave))

        if cross_fade_samples <= 0:
            final_wave = np.concatenate([final_wave, next_wave])
            continue

        prev_overlap = final_wave[-cross_fade_samples:]
        next_overlap = next_wave[:cross_fade_samples]
        fade_out = np.linspace(1, 0, cross_fade_samples)
        fade_in = np.linspace(0, 1, cross_fade_samples)
        cross_faded_overlap = prev_overlap * fade_out + next_overlap * fade_in
        final_wave = np.concatenate(
            [final_wave[:-cross_fade_samples], cross_faded_overlap, next_wave[cross_fade_samples:]]
        )

    combined_spectrogram = np.concatenate(spectrograms, axis=1)
    return final_wave, sr_out, combined_spectrogram


def process_text_file(
        txt_path: Path,
        output_path: Path,
        voice: dict[str, Path | str],
        model_obj,
        vocoder,
) -> bool:
    print(f"\nОбработка: {txt_path.name}")
    prepared_path = txt_path.with_suffix(".prepared.txt")
    prepare_file(
        input_path=txt_path,
        output_path=prepared_path,
    )

    raw_text = read_text_file(prepared_path)
    if not raw_text:
        print("Пропущено: файл пустой.")
        return False

    ref_file, ref_text = preprocess_ref_audio_text(str(voice["wav_path"]), str(voice["ref_text"]))
    try:
        wav, sr, _ = infer_process_sequential(
            ref_file,
            ref_text,
            raw_text,
            model_obj,
            vocoder,
            cross_fade_duration=0.15,
            nfe_step=64,
            speed=1,
            device=DEVICE,
        )
        if wav is None:
            print("Ошибка: генерация вернула пустое аудио.")
            return False

        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(output_path, wav, sr)
        print(f"Сохранено: {output_path}")
        return True
    except RuntimeError as error:
        print(f"Ошибка: {error}")
        return False


def main() -> None:
    voices = discover_voices(AUDIO_DIR)
    if not voices:
        raise SystemExit("В папке audio не найдено голосов. Ожидаются пары вида audio/name.wav + audio/name.txt.")

    input_files = discover_input_files(INPUT_DIR)
    if not input_files:
        raise SystemExit("В папке input не найдено .txt файлов.")

    selected_voice = prompt_voice_choice(voices)
    print(f"Выбран голос: {selected_voice['name']}")
    print(f"Найдено входных файлов: {len(input_files)}")

    model_obj, vocoder = load_inference_context()

    success_count = 0
    for txt_path in input_files:
        output_path = OUTPUT_DIR / f"{txt_path.stem}.wav"
        if process_text_file(txt_path, output_path, selected_voice, model_obj, vocoder):
            success_count += 1

    print(f"\nГотово: {success_count}/{len(input_files)} файлов сохранено в {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
