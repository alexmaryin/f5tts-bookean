#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path

# На Windows FFmpeg должен быть доступен и для DLL, и для subprocess (pydub).
# Настраиваем это до импорта torch/torchaudio/f5_tts.
_FFMPEG_DLL_HANDLES = []
if sys.platform == "win32":
    _ffmpeg_bin = Path(os.environ.get("FFMPEG_BIN", r"C:\ffmpeg\bin"))
    if _ffmpeg_bin.is_dir():
        os.environ["PATH"] = f"{_ffmpeg_bin}{os.pathsep}{os.environ.get('PATH', '')}"
        try:
            _FFMPEG_DLL_HANDLES.append(os.add_dll_directory(str(_ffmpeg_bin)))
        except (AttributeError, FileNotFoundError, OSError):
            pass

import numpy as np
import soundfile as sf
import torch
import torchaudio
from cached_path import cached_path
from f5_tts.infer.utils_infer import (
    chunk_text,
    hop_length,
    load_model,
    load_vocoder,
    preprocess_ref_audio_text,
    target_rms,
    target_sample_rate,
)
from f5_tts.model import DiT
from f5_tts.model.utils import convert_char_to_pinyin, seed_everything
from tqdm import tqdm

from prepare import prepare_file

BASE_DIR = Path(__file__).resolve().parent
DEVICE = "cuda"
WEIGHTS_PATH = "hf://Misha24-10/F5-TTS_RUSSIAN/F5TTS_v1_Base_v2/model_last_inference.safetensors"
VOCAB_PATH = "hf://Misha24-10/F5-TTS_RUSSIAN/F5TTS_v1_Base/vocab.txt"
AUDIO_DIR = BASE_DIR / "audio"
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"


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
    return sorted(
        path
        for path in input_dir.glob("*.txt")
        if path.is_file() and not path.name.endswith(".prepared.txt")
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Генератор аудиокниг на основе F5-TTS")
    parser.add_argument("--audio-dir", type=Path, default=AUDIO_DIR, help="Папка с референсными голосами")
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR, help="Папка с входными .txt")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Папка для готовых .wav")
    parser.add_argument("--voice", help="Имя голоса из audio/ (без интерактивного выбора)")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Пропускать файлы, для которых уже существует непустой выходной WAV",
    )
    parser.add_argument("--nfe-step", type=int, default=32, help="Количество шагов сэмплирования")
    parser.add_argument("--speed", type=float, default=1.0, help="Скорость речи")
    parser.add_argument("--cross-fade", type=float, default=0.15, help="Cross-fade между чанками, сек")
    return parser.parse_args(argv)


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


def _combine_waves(generated_waves, cross_fade_duration: float, sample_rate: int):
    if not generated_waves:
        return None
    if len(generated_waves) == 1:
        return np.asarray(generated_waves[0])

    dtype = np.result_type(*(wave.dtype for wave in generated_waves))
    cross_fade_samples = int(cross_fade_duration * sample_rate)

    overlaps = []
    total_len = len(generated_waves[0])
    for next_wave in generated_waves[1:]:
        overlap = max(0, min(cross_fade_samples, total_len, len(next_wave)))
        overlaps.append(overlap)
        total_len += len(next_wave) - overlap

    final_wave = np.empty(total_len, dtype=dtype)
    pos = len(generated_waves[0])
    final_wave[:pos] = generated_waves[0]

    for next_wave, overlap in zip(generated_waves[1:], overlaps):
        if overlap <= 0:
            final_wave[pos:pos + len(next_wave)] = next_wave
            pos += len(next_wave)
            continue

        prev_overlap = final_wave[pos - overlap:pos]
        next_overlap = next_wave[:overlap]
        fade_out = np.linspace(1, 0, overlap)
        fade_in = np.linspace(0, 1, overlap)
        blended = prev_overlap * fade_out + next_overlap * fade_in
        final_wave[pos - overlap:pos] = blended.astype(dtype, copy=False)
        remaining = next_wave[overlap:]
        final_wave[pos:pos + len(remaining)] = remaining
        pos += len(remaining)

    return final_wave[:pos]


@dataclass
class ReferenceContext:
    ref_text: str
    ref_audio_len: int
    duration_sec: float
    cond_mel: torch.Tensor
    output_scale: float


def prepare_reference_context(
    ref_audio: str,
    ref_text: str,
    model_obj,
    device: str = DEVICE,
) -> ReferenceContext:
    audio, sr = torchaudio.load(ref_audio)
    if audio.shape[0] > 1:
        audio = torch.mean(audio, dim=0, keepdim=True)
    duration_sec = audio.shape[-1] / sr

    rms = torch.sqrt(torch.mean(torch.square(audio)))
    output_scale = 1.0
    if rms < target_rms:
        output_scale = float((rms / target_rms).item())
        audio = audio * target_rms / rms
    if sr != target_sample_rate:
        resampler = torchaudio.transforms.Resample(sr, target_sample_rate)
        audio = resampler(audio)
    audio = audio.to(device)

    with torch.inference_mode():
        cond_mel = model_obj.mel_spec(audio)
        cond_mel = cond_mel.permute(0, 2, 1)

    return ReferenceContext(
        ref_text=ref_text,
        ref_audio_len=audio.shape[-1] // hop_length,
        duration_sec=duration_sec,
        cond_mel=cond_mel,
        output_scale=output_scale,
    )


def _infer_chunk(
    ref_context: ReferenceContext,
    gen_text: str,
    model_obj,
    vocoder,
    nfe_step: int = 32,
    speed: float = 1.0,
) -> np.ndarray:
    text_list = [f"{ref_context.ref_text}{gen_text}"]
    final_text_list = convert_char_to_pinyin(text_list)

    ref_audio_len = ref_context.ref_audio_len
    ref_text_len = len(ref_context.ref_text.encode("utf-8"))
    local_speed = speed
    if len(gen_text.encode("utf-8")) < 10:
        local_speed = speed * 0.3
    gen_text_len = len(gen_text.encode("utf-8"))
    duration = ref_audio_len + int(ref_audio_len / ref_text_len * gen_text_len / local_speed)

    with torch.inference_mode():
        generated, _ = model_obj.sample(
            cond=ref_context.cond_mel,
            text=final_text_list,
            duration=duration,
            steps=nfe_step,
            cfg_strength=2.0,
            sway_sampling_coef=-1,
        )
        generated = generated.to(torch.float32)
        generated = generated[:, ref_audio_len:, :]
        generated = generated.permute(0, 2, 1)
        generated_wave = vocoder.decode(generated)
        if ref_context.output_scale != 1.0:
            generated_wave = generated_wave * ref_context.output_scale
        return generated_wave.squeeze().cpu().numpy()


def infer_process(
        ref_context: ReferenceContext,
        gen_text: str,
        model_obj,
        vocoder,
        cross_fade_duration: float = 0.15,
        nfe_step: int = 32,
        speed: float = 1.0,
) -> tuple[np.ndarray | None, int, bool]:
    max_chars = max(
        50,
        int(
            len(ref_context.ref_text.encode("utf-8"))
            / ref_context.duration_sec
            * (22 - ref_context.duration_sec)
            * speed
        ),
    )
    gen_text_batches = chunk_text(gen_text, max_chars=max_chars)

    print(f"Генерация аудио в {len(gen_text_batches)} чанках...")

    generated_waves = []
    sample_rate = target_sample_rate
    interrupted = False
    progress_bar = tqdm(gen_text_batches, desc="Генерация", unit="чанк")

    try:
        for chunk_index, gen_text_batch in enumerate(progress_bar, start=1):
            wav = _infer_chunk(
                ref_context,
                gen_text_batch,
                model_obj,
                vocoder,
                nfe_step=nfe_step,
                speed=speed,
            )
            generated_waves.append(wav)
            progress_bar.set_postfix_str(f"chunk={chunk_index}/{len(gen_text_batches)}")
    except KeyboardInterrupt:
        interrupted = True
        print("\n⚠ Генерация прервана пользователем.")
    finally:
        progress_bar.close()

    if not generated_waves:
        return None, sample_rate, interrupted

    final_wave = _combine_waves(generated_waves, cross_fade_duration, sample_rate)
    return final_wave, sample_rate, interrupted


def process_text_file(
        txt_path: Path,
        output_path: Path,
        ref_context: ReferenceContext,
        model_obj,
        vocoder,
        nfe_step: int = 32,
        speed: float = 1.0,
        cross_fade_duration: float = 0.15,
) -> bool:
    print(f"\nОбработка: {txt_path.name}")
    prepared_path = txt_path.with_suffix(".prepared.txt")
    try:
        prepare_file(
            input_path=txt_path,
            output_path=prepared_path,
        )

        raw_text = read_text_file(prepared_path)
        if not raw_text:
            print("Пропущено: файл пустой.")
            return False

        wav, sr, interrupted = infer_process(
            ref_context,
            raw_text,
            model_obj,
            vocoder,
            cross_fade_duration=cross_fade_duration,
            nfe_step=nfe_step,
            speed=speed,
        )

        if interrupted:
            if wav is not None:
                partial_path = output_path.with_name(f"{output_path.stem}.partial{output_path.suffix}")
                partial_path.parent.mkdir(parents=True, exist_ok=True)
                sf.write(partial_path, wav, sr)
                print(f"⚠ Частичное аудио сохранено: {partial_path}")
            raise KeyboardInterrupt

        if wav is None:
            print("Ошибка: генерация вернула пустое аудио.")
            return False

        output_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(output_path, wav, sr)
        print(f"Сохранено: {output_path}")
        return True
    except Exception as error:
        print(f"Ошибка при обработке {txt_path.name}: {type(error).__name__}: {error}")
        if not isinstance(error, RuntimeError):
            traceback.print_exc()
        if DEVICE.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return False


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    voices = discover_voices(args.audio_dir)
    if not voices:
        raise SystemExit(
            "В папке audio не найдено голосов. Ожидаются пары вида audio/name.wav + audio/name.txt."
        )

    input_files = discover_input_files(args.input_dir)
    if not input_files:
        raise SystemExit("В папке input не найдено .txt файлов.")

    if args.voice:
        selected_voice = next((voice for voice in voices if voice["name"] == args.voice), None)
        if selected_voice is None:
            available = ", ".join(str(voice["name"]) for voice in voices)
            raise SystemExit(f"Голос «{args.voice}» не найден. Доступны: {available}")
    else:
        selected_voice = prompt_voice_choice(voices)

    print(f"Выбран голос: {selected_voice['name']}")
    print(f"Найдено входных файлов: {len(input_files)}")

    try:
        ref_file, ref_text = preprocess_ref_audio_text(
            str(selected_voice["wav_path"]),
            str(selected_voice["ref_text"]),
        )
    except Exception as error:
        raise SystemExit(f"Ошибка подготовки референсного аудио: {error}")

    model_obj, vocoder = load_inference_context()
    try:
        ref_context = prepare_reference_context(ref_file, ref_text, model_obj)
    except Exception as error:
        raise SystemExit(f"Ошибка подготовки референсного аудио: {error}")

    success_count = 0
    skipped_files: list[str] = []
    failed_files: list[str] = []
    interrupted = False

    try:
        for txt_path in input_files:
            output_path = args.output_dir / f"{txt_path.stem}.wav"
            if args.skip_existing and output_path.exists() and output_path.stat().st_size > 0:
                print(f"\nПропущено (уже существует): {output_path}")
                skipped_files.append(txt_path.name)
                continue

            if process_text_file(
                txt_path,
                output_path,
                ref_context,
                model_obj,
                vocoder,
                nfe_step=args.nfe_step,
                speed=args.speed,
                cross_fade_duration=args.cross_fade,
            ):
                success_count += 1
            else:
                failed_files.append(txt_path.name)
    except KeyboardInterrupt:
        interrupted = True
        print("\n⚠ Работа прервана пользователем.")

    print(f"\nГотово: {success_count}/{len(input_files)} файлов сохранено в {args.output_dir}")
    if skipped_files:
        print(f"Пропущено (уже существуют): {len(skipped_files)}")
    if failed_files:
        print(f"Не удалось обработать ({len(failed_files)}):")
        for name in failed_files:
            print(f"  - {name}")
    if interrupted:
        print("Запуск можно продолжить с флагом --skip-existing.")


if __name__ == "__main__":
    main()
