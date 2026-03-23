
#!/usr/bin/env python3
"""YouTube Auto Sub - Automated Video Subtitling Pipeline."""

import argparse
import asyncio
import re
import shutil
import time

import torch

import src.engines
import src.media
import src.youtube


STRICT_SYNC_MAX_LAG = 0.0
TTS_REWRITE_MAX_RETRIES = 2


_META_PREFIX_RE = re.compile(
    r"^\s*(?:"
    r"(?:translation|translated text|target text|current translation|revised translation|revision|result)(?:\s+is)?"
    r"|"
    r"(?:当前|本句|这一句)?(?:译文|翻译)(?:修订)?(?:结果)?(?:是|为)?"
    r"|"
    r"(?:修订后|修订版|译文修订|翻译结果|修订结果)"
    r")\s*[：:]?\s*",
    flags=re.I,
)


def _checkDeps() -> None:
    from shutil import which
    missing = []
    if not which("ffmpeg"):
        missing.append("ffmpeg")
    if not which("ffprobe"):
        missing.append("ffprobe")
    if missing:
        print(f"[!] CRITICAL: Missing dependencies: {', '.join(missing)}")
        raise SystemExit(1)
    print(f"[*] PyTorch {torch.__version__} | CUDA Available: {torch.cuda.is_available()}")


def _cleanup() -> None:
    max_retries = 5
    for attempt in range(max_retries):
        try:
            if src.engines.TEMP_DIR.exists():
                shutil.rmtree(src.engines.TEMP_DIR)
            src.engines.TEMP_DIR.mkdir(parents=True, exist_ok=True)
            return
        except PermissionError:
            wait_time = 0.5 * (2 ** attempt)
            print(f"[-] File locked (attempt {attempt + 1}/{max_retries}). Retrying in {wait_time}s...")
            time.sleep(wait_time)


def _sanitize_tts_text(text: str) -> str:
    text = re.sub(r"\s+", " ", (text or "").strip())
    text = text.replace("“", '"').replace("”", '"').replace("’", "'")
    prev = None
    while text and text != prev:
        prev = text
        text = _META_PREFIX_RE.sub("", text).strip()
    text = re.sub(r"^[\-–—:;,.!?\s]+", "", text)
    text = re.sub(r"[\s]+$", "", text)
    return text.strip()


def _pick_tts_candidates(chunk: dict) -> list[str]:
    candidates: list[str] = []
    primary = chunk.get("subtitle_trans_text") or chunk.get("trans_text", "")
    for value in [primary, _sanitize_tts_text(primary)]:
        value = _sanitize_tts_text(value)
        if value and value not in candidates:
            candidates.append(value)
    if not candidates:
        fallback = _sanitize_tts_text(chunk.get("text", ""))
        if fallback:
            candidates.append(fallback)
    return candidates


def main() -> None:
    parser = argparse.ArgumentParser(description="YouTube Auto Sub - Automated Video Subtitling")
    parser.add_argument("url", help="YouTube video URL to subtitle")
    parser.add_argument("--lang", "-l", default="es", help="Target language ISO code")
    parser.add_argument("--browser", "-b", help="Browser to extract cookies from")
    parser.add_argument("--cookies", "-c", help="Path to cookies.txt file")
    parser.add_argument("--gpu", action="store_true", help="Use GPU acceleration for Whisper")
    parser.add_argument("--whisper_model", "-wm", help="Whisper model override")
    parser.add_argument("--gender", "-g", default="female", choices=["female", "male"], help="TTS voice gender")
    parser.add_argument("--translator", choices=["google", "llm"], default="google", help="Translation backend")
    parser.add_argument("--llm_model", default="deepseek-v3", help="LLM model name for --translator llm")
    parser.add_argument("--source_lang", default=None, help="Source language code hint")
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("YOUTUBE AUTO SUB - INITIALIZING")
    print("=" * 60)
    _checkDeps()
    _cleanup()

    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    print(f"[*] Using device: {device.upper()}")

    if args.whisper_model:
        src.engines.ASR_MODEL = args.whisper_model
        print(f"[*] Using specified Whisper model: {args.whisper_model}")
    else:
        print(f"[*] Auto-selected Whisper model: {src.engines.ASR_MODEL}")

    engine = src.engines.Engine(device, translator_backend=args.translator, llm_model=args.llm_model)

    print(f"\n{'='*60}\nSTEP 1: DOWNLOADING CONTENT\n{'='*60}")
    videoPath, audioPath = src.youtube.downloadMedia(args.url, browser=args.browser, cookies_file=args.cookies)
    print(f"[+] Video downloaded: {videoPath}")
    print(f"[+] Audio extracted: {audioPath}")
    video_duration = src.media.get_duration(videoPath)
    if video_duration > 0:
        print(f"[*] Video duration: {video_duration:.2f}s")

    print(f"\n{'='*60}\nSTEP 2: SPEECH TRANSCRIPTION\n{'='*60}")
    raw_segments = engine.transcribeSafe(audioPath, source_lang=args.source_lang)
    print(f"[+] Transcription complete: {len(raw_segments)} segments")

    print(f"\n{'='*60}\nSTEP 3: INTELLIGENT CHUNKING\n{'='*60}")
    if args.translator == "llm":
        chunks = src.engines.llm_sentence_chunk(raw_segments, getattr(engine, "translator", None))
    else:
        chunks = src.engines.smartChunk(raw_segments)
    chunks = src.engines.stitch_bad_chunk_boundaries(chunks)
    chunks = src.engines.enrich_chunks_with_timing_context(chunks)
    print(f"[+] Optimized {len(raw_segments)} raw segments into {len(chunks)} chunks")

    print(f"\n{'='*60}\nSTEP 4: TIMELINE-AWARE TRANSLATION ({args.lang.upper()})\n{'='*60}")
    texts = [c["text"] for c in chunks]
    translated_texts = engine.translateSafe(texts, args.lang, source_lang=args.source_lang, chunks=chunks)
    translated_texts = src.engines.light_adjacent_repeat_cleanup(chunks, translated_texts, args.lang)
    for i, chunk in enumerate(chunks):
        translated = _sanitize_tts_text(translated_texts[i] if i < len(translated_texts) else "")
        if not translated:
            translated = _sanitize_tts_text(chunk.get("text", ""))
            print(f"[!] Empty translation for chunk {i}; falling back to source text.")
        chunk["trans_text"] = translated
        chunk["subtitle_trans_text"] = translated
    if chunks:
        print(f"[*] Sample: {chunks[0]['text'][:50]!r} -> {chunks[0]['trans_text'][:50]!r}")

    print(f"\n{'='*60}\nSTEP 5: TTS GENERATION\n{'='*60}")
    for i, chunk in enumerate(chunks):
        chunk["tts_raw_audio"] = None
        chunk["processed_audio"] = None
        chunk["processed_audio_dur"] = 0.0
        chunk["raw_dur"] = max(0.01, float(chunk["end"] - chunk["start"]))
        candidates = _pick_tts_candidates(chunk)
        if not candidates:
            continue
        lower, ideal, upper = src.engines._timing_band_for_chunk(chunk, max_local_lag=STRICT_SYNC_MAX_LAG)
        best = None
        attempt_queue = list(candidates)
        seen = set(attempt_queue)
        attempts = 0
        while attempt_queue and attempts < 8:
            tts_text = _sanitize_tts_text(attempt_queue.pop(0))
            if not tts_text:
                continue
            tts_path = src.engines.TEMP_DIR / f"tts_{i:04d}_{attempts}.mp3"
            tts_rate = engine.calcRate(tts_text, ideal, original_text=chunk.get("text", ""))
            try:
                asyncio.run(engine.synthesize(tts_text, args.lang, tts_path, gender=args.gender, rate=tts_rate))
                raw_dur = src.media.get_duration(tts_path)
                if raw_dur <= 0.03:
                    attempts += 1
                    continue
                score = abs(raw_dur - ideal)
                if raw_dur < lower:
                    score += (lower - raw_dur) * 2.2
                elif raw_dur > upper:
                    score += (raw_dur - upper) * 3.0
                candidate_info = {
                    "tts_text": tts_text,
                    "tts_path": tts_path,
                    "raw_dur": raw_dur,
                    "score": score,
                }
                if best is None or score < best["score"]:
                    best = candidate_info
                if lower - 0.02 <= raw_dur <= upper + 0.02:
                    best = candidate_info
                    break
            except Exception as e:
                print(f"[!] TTS failed for chunk {i} attempt {attempts + 1}: {e}")
            attempts += 1
        if best is not None:
            chunk["tts_text"] = best["tts_text"]
            chunk["tts_raw_audio"] = best["tts_path"]
            chunk["raw_dur"] = best["raw_dur"]
        else:
            print(f"[!] No readable TTS audio for chunk {i}; will insert silence fallback.")

    print(f"\n{'='*60}\nSTEP 6: AUDIO TIMING PLAN\n{'='*60}")
    chunks = src.engines.plan_sync_first_dub_timing(chunks, video_duration=video_duration, max_shift=STRICT_SYNC_MAX_LAG)
    for i, chunk in enumerate(chunks):
        raw_audio = chunk.get("tts_raw_audio")
        if not raw_audio:
            chunk["processed_audio"] = None
            chunk["processed_audio_dur"] = max(0.01, float(chunk.get("dub_end", chunk["end"])) - float(chunk.get("dub_start", chunk["start"])))
            continue
        speed = float(chunk.get("dub_speed", 1.0))
        target_dur = max(0.01, float(chunk.get("dub_end", chunk["end"])) - float(chunk.get("dub_start", chunk["start"])))
        processed_path = src.media.process_audio_for_slot(raw_audio, speed, target_dur, suffix=f"slot_{i:04d}")
        chunk["processed_audio"] = processed_path
        actual_dur = src.media.get_duration(processed_path)
        if actual_dur <= 0.01:
            actual_dur = max(0.01, chunk.get("raw_dur", target_dur) / max(speed, 1e-6))
        chunk["processed_audio_dur"] = actual_dur

    for _ in range(2):
        chunks = src.engines.apply_local_drift_correction(chunks, video_duration=video_duration, max_local_lag=STRICT_SYNC_MAX_LAG)
        needs_reprocess = False
        for i, chunk in enumerate(chunks):
            if not chunk.get("needs_reprocess") or not chunk.get("tts_raw_audio"):
                continue
            needs_reprocess = True
            corrected_path = src.media.process_audio_for_slot(
                chunk["tts_raw_audio"],
                float(chunk.get("dub_speed", 1.0)),
                max(0.01, float(chunk.get("dub_end", chunk.get("end", 0.0))) - float(chunk.get("dub_start", chunk.get("start", 0.0)))),
                suffix=f"corr_{i:04d}",
            )
            chunk["processed_audio"] = corrected_path
            corrected_dur = src.media.get_duration(corrected_path)
            if corrected_dur <= 0.01:
                corrected_dur = max(0.01, float(chunk.get("raw_dur", 0.0)) / max(float(chunk.get("dub_speed", 1.0)), 1e-6))
            chunk["processed_audio_dur"] = corrected_dur
            chunk.pop("needs_reprocess", None)
        chunks = src.engines.finalize_dub_timing_from_audio(chunks, video_duration=video_duration, max_local_lag=STRICT_SYNC_MAX_LAG)
        if not needs_reprocess:
            break

    if video_duration > 0 and chunks:
        last = chunks[-1]
        overflow = float(last.get("dub_end", 0.0)) - max(0.0, video_duration - 0.03)
        if overflow > 0.02 and last.get("processed_audio"):
            prev_end = float(chunks[-2].get("dub_end", 0.0)) if len(chunks) > 1 else 0.0
            earliest_start = max(0.0, float(last.get("start", 0.0)))
            earliest_start = max(earliest_start, prev_end + 0.03)
            allowed = max(0.20, (video_duration - 0.03) - earliest_start)
            current_dur = max(0.01, float(last.get("processed_audio_dur", 0.0)))
            if current_dur > allowed + 0.02:
                factor = current_dur / allowed
                new_speed = min(float(last.get("dub_speed", 1.0)) * factor * 1.01, 1.22)
                print(f"[*] Tightening final chunk slightly to finish before video end (speed={new_speed:.3f})")
                processed_path = src.media.process_audio_for_slot(last["tts_raw_audio"], new_speed, allowed, suffix="lastfit")
                last["processed_audio"] = processed_path
                last["processed_audio_dur"] = max(0.01, src.media.get_duration(processed_path))
                last["dub_speed"] = new_speed
                chunks[-1] = last
                chunks = src.engines.finalize_dub_timing_from_audio(chunks, video_duration=video_duration, max_local_lag=STRICT_SYNC_MAX_LAG)

    display_segments = src.engines.build_display_segments(chunks)
    subtitle_path = src.engines.TEMP_DIR / "subtitles.srt"
    src.media.generate_srt(display_segments, subtitle_path)
    print(f"[+] Subtitles generated: {subtitle_path}")

    concat_file = src.engines.TEMP_DIR / "concat_manifest.txt"
    silence_ref = src.engines.TEMP_DIR / "silence_ref.wav"
    src.media.create_concat_file(chunks, silence_ref, concat_file)
    print(f"[+] Concat manifest created: {concat_file}")

    print(f"\n{'='*60}\nSTEP 7: FINAL VIDEO RENDERING\n{'='*60}")
    video_name = videoPath.stem
    out_name = f"subtitled_{args.lang}_{video_name}.mp4"
    final_output = src.engines.OUTPUT_DIR / out_name
    src.media.render_video(videoPath, concat_file, final_output, subtitle_path=subtitle_path)
    if final_output.exists():
        print(f"\n[+] SUCCESS! Video rendered successfully.\n    Output: {final_output}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[!] Process interrupted by user")
        raise SystemExit(1)
    except Exception as e:
        print(f"\n[!] UNEXPECTED ERROR: {e}")
        raise SystemExit(1)
