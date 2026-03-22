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
    text = re.sub(r"^[\-–—:;,.!?\s]+", "", text)
    text = re.sub(r"[\s]+$", "", text)
    text = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text)
    text = re.sub(r"(?<=[（《「『])\s+", "", text)
    text = re.sub(r"\s+(?=[）》」』])", "", text)
    return text.strip()


def _pick_tts_candidates(chunk: dict) -> list[str]:
    candidates = []
    primary = [chunk.get("trans_text", ""), _sanitize_tts_text(chunk.get("trans_text", ""))]
    if not chunk.get("trans_text"):
        primary.append(chunk.get("text", ""))
    for value in primary:
        value = _sanitize_tts_text(value)
        if value and value not in candidates:
            candidates.append(value)
    return candidates


def _tts_candidate_score(raw_dur: float, target_slot: float, low_limit: float, soft_limit: float, hard_limit: float) -> float:
    score = abs(raw_dur - target_slot)
    if raw_dur < low_limit:
        # Too-short lines create dead air that timing cannot hide. Penalize this more strongly.
        score += 0.8 + (low_limit - raw_dur) * 4.5
    elif raw_dur < target_slot * 0.95:
        score += (target_slot * 0.95 - raw_dur) * 1.2
    if raw_dur > hard_limit:
        score += 0.8 + (raw_dur - hard_limit) * 4.0
    elif raw_dur > soft_limit:
        score += (raw_dur - soft_limit) * 1.2
    return score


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
    videoPath = src.youtube.downloadVideo(args.url, browser=args.browser, cookies_file=args.cookies)
    audioPath = src.youtube.downloadAudio(args.url, browser=args.browser, cookies_file=args.cookies)
    print(f"[+] Video downloaded: {videoPath}")
    print(f"[+] Audio extracted: {audioPath}")
    video_duration = src.media.get_duration(videoPath)
    if video_duration > 0:
        print(f"[*] Video duration: {video_duration:.2f}s")

    print(f"\n{'='*60}\nSTEP 2: SPEECH TRANSCRIPTION\n{'='*60}")
    raw_segments = engine.transcribeSafe(audioPath, source_lang=args.source_lang)
    print(f"[+] Transcription complete: {len(raw_segments)} segments")

    print(f"\n{'='*60}\nSTEP 3: SEMANTIC CHUNKING\n{'='*60}")
    chunks = engine.semanticChunkSafe(raw_segments, source_lang=args.source_lang)
    chunks = src.engines.enrich_chunks_with_timing_context(chunks)
    print(f"[+] Optimized {len(raw_segments)} raw segments into {len(chunks)} chunks")

    print(f"\n{'='*60}\nSTEP 4: WINDOW-AWARE TRANSLATION ({args.lang.upper()})\n{'='*60}")
    texts = [c["text"] for c in chunks]
    translated_texts = engine.translateSafe(texts, args.lang, source_lang=args.source_lang, chunks=chunks)
    for i, chunk in enumerate(chunks):
        translated = _sanitize_tts_text(translated_texts[i] if i < len(translated_texts) else "")
        if not translated:
            translated = _sanitize_tts_text(chunk.get("text", ""))
            print(f"[!] Empty translation for chunk {i}; falling back to source text.")
        chunk["trans_text"] = translated
    if chunks:
        print(f"[*] Sample: {chunks[0]['text'][:50]!r} -> {chunks[0]['trans_text'][:50]!r}")

    print(f"\n{'='*60}\nSTEP 5: TTS GENERATION\n{'='*60}")
    for i, chunk in enumerate(chunks):
        chunk["tts_raw_audio"] = None
        chunk["processed_audio"] = None
        chunk["processed_audio_dur"] = 0.0
        chunk["raw_dur"] = max(0.01, float(chunk["end"] - chunk["start"]))

        target_slot = max(0.2, float(chunk.get("soft_target_dur", chunk.get("slot_dur", chunk["end"] - chunk["start"]))))
        slot_dur = max(0.2, float(chunk.get("slot_dur", chunk["end"] - chunk["start"])))
        low_limit = max(min(target_slot * 0.86, target_slot - min(0.45, target_slot * 0.18)), slot_dur * 0.94)
        soft_limit = max(target_slot * 1.02, target_slot + 0.02)
        hard_limit = max(soft_limit + 0.10, min(target_slot + 0.45, target_slot * 1.14 + 0.10))

        pending_candidates = _pick_tts_candidates(chunk)
        seen_texts = set()
        rewrite_count = 0
        max_rewrites = 3 if args.translator == "llm" else 0
        best_choice = None
        last_duration = None

        while pending_candidates or rewrite_count < max_rewrites:
            if pending_candidates:
                tts_text = _sanitize_tts_text(pending_candidates.pop(0))
            else:
                if last_duration is not None and last_duration < low_limit:
                    instruction = (
                        f"The previous dubbed line became too short and left too much silence. Aim for about {target_slot:.2f} seconds "
                        f"and not shorter than about {low_limit:.2f} seconds. Keep the sentence complete, make it a little fuller and more natural, "
                        "but do not add new information."
                    )
                else:
                    instruction = (
                        f"The previous dubbed line was too long for its slot. Aim for about {target_slot:.2f} seconds, "
                        f"ideally not shorter than about {low_limit:.2f} seconds. Keep the sentence complete, shorten only as much as needed, "
                        "and keep it natural and easy to say."
                    )
                tts_text = _sanitize_tts_text(
                    engine.rewrite_dub_text_with_context(
                        chunk_index=i,
                        chunks=chunks,
                        target_lang=args.lang,
                        source_lang=args.source_lang,
                        instruction=instruction,
                        current_translation=chunk.get("trans_text", ""),
                    )
                )
                rewrite_count += 1
                if not tts_text or tts_text in seen_texts:
                    continue
                print(f"[TTS RETRANS] idx={i} -> {tts_text[:60]!r}")

            if not tts_text or tts_text in seen_texts:
                continue
            seen_texts.add(tts_text)

            attempt_idx = len(seen_texts) - 1
            tts_path = src.engines.TEMP_DIR / f"tts_{i:04d}_{attempt_idx}.mp3"
            tts_rate = engine.calcRate(tts_text, target_slot, original_text=chunk.get("text", ""))
            try:
                asyncio.run(engine.synthesize(tts_text, args.lang, tts_path, gender=args.gender, rate=tts_rate))
                raw_dur = src.media.get_duration(tts_path)
                if raw_dur <= 0.03:
                    raise RuntimeError("Unreadable or near-empty TTS output")
                score = _tts_candidate_score(raw_dur, target_slot, low_limit, soft_limit, hard_limit)
                candidate = {
                    "tts_text": tts_text,
                    "tts_path": tts_path,
                    "raw_dur": raw_dur,
                    "tts_rate": tts_rate,
                    "score": score,
                }
                if best_choice is None or score + 1e-6 < best_choice["score"]:
                    best_choice = candidate
                last_duration = raw_dur
                if low_limit <= raw_dur <= soft_limit:
                    break
                if ((raw_dur > hard_limit) or (raw_dur < low_limit)) and args.translator == "llm" and rewrite_count < max_rewrites:
                    continue
            except Exception as e:
                print(f"[!] TTS failed for chunk {i} candidate {attempt_idx + 1}: {e}")

        if best_choice is not None:
            chunk["trans_text"] = best_choice["tts_text"]
            chunk["tts_text"] = best_choice["tts_text"]
            chunk["tts_raw_audio"] = best_choice["tts_path"]
            chunk["raw_dur"] = best_choice["raw_dur"]
            chunk["tts_rate"] = best_choice["tts_rate"]
            if best_choice["raw_dur"] > hard_limit:
                print(
                    f"[*] Chunk {i} still long after rewrite attempts: raw={best_choice['raw_dur']:.2f}s, "
                    f"target={target_slot:.2f}s. Keeping full sentence and letting timing plan absorb the remainder."
                )
        else:
            if last_duration is not None:
                print(f"[!] No acceptable TTS candidate for chunk {i}; last raw duration was {last_duration:.2f}s.")
            else:
                print(f"[!] No readable TTS audio for chunk {i}; will insert silence fallback.")

    print(f"\n{'='*60}\nSTEP 6: FLEXIBLE DUB TIMING PLAN\n{'='*60}")
    chunks = src.engines.plan_sync_first_dub_timing(chunks, video_duration=video_duration)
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

    chunks = src.engines.finalize_dub_timing_from_audio(chunks, video_duration=video_duration)

    if video_duration > 0 and chunks:
        last = chunks[-1]
        overflow = float(last.get("dub_end", 0.0)) - max(0.0, video_duration - 0.03)
        if overflow > 0.02 and last.get("processed_audio"):
            prev_end = float(chunks[-2].get("dub_end", 0.0)) if len(chunks) > 1 else 0.0
            earliest_start = max(0.0, float(last.get("start", 0.0)) - min(1.0, float(last.get("prev_share", 0.0))))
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
                chunks = src.engines.finalize_dub_timing_from_audio(chunks, video_duration=video_duration)

    subtitle_path = src.engines.TEMP_DIR / "subtitles.srt"
    src.media.generate_srt(chunks, subtitle_path)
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
