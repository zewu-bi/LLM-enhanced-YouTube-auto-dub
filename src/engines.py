"""Core AI/ML engines for the auto-dub pipeline."""

from __future__ import annotations

import asyncio
import gc
import json
import random
import re
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import edge_tts
import numpy as np
import torch

from src.core_utils import ModelLoadError, TTSError, TranscriptionError, TranslationError, _handleError
from src.googlev4 import GoogleTranslator
from src.llm_translator import LLMTranslator

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / ".cache"
OUTPUT_DIR = BASE_DIR / "output"
TEMP_DIR = BASE_DIR / "temp"
LANG_MAP_FILE = BASE_DIR / "language_map.json"
for directory_path in [CACHE_DIR, OUTPUT_DIR, TEMP_DIR]:
    directory_path.mkdir(parents=True, exist_ok=True)

SAMPLE_RATE = 24000
AUDIO_CHANNELS = 1
DEFAULT_VOICE = "en-US-AriaNeural"

LEADING_CONNECTORS = [
    "and", "but", "or", "so", "because", "when", "while", "if", "then", "that", "which", "who",
    "whose", "where", "after", "before", "since", "although", "though", "unless", "until", "as",
    "instead", "instead of", "for example", "like", "such as", "to", "in order to", "so that",
]
TRAILING_INCOMPLETE_WORDS = {
    "and", "but", "or", "so", "because", "when", "if", "then", "that", "which", "who", "whose",
    "where", "after", "before", "since", "although", "though", "unless", "until", "as", "to", "of",
    "for", "with", "into", "from", "than", "like", "instead",
}


def _select_optimal_whisper_model(device: str = "cpu") -> str:
    if device == "cpu":
        return "base"
    try:
        if not torch.cuda.is_available():
            return "base"
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if gpu_memory < 4:
            return "tiny"
        if gpu_memory < 8:
            return "base"
        if gpu_memory < 12:
            return "small"
        if gpu_memory < 16:
            return "medium"
        return "large-v3"
    except Exception:
        return "base"


ASR_MODEL = _select_optimal_whisper_model(device="cuda" if torch.cuda.is_available() else "cpu")

try:
    with open(LANG_MAP_FILE, "r", encoding="utf-8") as f:
        LANG_DATA = json.load(f)
except Exception:
    LANG_DATA = {}


class DeviceManager:
    def __init__(self, device: Optional[str] = None):
        if device is None:
            if torch.backends.mps.is_available():
                device = "mps"
            elif torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
        self.device = device

    def clearCache(self) -> None:
        if self.device == "cuda":
            torch.cuda.empty_cache()
        gc.collect()


class ConfigManager:
    def getLanguageConfig(self, lang_code: str) -> Dict[str, Any]:
        return LANG_DATA.get(lang_code, {})

    def getVoicePool(self, lang_code: str, gender: str) -> List[str]:
        lang_config = self.getLanguageConfig(lang_code)
        voices = lang_config.get("voices", {})
        pool = voices.get(gender, [DEFAULT_VOICE])
        if isinstance(pool, str):
            pool = [pool]
        return pool


def _looks_chinese(s: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in s or "")


def _normalize_space(text: str) -> str:
    text = re.sub(r"\s+", " ", (text or "").strip())
    text = re.sub(r"\s+([,.!?;:，。！？；：])", r"\1", text)
    text = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text)
    return text.strip()


def _window_style_label(duration: float) -> str:
    if duration < 2.2:
        return "very concise"
    if duration < 3.6:
        return "concise"
    if duration < 6.0:
        return "natural"
    return "slightly fuller"


def _starts_with_connector(text: str) -> bool:
    probe = re.sub(r'^[\s"“”‘’\-–—,;:()\[\]{}]+', "", (text or "").lower())
    for phrase in sorted(LEADING_CONNECTORS, key=len, reverse=True):
        if probe == phrase or probe.startswith(phrase + " "):
            return True
    return False


def _ends_with_sentence_punct(text: str) -> bool:
    return bool(re.search(r"[.!?…。！？]['\")\]”’]*\s*$", text or ""))


def _looks_incomplete_tail(text: str) -> bool:
    text = (text or "").strip()
    if not text:
        return False
    if re.search(r"[,;:，；：]\s*$", text):
        return True
    if _ends_with_sentence_punct(text):
        return False
    tokens = re.findall(r"[A-Za-z']+", text.lower())
    if tokens and tokens[-1] in TRAILING_INCOMPLETE_WORDS:
        return True
    if re.search(r"(?:instead of|because|when|if|so that|in order to)\s*$", text.lower()):
        return True
    if text.count('"') % 2 == 1 or text.count("“") != text.count("”"):
        return True
    return False


def _translation_common_prefix_chars(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _text_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def _is_retryable_tts_error(exc: Exception) -> bool:
    msg = str(exc)
    markers = [
        "503",
        "Invalid response status",
        "WSServerHandshakeError",
        "temporarily unavailable",
        "Server disconnected",
        "Cannot connect",
        "timeout",
    ]
    return any(marker.lower() in msg.lower() for marker in markers)


class Engine:
    def __init__(self, device: Optional[str] = None, translator_backend: str = "google", llm_model: str = "deepseek-v3"):
        self.device_manager = DeviceManager(device)
        self.config_manager = ConfigManager()
        self.device = self.device_manager.device
        self._asr = None
        self.translator_backend = translator_backend
        if translator_backend == "llm":
            self.translator = LLMTranslator(model=llm_model)
            print(f"[+] Using LLM translator: {llm_model}")
        else:
            self.translator = GoogleTranslator()
            print("[+] Using Google translator")
        print("[+] AI Engine initialized successfully")

    @property
    def asrModel(self):
        if not self._asr:
            print(f"[*] Loading Whisper model ({ASR_MODEL}) on {self.device}...")
            try:
                from faster_whisper import WhisperModel

                compute_type = "float16" if self.device == "cuda" else "int8"
                self._asr = WhisperModel(ASR_MODEL, device=self.device, compute_type=compute_type)
                print("[+] Whisper model loaded successfully")
            except Exception as e:
                raise ModelLoadError(f"Failed to load Whisper model: {e}") from e
        return self._asr

    def releaseMemory(self, component: Optional[str] = None) -> None:
        if component in [None, "asr"] and self._asr is not None:
            del self._asr
            self._asr = None
            self.device_manager.clearCache()

    def transcribeSafe(self, audio_path: Path, source_lang: Optional[str] = None) -> List[Dict]:
        try:
            res = self.transcribe(audio_path, source_lang=source_lang)
            self.releaseMemory("asr")
            return res
        except Exception as e:
            _handleError(e, "transcription")
            raise TranscriptionError(f"Transcription failed: {e}") from e

    def transcribe(self, audio_path: Path, source_lang: Optional[str] = None) -> List[Dict]:
        segments, _ = self.asrModel.transcribe(str(audio_path), word_timestamps=False, language=source_lang)
        return [{"start": s.start, "end": s.end, "text": _normalize_space(s.text)} for s in segments if _normalize_space(s.text)]

    def semanticChunkSafe(self, segments: List[Dict], source_lang: Optional[str] = None) -> List[Dict]:
        if not segments:
            return []
        if self.translator_backend != "llm":
            return smartChunk(segments)
        try:
            return self.semanticChunk(segments, source_lang=source_lang)
        except Exception as e:
            print(f"[!] Semantic chunking failed, falling back to rule-based chunking: {e}")
            return smartChunk(segments)

    def semanticChunk(self, segments: List[Dict], source_lang: Optional[str] = None) -> List[Dict]:
        cleaned = []
        for i, seg in enumerate(segments):
            text = _normalize_space(seg.get("text", ""))
            if not text:
                continue
            cleaned.append(
                {
                    "id": i,
                    "start": float(seg["start"]),
                    "end": float(seg["end"]),
                    "dur": max(0.01, float(seg["end"]) - float(seg["start"])),
                    "text": text,
                }
            )
        if not cleaned:
            return []
        if len(cleaned) == 1:
            only = cleaned[0]
            return [{"start": only["start"], "end": only["end"], "text": only["text"], "src_ids": [only["id"]]}]

        llm_break_votes: Dict[int, List[bool]] = {seg["id"]: [] for seg in cleaned[:-1]}
        groups = _group_segments_for_chunk_planning(cleaned)
        for group in groups:
            group_segs = [cleaned[idx] for idx in group]
            if len(group_segs) <= 1:
                continue
            local_items = []
            running = 0.0
            for pos, seg in enumerate(group_segs):
                gap_to_next = 0.0
                if pos < len(group_segs) - 1:
                    gap_to_next = max(0.0, group_segs[pos + 1]["start"] - seg["end"])
                running += seg["dur"] + gap_to_next
                local_items.append(
                    {
                        "id": int(seg["id"]),
                        "text": seg["text"],
                        "duration": round(seg["dur"], 3),
                        "gap_to_next": round(gap_to_next, 3),
                        "cumulative_seconds_if_joined": round(running, 3),
                    }
                )
            try:
                decisions = self.translator.plan_chunk_boundaries(
                    local_items,
                    source_lang=source_lang,
                    left_context=[cleaned[max(0, group[0] - 1)]["text"]] if group[0] > 0 else [],
                    right_context=[cleaned[min(len(cleaned) - 1, group[-1] + 1)]["text"]] if group[-1] + 1 < len(cleaned) else [],
                    temperature=0.0,
                )
                for row in decisions:
                    sid = int(row["id"])
                    if sid in llm_break_votes:
                        llm_break_votes[sid].append(bool(row.get("break_after", False)))
            except Exception as e:
                print(f"[!] Chunk planning window failed, using rule fallback for that window: {e}")

        out: List[Dict[str, Any]] = []
        current: List[Dict[str, Any]] = [cleaned[0]]
        current_start = cleaned[0]["start"]
        max_chunk_seconds = 6.8
        soft_chunk_seconds = 5.6
        max_chunk_segments = 4

        for i in range(len(cleaned) - 1):
            seg = cleaned[i]
            nxt = cleaned[i + 1]
            gap = max(0.0, nxt["start"] - seg["end"])
            proposed_seconds = nxt["end"] - current_start
            votes = llm_break_votes.get(seg["id"], [])
            llm_break = votes.count(True) > votes.count(False) if votes else None
            rule_break = _rule_break_between(seg, nxt, gap, proposed_seconds, len(current))

            should_break = False
            if gap >= 1.8:
                should_break = True
            elif proposed_seconds >= max_chunk_seconds or len(current) >= max_chunk_segments:
                should_break = True
            elif llm_break is not None:
                should_break = llm_break
                if proposed_seconds > soft_chunk_seconds and not _pair_requires_join(seg, nxt):
                    should_break = True
                if _pair_requires_join(seg, nxt) and proposed_seconds <= max_chunk_seconds + 0.6:
                    should_break = False
            else:
                should_break = rule_break

            if should_break:
                out.append(_emit_chunk(current))
                current = [nxt]
                current_start = nxt["start"]
            else:
                current.append(nxt)

        if current:
            out.append(_emit_chunk(current))
        print(f"[+] Semantic chunking: {len(out)} chunks from {len(cleaned)} segments")
        return out

    def translateSafe(
        self,
        texts: List[str],
        target_lang: str,
        source_lang: Optional[str] = None,
        chunks: Optional[List[Dict]] = None,
    ) -> List[str]:
        self.releaseMemory()
        return self.translate(texts, target_lang, source_lang=source_lang, chunks=chunks)

    def _clean_translation(self, text: str, fallback: str) -> str:
        if text is None:
            return fallback
        out = str(text).strip()
        out = re.sub(r"^```(?:text|json)?", "", out).strip()
        out = re.sub(r"```$", "", out).strip()
        out = re.sub(r"^(translation|translated text|target text)\s*:\s*", "", out, flags=re.I)
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        if len(lines) > 1:
            usable = [ln for ln in lines if not re.match(r"^(source|duration|timing|note)\s*:", ln, flags=re.I)]
            if usable:
                out = " ".join(usable).strip()
        out = out.strip().strip('"')
        out = re.sub(r"\s+([,.!?;:，。！？；：])", r"\1", out)
        out = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", out)
        out = re.sub(r"(?<=[（《「『])\s+", "", out)
        out = re.sub(r"\s+(?=[）》」』])", "", out)
        return out or fallback.strip()

    def estimate_speech_seconds(self, text: str) -> float:
        text = (text or "").strip()
        if not text:
            return 0.0
        cjk_chars = len(re.findall(r"[一-鿿]", text))
        latin_words = len(re.findall(r"[A-Za-zÀ-ÿ0-9']+", text))
        compact_len = len(re.sub(r"\s+", "", text))
        punctuation_count = len(re.findall(r"[,.!?;:，。！？；：]", text))
        if cjk_chars >= max(6, latin_words * 2):
            estimated = cjk_chars / 4.8
        else:
            estimated = max(latin_words / 2.9, compact_len / 13.8)
        estimated += punctuation_count * 0.08
        return max(0.15, estimated)

    def _timing_target(self, chunk: Optional[Dict]) -> float:
        if not chunk:
            return 3.0
        return max(0.2, float(chunk.get("soft_target_dur", chunk.get("slot_dur", float(chunk.get("end", 0.0)) - float(chunk.get("start", 0.0))))))

    def _looks_target_script(self, text: str, target_lang: str) -> bool:
        text = (text or "").strip()
        if not text:
            return False
        normalized_target = "zh-CN" if target_lang == "zh" else target_lang
        if normalized_target in ("zh", "zh-CN"):
            return _looks_chinese(text)
        return True

    def _timing_band(self, chunk: Optional[Dict]) -> Tuple[float, float, float]:
        target_dur = self._timing_target(chunk)
        slot_dur = max(0.2, float((chunk or {}).get("slot_dur", target_dur)))
        low = max(min(target_dur * 0.86, target_dur - min(0.45, target_dur * 0.18)), slot_dur * 0.94)
        high = max(target_dur * 1.04, target_dur + 0.06)
        return low, target_dur, high

    def _translation_fit_error(self, translated_text: str, chunk: Optional[Dict], target_lang: Optional[str] = None) -> float:
        low, target_dur, high = self._timing_band(chunk)
        est = self.estimate_speech_seconds(translated_text)
        err = abs(est - target_dur) / max(target_dur, 0.1)
        if est < low:
            err += 0.65 + (low - est) / max(target_dur, 0.1) * 1.8
        elif est > high:
            err += (est - high) / max(target_dur, 0.1) * 1.1
        if target_lang and translated_text and not self._looks_target_script(translated_text, target_lang):
            err += 5.0
        return err

    def _needs_timing_retry(self, translated_text: str, chunk: Optional[Dict]) -> bool:
        if not chunk:
            return False
        low, _, high = self._timing_band(chunk)
        est = self.estimate_speech_seconds(translated_text)
        return est > high * 1.08 or est < low * 0.96

    def _chunk_payload(self, idx: int, text: str, chunk: Optional[Dict]) -> Dict[str, Any]:
        chunk = chunk or {}
        target_dur = self._timing_target(chunk)
        slot_dur = max(0.2, float(chunk.get("slot_dur", float(chunk.get("end", 0.0)) - float(chunk.get("start", 0.0)) or target_dur)))
        return {
            "id": idx,
            "text": text,
            "slot_seconds": round(slot_dur, 3),
            "target_seconds": round(target_dur, 3),
            "prev_gap": round(float(chunk.get("prev_gap", 0.0)), 3),
            "next_gap": round(float(chunk.get("next_gap", 0.0)), 3),
            "style": _window_style_label(target_dur),
        }

    def _group_chunk_indices(self, chunks: List[Dict], ultra_break_gap: float = 3.2) -> List[List[int]]:
        if not chunks:
            return []
        groups: List[List[int]] = [[0]]
        for i in range(1, len(chunks)):
            gap = max(0.0, float(chunks[i]["start"]) - float(chunks[i - 1]["end"]))
            if gap >= ultra_break_gap:
                groups.append([i])
            else:
                groups[-1].append(i)
        return groups

    def _window_slices(self, chunks: List[Dict], max_items: int = 3, ultra_break_gap: float = 3.2) -> Iterable[Tuple[List[int], List[str], List[str]]]:
        for group in self._group_chunk_indices(chunks, ultra_break_gap=ultra_break_gap):
            local_pos = 0
            while local_pos < len(group):
                indices = group[local_pos:local_pos + max_items]
                left_context = [chunks[group[local_pos - 1]]["text"]] if local_pos > 0 else []
                right_context = [chunks[group[local_pos + max_items]]["text"]] if local_pos + max_items < len(group) else []
                yield indices, left_context, right_context
                local_pos += max_items

    def _maybe_detect_cross_contamination(self, idx: int, texts: List[str], translated: List[str]) -> bool:
        if idx <= 0 or idx >= len(translated):
            return False
        prev = re.sub(r"\s+", "", translated[idx - 1] or "")
        curr = re.sub(r"\s+", "", translated[idx] or "")
        if not prev or not curr:
            return False
        prefix_len = _translation_common_prefix_chars(prev, curr)
        sim = _text_similarity(prev, curr)
        if curr == prev and len(curr) >= 6:
            return True
        if prefix_len >= 8 and len(curr) >= 10:
            return True
        if sim >= 0.84 and max(len(prev), len(curr)) >= 12:
            return True
        src_prev = re.sub(r"\s+", " ", (texts[idx - 1] or "").lower())
        src_curr = re.sub(r"\s+", " ", (texts[idx] or "").lower())
        if src_prev == src_curr:
            return False
        return False

    def _review_local_window(self, indices: List[int], texts: List[str], chunks: List[Dict], translated: List[str], target_lang: str, source_lang: Optional[str]) -> None:
        if self.translator_backend != "llm":
            return
        review_items = []
        for idx in indices:
            review_items.append(
                {
                    "id": idx,
                    "source": texts[idx],
                    "translation": translated[idx],
                    "target_seconds": round(self._timing_target(chunks[idx]), 3),
                }
            )
        try:
            decisions = self.translator.validate_local_consistency(review_items, target_lang=target_lang, temperature=0.0)
        except Exception:
            return
        for row in decisions:
            idx = int(row.get("id", -1))
            if idx not in indices or row.get("status") != "revise":
                continue
            current = translated[idx]
            new_text = self.rewrite_dub_text_with_context(
                chunk_index=idx,
                chunks=chunks,
                target_lang=target_lang,
                source_lang=source_lang,
                instruction=str(row.get("instruction") or row.get("reason") or "Improve local coherence and timing fit."),
                current_translation=current,
            )
            new_text = self._clean_translation(new_text, current)
            old_err = self._translation_fit_error(current, chunks[idx], target_lang=target_lang)
            new_err = self._translation_fit_error(new_text, chunks[idx], target_lang=target_lang)
            if new_text and new_err <= old_err + 0.12:
                translated[idx] = new_text
                print(f"[TRANS CONSISTENCY] idx={idx} revised locally: {current[:40]!r} -> {new_text[:40]!r}")

    def rewrite_dub_text_with_context(
        self,
        chunk_index: int,
        chunks: List[Dict],
        target_lang: str,
        source_lang: Optional[str] = None,
        instruction: str = "",
        current_translation: Optional[str] = None,
    ) -> str:
        if self.translator_backend != "llm":
            return _normalize_space(current_translation or chunks[chunk_index].get("trans_text", "") or chunks[chunk_index].get("text", ""))
        chunk = chunks[chunk_index]
        current_translation = current_translation or chunk.get("trans_text") or chunk.get("text", "")
        context_before: List[str] = []
        context_after: List[str] = []
        if chunk_index > 0:
            prev_chunk = chunks[chunk_index - 1]
            prev_trans = prev_chunk.get("trans_text", "")
            context_before.append(f"SRC: {prev_chunk.get('text', '')}")
            if prev_trans:
                context_before.append(f"TGT: {prev_trans}")
        if chunk_index + 1 < len(chunks):
            next_chunk = chunks[chunk_index + 1]
            next_trans = next_chunk.get("trans_text", "")
            context_after.append(f"SRC: {next_chunk.get('text', '')}")
            if next_trans:
                context_after.append(f"TGT: {next_trans}")
        low_seconds, target_seconds, high_seconds = self._timing_band(chunk)
        if instruction:
            instruction = f"{instruction} Aim near {target_seconds:.2f}s; avoid going below about {low_seconds:.2f}s or above about {high_seconds:.2f}s unless absolutely necessary."
        else:
            instruction = f"Keep the line complete, natural, and timing-friendly for dubbing. Aim near {target_seconds:.2f}s; avoid going below about {low_seconds:.2f}s or above about {high_seconds:.2f}s unless absolutely necessary."
        return self.translator.rewrite_dub_line(
            source_text=chunk.get("text", ""),
            current_translation=current_translation,
            target_lang=target_lang,
            source_lang=source_lang,
            context_before=context_before,
            context_after=context_after,
            target_seconds=target_seconds,
            instruction=instruction,
            temperature=0.15,
        )

    def translate(
        self,
        texts: List[str],
        target_lang: str,
        source_lang: Optional[str] = None,
        chunks: Optional[List[Dict]] = None,
    ) -> List[str]:
        if not texts:
            return []
        normalized_target = "zh-CN" if target_lang == "zh" else target_lang
        print(f"[*] Translating {len(texts)} segments to '{normalized_target}'...")

        if self.translator_backend == "llm" and chunks:
            results = [""] * len(texts)
            for indices, left_context, right_context in self._window_slices(chunks, max_items=3):
                items = [self._chunk_payload(idx, texts[idx], chunks[idx]) for idx in indices]
                try:
                    translated_batch = self.translator.translate_window(
                        items=items,
                        target_lang=normalized_target,
                        source_lang=source_lang,
                        left_context=left_context,
                        right_context=right_context,
                        temperature=0.15,
                    )
                except Exception as e:
                    print(f"[!] translate_window failed for indices {indices}, falling back to per-item translation: {e}")
                    translated_batch = self.translator.translate_batch(
                        [texts[idx] for idx in indices],
                        target_lang=normalized_target,
                        source_lang=source_lang,
                        temperature=0.15,
                    )
                for idx, out_text in zip(indices, translated_batch):
                    cleaned = self._clean_translation(out_text, texts[idx])
                    results[idx] = cleaned
                    print(f"[TRANS DEBUG] target={normalized_target} | idx={idx} | orig={texts[idx][:60]!r} | out={cleaned[:60]!r}")

            # targeted repair for obvious cross-chunk contamination or timing mismatch
            for i in range(len(results)):
                current = results[i]
                if not current:
                    results[i] = texts[i]
                    continue
                need_rewrite = self._maybe_detect_cross_contamination(i, texts, results) or self._needs_timing_retry(current, chunks[i])
                if not need_rewrite:
                    continue
                if self._maybe_detect_cross_contamination(i, texts, results):
                    instruction = "The line seems polluted by a neighboring line. Translate strictly from this source line only, while keeping local continuity."
                else:
                    instruction = "Keep the sentence complete, but make it shorter or fuller so it better fits the target timing."
                new_text = self.rewrite_dub_text_with_context(
                    chunk_index=i,
                    chunks=chunks,
                    target_lang=normalized_target,
                    source_lang=source_lang,
                    instruction=instruction,
                    current_translation=current,
                )
                new_text = self._clean_translation(new_text, current)
                old_err = self._translation_fit_error(current, chunks[i], target_lang=normalized_target)
                new_err = self._translation_fit_error(new_text, chunks[i], target_lang=normalized_target)
                temp_results = list(results)
                temp_results[i] = new_text
                contamination_fixed = self._maybe_detect_cross_contamination(i, texts, results) and not self._maybe_detect_cross_contamination(i, texts, temp_results)
                if new_text and (new_err + 0.05 < old_err or contamination_fixed):
                    if new_text != current:
                        print(f"[TRANS RETRY] idx={i} -> {new_text[:60]!r}")
                    results[i] = new_text
                chunks[i]["trans_est_dur"] = self.estimate_speech_seconds(results[i])

            for indices, _, _ in self._window_slices(chunks, max_items=3):
                self._review_local_window(indices, texts, chunks, results, normalized_target, source_lang)
            return results

        if self.translator_backend == "llm":
            translated_batch = self.translator.translate_batch(texts, target_lang=normalized_target, source_lang=source_lang, temperature=0.15)
            return [self._clean_translation(out_text, texts[i]) for i, out_text in enumerate(translated_batch)]

        results: List[str] = []
        for text in texts:
            try:
                if not text.strip():
                    results.append("")
                    continue
                translated = self.translator.translate(text, target=normalized_target)
                translated = self._clean_translation(translated, text)
                print(f"[TRANS DEBUG] target={normalized_target} | orig={text[:60]!r} | out={translated[:60]!r}")
                if translated.startswith(("Error:", "Parse Error:")):
                    raise TranslationError(f"Translator returned error text: {translated}")
                if normalized_target in ("zh", "zh-CN") and translated.strip() and not _looks_chinese(translated):
                    raise TranslationError(f"Expected Chinese for zh, got: {translated}")
                results.append(translated)
                time.sleep(random.uniform(0.1, 0.35))
            except Exception as e:
                _handleError(e, "translation")
                raise TranslationError(f"Translation failed: {e}") from e
        return results

    def calcRate(self, text: str, target_dur: float, original_text: str = "") -> str:
        text = (text or "").strip()
        if not text or target_dur <= 0:
            return "+0%"
        estimated = self.estimate_speech_seconds(text)
        ratio = estimated / max(target_dur, 0.1)
        if ratio <= 1.06:
            return "+0%"
        if ratio <= 1.15:
            speed_percent = int(round((ratio - 1.0) * 38))
        elif ratio <= 1.28:
            speed_percent = int(round((ratio - 1.0) * 33))
        else:
            speed_percent = int(round((ratio - 1.0) * 28))
        if original_text:
            orig_words = max(1, len(re.findall(r"\S+", original_text)))
            trans_words = max(1, len(re.findall(r"\S+", text)))
            if trans_words > orig_words * 1.35:
                speed_percent = min(speed_percent + 2, 18)
        speed_percent = max(0, min(speed_percent, 18))
        return f"{speed_percent:+d}%"

    async def synthesize(
        self,
        text: str,
        target_lang: str,
        out_path: Path,
        gender: str = "female",
        rate: str = "+0%",
    ) -> None:
        if not text.strip():
            raise ValueError("Text empty")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        voice_pool = self.config_manager.getVoicePool(target_lang, gender) or [DEFAULT_VOICE]
        last_error: Optional[Exception] = None
        max_attempts = max(3, min(5, len(voice_pool) + 2))
        for attempt in range(max_attempts):
            voice = voice_pool[attempt % len(voice_pool)]
            try:
                communicate = edge_tts.Communicate(text, voice=voice, rate=rate)
                await communicate.save(str(out_path))
                if not out_path.exists() or out_path.stat().st_size < 1024:
                    raise RuntimeError("TTS file invalid")
                return
            except Exception as e:
                last_error = e
                if out_path.exists():
                    out_path.unlink(missing_ok=True)
                if attempt + 1 < max_attempts and _is_retryable_tts_error(e):
                    wait_s = min(2.2, 0.5 * (2 ** attempt) + random.uniform(0.0, 0.25))
                    print(f"[TTS RETRY] attempt {attempt + 1}/{max_attempts} failed for voice={voice}: {e}")
                    await asyncio.sleep(wait_s)
                    continue
                break
        _handleError(last_error, "TTS synthesis")
        raise TTSError(f"TTS failed: {last_error}") from last_error


def _group_segments_for_chunk_planning(segments: List[Dict], hard_gap: float = 2.4, max_items: int = 8, max_seconds: float = 16.0) -> List[List[int]]:
    groups: List[List[int]] = []
    current: List[int] = []
    group_start: Optional[float] = None
    for idx, seg in enumerate(segments):
        if not current:
            current = [idx]
            group_start = seg["start"]
            continue
        prev = segments[idx - 1]
        gap = max(0.0, seg["start"] - prev["end"])
        span = seg["end"] - (group_start if group_start is not None else seg["start"])
        if gap >= hard_gap or len(current) >= max_items or span >= max_seconds:
            groups.append(current)
            current = [idx]
            group_start = seg["start"]
        else:
            current.append(idx)
    if current:
        groups.append(current)
    return groups


def _pair_requires_join(prev_seg: Dict, next_seg: Dict) -> bool:
    if _looks_incomplete_tail(prev_seg["text"]):
        return True
    if _starts_with_connector(next_seg["text"]):
        return True
    if prev_seg["dur"] < 0.85:
        return True
    return False


def _rule_break_between(prev_seg: Dict, next_seg: Dict, gap: float, proposed_seconds: float, current_len: int) -> bool:
    if gap >= 1.2:
        return True
    if proposed_seconds >= 6.2:
        return True
    if current_len >= 4:
        return True
    if _pair_requires_join(prev_seg, next_seg):
        return False
    if _ends_with_sentence_punct(prev_seg["text"]) and gap >= 0.18:
        return True
    if gap >= 0.55 and prev_seg["dur"] >= 1.0:
        return True
    return False


def _emit_chunk(segments: List[Dict[str, Any]]) -> Dict[str, Any]:
    text = _normalize_space(" ".join(seg["text"] for seg in segments))
    return {
        "start": float(segments[0]["start"]),
        "end": float(segments[-1]["end"]),
        "text": text,
        "src_ids": [int(seg["id"]) for seg in segments],
    }


def smartChunk(segments: List[Dict]) -> List[Dict]:
    n = len(segments)
    if n == 0:
        return []
    cleaned = []
    for i, seg in enumerate(segments):
        text = _normalize_space(seg.get("text", ""))
        if not text:
            continue
        cleaned.append({"id": i, "start": float(seg["start"]), "end": float(seg["end"]), "text": text, "dur": max(0.01, float(seg["end"]) - float(seg["start"]))})
    if not cleaned:
        return []
    if len(cleaned) == 1:
        only = cleaned[0]
        return [{"start": only["start"], "end": only["end"], "text": only["text"], "src_ids": [only["id"]]}]

    durations = [s["dur"] for s in cleaned]
    gaps = [max(0.0, cleaned[i]["start"] - cleaned[i - 1]["end"]) for i in range(1, len(cleaned))]
    avg_gap = sum(gaps) / len(gaps) if gaps else 0.35
    max_dur = max(4.2, min(7.0, float(np.percentile(durations, 90)) * 2.6 if len(cleaned) > 5 else 5.8))
    gap_threshold = max(0.55, avg_gap * 1.8)

    out: List[Dict[str, Any]] = []
    current: List[Dict[str, Any]] = [cleaned[0]]
    for i in range(1, len(cleaned)):
        prev = cleaned[i - 1]
        curr = cleaned[i]
        gap = max(0.0, curr["start"] - prev["end"])
        proposed_seconds = curr["end"] - current[0]["start"]
        should_break = False
        if gap >= max(1.4, gap_threshold):
            should_break = True
        elif proposed_seconds >= max_dur:
            should_break = True
        elif _rule_break_between(prev, curr, gap, proposed_seconds, len(current)):
            should_break = True
        if should_break:
            out.append(_emit_chunk(current))
            current = [curr]
        else:
            current.append(curr)
    if current:
        out.append(_emit_chunk(current))
    print(f"[+] Rule chunking: {len(out)} chunks (max={max_dur:.1f}s, gap_thr={gap_threshold:.2f}s)")
    return out


def enrich_chunks_with_timing_context(chunks: List[Dict], keep_short_gap: float = 0.06) -> List[Dict]:
    enriched = [dict(ch) for ch in chunks]
    for i, chunk in enumerate(enriched):
        prev_gap = 0.0 if i == 0 else max(0.0, float(chunk["start"]) - float(enriched[i - 1]["end"]))
        next_gap = 0.0 if i == len(enriched) - 1 else max(0.0, float(enriched[i + 1]["start"]) - float(chunk["end"]))
        chunk["prev_gap"] = prev_gap
        chunk["next_gap"] = next_gap
        chunk["slot_dur"] = max(0.01, float(chunk["end"]) - float(chunk["start"]))
        chunk["prev_share"] = max(0.0, prev_gap - keep_short_gap) * 0.5
        chunk["next_share"] = max(0.0, next_gap - keep_short_gap) * 0.5
        chunk["soft_target_dur"] = chunk["slot_dur"] + chunk["prev_share"] + chunk["next_share"]
    return enriched


def build_timing_windows(chunks: List[Dict], ultra_break_gap: float = 3.2) -> List[List[Dict]]:
    if not chunks:
        return []
    ordered = sorted([dict(ch) for ch in chunks], key=lambda x: x["start"])
    windows: List[List[Dict]] = [[ordered[0]]]
    for chunk in ordered[1:]:
        prev = windows[-1][-1]
        gap = max(0.0, float(chunk["start"]) - float(prev["end"]))
        if gap >= ultra_break_gap:
            windows.append([chunk])
        else:
            windows[-1].append(chunk)
    return windows


def plan_sync_first_dub_timing(
    chunks: List[Dict],
    video_duration: Optional[float] = None,
    max_shift: float = 1.0,
    min_gap: float = 0.03,
    preferred_max_speed: float = 1.08,
    hard_max_speed: float = 1.16,
    keep_short_gap: float = 0.06,
    tail_margin: float = 0.03,
) -> List[Dict]:
    if not chunks:
        return []
    planned = enrich_chunks_with_timing_context(chunks, keep_short_gap=keep_short_gap)
    ordered = sorted(planned, key=lambda x: float(x["start"]))
    out: List[Dict] = []
    prev_end: Optional[float] = None

    for i, chunk in enumerate(ordered):
        orig_start = float(chunk["start"])
        orig_end = float(chunk["end"])
        slot_dur = max(0.01, orig_end - orig_start)
        raw_dur = max(0.01, float(chunk.get("raw_dur", slot_dur)))

        prev_gap = 0.0 if i == 0 else max(0.0, orig_start - float(ordered[i - 1]["end"]))
        next_gap = 0.0 if i == len(ordered) - 1 else max(0.0, float(ordered[i + 1]["start"]) - orig_end)
        prev_share = max(0.0, prev_gap - keep_short_gap) * 0.5
        next_share = max(0.0, next_gap - keep_short_gap) * 0.5
        if i == len(ordered) - 1 and video_duration and video_duration > orig_end:
            tail_share = max(0.0, (video_duration - tail_margin) - orig_end)
            next_share = max(next_share, min(max_shift, tail_share))

        earliest_start = max(0.0, orig_start - min(max_shift, prev_share))
        if prev_end is not None:
            earliest_start = max(earliest_start, prev_end + min_gap)

        latest_end = orig_end + min(max_shift, next_share)
        if i == len(ordered) - 1 and video_duration:
            latest_end = min(latest_end, max(earliest_start + 0.05, video_duration - tail_margin))

        preferred_budget = max(0.05, latest_end - earliest_start)
        needed_speed = raw_dur / preferred_budget
        if needed_speed <= 1.0:
            speed = 1.0
        elif needed_speed <= preferred_max_speed:
            speed = needed_speed
        else:
            speed = min(hard_max_speed, needed_speed)

        scaled_dur = raw_dur / max(speed, 1e-6)
        latest_start_that_fits = latest_end - scaled_dur
        anchor_start = orig_start if prev_end is None else max(orig_start, prev_end + min_gap)

        if latest_start_that_fits >= anchor_start:
            start_time = anchor_start
        else:
            start_time = max(earliest_start, latest_start_that_fits)
            if prev_end is not None:
                start_time = max(start_time, prev_end + min_gap)

        end_time = start_time + scaled_dur
        item = dict(chunk)
        item["prev_share"] = prev_share
        item["next_share"] = next_share
        item["dub_speed"] = speed
        item["dub_start"] = start_time
        item["dub_end"] = end_time
        out.append(item)
        prev_end = end_time

    return out


def finalize_dub_timing_from_audio(
    chunks: List[Dict],
    video_duration: Optional[float] = None,
    max_shift: float = 1.0,
    min_gap: float = 0.03,
    keep_short_gap: float = 0.06,
    tail_margin: float = 0.03,
) -> List[Dict]:
    if not chunks:
        return []
    ordered = enrich_chunks_with_timing_context(chunks, keep_short_gap=keep_short_gap)
    ordered = sorted(ordered, key=lambda x: float(x.get("start", 0.0)))
    fixed: List[Dict] = []
    prev_end: Optional[float] = None

    for i, chunk in enumerate(ordered):
        orig_start = float(chunk["start"])
        orig_end = float(chunk["end"])
        actual_dur = float(chunk.get("processed_audio_dur", 0.0) or chunk.get("raw_dur", orig_end - orig_start))
        actual_dur = max(0.01, actual_dur)

        prev_gap = 0.0 if i == 0 else max(0.0, orig_start - float(ordered[i - 1]["end"]))
        next_gap = 0.0 if i == len(ordered) - 1 else max(0.0, float(ordered[i + 1]["start"]) - orig_end)
        prev_share = max(0.0, prev_gap - keep_short_gap) * 0.5
        next_share = max(0.0, next_gap - keep_short_gap) * 0.5
        if i == len(ordered) - 1 and video_duration and video_duration > orig_end:
            next_share = max(next_share, min(max_shift, max(0.0, (video_duration - tail_margin) - orig_end)))

        earliest_start = max(0.0, orig_start - min(max_shift, prev_share))
        if prev_end is not None:
            earliest_start = max(earliest_start, prev_end + min_gap)

        latest_end = orig_end + min(max_shift, next_share)
        if i == len(ordered) - 1 and video_duration:
            latest_end = min(latest_end, max(earliest_start + 0.05, video_duration - tail_margin))

        latest_start_that_fits = latest_end - actual_dur
        anchor_start = orig_start if prev_end is None else max(orig_start, prev_end + min_gap)

        if latest_start_that_fits >= anchor_start:
            start_time = anchor_start
        else:
            start_time = max(earliest_start, latest_start_that_fits)
            if prev_end is not None:
                start_time = max(start_time, prev_end + min_gap)

        item = dict(chunk)
        item["prev_share"] = prev_share
        item["next_share"] = next_share
        item["dub_start"] = start_time
        item["dub_end"] = start_time + actual_dur
        fixed.append(item)
        prev_end = item["dub_end"]
    return fixed
