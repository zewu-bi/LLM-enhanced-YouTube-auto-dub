"""Core AI/ML engines for the auto-dub pipeline."""

from __future__ import annotations

import gc
import json
import random
import re
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional

import edge_tts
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
ENGLISH_DISPLAY_MAX_CHARS = 42
ENGLISH_DISPLAY_MAX_WORDS = 10
CHINESE_DISPLAY_MAX_CHARS = 18

TIMING_FILL_LOWER = 0.86
TIMING_FILL_IDEAL = 0.95
TIMING_FILL_UPPER = 1.03
TIMING_SHORT_EPS = 0.08
TIMING_LONG_EPS = 0.06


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
    return any("\u4e00" <= ch <= "\u9fff" for ch in s)



def normalize_text(text: str) -> str:
    out = re.sub(r"\s+", " ", str(text or "").strip())
    out = out.replace("“", '"').replace("”", '"').replace("’", "'")
    return out.strip()





_META_PREFIX_RE = re.compile(
    r"^\s*(?:"
    r"(?:translation|translated text|target text|current translation|revised translation|revision|result)"
    r"(?:\s+is)?"
    r"|"
    r"(?:当前|本句|这一句)?(?:译文|翻译)(?:修订)?(?:结果)?(?:是|为)?"
    r"|"
    r"(?:修订后|修订版|译文修订|翻译结果|修订结果)"
    r")\s*[：:]\s*",
    flags=re.I,
)

_META_LINE_RE = re.compile(
    r"^\s*(?:"
    r"(?:source|duration|timing|note|context|translation|translated text|target text|current translation|revised translation|revision|result)"
    r"(?:\s+is)?"
    r"|"
    r"(?:当前|本句|这一句)?(?:译文|翻译)(?:修订)?(?:结果)?(?:是|为)?"
    r"|"
    r"(?:修订后|修订版|译文修订|翻译结果|修订结果)"
    r")\s*(?:[：:]|$)",
    flags=re.I,
)


def _strip_meta_prefixes(text: str) -> str:
    out = str(text or "").strip()
    prev = None
    while out and out != prev:
        prev = out
        out = _META_PREFIX_RE.sub("", out).strip()
    return out

def clean_translation_text(text: str, fallback: str = "") -> str:
    if text is None:
        return normalize_text(fallback)
    out = str(text).strip()
    out = re.sub(r"^```(?:text|json)?", "", out).strip()
    out = re.sub(r"```$", "", out).strip()
    out = _strip_meta_prefixes(out)
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    if len(lines) > 1:
        usable = [_strip_meta_prefixes(ln) for ln in lines if not _META_LINE_RE.match(ln)]
        usable = [ln for ln in usable if ln]
        if usable:
            out = " ".join(usable)
        else:
            out = ""
    else:
        out = _strip_meta_prefixes(out)
    out = out.strip().strip('"')
    out = re.sub(r"\s+", " ", out)
    return out or normalize_text(fallback)

def estimate_speech_seconds(text: str) -> float:
    text = normalize_text(text)
    if not text:
        return 0.0
    cjk_chars = len(re.findall(r"[一-鿿]", text))
    latin_words = len(re.findall(r"[A-Za-zÀ-ÿ0-9']+", text))
    compact_len = len(re.sub(r"\s+", "", text))
    punctuation_count = len(re.findall(r"[,.!?;:，。！？；：…]", text))
    if cjk_chars >= max(6, latin_words * 2):
        estimated = cjk_chars / 4.8
    else:
        estimated = max(latin_words / 2.85, compact_len / 14.5)
    estimated += punctuation_count * 0.08
    return max(0.15, estimated)



def _norm_cmp(text: str) -> str:
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", (text or "").lower())



def _overlap_ratio(a: str, b: str) -> float:
    a2, b2 = _norm_cmp(a), _norm_cmp(b)
    if not a2 or not b2:
        return 0.0
    return SequenceMatcher(None, a2, b2).ratio()



def _join_segment_texts(items: List[Dict]) -> str:
    return normalize_text(" ".join((s.get("text") or "").strip() for s in items))


_STRONG_SENT_END_RE = re.compile(r"[.!?。！？…][\'\"\)\]]*$")
_SOFT_BREAK_RE = re.compile(r"[,;:，；：]\s*$")



def _ends_sentence(text: str) -> bool:
    text = normalize_text(text)
    return bool(text and _STRONG_SENT_END_RE.search(text))



def _ends_soft_break(text: str) -> bool:
    text = normalize_text(text)
    return bool(text and _SOFT_BREAK_RE.search(text))


_EN_DANGLING_END_WORDS = {
    'and', 'or', 'but', 'so', 'yet', 'nor', 'to', 'of', 'for', 'with', 'in', 'on', 'at', 'from',
    'by', 'as', 'than', 'that', 'which', 'who', 'whom', 'whose', 'when', 'while', 'if', 'because',
    'though', 'although', 'since', 'into', 'onto', 'over', 'under', 'about', 'through'
}
_EN_FOLLOW_UNIT_WORDS = {'bit', 'bits', 'byte', 'bytes', 'year', 'years', 'day', 'days', 'hour', 'hours', 'minute', 'minutes', 'percent', '%'}
_ZH_DANGLING_END_CHARS = set('和与及并或而但且由对把将向给为因在从比')


def _ends_with_english_dangling_word(text: str) -> bool:
    words = re.findall(r"[A-Za-zÀ-ÿ0-9%']+", normalize_text(text).lower())
    return bool(words and words[-1] in _EN_DANGLING_END_WORDS)


def _starts_with_lowercase_continuation(text: str) -> bool:
    t = normalize_text(text)
    return bool(t and re.match(r"^[a-z0-9(\"']", t))


def _ends_with_dangling_cjk_char(text: str) -> bool:
    t = normalize_text(text)
    return bool(t and t[-1] in _ZH_DANGLING_END_CHARS)


def _should_stitch_chunk_boundary(prev_text: str, next_text: str) -> bool:
    prev = normalize_text(prev_text)
    nxt = normalize_text(next_text)
    if not prev or not nxt or _ends_sentence(prev):
        return False
    if prev.endswith(('—', '-', '–', ':', '：', '(', '（', '/')):
        return True
    if _ends_with_english_dangling_word(prev) or _ends_with_dangling_cjk_char(prev):
        return True
    if re.search(r"[,;:，；：]$", prev) and _starts_with_lowercase_continuation(nxt):
        return True
    if re.search(r"[A-Za-z]$", prev) and _starts_with_lowercase_continuation(nxt):
        return True
    return False


def stitch_bad_chunk_boundaries(chunks: List[Dict], max_gap: float = 0.42, max_duration: float = 12.0) -> List[Dict]:
    if not chunks:
        return []
    ordered = [dict(ch) for ch in sorted(chunks, key=lambda x: float(x.get('start', 0.0)))]
    stitched: List[Dict] = []
    i = 0
    while i < len(ordered):
        cur = dict(ordered[i])
        while i + 1 < len(ordered):
            nxt = ordered[i + 1]
            gap = max(0.0, float(nxt.get('start', cur.get('end', 0.0))) - float(cur.get('end', 0.0)))
            combined_dur = max(0.01, float(nxt.get('end', 0.0)) - float(cur.get('start', 0.0)))
            if gap > max_gap or combined_dur > max_duration:
                break
            if not _should_stitch_chunk_boundary(cur.get('text', ''), nxt.get('text', '')):
                break
            cur = {
                'start': float(cur.get('start', 0.0)),
                'end': float(nxt.get('end', cur.get('end', 0.0))),
                'text': _join_segment_texts([cur, nxt]),
            }
            i += 1
        stitched.append(cur)
        i += 1
    return stitched


def _normalize_compact_cjk(text: str) -> str:
    return re.sub(r"\s+", '', normalize_text(text))


def _trim_compact_suffix(raw: str, compact_suffix: str) -> str:
    compact_suffix = compact_suffix or ''
    if not compact_suffix:
        return normalize_text(raw)
    out = list(str(raw or ''))
    remain = len(compact_suffix)
    idx = len(out) - 1
    while idx >= 0 and remain > 0:
        if out[idx].isspace():
            idx -= 1
            continue
        remain -= 1
        idx -= 1
    trimmed = ''.join(out[:idx + 1]).rstrip('—-–:：,，;； ')
    return normalize_text(trimmed)


def _boundary_overlap_compact(prev_text: str, next_text: str, max_chars: int = 8) -> str:
    a = _normalize_compact_cjk(prev_text)
    b = _normalize_compact_cjk(next_text)
    max_len = min(max_chars, len(a), len(b))
    best = ''
    for k in range(2, max_len + 1):
        cand = b[:k]
        if a.endswith(cand):
            best = cand
    return best


def light_adjacent_repeat_cleanup(chunks: List[Dict], translated_texts: List[str], target_lang: str) -> List[str]:
    if not translated_texts or len(translated_texts) < 2:
        return translated_texts
    refined = list(translated_texts)
    total = min(len(chunks), len(refined))
    normalized_target = (target_lang or '').lower()
    prefer_cjk = normalized_target.startswith('zh') or normalized_target in {'ja', 'ko'}
    for i in range(total - 1):
        src1 = normalize_text(chunks[i].get('text', ''))
        src2 = normalize_text(chunks[i + 1].get('text', ''))
        cur1 = clean_translation_text(refined[i], src1)
        cur2 = clean_translation_text(refined[i + 1], src2)
        if not src1 or not src2 or not cur1 or not cur2:
            continue
        if _overlap_ratio(src1, src2) >= 0.45:
            continue
        if prefer_cjk:
            overlap = _boundary_overlap_compact(cur1, cur2, max_chars=8)
            if len(overlap) >= 2:
                trimmed = _trim_compact_suffix(cur1, overlap)
                if trimmed and estimate_speech_seconds(trimmed) >= 0.45 and len(_normalize_compact_cjk(trimmed)) >= 4:
                    refined[i] = trimmed
                    continue
        if _overlap_ratio(cur1, cur2) > 0.86:
            if estimate_speech_seconds(cur1) <= estimate_speech_seconds(cur2):
                refined[i + 1] = ''
            else:
                refined[i] = ''
    return refined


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
        return [{"start": s.start, "end": s.end, "text": normalize_text(s.text)} for s in segments if normalize_text(s.text)]

    def translateSafe(
        self,
        texts: List[str],
        target_lang: str,
        source_lang: Optional[str] = None,
        chunks: Optional[List[Dict]] = None,
    ) -> List[str]:
        self.releaseMemory()
        return self.translate(texts, target_lang, source_lang=source_lang, chunks=chunks)


    def _build_llm_translate_prompt(self, text: str, idx: int, total: int, target_lang: str, chunk: Optional[Dict], prev_text: str = "", next_text: str = "") -> str:
        lower, ideal, upper = _timing_band_for_chunk(chunk or {}, max_local_lag=0.0)
        return (
            f"Translate ONLY the CURRENT sentence into {target_lang}.\n"
            "Return ONLY the translation of the current sentence, with no quotes and no notes.\n"
            "The output must sound natural for spoken dubbing.\n"
            "Do not omit key meaning, but do not over-explain.\n"
            "Do not repeat content that belongs to the previous or next sentence.\n"
            "Keep the current sentence boundary. Do not merge neighboring sentences.\n"
            f"Chunk {idx + 1}/{total}. Aim for spoken length about {ideal:.2f}s; acceptable range {lower:.2f}s to {upper:.2f}s.\n"
            f"Previous sentence (context only): {prev_text or '[none]'}\n"
            f"Current sentence to translate: {text}\n"
            f"Next sentence (context only): {next_text or '[none]'}"
        )

    def _needs_timing_retry(self, translated_text: str, chunk: Optional[Dict]) -> bool:
        if not chunk:
            return False
        lower, ideal, upper = _timing_band_for_chunk(chunk, max_local_lag=0.0)
        est = estimate_speech_seconds(translated_text)
        return est < lower - 0.10 or est > upper + 0.06

    def _retry_translation_for_timing(
        self,
        source_text: str,
        current_translation: str,
        target_lang: str,
        chunk: Dict,
        prev_translation: str = "",
        next_translation: str = "",
        observed_dur: Optional[float] = None,
        mode: Optional[str] = None,
    ) -> str:
        lower, ideal, upper = _timing_band_for_chunk(chunk, max_local_lag=0.0)
        current_est = observed_dur if observed_dur and observed_dur > 0 else estimate_speech_seconds(current_translation)
        if mode == 'shorter' or current_est > upper:
            instruction = "Make it shorter and tighter, but still natural and complete."
        elif mode == 'longer' or current_est < lower:
            instruction = "Make it a bit fuller so it does not end too early, but keep the same meaning and stay natural."
        else:
            instruction = "Adjust the length slightly so it fits the target timing while staying natural."
        prompt = (
            f"Rewrite ONLY the CURRENT translated sentence in {target_lang} for dubbing timing.\n"
            "Return ONLY the revised sentence.\n"
            "Do not translate neighboring sentences.\n"
            "Do not repeat meaning that belongs to the previous or next sentence.\n"
            f"Previous translated sentence (context only): {prev_translation or '[none]'}\n"
            f"Current source sentence: {source_text}\n"
            f"Current translation: {current_translation}\n"
            f"Next translated sentence (context only): {next_translation or '[none]'}\n"
            f"Target spoken length: ideally {ideal:.2f}s, acceptable {lower:.2f}s to {upper:.2f}s.\n"
            f"Current observed/estimated length: {current_est:.2f}s.\n"
            f"{instruction}"
        )
        return clean_translation_text(
            self.translator.complete_text(
                prompt,
                system_prompt="You revise one subtitle sentence only for natural dubbing timing.",
                temperature=0.12,
            ),
            current_translation,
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

        if self.translator_backend == "llm":
            results: List[str] = []
            total = len(texts)
            for i, text in enumerate(texts):
                try:
                    chunk = chunks[i] if chunks and i < len(chunks) else None
                    prev_src = texts[i - 1] if i > 0 else ""
                    next_src = texts[i + 1] if i + 1 < total else ""
                    prompt = self._build_llm_translate_prompt(text, i, total, normalized_target, chunk, prev_src, next_src)
                    translated = clean_translation_text(
                        self.translator.complete_text(
                            prompt,
                            system_prompt="You are a precise subtitle translator. Output only the translation of the current sentence.",
                            temperature=0.15,
                        ),
                        text,
                    )
                    if i > 0 and _overlap_ratio(translated, results[-1]) > 0.88 and _overlap_ratio(text, texts[i - 1]) < 0.70:
                        translated = clean_translation_text(
                            self.translator.complete_text(
                                prompt + f"\nWarning: your previous output overlapped too much with the previous translated sentence: {results[-1]}",
                                system_prompt="You are a precise subtitle translator. Never repeat the previous sentence.",
                                temperature=0.08,
                            ),
                            translated,
                        )
                    if normalized_target in ("zh", "zh-CN") and translated and not _looks_chinese(translated):
                        raise TranslationError(f"Expected Chinese for zh, got: {translated}")
                    if chunk:
                        chunk["trans_est_dur"] = estimate_speech_seconds(translated)
                    if chunk and self._needs_timing_retry(translated, chunk):
                        retried = self._retry_translation_for_timing(
                            text,
                            translated,
                            normalized_target,
                            chunk,
                            results[-1] if results else "",
                            texts[i + 1] if i + 1 < total else "",
                        )
                        old_err = _timing_error_seconds(chunk, translated, max_local_lag=0.0)
                        new_err = _timing_error_seconds(chunk, retried, max_local_lag=0.0)
                        if retried and new_err + 0.03 < old_err and (not results or _overlap_ratio(retried, results[-1]) < 0.88):
                            translated = retried
                    print(f"[TRANS DEBUG] target={normalized_target} | orig={text[:60]!r} | out={translated[:60]!r}")
                    results.append(translated)
                    time.sleep(random.uniform(0.04, 0.12))
                except Exception as e:
                    _handleError(e, "translation")
                    raise TranslationError(f"Translation failed: {e}") from e
            return results

        results = []
        for text in texts:
            try:
                if not text.strip():
                    results.append("")
                    continue
                translated = self.translator.translate(text, target=normalized_target)
                translated = clean_translation_text(translated, text)
                print(f"[TRANS DEBUG] target={normalized_target} | orig={text[:60]!r} | out={translated[:60]!r}")
                if translated.startswith(("Error:", "Parse Error:")):
                    raise TranslationError(f"Translator returned error text: {translated}")
                if normalized_target in ("zh", "zh-CN") and translated.strip() and not _looks_chinese(translated):
                    raise TranslationError(f"Expected Chinese for zh, got: {translated}")
                results.append(translated)
                time.sleep(random.uniform(0.1, 0.25))
            except Exception as e:
                _handleError(e, "translation")
                raise TranslationError(f"Translation failed: {e}") from e
        return results

    def calcRate(self, text: str, target_dur: float, original_text: str = "") -> str:
        text = normalize_text(text)
        if not text or target_dur <= 0:
            return "+0%"
        estimated = estimate_speech_seconds(text)
        ratio = estimated / max(target_dur, 0.1)
        if 0.93 <= ratio <= 1.05:
            speed_percent = 0
        elif ratio < 0.93:
            speed_percent = -int(round(min((1.0 - ratio) * 32, 12)))
        elif ratio <= 1.18:
            speed_percent = int(round((ratio - 1.0) * 42))
        elif ratio <= 1.35:
            speed_percent = int(round((ratio - 1.0) * 35))
        else:
            speed_percent = int(round((ratio - 1.0) * 29))
        if original_text:
            orig_words = max(1, len(re.findall(r"\S+", original_text)))
            trans_words = max(1, len(re.findall(r"\S+", text)))
            if trans_words > orig_words * 1.45:
                speed_percent = min(speed_percent + 2, 24)
        speed_percent = max(-12, min(speed_percent, 24))
        return f"{speed_percent:+d}%"

    async def synthesize(self, text: str, target_lang: str, out_path: Path, gender: str = "female", rate: str = "+0%") -> None:
        text = normalize_text(text)
        if not text:
            raise ValueError("Text empty")
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fallback_voices = {
            "zh": {"female": "zh-CN-XiaoxiaoNeural", "male": "zh-CN-YunxiNeural"},
            "zh-cn": {"female": "zh-CN-XiaoxiaoNeural", "male": "zh-CN-YunxiNeural"},
            "en": {"female": "en-US-AriaNeural", "male": "en-US-GuyNeural"},
            "en-us": {"female": "en-US-AriaNeural", "male": "en-US-GuyNeural"},
            "ja": {"female": "ja-JP-NanamiNeural", "male": "ja-JP-KeitaNeural"},
            "ja-jp": {"female": "ja-JP-NanamiNeural", "male": "ja-JP-KeitaNeural"},
            "ko": {"female": "ko-KR-SunHiNeural", "male": "ko-KR-InJoonNeural"},
            "ko-kr": {"female": "ko-KR-SunHiNeural", "male": "ko-KR-InJoonNeural"},
            "es": {"female": "es-ES-ElviraNeural", "male": "es-ES-AlvaroNeural"},
            "es-es": {"female": "es-ES-ElviraNeural", "male": "es-ES-AlvaroNeural"},
            "de": {"female": "de-DE-KatjaNeural", "male": "de-DE-ConradNeural"},
            "de-de": {"female": "de-DE-KatjaNeural", "male": "de-DE-ConradNeural"},
            "fr": {"female": "fr-FR-DeniseNeural", "male": "fr-FR-HenriNeural"},
            "fr-fr": {"female": "fr-FR-DeniseNeural", "male": "fr-FR-HenriNeural"},
        }
        lang_key = str(target_lang or "").strip().lower()
        short_key = lang_key.split("-")[0] if lang_key else ""
        try:
            voice_pool = self.config_manager.getVoicePool(target_lang, gender)
            voice = None
            if voice_pool:
                voice = voice_pool[0]
            if not voice or voice == DEFAULT_VOICE:
                voice = fallback_voices.get(lang_key, {}).get(gender) or fallback_voices.get(short_key, {}).get(gender) or DEFAULT_VOICE
            communicate = edge_tts.Communicate(text, voice=voice, rate=rate)
            await communicate.save(str(out_path))
            if not out_path.exists() or out_path.stat().st_size < 1024:
                raise RuntimeError("TTS file invalid")
        except Exception as e:
            if out_path.exists():
                out_path.unlink(missing_ok=True)
            _handleError(e, "TTS synthesis")
            raise TTSError(f"TTS failed: {e}") from e

def smartChunk(segments: List[Dict]) -> List[Dict]:
    if not segments:
        return []
    out: List[Dict] = []
    current = [segments[0]]
    for seg in segments[1:]:
        prev = current[-1]
        gap = max(0.0, float(seg["start"]) - float(prev["end"]))
        cand_text = _join_segment_texts(current + [seg])
        cand_dur = max(0.01, float(seg["end"]) - float(current[0]["start"]))
        prev_text = normalize_text(prev.get("text", ""))
        next_text = normalize_text(seg.get("text", ""))
        should_break = False
        if gap > 0.8:
            should_break = True
        elif cand_dur > 9.5:
            should_break = True
        elif cand_dur > 6.5 and (_ends_sentence(prev_text) or _ends_soft_break(prev_text)):
            should_break = True
        if should_break and _should_stitch_chunk_boundary(prev_text, next_text) and cand_dur <= 12.0 and gap <= 0.42:
            should_break = False
        if should_break:
            out.append({"start": float(current[0]["start"]), "end": float(current[-1]["end"]), "text": _join_segment_texts(current)})
            current = [seg]
        else:
            current.append(seg)
    if current:
        out.append({"start": float(current[0]["start"]), "end": float(current[-1]["end"]), "text": _join_segment_texts(current)})
    return stitch_bad_chunk_boundaries(out)



def _parse_llm_json_array(text: str) -> Optional[list]:
    text = (text or "").strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    text2 = re.sub(r"^```(?:json)?\s*", "", text)
    text2 = re.sub(r"\s*```$", "", text2).strip()
    try:
        return json.loads(text2)
    except Exception:
        return None




def llm_sentence_chunk(raw_segments: List[Dict], llm: Optional[LLMTranslator], max_batch: int = 24) -> List[Dict]:
    if not raw_segments:
        return []
    if llm is None:
        return smartChunk(raw_segments)

    groups: List[List[Dict]] = []
    pending: List[Dict] = []
    for seg in raw_segments:
        pending.append(seg)
        if len(pending) >= max_batch or (_ends_sentence(seg.get("text", "")) and len(pending) >= 8):
            groups.append(pending)
            pending = []
    if pending:
        groups.append(pending)

    merged_chunks: List[Dict] = []
    for batch in groups:
        payload = [{"id": i, "start": float(s["start"]), "end": float(s["end"]), "text": normalize_text(s.get("text", ""))} for i, s in enumerate(batch)]
        prompt = (
            "Group the ASR fragments into complete sentence chunks.\n"
            "Rules:\n"
            "1. Keep original order.\n"
            "2. Each output chunk should be one complete sentence when possible.\n"
            "3. Use contiguous ids only.\n"
            "4. Do not skip or duplicate ids.\n"
            "5. Strongly avoid splitting one obvious sentence into two chunks.\n"
            'Return ONLY a JSON array like [[0,1,2],[3,4],[5]].\n'
            f"Input fragments: {json.dumps(payload, ensure_ascii=False)}"
        )
        try:
            raw = llm.complete_text(prompt, system_prompt="You merge ASR fragments into sentence chunks.", temperature=0.08)
            arr = _parse_llm_json_array(raw)
            if not isinstance(arr, list):
                raise ValueError("chunk response is not list")
            covered: List[int] = []
            local_chunks: List[Dict] = []
            for item in arr:
                if not isinstance(item, list) or not item:
                    raise ValueError("invalid chunk item")
                idxs = [int(x) for x in item]
                if idxs != list(range(idxs[0], idxs[-1] + 1)):
                    raise ValueError("ids not contiguous")
                covered.extend(idxs)
                segs = [batch[j] for j in idxs]
                local_chunks.append({
                    "start": float(segs[0]["start"]),
                    "end": float(segs[-1]["end"]),
                    "text": _join_segment_texts(segs),
                })
            if covered != list(range(len(batch))):
                raise ValueError("ids not covering full batch exactly once")
            merged_chunks.extend(local_chunks)
        except Exception:
            merged_chunks.extend(smartChunk(batch))
    return stitch_bad_chunk_boundaries(merged_chunks)


def enrich_chunks_with_timing_context(chunks: List[Dict], keep_short_gap: float = 0.06) -> List[Dict]:
    enriched = [dict(ch) for ch in chunks]
    for i, chunk in enumerate(enriched):
        prev_gap = 0.0 if i == 0 else max(0.0, float(chunk["start"]) - float(enriched[i - 1]["end"]))
        next_gap = 0.0 if i == len(enriched) - 1 else max(0.0, float(enriched[i + 1]["start"]) - float(chunk["end"]))
        slot_dur = max(0.01, float(chunk["end"]) - float(chunk["start"]))
        chunk["prev_gap"] = prev_gap
        chunk["next_gap"] = next_gap
        chunk["slot_dur"] = slot_dur
        chunk["prev_share"] = max(0.0, prev_gap - keep_short_gap) * 0.25
        chunk["next_share"] = max(0.0, next_gap - keep_short_gap) * 0.45
        chunk["soft_target_dur"] = slot_dur + chunk["prev_share"] + chunk["next_share"]
        lower, ideal, upper = _timing_band_for_chunk(chunk, max_local_lag=0.0)
        chunk["timing_lower"] = lower
        chunk["timing_ideal"] = ideal
        chunk["timing_upper"] = upper
    return enriched


def _strict_sync_target_dur(chunk: Dict, max_local_lag: float = 0.0) -> float:
    slot_dur = max(0.20, float(chunk.get("slot_dur", float(chunk.get("end", 0.0)) - float(chunk.get("start", 0.0)))))
    prev_share = max(0.0, float(chunk.get("prev_share", 0.0)))
    next_share = max(0.0, float(chunk.get("next_share", 0.0)))
    extra = min(max_local_lag, prev_share + next_share)
    return max(slot_dur, min(slot_dur + extra, slot_dur + max_local_lag))


def _timing_band_for_chunk(chunk: Dict, max_local_lag: float = 0.0) -> tuple[float, float, float]:
    slot_dur = max(0.20, float(chunk.get("slot_dur", float(chunk.get("end", 0.0)) - float(chunk.get("start", 0.0)))))
    strict = _strict_sync_target_dur(chunk, max_local_lag=max_local_lag)
    soft = max(slot_dur, float(chunk.get("soft_target_dur", strict)))
    ideal = min(strict, max(slot_dur * TIMING_FILL_LOWER, min(soft, slot_dur * TIMING_FILL_IDEAL + 0.20)))
    lower = max(0.18, min(ideal, slot_dur * TIMING_FILL_LOWER))
    upper = max(lower + 0.04, min(strict, slot_dur * TIMING_FILL_UPPER))
    if ideal < lower:
        ideal = lower
    if ideal > upper:
        ideal = upper
    return lower, ideal, upper


def _timing_error_seconds(chunk: Dict, text: str, max_local_lag: float = 0.0) -> float:
    lower, ideal, upper = _timing_band_for_chunk(chunk, max_local_lag=max_local_lag)
    est = estimate_speech_seconds(text)
    if est < lower:
        return (lower - est) * 1.55 + abs(ideal - est)
    if est > upper:
        return (est - upper) * 2.1 + abs(ideal - est)
    return abs(est - ideal)


def _looks_dangling_translation(text: str) -> bool:
    t = normalize_text(text)
    if not t:
        return False
    if re.search(r"[的地得而并及或与和]$", t):
        return True
    if re.search(r"约[^，。！？!?]*的人$", t):
        return True
    if re.search(r"根据.*显示[，,]?$", t):
        return True
    if re.search(r"[\(（]$", t):
        return True
    return False


def retime_translations_to_source_window(
    chunks: List[Dict],
    translated_texts: List[str],
    llm: Optional[LLMTranslator],
    target_lang: str,
    max_local_lag: float = 0.0,
) -> List[str]:
    if llm is None or not translated_texts or not chunks:
        return translated_texts
    refined = list(translated_texts)
    total = min(len(chunks), len(refined))
    for i in range(total):
        chunk = chunks[i]
        source = normalize_text(chunk.get("text", ""))
        current = clean_translation_text(refined[i], source)
        if not current or not source:
            continue
        lower, ideal, upper = _timing_band_for_chunk(chunk, max_local_lag=max_local_lag)
        current_est = estimate_speech_seconds(current)
        current_err = _timing_error_seconds(chunk, current, max_local_lag=max_local_lag)
        if lower - 0.06 <= current_est <= upper + 0.04:
            continue
        if current_est > upper:
            instruction = "Make it shorter and tighter, while keeping the same meaning and staying natural for dubbing."
        else:
            instruction = "Make it a bit fuller so it does not finish too early, while keeping the same meaning and staying natural for dubbing."
        prev_trans = clean_translation_text(refined[i - 1], "") if i > 0 else ""
        next_trans = clean_translation_text(refined[i + 1], "") if i + 1 < total else ""
        prompt = (
            f"Rewrite ONLY the CURRENT translated sentence in {target_lang} for dubbing timing.\n"
            "Return ONLY the revised sentence.\n"
            "Keep the same meaning. Do not merge with neighbors. Do not repeat previous or next sentence.\n"
            f"Target spoken length: ideally {ideal:.2f}s, acceptable {lower:.2f}s to {upper:.2f}s.\n"
            f"Previous translated sentence (context only): {prev_trans or '[none]'}\n"
            f"Current source sentence: {source}\n"
            f"Current translation: {current}\n"
            f"Next translated sentence (context only): {next_trans or '[none]'}\n"
            f"{instruction}"
        )
        try:
            candidate = clean_translation_text(
                llm.complete_text(
                    prompt,
                    system_prompt="You rewrite one subtitle sentence only for dubbing timing.",
                    temperature=0.12,
                ),
                current,
            )
            if not candidate:
                continue
            if i > 0 and _overlap_ratio(candidate, refined[i - 1]) > 0.88 and _overlap_ratio(source, chunks[i - 1].get("text", "")) < 0.72:
                continue
            if i + 1 < total and _overlap_ratio(candidate, refined[i + 1]) > 0.88 and _overlap_ratio(source, chunks[i + 1].get("text", "")) < 0.72:
                continue
            cand_err = _timing_error_seconds(chunk, candidate, max_local_lag=max_local_lag)
            if cand_err + 0.04 < current_err:
                refined[i] = candidate
        except Exception:
            continue
    return refined


def apply_local_drift_correction(
    chunks: List[Dict],
    video_duration: Optional[float] = None,
    max_local_lag: float = 0.0,
    min_gap: float = 0.03,
    hard_max_speed: float = 1.22,
    tail_margin: float = 0.03,
) -> List[Dict]:
    if not chunks:
        return []
    corrected: List[Dict] = []
    prev_end: Optional[float] = None
    ordered = sorted([dict(ch) for ch in chunks], key=lambda x: float(x.get("start", 0.0)))
    for chunk in ordered:
        item = dict(chunk)
        orig_start = float(item.get("start", 0.0))
        orig_end = float(item.get("end", orig_start))
        current_speed = float(item.get("dub_speed", 1.0))
        raw_dur = max(0.01, float(item.get("raw_dur", item.get("processed_audio_dur", orig_end - orig_start))))
        actual_dur = max(0.01, float(item.get("processed_audio_dur", 0.0) or raw_dur / max(current_speed, 1e-6)))
        start_time = orig_start if prev_end is None else max(orig_start, prev_end + min_gap)
        latest_end = orig_end + max_local_lag
        if video_duration is not None:
            latest_end = min(latest_end, max(0.0, float(video_duration) - tail_margin))
        allowed_dur = max(0.18, latest_end - start_time)
        if actual_dur > allowed_dur + 0.02:
            needed_speed = min(hard_max_speed, max(current_speed, raw_dur / max(allowed_dur, 0.10) * 1.01))
            if needed_speed > current_speed + 0.003:
                item["dub_speed"] = needed_speed
                item["needs_reprocess"] = True
                actual_dur = raw_dur / max(needed_speed, 1e-6)
                item["processed_audio_dur"] = actual_dur
        item["dub_start"] = start_time
        item["dub_end"] = start_time + actual_dur
        item["local_start_error"] = max(0.0, item["dub_start"] - orig_start)
        item["local_end_error"] = max(0.0, item["dub_end"] - orig_end)
        corrected.append(item)
        prev_end = item["dub_end"]
    return corrected

def llm_pair_refine_neighbors(
    chunks: List[Dict],
    translated_texts: List[str],
    llm: Optional[LLMTranslator],
    target_lang: str,
    max_local_lag: float = 0.0,
) -> List[str]:
    if llm is None or len(translated_texts) < 2 or not chunks:
        return translated_texts
    refined = list(translated_texts)
    total = min(len(chunks), len(refined))
    for i in range(total - 1):
        src1 = normalize_text(chunks[i].get("text", ""))
        src2 = normalize_text(chunks[i + 1].get("text", ""))
        cur1 = clean_translation_text(refined[i], src1)
        cur2 = clean_translation_text(refined[i + 1], src2)
        if not src1 or not src2 or not cur1 or not cur2:
            continue
        trigger = False
        if not _ends_sentence(src1):
            trigger = True
        if _overlap_ratio(cur1, cur2) > 0.32:
            trigger = True
        if _looks_dangling_translation(cur1):
            trigger = True
        if not trigger:
            continue
        low1, ideal1, up1 = _timing_band_for_chunk(chunks[i], max_local_lag=max_local_lag)
        low2, ideal2, up2 = _timing_band_for_chunk(chunks[i + 1], max_local_lag=max_local_lag)
        prompt = (
            f"Revise the CURRENT PAIR of subtitle translations in {target_lang}.\n"
            'Return ONLY a JSON array with exactly two strings, like ["line1", "line2"].\n'
            "Goals:\n"
            "1. Remove duplicated meaning between the two lines.\n"
            "2. Make the transition natural and coherent.\n"
            "3. Keep the same two-line boundary; do not merge into one line and do not add a third line.\n"
            "4. If the source sentence was split across the boundary, let line 1 be a natural lead-in and line 2 carry the rest, without repeating quantity or subject twice.\n"
            f"Line1 target spoken length: ideally {ideal1:.2f}s, acceptable {low1:.2f}s to {up1:.2f}s.\n"
            f"Line2 target spoken length: ideally {ideal2:.2f}s, acceptable {low2:.2f}s to {up2:.2f}s.\n"
            f"Source line1: {src1}\n"
            f"Source line2: {src2}\n"
            f"Current translation line1: {cur1}\n"
            f"Current translation line2: {cur2}"
        )
        try:
            raw = llm.complete_text(
                prompt,
                system_prompt="You revise exactly two neighboring subtitle lines and return JSON only.",
                temperature=0.08,
            )
            arr = _parse_llm_json_array(raw)
            if not isinstance(arr, list) or len(arr) != 2:
                continue
            cand1 = clean_translation_text(arr[0], cur1)
            cand2 = clean_translation_text(arr[1], cur2)
            if not cand1 or not cand2:
                continue
            before = _timing_error_seconds(chunks[i], cur1, max_local_lag=max_local_lag) + _timing_error_seconds(chunks[i + 1], cur2, max_local_lag=max_local_lag) + _overlap_ratio(cur1, cur2) * 1.2 + (0.35 if _looks_dangling_translation(cur1) else 0.0)
            after = _timing_error_seconds(chunks[i], cand1, max_local_lag=max_local_lag) + _timing_error_seconds(chunks[i + 1], cand2, max_local_lag=max_local_lag) + _overlap_ratio(cand1, cand2) * 1.2 + (0.35 if _looks_dangling_translation(cand1) else 0.0)
            if after + 0.05 < before:
                refined[i] = cand1
                refined[i + 1] = cand2
        except Exception:
            continue
    return refined


def llm_context_refine_translations(
    chunks: List[Dict],
    translated_texts: List[str],
    llm: Optional[LLMTranslator],
    target_lang: str,
    source_lang: Optional[str] = None,
    max_local_lag: float = 0.0,
) -> List[str]:
    if llm is None or not translated_texts:
        return translated_texts
    refined = list(translated_texts)
    total = min(len(chunks), len(refined))
    for i in range(total):
        source = normalize_text(chunks[i].get("text", ""))
        current = clean_translation_text(refined[i], source)
        prev_src = normalize_text(chunks[i - 1].get("text", "")) if i > 0 else ""
        next_src = normalize_text(chunks[i + 1].get("text", "")) if i + 1 < total else ""
        prev_trans = clean_translation_text(refined[i - 1], "") if i > 0 else ""
        next_trans = clean_translation_text(refined[i + 1], "") if i + 1 < total else ""
        lower, ideal, upper = _timing_band_for_chunk(chunks[i], max_local_lag=max_local_lag)
        prompt = (
            f"Revise ONLY the CURRENT translation in {target_lang}.\n"
            "Return ONLY the revised translation of the current sentence.\n"
            "Keep the same sentence boundary. Do not merge or split sentences.\n"
            "Remove duplicated meaning with the previous or next sentence when the source sentences are different.\n"
            "Make the transition with adjacent sentences smoother and more coherent.\n"
            "Do not make the sentence too short or too long for dubbing.\n"
            f"Target spoken length: ideally {ideal:.2f}s, acceptable {lower:.2f}s to {upper:.2f}s.\n"
            f"Previous source: {prev_src or '[none]'}\n"
            f"Current source: {source}\n"
            f"Next source: {next_src or '[none]'}\n"
            f"Previous translation: {prev_trans or '[none]'}\n"
            f"Current translation: {current}\n"
            f"Next translation: {next_trans or '[none]'}"
        )
        try:
            candidate = clean_translation_text(
                llm.complete_text(
                    prompt,
                    system_prompt="You revise one subtitle sentence only.",
                    temperature=0.08,
                ),
                current,
            )
            if not candidate:
                continue
            if i > 0 and _overlap_ratio(candidate, refined[i - 1]) > 0.88 and _overlap_ratio(source, prev_src) < 0.72:
                continue
            if i + 1 < total and _overlap_ratio(candidate, refined[i + 1]) > 0.88 and _overlap_ratio(source, next_src) < 0.72:
                continue
            old_score = _timing_error_seconds(chunks[i], current, max_local_lag=max_local_lag) + (0.30 if _looks_dangling_translation(current) else 0.0)
            new_score = _timing_error_seconds(chunks[i], candidate, max_local_lag=max_local_lag) + (0.30 if _looks_dangling_translation(candidate) else 0.0)
            if new_score <= old_score + 0.02:
                refined[i] = candidate
        except Exception:
            continue
    return refined


def plan_sync_first_dub_timing(
    chunks: List[Dict],
    video_duration: Optional[float] = None,
    max_shift: float = 0.0,
    min_gap: float = 0.03,
    preferred_max_speed: float = 1.10,
    hard_max_speed: float = 1.22,
    keep_short_gap: float = 0.06,
    tail_margin: float = 0.03,
    preferred_min_speed: float = 0.92,
) -> List[Dict]:
    if not chunks:
        return []
    planned = enrich_chunks_with_timing_context(chunks, keep_short_gap=keep_short_gap)
    ordered = sorted(planned, key=lambda x: float(x["start"]))
    out: List[Dict] = []
    prev_end: Optional[float] = None
    for chunk in ordered:
        orig_start = float(chunk["start"])
        orig_end = float(chunk["end"])
        raw_dur = max(0.01, float(chunk.get("raw_dur", max(0.01, orig_end - orig_start))))
        lower, ideal, upper = _timing_band_for_chunk(chunk, max_local_lag=max_shift)
        ideal_speed = raw_dur / max(ideal, 0.10)
        speed = min(hard_max_speed, max(preferred_min_speed, ideal_speed))
        if speed > 1.0 and speed <= preferred_max_speed:
            speed = min(speed, preferred_max_speed)
        actual_dur = raw_dur / max(speed, 1e-6)

        earliest_start = orig_start if prev_end is None else max(orig_start, prev_end + min_gap)
        latest_end = orig_end + max_shift
        if video_duration is not None:
            latest_end = min(latest_end, max(0.0, float(video_duration) - tail_margin))
        latest_start = max(earliest_start, latest_end - actual_dur)

        if actual_dur > latest_end - earliest_start + 0.01:
            allowed = max(0.12, latest_end - earliest_start)
            speed = min(hard_max_speed, max(speed, raw_dur / allowed * 1.01))
            actual_dur = raw_dur / max(speed, 1e-6)
            latest_start = max(earliest_start, latest_end - actual_dur)

        if actual_dur >= ideal - 0.04:
            start_time = earliest_start
        else:
            desired_end = min(latest_end, orig_start + ideal)
            start_time = min(latest_start, max(earliest_start, desired_end - actual_dur))
        item = dict(chunk)
        item["dub_speed"] = speed
        item["dub_start"] = start_time
        item["dub_end"] = start_time + actual_dur
        out.append(item)
        prev_end = item["dub_end"]
    return out


def finalize_dub_timing_from_audio(
    chunks: List[Dict],
    video_duration: Optional[float] = None,
    min_gap: float = 0.03,
    tail_margin: float = 0.03,
    max_local_lag: float = 0.0,
) -> List[Dict]:
    if not chunks:
        return []
    fixed: List[Dict] = []
    prev_end: Optional[float] = None
    ordered = sorted([dict(ch) for ch in chunks], key=lambda x: float(x.get("dub_start", x.get("start", 0.0))))
    for chunk in ordered:
        orig_start = float(chunk.get("start", 0.0))
        orig_end = float(chunk.get("end", orig_start))
        actual_dur = max(0.01, float(chunk.get("processed_audio_dur", 0.0) or float(chunk.get("dub_end", orig_end)) - float(chunk.get("dub_start", orig_start))))
        start_time = orig_start if prev_end is None else max(orig_start, prev_end + min_gap)
        latest_end = orig_end + max_local_lag
        if video_duration is not None:
            latest_end = min(latest_end, max(0.0, float(video_duration) - tail_margin))
        if start_time + actual_dur > latest_end:
            start_time = max(orig_start, latest_end - actual_dur)
            if prev_end is not None:
                start_time = max(start_time, prev_end + min_gap)
        item = dict(chunk)
        item["dub_start"] = start_time
        item["dub_end"] = start_time + actual_dur
        item["local_start_error"] = max(0.0, item["dub_start"] - orig_start)
        item["local_end_error"] = max(0.0, item["dub_end"] - orig_end)
        fixed.append(item)
        prev_end = item["dub_end"]
    return fixed

def _cleanup_spaces_around_punct(text: str) -> str:
    text = normalize_text(text)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"([([{])\s+", r"\1", text)
    text = re.sub(r"\s+([)\]}])", r"\1", text)
    return normalize_text(text)


def _is_punct_only(text: str) -> bool:
    compact = normalize_text(text).replace(" ", "")
    punct_chars = set(".,!?;:，。！？；：、…()[]{}<>\"'“”‘’-—")
    return bool(compact) and all(ch in punct_chars for ch in compact)


def _count_meaningful_cjk(text: str) -> int:
    return len(re.findall(r"[一-鿿]", normalize_text(text)))


def _count_meaningful_english_words(text: str) -> int:
    return len(re.findall(r"[A-Za-zÀ-ÿ0-9']+", normalize_text(text)))


def _merge_tail_page_if_tiny(pages: List[str], language: str = "zh") -> List[str]:
    pages = [normalize_text(p) for p in (pages or [""])]
    if len(pages) < 2:
        return pages or [""]
    last = normalize_text(pages[-1])
    if not last:
        return pages[:-1] or [""]
    if _is_punct_only(last):
        tiny = True
    elif language == "zh":
        tiny = _count_meaningful_cjk(last) <= 1
    else:
        tiny = _count_meaningful_english_words(last) <= 1
    if not tiny:
        return pages
    prev = normalize_text(pages[-2])
    merged = normalize_text(f"{prev}{last}") if language == "zh" or _is_punct_only(last) else _cleanup_spaces_around_punct(f"{prev} {last}")
    return pages[:-2] + [merged]


def _split_english_words(text: str, max_chars: int = 42, max_words: int = 10) -> List[str]:
    text = _cleanup_spaces_around_punct(text)
    if not text:
        return [""]
    preferred_units = re.split(r'(?<=[,.;:!?])\s+', text)
    preferred_units = [u.strip() for u in preferred_units if u.strip()]
    if not preferred_units:
        preferred_units = [text]
    pages: List[str] = []
    cur = ""
    for unit in preferred_units:
        candidate = _cleanup_spaces_around_punct(f"{cur} {unit}" if cur else unit)
        # Prefer flipping at punctuation BEFORE hard limit is hit.
        if cur and (len(candidate) > max_chars or _count_meaningful_english_words(candidate) > max_words):
            pages.append(cur)
            cur = unit
        else:
            cur = candidate
        # fallback for very long single unit with no punctuation
        while len(cur) > max_chars or _count_meaningful_english_words(cur) > max_words:
            words = cur.split()
            head = []
            for w in words:
                probe = _cleanup_spaces_around_punct(" ".join(head + [w]))
                if head and (len(probe) > max_chars or len(head) >= max_words):
                    break
                head.append(w)
            if not head:
                break
            head_text = _cleanup_spaces_around_punct(" ".join(head))
            if len(head_text) < len(cur):
                pages.append(head_text)
                cur = _cleanup_spaces_around_punct(cur[len(head_text):].strip())
            else:
                break
    if cur:
        pages.append(cur)
    pages = _rebalance_english_pages(pages or [text], max_chars=max_chars, max_words=max_words)
    return _merge_tail_page_if_tiny(pages, language="en")


def _split_cjk_text(text: str, max_chars: int = 18) -> List[str]:
    text = normalize_text(text)
    if not text:
        return [""]
    units: List[str] = []
    buf = ""
    for ch in text:
        buf += ch
        if ch in "，。！？；：、,.!?;:":
            piece = buf.strip()
            if piece:
                units.append(piece)
            buf = ""
    if buf.strip():
        units.append(buf.strip())
    pages: List[str] = []
    cur = ""
    for unit in units or [text]:
        candidate = normalize_text(f"{cur}{unit}")
        # Prefer flipping at punctuation BEFORE hard limit is hit.
        if cur and len(candidate) > max_chars:
            pages.append(cur)
            cur = unit
        else:
            cur = candidate
        while len(cur) > max_chars + 4:
            pages.append(cur[:max_chars].strip())
            cur = cur[max_chars:].strip()
    if cur:
        pages.append(cur)
    pages = _rebalance_cjk_pages(pages or [text], max_chars=max_chars)
    return _merge_tail_page_if_tiny(pages, language="zh")


def _take_cjk_lead_token(text: str) -> tuple[str, str]:
    text = normalize_text(text)
    if not text:
        return '', ''
    m = re.match(r"^([A-Za-z0-9]+(?:[%/.-][A-Za-z0-9]+)*[位年月日秒分%]?)(.*)$", text)
    if m:
        return normalize_text(m.group(1)), normalize_text(m.group(2))
    if len(text) >= 2 and re.match(r"^[一-鿿]{1,2}[位年天秒分次级类项种]", text):
        return normalize_text(text[:3]), normalize_text(text[3:])
    return text[:1], normalize_text(text[1:])


def _rebalance_english_pages(pages: List[str], max_chars: int, max_words: int) -> List[str]:
    pages = [normalize_text(p) for p in pages if normalize_text(p)] or ['']
    hard_chars = max_chars + 12
    hard_words = max_words + 3
    for i in range(len(pages) - 1):
        left = normalize_text(pages[i])
        right = normalize_text(pages[i + 1])
        if not left or not right:
            continue
        moved = False
        while right and (_ends_with_english_dangling_word(left) or re.search(r"\b\d+$", left)):
            words = right.split()
            if not words:
                break
            probe = _cleanup_spaces_around_punct(f"{left} {words[0]}")
            if len(probe) > hard_chars or _count_meaningful_english_words(probe) > hard_words:
                break
            left = probe
            right = _cleanup_spaces_around_punct(' '.join(words[1:]))
            moved = True
            if words[0].lower() not in _EN_DANGLING_END_WORDS and not re.search(r"\b\d+$", left):
                break
        while right and re.search(r"\b\d+$", left):
            words = right.split()
            if not words or words[0].lower() not in _EN_FOLLOW_UNIT_WORDS:
                break
            probe = _cleanup_spaces_around_punct(f"{left} {words[0]}")
            if len(probe) > hard_chars or _count_meaningful_english_words(probe) > hard_words:
                break
            left = probe
            right = _cleanup_spaces_around_punct(' '.join(words[1:]))
            moved = True
        if moved:
            pages[i] = left
            pages[i + 1] = right or pages[i + 1]
    return [p for p in pages if normalize_text(p)] or ['']


def _rebalance_cjk_pages(pages: List[str], max_chars: int) -> List[str]:
    pages = [normalize_text(p) for p in pages if normalize_text(p)] or ['']
    hard_chars = max_chars + 4
    for i in range(len(pages) - 1):
        left = normalize_text(pages[i])
        right = normalize_text(pages[i + 1])
        if not left or not right:
            continue
        moved = False
        while right and (_ends_with_dangling_cjk_char(left) or re.search(r"[A-Za-z0-9]$", left)):
            token, remainder = _take_cjk_lead_token(right)
            if not token:
                break
            probe = normalize_text(f"{left}{token}")
            if len(probe) > hard_chars:
                break
            left = probe
            right = remainder
            moved = True
            if not _ends_with_dangling_cjk_char(left) and not re.search(r"[A-Za-z0-9]$", left):
                break
        if moved:
            pages[i] = left
            pages[i + 1] = right or pages[i + 1]
    return [p for p in pages if normalize_text(p)] or ['']


def _page_weights(pages: List[str], language: str) -> List[float]:
    weights: List[float] = []
    for page in pages:
        page = normalize_text(page)
        if not page:
            weights.append(0.25)
            continue
        if language == "zh":
            weights.append(max(0.18, estimate_speech_seconds(page)))
        else:
            words = _count_meaningful_english_words(page)
            chars = len(page)
            punct = len(re.findall(r"[,.!?;:]", page))
            weights.append(max(0.18, words * 0.34 + chars * 0.012 + punct * 0.05))
    return weights or [1.0]


def _allocate_page_windows(pages: List[str], start: float, end: float, language: str) -> List[tuple[float, float]]:
    pages = pages or [""]
    start = float(start)
    end = float(end)
    total = max(0.08, end - start)
    if len(pages) == 1:
        return [(start, end)]
    weights = _page_weights(pages, language)
    total_w = sum(weights) or 1.0
    windows: List[tuple[float, float]] = []
    cursor = start
    for i, w in enumerate(weights):
        seg_len = total * w / total_w
        seg_end = end if i == len(weights) - 1 else min(end, cursor + seg_len)
        windows.append((cursor, seg_end))
        cursor = seg_end
    return windows


def _active_page_index(windows: List[tuple[float, float]], t: float) -> int:
    if not windows:
        return 0
    for i, (a, b) in enumerate(windows):
        if a - 1e-6 <= t < b - 1e-6:
            return i
    return len(windows) - 1


def _collapse_identical_display_segments(segments: List[Dict]) -> List[Dict]:
    if not segments:
        return []
    collapsed: List[Dict] = [dict(segments[0])]
    for seg in segments[1:]:
        last = collapsed[-1]
        same_text = normalize_text(last.get("display_trans_text", "")) == normalize_text(seg.get("display_trans_text", ""))
        same_src = normalize_text(last.get("display_source_text", "")) == normalize_text(seg.get("display_source_text", ""))
        contiguous = abs(float(seg.get("display_start", 0.0)) - float(last.get("display_end", 0.0))) <= 1e-3
        if same_text and same_src and contiguous:
            last["display_end"] = float(seg.get("display_end", last.get("display_end", 0.0)))
        else:
            collapsed.append(dict(seg))
    return collapsed


def build_display_segments(chunks: List[Dict]) -> List[Dict]:
    display_segments: List[Dict] = []
    zh_max_chars = int(globals().get("CHINESE_DISPLAY_MAX_CHARS", 18) or 18)
    en_max_chars = int(globals().get("ENGLISH_DISPLAY_MAX_CHARS", 42) or 42)
    en_max_words = int(globals().get("ENGLISH_DISPLAY_MAX_WORDS", 10) or 10)
    for chunk in chunks:
        trans = normalize_text(chunk.get("subtitle_trans_text") or chunk.get("trans_text", ""))
        src = _cleanup_spaces_around_punct(chunk.get("punctuated_text") or chunk.get("text", ""))
        start = float(chunk.get("dub_start", chunk.get("start", 0.0)))
        end = float(chunk.get("dub_end", chunk.get("end", start)))
        if end <= start:
            end = start + 0.08
        trans_pages = _split_cjk_text(trans, max_chars=zh_max_chars)
        src_pages = _split_english_words(src, max_chars=en_max_chars, max_words=en_max_words)
        zh_windows = _allocate_page_windows(trans_pages, start, end, language="zh")
        en_windows = _allocate_page_windows(src_pages, start, end, language="en")
        boundaries = {start, end}
        for _, b in zh_windows[:-1]:
            boundaries.add(b)
        for _, b in en_windows[:-1]:
            boundaries.add(b)
        sorted_bounds = sorted(x for x in boundaries if start <= x <= end)
        for left, right in zip(sorted_bounds, sorted_bounds[1:]):
            if right - left <= 1e-4:
                continue
            mid = (left + right) / 2.0
            zh_idx = _active_page_index(zh_windows, mid)
            en_idx = _active_page_index(en_windows, mid)
            seg = dict(chunk)
            seg["display_start"] = left
            seg["display_end"] = right
            seg["display_trans_text"] = trans_pages[zh_idx] if zh_idx < len(trans_pages) else (trans_pages[-1] if trans_pages else "")
            seg["display_source_text"] = src_pages[en_idx] if en_idx < len(src_pages) else (src_pages[-1] if src_pages else "")
            display_segments.append(seg)
    return _collapse_identical_display_segments(display_segments)
