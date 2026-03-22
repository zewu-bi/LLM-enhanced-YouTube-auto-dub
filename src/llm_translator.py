import json
import os
import re
import time
from typing import Any, Dict, List, Optional

from openai import OpenAI


class LLMTranslator:
    def __init__(
        self,
        api_key_env: str = "SJTU_API_KEY",
        base_url: str = "https://models.sjtu.edu.cn/api/v1",
        model: str = "deepseek-v3",
    ):
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise ValueError(f"Environment variable {api_key_env} is not set")
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    def _target_desc(self, target_lang: str) -> str:
        mapping = {
            "zh": "简体中文",
            "zh-CN": "简体中文",
            "en": "English",
            "ja": "日本語",
            "ko": "한국어",
            "fr": "Français",
            "de": "Deutsch",
            "es": "Español",
            "it": "Italiano",
            "pt": "Português",
            "ru": "Русский",
        }
        return mapping.get(target_lang, target_lang)

    def _extract_json(self, text: str) -> Any:
        text = (text or "").strip()
        if not text:
            raise ValueError("Empty model response")
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        array_match = re.search(r"\[[\s\S]*\]", text)
        object_match = re.search(r"\{[\s\S]*\}", text)
        candidate = array_match.group(0) if array_match else (object_match.group(0) if object_match else None)
        if candidate is None:
            raise ValueError(f"Model output is not valid JSON:\n{text}")
        return json.loads(candidate)

    def _chat(self, messages: List[Dict[str, str]], temperature: float = 0.2, max_retries: int = 3) -> str:
        last_error: Optional[Exception] = None
        for attempt in range(max_retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                )
                content = resp.choices[0].message.content
                if not content or not str(content).strip():
                    raise ValueError("Empty model response")
                return str(content)
            except Exception as e:
                last_error = e
                if attempt + 1 < max_retries:
                    time.sleep(0.6 * (attempt + 1))
        raise RuntimeError(f"LLM request failed after {max_retries} attempts: {last_error}")

    def chat_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_retries: int = 3,
    ) -> str:
        return self._chat(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_retries=max_retries,
        )

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_retries: int = 3,
    ) -> Any:
        content = self.chat_text(system_prompt, user_prompt, temperature=temperature, max_retries=max_retries)
        return self._extract_json(content)

    def translate_batch(
        self,
        texts: List[str],
        target_lang: str,
        source_lang: Optional[str] = None,
        temperature: float = 0.2,
    ) -> List[str]:
        if not texts:
            return []

        normalized_target = "zh-CN" if target_lang == "zh" else target_lang
        target_desc = self._target_desc(normalized_target)
        source_desc = source_lang or "auto-detected source language"
        payload = [{"id": i, "text": t} for i, t in enumerate(texts)]

        system_prompt = (
            "You are a professional subtitle and dubbing translator.\n"
            "Translate each input item for video subtitles and dubbing.\n"
            "Requirements:\n"
            "1. Return ONLY a JSON array of strings.\n"
            "2. Keep the same order and same number of items as input.\n"
            "3. No explanations, no markdown, no extra text.\n"
            "4. Make the translation natural, concise, and suitable for spoken dubbing.\n"
            "5. Preserve labels like [Music], [Applause], laughter cues, and speaker names if present.\n"
            "6. Do not merge or split items.\n"
            "7. If a segment is empty, return an empty string for that item.\n"
            "8. Each line must remain complete and speakable. Never leave a sentence hanging.\n"
        )
        user_prompt = (
            f"Translate the following subtitle segments from {source_desc} to {target_desc}.\n"
            f"Input JSON:\n{json.dumps(payload, ensure_ascii=False)}\n\n"
            'Return format example:\n["翻译1", "翻译2", "翻译3"]'
        )
        arr = self.chat_json(system_prompt=system_prompt, user_prompt=user_prompt, temperature=temperature)
        if not isinstance(arr, list):
            raise ValueError(f"Expected list, got: {type(arr)}")
        if len(arr) != len(texts):
            raise ValueError(f"Translated segment count mismatch: expected {len(texts)}, got {len(arr)}")
        return [str(x) if x is not None else "" for x in arr]

    def translate_window(
        self,
        items: List[Dict[str, Any]],
        target_lang: str,
        source_lang: Optional[str] = None,
        left_context: Optional[List[str]] = None,
        right_context: Optional[List[str]] = None,
        temperature: float = 0.15,
    ) -> List[str]:
        if not items:
            return []
        normalized_target = "zh-CN" if target_lang == "zh" else target_lang
        target_desc = self._target_desc(normalized_target)
        source_desc = source_lang or "auto-detected source language"
        payload = {
            "left_context": left_context or [],
            "items": items,
            "right_context": right_context or [],
        }
        system_prompt = (
            "You are a professional subtitle and dubbing translator.\n"
            "Translate a short local window of subtitle chunks for dubbing.\n"
            "Goals, in order:\n"
            "1. Each chunk must become a complete, speakable line. Never leave a sentence unfinished.\n"
            "2. Keep local consistency with neighboring chunks in wording and references.\n"
            "3. Keep each line natural and concise so it fits its target_seconds at normal speech.\n"
            "4. Prefer shorter, natural wording over delaying the timeline or extreme speed-up.\n"
            "5. Preserve meaning. Do not add information. Do not merge or split chunks.\n"
            "6. Return ONLY a JSON array of objects with keys id and translation, in the same order.\n"
        )
        user_prompt = (
            f"Translate the following subtitle window from {source_desc} to {target_desc}.\n"
            "Use left/right context only to keep local flow coherent.\n"
            "For each item, respect target_seconds and keep the line compact enough for dubbing while remaining complete.\n"
            f"Input JSON:\n{json.dumps(payload, ensure_ascii=False)}"
        )
        data = self.chat_json(system_prompt=system_prompt, user_prompt=user_prompt, temperature=temperature)
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON list from translate_window, got: {type(data)}")

        by_id: Dict[int, str] = {}
        fallback_order: List[str] = []
        for row in data:
            if isinstance(row, dict):
                try:
                    by_id[int(row.get("id"))] = str(row.get("translation", ""))
                except Exception:
                    fallback_order.append(str(row.get("translation", "")))
            else:
                fallback_order.append(str(row))

        out: List[str] = []
        for item in items:
            item_id = int(item["id"])
            if item_id in by_id:
                out.append(by_id[item_id])
            elif fallback_order:
                out.append(fallback_order.pop(0))
            else:
                out.append("")
        return out

    def validate_local_consistency(
        self,
        items: List[Dict[str, Any]],
        target_lang: str,
        temperature: float = 0.0,
    ) -> List[Dict[str, Any]]:
        if not items:
            return []
        normalized_target = "zh-CN" if target_lang == "zh" else target_lang
        target_desc = self._target_desc(normalized_target)
        system_prompt = (
            "You review a short window of dubbed subtitle translations.\n"
            "Check only local issues that matter for dubbing:\n"
            "- inconsistent wording or register across adjacent chunks\n"
            "- a line that sounds incomplete, hanging, or copied from the previous line\n"
            "- a line that should be revised to better fit timing while remaining complete\n"
            "Return ONLY a JSON array of objects with keys: id, status, reason, instruction.\n"
            "status must be one of: ok, revise.\n"
            "Keep reasons and instructions short.\n"
        )
        user_prompt = f"Target language: {target_desc}.\nInput JSON:\n{json.dumps(items, ensure_ascii=False)}"
        data = self.chat_json(system_prompt=system_prompt, user_prompt=user_prompt, temperature=temperature)
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON list from validate_local_consistency, got: {type(data)}")
        return [row for row in data if isinstance(row, dict)]

    def rewrite_dub_line(
        self,
        source_text: str,
        current_translation: str,
        target_lang: str,
        source_lang: Optional[str] = None,
        context_before: Optional[List[str]] = None,
        context_after: Optional[List[str]] = None,
        target_seconds: Optional[float] = None,
        instruction: str = "",
        temperature: float = 0.15,
    ) -> str:
        normalized_target = "zh-CN" if target_lang == "zh" else target_lang
        target_desc = self._target_desc(normalized_target)
        source_desc = source_lang or "auto-detected source language"
        system_prompt = (
            "You rewrite one subtitle line for dubbing.\n"
            "Rules:\n"
            "1. Return ONLY the rewritten translated line, with no notes and no quotes.\n"
            "2. The line must remain complete and speakable. Never cut the sentence off.\n"
            "3. Prefer a shorter, more natural line if timing is tight.\n"
            "4. Preserve the original meaning and local continuity.\n"
            "5. Do not add information and do not translate into a different language.\n"
        )
        target_seconds_text = f"{float(target_seconds):.2f}s" if target_seconds is not None else "not specified"
        user_prompt = (
            f"Rewrite the current translated subtitle from {source_desc} into {target_desc}.\n"
            f"Target duration: about {target_seconds_text}.\n"
            f"Instruction: {instruction or 'Improve timing fit and local naturalness.'}\n"
            f"Context before: {json.dumps(context_before or [], ensure_ascii=False)}\n"
            f"Source text: {source_text}\n"
            f"Current translation: {current_translation}\n"
            f"Context after: {json.dumps(context_after or [], ensure_ascii=False)}"
        )
        return self.chat_text(system_prompt=system_prompt, user_prompt=user_prompt, temperature=temperature).strip()

    def plan_chunk_boundaries(
        self,
        items: List[Dict[str, Any]],
        source_lang: Optional[str] = None,
        left_context: Optional[List[str]] = None,
        right_context: Optional[List[str]] = None,
        temperature: float = 0.0,
    ) -> List[Dict[str, Any]]:
        if not items:
            return []
        source_desc = source_lang or "auto-detected source language"
        payload = {
            "left_context": left_context or [],
            "items": items,
            "right_context": right_context or [],
        }
        system_prompt = (
            "You segment ASR subtitle pieces into semantic dubbing chunks.\n"
            "Task: for each item, decide whether a chunk should BREAK AFTER this item.\n"
            "Think semantically first, timing second.\n"
            "Prefer keeping together text that belongs to one complete thought, such as:\n"
            "- a setup clause plus its completion\n"
            "- connectors like and/but/so/because/when/if/that leading into the next item\n"
            "- quotations or examples whose meaning completes in the next item\n"
            "But do break when a thought is complete and a natural new thought begins.\n"
            "Respect hard timing hints: avoid creating overly long spoken chunks when a clear earlier break is available.\n"
            "Return ONLY a JSON array of objects with keys: id, break_after, reason.\n"
            "Use booleans for break_after. Keep reason very short.\n"
        )
        user_prompt = (
            f"Source language: {source_desc}.\n"
            "Each item has id, text, duration, gap_to_next, and cumulative_seconds_if_joined.\n"
            f"Input JSON:\n{json.dumps(payload, ensure_ascii=False)}"
        )
        data = self.chat_json(system_prompt=system_prompt, user_prompt=user_prompt, temperature=temperature)
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON list from plan_chunk_boundaries, got: {type(data)}")
        out: List[Dict[str, Any]] = []
        for row in data:
            if not isinstance(row, dict) or "id" not in row:
                continue
            out.append(
                {
                    "id": int(row["id"]),
                    "break_after": bool(row.get("break_after", False)),
                    "reason": str(row.get("reason", "")),
                }
            )
        return out
