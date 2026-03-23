import json
import os
import re
from typing import List, Optional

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

    def _extract_json_array(self, text: str):
        text = (text or "").strip()
        try:
            return json.loads(text)
        except Exception:
            pass

        fenced = re.search(r"```(?:json)?\s*(\[[\s\S]*?\])\s*```", text, re.IGNORECASE)
        if fenced:
            return json.loads(fenced.group(1))

        m = re.search(r"\[[\s\S]*\]", text)
        if not m:
            raise ValueError(f"Model output is not a JSON array:\n{text}")
        return json.loads(m.group(0))

    def _normalize_batch_output(self, arr, expected_len: int) -> List[str]:
        if not isinstance(arr, list):
            raise ValueError(f"Expected list, got: {type(arr)}")
        normalized = [str(x) if x is not None else "" for x in arr]
        if len(normalized) > expected_len:
            normalized = normalized[:expected_len]
        elif len(normalized) < expected_len:
            normalized.extend([""] * (expected_len - len(normalized)))
        return normalized

    def complete_text(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.2,
    ) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
        )
        content = resp.choices[0].message.content
        return content.strip() if content else ""

    def translate(
        self,
        text: str,
        target: str,
        source_lang: Optional[str] = None,
        temperature: float = 0.2,
    ) -> str:
        if not (text or "").strip():
            return ""

        normalized_target = "zh-CN" if target == "zh" else target
        target_desc = self._target_desc(normalized_target)
        source_desc = source_lang or "auto-detected source language"

        system_prompt = (
            "You are a professional subtitle and dubbing translator. "
            "Translate the user's text naturally and faithfully for spoken video dubbing. "
            "Return only the translated text, with no explanation and no quotes."
        )
        user_prompt = f"Translate from {source_desc} to {target_desc}:\n\n{text}"
        return self.complete_text(user_prompt, system_prompt=system_prompt, temperature=temperature)

    def refine_translation_batch(
        self,
        source_texts: List[str],
        translated_texts: List[str],
        target_lang: str,
        source_lang: Optional[str] = None,
        temperature: float = 0.1,
    ) -> List[str]:
        if not translated_texts:
            return []

        normalized_target = "zh-CN" if target_lang == "zh" else target_lang
        target_desc = self._target_desc(normalized_target)
        source_desc = source_lang or "auto-detected source language"

        payload = []
        total = max(len(source_texts), len(translated_texts))
        for i in range(total):
            payload.append(
                {
                    "id": i,
                    "source": source_texts[i] if i < len(source_texts) else "",
                    "translation": translated_texts[i] if i < len(translated_texts) else "",
                }
            )

        system_prompt = (
            "You are a subtitle sequence editor for dubbing.\n"
            "Revise the target-language translations item by item while considering neighboring items.\n"
            "Requirements:\n"
            "1. Return ONLY a JSON array of strings.\n"
            "2. Keep the same order and same number of items.\n"
            "3. Do not merge or split items.\n"
            "4. Keep each item aligned to its own source sentence.\n"
            "5. Remove accidental repetition of meaning across adjacent items.\n"
            "6. Improve local coherence and transitions between adjacent items.\n"
            "7. Do not move important content from one item to another.\n"
            "8. Keep the revised length close to the current translation unless shortening is needed to remove repetition.\n"
            "9. Return only the revised translations, with no notes and no markdown.\n"
        )

        user_prompt = (
            f"The source language is {source_desc}. The target language is {target_desc}.\n"
            "Each object contains the source sentence and the current translation.\n"
            "Revise the translations to improve continuity and remove duplicated meaning between neighboring items.\n"
            f"Input JSON:\n{json.dumps(payload, ensure_ascii=False)}\n\n"
            "Return format example:\n"
            '["修订1", "修订2", "修订3"]'
        )

        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
        )

        content = resp.choices[0].message.content
        arr = self._extract_json_array(content)
        return self._normalize_batch_output(arr, len(payload))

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
            "5. Preserve special labels like [Music], [Applause], laughter cues, speaker names if present.\n"
            "6. Do not merge or split items.\n"
            "7. If a segment is empty, return an empty string for that item.\n"
        )

        user_prompt = (
            f"Translate the following subtitle segments from {source_desc} to {target_desc}.\n"
            f"Input JSON:\n{json.dumps(payload, ensure_ascii=False)}\n\n"
            "Return format example:\n"
            '["翻译1", "翻译2", "翻译3"]'
        )

        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
        )

        content = resp.choices[0].message.content
        arr = self._extract_json_array(content)
        return self._normalize_batch_output(arr, len(texts))
