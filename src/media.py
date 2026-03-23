
"""Media Processing Module for YouTube Auto Dub."""

import subprocess
from pathlib import Path
from typing import Dict, List, Optional

from src.engines import AUDIO_CHANNELS, SAMPLE_RATE


def get_duration(path: Path) -> float:
    if not path or not Path(path).exists():
        return 0.0
    try:
        cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=60)
        return float(result.stdout.strip() or 0.0)
    except Exception:
        return 0.0


def _make_atempo_chain(speed: float) -> str:
    speed = max(0.5, min(2.0, float(speed)))
    return f"atempo={speed:.4f}"


def apply_playback_speed(audio_path: Path, speed: float, suffix: str = "spd") -> Path:
    audio_path = Path(audio_path)
    if not audio_path.exists():
        return audio_path
    out_path = audio_path.parent / f"{audio_path.stem}_{suffix}.wav"
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(audio_path),
        "-filter:a", f"{_make_atempo_chain(speed)},aresample={SAMPLE_RATE}",
        "-c:a", "pcm_s16le",
        str(out_path),
    ]
    try:
        subprocess.run(cmd, check=True, timeout=120)
        return out_path if out_path.exists() else audio_path
    except Exception:
        return audio_path


def process_audio_for_slot(audio_path: Path, speed: float, target_dur: float, suffix: str = "slot") -> Path:
    _ = target_dur  # kept for API compatibility; we do not trim or pad here.
    return apply_playback_speed(audio_path, speed, suffix=suffix)


def _generate_silence_segment(duration: float, silence_ref: Path) -> Optional[Path]:
    if duration <= 0:
        return None
    output_path = silence_ref.parent / f"gap_{duration:.4f}.wav"
    if output_path.exists():
        return output_path
    try:
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"anullsrc=r={SAMPLE_RATE}:cl=mono",
            "-t", f"{duration:.4f}",
            "-c:a", "pcm_s16le",
            str(output_path),
        ]
        subprocess.run(cmd, check=True, timeout=60)
        return output_path
    except Exception:
        return None


def create_concat_file(segments: List[Dict], silence_ref: Path, output_txt: Path) -> None:
    if not segments:
        return
    ordered = sorted(segments, key=lambda x: float(x.get("dub_start", x["start"])))
    with open(output_txt, "w", encoding="utf-8") as f:
        current_timeline = 0.0
        for segment in ordered:
            start_time = float(segment.get("dub_start", segment["start"]))
            audio_path = segment.get("processed_audio")
            audio_dur = float(segment.get("processed_audio_dur", 0.0) or 0.0)
            if audio_path and Path(audio_path).exists() and audio_dur <= 0:
                audio_dur = get_duration(Path(audio_path))
            if audio_dur <= 0:
                audio_dur = max(0.01, float(segment.get("dub_end", segment["end"])) - start_time)
            gap = start_time - current_timeline
            if gap > 0.01:
                silence_gap = _generate_silence_segment(gap, silence_ref)
                if silence_gap:
                    f.write(f"file '{silence_gap.resolve().as_posix()}'\n")
                    current_timeline += gap
            if audio_path and Path(audio_path).exists():
                f.write(f"file '{Path(audio_path).resolve().as_posix()}'\n")
                current_timeline += audio_dur
            else:
                silence_err = _generate_silence_segment(audio_dur, silence_ref)
                if silence_err:
                    f.write(f"file '{silence_err.resolve().as_posix()}'\n")
                current_timeline += audio_dur


def render_video(video_path: Path, concat_file: Optional[Path], output_path: Path, subtitle_path: Optional[Path] = None) -> None:
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    if concat_file is not None and not concat_file.exists():
        raise FileNotFoundError(f"Concat file not found: {concat_file}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if concat_file is None:
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-i", str(video_path),
            "-map", "0:v:0",
            "-map", "0:a:0?",
            "-c:a", "aac", "-b:a", "192k",
        ]
        if subtitle_path is not None:
            sub_path = str(subtitle_path.resolve()).replace("\\", "/").replace(":", "\\:")
            cmd += ["-vf", f"subtitles='{sub_path}'", "-c:v", "libx264"]
        else:
            cmd += ["-c:v", "copy"]
        cmd.append(str(output_path))
        subprocess.run(cmd, check=True, timeout=None)
        return

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(video_path),
        "-f", "concat", "-safe", "0", "-i", str(concat_file),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:a", "aac", "-b:a", "192k",
        "-ar", str(SAMPLE_RATE),
        "-ac", str(AUDIO_CHANNELS),
    ]
    if subtitle_path is not None:
        sub_path = str(subtitle_path.resolve()).replace("\\", "/").replace(":", "\\:")
        cmd += ["-vf", f"subtitles='{sub_path}'", "-c:v", "libx264"]
    else:
        cmd += ["-c:v", "copy"]
    cmd.append(str(output_path))
    subprocess.run(cmd, check=True, timeout=None)


def generate_srt(segments: List[Dict], output_path: Path, bilingual: bool = True) -> None:
    if not segments:
        return
    ordered = sorted(segments, key=lambda x: float(x.get("display_start", x.get("dub_start", x.get("start", 0.0)))))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for i, segment in enumerate(ordered, 1):
            start_s = float(segment.get("display_start", segment.get("dub_start", segment.get("start", 0.0))))
            end_s = float(segment.get("display_end", segment.get("dub_end", segment.get("end", start_s))))
            start = _format_timestamp_srt(start_s)
            end = _format_timestamp_srt(end_s)
            trans_text = (segment.get("display_trans_text") or segment.get("trans_text") or "").strip()
            src_text = (segment.get("display_source_text") or segment.get("text") or "").strip()
            if bilingual and trans_text and src_text and trans_text != src_text:
                block_text = trans_text + "\n" + src_text
            else:
                block_text = trans_text or src_text
            f.write(str(i) + "\n" + start + " --> " + end + "\n" + block_text + "\n\n")


def _format_timestamp_srt(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    if millis == 1000:
        secs += 1
        millis = 0
    if secs == 60:
        minutes += 1
        secs = 0
    if minutes == 60:
        hours += 1
        minutes = 0
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
