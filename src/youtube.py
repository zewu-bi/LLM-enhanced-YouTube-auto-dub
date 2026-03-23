"""YouTube Content Download Module for YouTube Auto Dub.

This module provides a robust interface for downloading video/audio content
using yt-dlp. It now keeps multipart/playlist selections stable across video
and audio downloads, and uses part-aware cache keys to avoid overwriting files.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
from urllib.parse import parse_qs, urlparse

import yt_dlp

from src.engines import CACHE_DIR


@dataclass(frozen=True)
class MediaSelection:
    """Resolved media selection for one logical video/part."""

    source_url: str
    download_url: str
    video_id: str
    cache_stem: str
    title: str
    duration: int
    uploader: str
    part_index: Optional[int] = None
    part_count: Optional[int] = None
    used_playlist_items: bool = False


def _getOpts(browser: Optional[str] = None,
             cookies_file: Optional[str] = None,
             quiet: bool = True) -> Dict[str, Any]:
    """Generate common yt-dlp options with authentication configuration."""
    opts = {
        'quiet': quiet,
        'no_warnings': True,
        'extract_flat': False,
    }

    if cookies_file:
        cookies_path = Path(cookies_file)
        if not cookies_path.exists():
            raise FileNotFoundError(f"Cookies file not found: {cookies_file}")

        opts['cookiefile'] = str(cookies_path)
        print(f"[*] Using cookies file: {cookies_file}")

    elif browser:
        valid_browsers = ['chrome', 'firefox', 'edge', 'safari', 'opera', 'brave']
        browser_lower = browser.lower()

        if browser_lower not in valid_browsers:
            raise ValueError(f"Invalid browser '{browser}'. Supported: {', '.join(valid_browsers)}")

        opts['cookiesfrombrowser'] = (browser_lower,)
        print(f"[*] Extracting cookies from browser: {browser}")

    else:
        print(f"[*] No authentication configured (public videos only)")

    return opts


def _extract_requested_part(url: str) -> Optional[int]:
    """Extract a user-requested part/page index from URL query parameters."""
    query = parse_qs(urlparse(url).query)
    for key in ('p', 'index', 'page'):
        values = query.get(key)
        if not values:
            continue
        raw = str(values[0]).strip()
        if raw.isdigit():
            value = int(raw)
            if value >= 1:
                return value
    return None


def _has_entries(info: Dict[str, Any]) -> bool:
    try:
        entries = info.get('entries')
        return entries is not None
    except AttributeError:
        return False


def _resolve_selection(url: str,
                       browser: Optional[str] = None,
                       cookies_file: Optional[str] = None) -> MediaSelection:
    """Resolve URL to a single selected media entry and stable cache stem."""
    if not url or not isinstance(url, str):
        raise ValueError("URL must be a non-empty string")

    print(f"[*] Resolving media selection from: {url[:80]}{'...' if len(url) > 80 else ''}")
    requested_part = _extract_requested_part(url)
    opts = _getOpts(browser=browser, cookies_file=cookies_file)

    with yt_dlp.YoutubeDL(opts) as ydl:
        try:
            info = ydl.extract_info(url, download=False)
        except yt_dlp.DownloadError as e:
            if "Sign in to confirm" in str(e) or "private video" in str(e).lower():
                raise ValueError(
                    f"Authentication required for this video. Please use --browser or --cookies. Original error: {e}"
                ) from e
            raise RuntimeError(f"yt-dlp extraction failed: {e}") from e

    if not isinstance(info, dict):
        raise RuntimeError("yt-dlp returned invalid metadata")

    playlist_entries = list(info.get('entries') or []) if _has_entries(info) else []
    selected_info = info
    part_index: Optional[int] = None
    part_count: Optional[int] = None
    used_playlist_items = False
    download_url = url

    if playlist_entries:
        part_count = len(playlist_entries)
        # URLs like bilibili ?p=2 or playlist-style URLs must be pinned to one entry.
        if requested_part is not None:
            if requested_part < 1 or requested_part > part_count:
                raise ValueError(f"Requested part {requested_part} is out of range 1..{part_count}")
            selected_info = playlist_entries[requested_part - 1]
            part_index = requested_part
            used_playlist_items = True
        else:
            selected_info = playlist_entries[0]
            part_index = 1
            used_playlist_items = True

        if not isinstance(selected_info, dict):
            raise RuntimeError("Selected playlist entry is invalid")
    else:
        raw_index = selected_info.get('playlist_index') or selected_info.get('playlist_autonumber')
        if isinstance(raw_index, int) and raw_index >= 1:
            part_index = raw_index
        elif requested_part is not None:
            part_index = requested_part

        raw_count = selected_info.get('n_entries') or selected_info.get('playlist_count')
        if isinstance(raw_count, int) and raw_count >= 1:
            part_count = raw_count

    video_id = selected_info.get('id') or info.get('id')
    if not video_id:
        raise RuntimeError("No video ID found in extracted information")

    title = selected_info.get('title') or info.get('title') or 'Unknown'
    duration = int(selected_info.get('duration') or info.get('duration') or 0)
    uploader = selected_info.get('uploader') or info.get('uploader') or 'Unknown'

    multiple_parts = bool((part_count or 0) > 1 or requested_part is not None or part_index is not None)
    if multiple_parts and part_index is not None:
        cache_stem = f"{video_id}_p{part_index:03d}"
    else:
        cache_stem = str(video_id)

    entry_url = selected_info.get('webpage_url') or selected_info.get('url') or url
    if isinstance(entry_url, str) and entry_url:
        download_url = entry_url

    print(f"[+] Media resolved: {cache_stem}")
    print(f"    Title: {title[:70]}{'...' if len(title) > 70 else ''}")
    print(f"    Duration: {duration}s ({duration//60}:{duration%60:02d})")
    print(f"    Uploader: {uploader}")
    if part_index is not None:
        suffix = f"/{part_count}" if part_count else ""
        print(f"    Part: {part_index}{suffix}")

    return MediaSelection(
        source_url=url,
        download_url=download_url,
        video_id=str(video_id),
        cache_stem=cache_stem,
        title=title,
        duration=duration,
        uploader=uploader,
        part_index=part_index,
        part_count=part_count,
        used_playlist_items=used_playlist_items,
    )


def getId(url: str,
          browser: Optional[str] = None,
          cookies_file: Optional[str] = None) -> str:
    """Return a stable cache key for the selected media entry."""
    selection = _resolve_selection(url, browser=browser, cookies_file=cookies_file)
    return selection.cache_stem


def _download_target(selection: MediaSelection,
                     fmt: str,
                     final_path: Path,
                     browser: Optional[str] = None,
                     cookies_file: Optional[str] = None,
                     merge_output_format: Optional[str] = None,
                     postprocessors: Optional[list] = None) -> Path:
    """Internal helper to download a single resolved media target."""
    outtmpl = str(CACHE_DIR / f"{selection.cache_stem}.%(ext)s")
    opts = _getOpts(browser=browser, cookies_file=cookies_file)
    opts.update({
        'format': fmt,
        'outtmpl': outtmpl,
    })
    if merge_output_format:
        opts['merge_output_format'] = merge_output_format
    if postprocessors is not None:
        opts['postprocessors'] = postprocessors
    if selection.used_playlist_items and selection.part_index is not None:
        opts['playlist_items'] = str(selection.part_index)

    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([selection.source_url])

    if final_path.exists():
        return final_path

    # Fallback: some extractors/postprocessors may emit a nearby filename.
    candidates = sorted(CACHE_DIR.glob(f"{selection.cache_stem}.*"))
    for candidate in candidates:
        if candidate.suffix.lower() == final_path.suffix.lower() and candidate.is_file():
            return candidate

    raise RuntimeError(f"Expected output file not created: {final_path}")


def downloadVideo(url: str,
                  browser: Optional[str] = None,
                  cookies_file: Optional[str] = None,
                  selection: Optional[MediaSelection] = None) -> Path:
    """Download the best quality video with audio."""
    try:
        selection = selection or _resolve_selection(url, browser=browser, cookies_file=cookies_file)
    except Exception as e:
        raise ValueError(f"Failed to validate video URL: {e}") from e

    out_path = CACHE_DIR / f"{selection.cache_stem}.mp4"
    if out_path.exists():
        file_size = out_path.stat().st_size
        if file_size > 1024 * 1024:
            print(f"[*] Video already cached: {out_path}")
            return out_path
        print(f"[!] WARNING: Cached video seems too small ({file_size} bytes), re-downloading")
        out_path.unlink()

    try:
        print(f"[*] Downloading video: {selection.cache_stem}")
        path = _download_target(
            selection=selection,
            fmt=(
                'bestvideo[ext=mp4][vcodec^=avc]+bestaudio[ext=m4a]/'
                'best[ext=mp4]/'
                'best'
            ),
            final_path=out_path,
            browser=browser,
            cookies_file=cookies_file,
            merge_output_format='mp4',
            postprocessors=[],
        )
        file_size = path.stat().st_size
        if file_size < 1024 * 1024:
            raise RuntimeError(f"Downloaded video file is too small: {file_size} bytes")

        print(f"[+] Video downloaded successfully:")
        print(f"    File: {path}")
        print(f"    Size: {file_size / (1024*1024):.1f} MB")
        return path

    except yt_dlp.DownloadError as e:
        error_msg = str(e).lower()
        if "sign in to confirm" in error_msg or "private video" in error_msg:
            raise ValueError(
                f"Authentication required for this video. Please try:\n"
                f"1. Close all browser windows and use --browser\n"
                f"2. Export fresh cookies.txt and use --cookies\n"
                f"3. Check if video is public/accessible\n"
                f"Original error: {e}"
            )
        raise RuntimeError(f"Video download failed: {e}") from e
    except Exception as e:
        if out_path.exists():
            out_path.unlink()
        raise RuntimeError(f"Video download failed: {e}") from e


def downloadAudio(url: str,
                  browser: Optional[str] = None,
                  cookies_file: Optional[str] = None,
                  selection: Optional[MediaSelection] = None) -> Path:
    """Download audio-only in WAV format for transcription processing."""
    try:
        selection = selection or _resolve_selection(url, browser=browser, cookies_file=cookies_file)
    except Exception as e:
        raise ValueError(f"Failed to validate video URL: {e}") from e

    final_path = CACHE_DIR / f"{selection.cache_stem}.wav"
    if final_path.exists():
        file_size = final_path.stat().st_size
        if file_size > 1024 * 100:
            print(f"[*] Audio already cached: {final_path}")
            return final_path
        print(f"[!] WARNING: Cached audio seems too small ({file_size} bytes), re-downloading")
        final_path.unlink()

    try:
        print(f"[*] Downloading audio: {selection.cache_stem}")
        path = _download_target(
            selection=selection,
            fmt='bestaudio/best',
            final_path=final_path,
            browser=browser,
            cookies_file=cookies_file,
            postprocessors=[{
                'key': 'FFmpegExtractAudio',
                'preferredcodec': 'wav',
                'preferredquality': '192',
            }],
        )
        file_size = path.stat().st_size
        if file_size < 1024 * 100:
            raise RuntimeError(f"Downloaded audio file is too small: {file_size} bytes")

        print(f"[+] Audio downloaded successfully:")
        print(f"    File: {path}")
        print(f"    Size: {file_size / (1024*1024):.1f} MB")

        try:
            from src.media import _get_duration
            duration = _get_duration(path)
            if duration > 0:
                print(f"    Duration: {duration:.1f}s ({duration//60}:{duration%60:02d})")
            else:
                print(f"[!] WARNING: Could not determine audio duration")
        except Exception as e:
            print(f"[!] WARNING: Audio validation failed: {e}")

        return path

    except yt_dlp.DownloadError as e:
        error_msg = str(e).lower()
        if "sign in to confirm" in error_msg or "private video" in error_msg:
            raise ValueError(
                f"Authentication required for this video. Please try:\n"
                f"1. Close all browser windows and use --browser\n"
                f"2. Export fresh cookies.txt and use --cookies\n"
                f"3. Check if video is public/accessible\n"
                f"Original error: {e}"
            )
        raise RuntimeError(f"Audio download failed: {e}") from e
    except Exception as e:
        if final_path.exists():
            final_path.unlink()
        raise RuntimeError(f"Audio download failed: {e}") from e


def downloadMedia(url: str,
                  browser: Optional[str] = None,
                  cookies_file: Optional[str] = None) -> Tuple[Path, Path]:
    """Download video and audio for the exact same resolved media entry."""
    selection = _resolve_selection(url, browser=browser, cookies_file=cookies_file)
    video_path = downloadVideo(url, browser=browser, cookies_file=cookies_file, selection=selection)
    audio_path = downloadAudio(url, browser=browser, cookies_file=cookies_file, selection=selection)
    return video_path, audio_path
