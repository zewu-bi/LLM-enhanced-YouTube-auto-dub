# LLM-Enhanced YouTube Auto Dub

An enhanced automatic video dubbing pipeline built on top of the open-source [youtube-auto-dub](https://github.com/mangodxd/youtube-auto-dub) project. This fork focuses on improving **semantic chunking**, **context-aware translation**, **subtitle rendering**, **timing planning**, and **audio-video synchronization**, with special attention to challenging language pairs such as **English → Chinese**.

## Overview

End-to-end dubbing quality depends on much more than ASR and TTS. In practice, the final result is strongly affected by whether the pipeline can:

- segment subtitles at semantically appropriate boundaries,
- preserve context across neighboring sentences,
- avoid over-compressed or under-compressed translations,
- render subtitles page by page in a readable way,
- and keep synthesized speech aligned with the original video rhythm.

This project upgrades the original workflow from:

> **smart chunk + Google translation**

to:

> **LLM chunk + LLM translation + timing-aware sync planning**

The result is a more robust engineering fork aimed at producing more natural Chinese dubbing, better bilingual subtitles, and more stable synchronization in real videos.

## Why LLM-Based Chunking Is Needed

For professionally edited news clips or highly structured educational videos, pauses often align well with sentence boundaries, so time-based chunking may already work reasonably well.

However, many real-world videos are more conversational. In those cases:

- a pause may only indicate hesitation within the same sentence,
- continuous speech may actually contain multiple independent sentences,
- and naive time-based splitting can cut a complete idea into two unnatural pieces.

Because of this, this project uses **LLM-assisted semantic chunking** to determine chunk boundaries based on meaning rather than pause duration alone.

## Main Improvements Over the Upstream Project

### 1. True semantic chunking
Instead of relying only on rule-based pause heuristics, this fork performs LLM-assisted segmentation so that complete sentences or meaning units are more likely to stay together.

### 2. Contextual translation over local windows
The pipeline no longer treats every chunk as an isolated sentence. It performs translation with local context, which improves continuity, reduces literal machine-translation style, and makes neighboring lines read more naturally together.

### 3. Better subtitle pagination
This fork improves subtitle page splitting so that:

- a single page is less likely to become too long,
- one sentence is less likely to be cut into two awkward subtitle pages,
- and pagination is more likely to happen at natural semantic breakpoints.

### 4. Bilingual subtitle support
The pipeline supports **Chinese + English bilingual subtitles**, making the output more suitable for learning-oriented or reposted educational content.

### 5. Improved synchronization
This project addresses both major sync failure modes:

- translations that are too long, causing subtitle and dubbing lag,
- translations that are too short, creating excessive gaps.

To mitigate this, the system improves timing-aware rewriting, candidate selection, and final dub timing planning so that speech remains natural while still fitting the available window more closely.

### 6. More stable speech rhythm
One issue in automatic dubbing is over-optimizing each chunk to fit time, which can create unstable rhythm such as “too compressed here, too slow there.” This fork weakens excessive compression behavior and prefers **normal translation + normal reading** whenever possible.

### 7. Robustness against bad translation outputs
This fork adds stronger safeguards around the translation stage, especially for English-to-Chinese dubbing:

- reduce the chance of untranslated English being sent directly to TTS,
- avoid large English fragments leaking into supposedly Chinese output,
- strip meta-style prefixes such as `Current translation:` or `当前译文修订：` before subtitle/TTS generation,
- and add retry / cleaning logic when translation output looks suspicious.

### 8. Practical bug fixes
This fork also fixes several workflow-level problems encountered during real usage, including:

- the multi-part video download issue (avoiding incorrect handling of videos with the same main ID but different part indices),
- unstable translation behavior in long pipelines,
- Chinese routing / validation problems,
- and several subtitle display edge cases.

## Concrete Changes in This Fork

Compared with the upstream baseline, the following user-visible improvements have been implemented:

- fixed the issue where multi-part videos could be downloaded incorrectly,
- implemented bilingual Chinese-English subtitles,
- fixed overly long single-page subtitles,
- reduced the chance that one complete sentence is split into two chunks,
- improved page breaks so each subtitle page is shown at more natural semantic boundaries,
- implemented genuinely semantic chunking instead of purely time-based splitting,
- improved subtitle page-turn logic,
- improved audio-video synchronization for both overlong and overshort translations,
- reduced over-compression in timing-aware translation,
- and improved robustness against untranslated English or prompt-meta text leaking into the final subtitles and dubbing.

## Pipeline

The enhanced pipeline can be summarized as:

```text
YouTube URL
  → Download
  → ASR (Whisper)
  → LLM-based semantic chunking
  → Window-level contextual translation
  → Translation cleaning and validation
  → TTS synthesis
  → Flexible dub timing plan
  → Audio stitching and rendering
  → Final dubbed video with subtitles
```

## Upstream Project and Attribution

This repository is built on top of the open-source project:

- **youtube-auto-dub**: https://github.com/mangodxd/youtube-auto-dub

If you redistribute this fork, you should retain the original license notice and any attribution required by the upstream project.

## Example Videos Used During Testing

The following videos were used during testing / demonstration:

1. **How to think in English, Improve your English**  
   https://www.youtube.com/watch?v=DlJ8yUKLk_k

2. **What Do We Do About the Homeless? | 5 Minute Video**  
   https://www.youtube.com/watch?v=8md0LSsVsR4

## Quick Start

### Requirements

- Python 3.8+
- FFmpeg available in `PATH`
- Python dependencies installed from `requirements.txt`
- A working ASR / translation / TTS backend in your local environment

### Installation

```bash
git clone <your-repo-url>
cd <your-repo-folder>
pip install -r requirements.txt
```

### Run the Main Pipeline

Example command:

```bash
python main.py "https://www.youtube.com/watch?v=DlJ8yUKLk_k" --lang zh --source_lang en --translator llm --llm_model deepseek-v3 --gender female
```

### Typical Use Case

This fork is particularly suitable for:

- English educational videos dubbed into Chinese,
- learning-oriented bilingual subtitle videos,
- more conversational videos where time-based chunking fails,
- and cases where naturalness and sync matter more than rigid one-to-one sentence alignment.

## Repository Positioning

This repository should be viewed as an **enhanced research / engineering fork** of the original project rather than a completely independent system built from scratch. Its core focus is the automatic dubbing path itself:

- semantic chunking,
- contextual translation,
- subtitle pagination,
- timing planning,
- and final sync quality.

## Suggested Resume / Project Description

If you want a concise project description for a resume, portfolio, or project page, you can use the following wording:

> Built on top of the open-source `youtube-auto-dub` project, this work reconstructs the automatic dubbing pipeline by upgrading rule-based chunking and sentence-wise translation into LLM-driven semantic chunking and contextual translation. It further improves bilingual subtitle rendering, timing-aware sync planning, output cleaning, and robustness against untranslated or meta-style translation leakage, leading to more natural dubbing and better audio-video synchronization for English-to-Chinese videos.

## Citation and Usage Note

For a GitHub README, a formal academic citation is usually not necessary if:

1. the upstream repository is clearly credited,
2. the original repository URL is provided,
3. and the original license obligations are respected.

If this project is later described in a paper, thesis, or report, it is better to explicitly cite the upstream repository and the main ASR / TTS / LLM components used in the pipeline.

## Acknowledgments

This project is based on and inspired by:

- the open-source `youtube-auto-dub` repository,
- Whisper-based ASR,
- LLM-assisted segmentation and translation,
- and neural TTS components used in the dubbing pipeline.

## Disclaimer

This repository is intended for research, engineering exploration, and educational use. Users are responsible for ensuring compliance with platform policies, copyright rules, and the terms of service associated with the source videos, models, and external services they use.
