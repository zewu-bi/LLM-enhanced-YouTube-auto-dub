# LLM-Enhanced YouTube Auto Dub

An enhanced automatic video dubbing pipeline built on top of the open-source [youtube-auto-dub](https://github.com/mangodxd/youtube-auto-dub) project. This repository focuses on improving **translation quality**, **semantic chunking**, **timing planning**, and **audio-video synchronization**, especially for language pairs with substantial differences in information density such as **English → Chinese**.

## Overview

Automatic dubbing is not only a speech recognition and text-to-speech problem. In practice, the final quality strongly depends on whether the system can:

- split subtitles into semantically coherent units,
- preserve context across neighboring sentences,
- choose translations that fit time constraints,
- and generate speech that sounds natural while remaining synchronized with the original video.

The original `youtube-auto-dub` pipeline provides a strong end-to-end baseline for downloading, transcribing, translating, synthesizing, and rendering dubbed videos. This project extends that baseline by replacing parts of the rule-driven pipeline with **LLM-assisted semantic processing and timing-aware rewriting**, moving the system from:

> **smart chunk + Google translation**

to:

> **LLM chunk + LLM translation**

## What This Project Improves

Compared with the upstream implementation, this repository introduces a more robust dubbing pipeline with the following goals:

1. **Better translation naturalness**  
   Reduce literal, sentence-by-sentence machine translation artifacts by using contextual translation over local windows instead of isolated chunk-level translation.

2. **More stable speech rhythm**  
   Avoid the "fast-slow-fast" speaking pattern caused by excessive per-chunk compression.

3. **Improved synchronization**  
   Better match dubbed speech to the original subtitle timing while still allowing each sentence to be completed naturally.

4. **Higher pipeline robustness**  
   Address practical failure cases such as translation failure, incorrect Chinese routing, and unstable TTS generation behavior.

## Key Enhancements

### 1. LLM-based semantic chunking
Instead of relying only on rule-based smart chunking, this project uses LLM-assisted segmentation to preserve semantic integrity across subtitle boundaries. This helps reduce unnatural sentence breaks and improves downstream translation and speech generation quality.

### 2. Window-level contextual translation
Rather than translating each chunk independently, the system performs **joint translation over local context windows**, which improves discourse consistency, reduces mistranslations caused by missing context, and mitigates the "machine-translated" tone often seen in isolated sentence translation.

### 3. Timing-aware rewriting
The translation stage is no longer optimized only for semantic adequacy. It also considers **target duration**, enabling the system to produce text that is easier to read aloud within the available time budget.

### 4. Local consistency checking and retry logic
The pipeline includes more robust failure handling, including:

- translation retry on failed or suspicious outputs,
- local consistency checks across neighboring segments,
- and more stable TTS generation strategies.

These additions improve end-to-end reliability in long-form dubbing tasks.

### 5. Intelligent duration borrowing and boundary rhythm correction
To better align dubbed speech with the source video, this project introduces timing strategies such as:

- **intelligent duration borrowing** from adjacent regions,
- **boundary rhythm correction**,
- and **candidate selection closer to the target duration**.

The objective is not rigid timestamp matching at all costs, but rather a better balance between **semantic completeness**, **natural speaking rhythm**, and **audio-video synchronization**.

### 6. Practical bug fixes
This project also fixes several issues observed in the original workflow, including:

- translation failures in long pipelines,
- incorrect Chinese language routing,
- excessive compression caused by chunk-wise duration fitting,
- and synchronization degradation caused by unnatural subtitle segmentation.

## Resulting Effect

Overall, these modifications substantially improve the dubbed output in three aspects:

- **Naturalness**: translations sound less literal and more context-aware;
- **Stability**: speech tempo varies less across neighboring chunks;
- **Synchronization**: the final dubbed track better fits the original timing without cutting sentences unnaturally.

This is particularly useful when dubbing English educational or storytelling videos into Chinese, where differences in wording density and sentence structure often make naive one-to-one timing alignment unstable.

## Pipeline

The enhanced pipeline can be summarized as:

```text
YouTube URL
  → Download
  → ASR (Whisper)
  → LLM-based semantic chunking
  → Window-level LLM translation
  → Timing-aware text rewriting
  → TTS synthesis
  → Flexible dub timing plan
  → Audio stitching and rendering
  → Final dubbed video
```

## Upstream Project

This repository is built upon the open-source project:

- **youtube-auto-dub**: https://github.com/mangodxd/youtube-auto-dub

If your repository reuses substantial source code from the upstream project, you should retain the original license notice and attribution required by that project.

## Example Videos Used

The following videos were used during testing / demonstration:

1. **How to think in English, Improve your English**  
   https://www.youtube.com/watch?v=DlJ8yUKLk_k

2. **The Secret to Telling a Great Story — in Less Than 60 Seconds | Jenny Hoyos | TED**  
   https://www.youtube.com/watch?v=ZmNpeXTj2c4

## Quick Start

### Requirements

- Python 3.8+
- FFmpeg available in `PATH`
- Python dependencies installed from `requirements.txt`
- Access to the configured translation / LLM backend used in your local setup

### Installation

```bash
git clone <your-repo-url>
cd <your-repo-folder>
pip install -r requirements.txt
```

## Run the Main Pipeline

Example command:

```bash
python main.py "https://www.youtube.com/watch?v=DlJ8yUKLk_k" --lang zh --source_lang en --translator llm --llm_model deepseek-v3 --gender female
```

### Parameter notes

- `--lang zh`: target language is Chinese
- `--source_lang en`: source language is English
- `--translator llm`: use the LLM-based translation path
- `--llm_model deepseek-v3`: choose `deepseek-v3` as the LLM backend
- `--gender female`: use a female TTS voice

## Repository Focus

This repository mainly focuses on the **core automatic dubbing path**, especially:

- semantic chunking,
- contextual translation,
- timing planning,
- and final sync quality.

It is therefore best viewed as an **enhanced research/engineering fork** of the original project rather than a completely independent system built from scratch.

## Suggested Academic / Resume Description

If you need a concise and academically safer description for a resume, report, or project page, you can use the following wording:

> Built on top of the open-source `youtube-auto-dub` project, this work reconstructs the core automatic dubbing pipeline by upgrading rule-based smart chunking and sentence-wise machine translation to LLM-driven semantic chunking and window-level contextual translation. It further introduces timing-aware rewriting, local consistency checking, retry mechanisms, intelligent duration borrowing, and rhythm correction to improve translation naturalness, speech-rate stability, and audio-video synchronization while preserving sentence completeness.

## Citation and Attribution

For a GitHub README, a formal academic citation is usually **not mandatory** when acknowledging an upstream open-source repository, as long as:

1. the upstream project is clearly credited,
2. the original repository URL is provided,
3. and the original license obligations are respected.

However, if you later describe this project in a paper, thesis, or technical report, it is better to explicitly cite:

- the upstream repository,
- the ASR/TTS/translation components you rely on,
- and any LLM service or model used in the pipeline.

## Acknowledgments

This project is based on and inspired by:

- the open-source `youtube-auto-dub` repository,
- Whisper-based ASR,
- LLM-assisted translation and rewriting,
- and neural TTS components used in the dubbing pipeline.

## Disclaimer

This repository is intended for research, engineering exploration, and educational use. Users are responsible for ensuring compliance with the terms of service, copyright rules, and platform policies associated with the source videos, models, and external services they use.
