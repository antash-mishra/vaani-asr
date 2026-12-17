# Hindi ASR Benchmarking Guide

This document describes the ASR benchmarking setup for evaluating Hindi speech recognition models.

## Overview

We evaluate multiple ASR models on two Hindi speech datasets:
- **FLEURS Hindi**: Read speech (formal, scripted)
- **IndicVoices Hindi**: Conversational speech (spontaneous, varied)

## Directory Structure

```
vaani-asr/
├── data/
│   └── benchmarks/
│       ├── fleurs_hindi/
│       │   ├── audio/                    # 16kHz WAV files
│       │   ├── test.jsonl                # Evaluation manifest
│       │   └── test_stats.json           # Dataset statistics
│       └── indicvoices_hindi/
│           ├── audio/                    # 16kHz WAV files
│           ├── test.jsonl                # Evaluation manifest
│           └── test_stats.json           # Dataset statistics
├── scripts/
│   ├── prepare_fleurs_hindi.py           # Download & prepare FLEURS
│   ├── prepare_commonvoice_hindi.py      # Download & prepare IndicVoices
│   ├── benchmark_eval.py                 # Evaluate Qwen3-ASR models
│   ├── eval_whisper.py                   # Evaluate Whisper models
│   ├── eval_azure_speech.py              # Evaluate Azure Speech-to-Text
│   ├── compare_results.py                # Generate comparison reports
│   └── hindi_normalizer.py               # Text normalization for Hindi
├── results/
│   ├── qwen_base_iv.json                 # Qwen3-ASR-0.6B on IndicVoices
│   ├── qwen_finetuned_iv.json            # Fine-tuned model on IndicVoices
│   ├── whisper_medium_iv.json            # Whisper medium on IndicVoices
│   ├── whisper_large_iv.json             # Whisper large-v3 on IndicVoices
│   ├── azure_speech_fleurs.json          # Azure Speech on FLEURS
│   ├── azure_speech_iv.json              # Azure Speech on IndicVoices
│   └── comparison_report.md              # Combined comparison
└── docs/
    └── benchmarking.md                   # This file
```

## Datasets

### FLEURS Hindi
- **Source**: `google/fleurs` (hi_in config)
- **Type**: Read speech (formal recordings)
- **Samples**: 418 test samples
- **Duration**: ~1.5 hours
- **Use case**: Baseline evaluation on clean, read speech

### IndicVoices Hindi
- **Source**: `ai4bharat/IndicVoices` (hindi config, valid split)
- **Type**: Conversational speech (spontaneous, crowd-sourced)
- **Samples**: 4,740 test samples
- **Duration**: ~7.3 hours
- **Use case**: Real-world conversational speech evaluation

## Data Format

### Manifest Format (test.jsonl)
Each line is a JSON object:
```json
{
  "id": "sample_001",
  "audio": "/absolute/path/to/audio.wav",
  "text": "हिंदी में ट्रांसक्रिप्शन",
  "duration": 5.5
}
```

### Audio Format
- Format: WAV
- Sample rate: 16kHz
- Channels: Mono
- Bit depth: 16-bit PCM (float32 internally)

### Statistics File (test_stats.json)
```json
{
  "dataset": "ai4bharat/IndicVoices",
  "language": "hindi",
  "split": "valid",
  "total_samples": 4740,
  "total_duration_seconds": 26320.87,
  "total_duration_hours": 7.31,
  "avg_duration_seconds": 5.55
}
```

## Models Evaluated

| Model | Type | Size | Source |
|-------|------|------|--------|
| Qwen3-ASR-0.6B | Open-source | 0.6B params | Local |
| Qwen3-ASR-0.6B (fine-tuned) | Fine-tuned | 0.6B params | Local |
| Whisper medium | Open-source | 769M params | HuggingFace |
| Whisper large-v3 | Open-source | 1.5B params | HuggingFace |
| Azure Speech-to-Text | Cloud API | N/A | Azure |

## Benchmark Results

### FLEURS Hindi (Read Speech)

| Model | WER | CER |
|-------|-----|-----|
| Qwen3-ASR-0.6B (base) | 19.47% | 9.24% |
| Azure Speech-to-Text | 20.12% | 12.44% |
| Qwen3-ASR-0.6B (fine-tuned) | 21.62% | 9.59% |
| Whisper large-v3 | 26.90% | 9.36% |
| Whisper medium | 39.49% | 16.63% |

### IndicVoices Hindi (Conversational)

| Model | WER | CER |
|-------|-----|-----|
| Qwen3-ASR-0.6B (fine-tuned) | 24.75% | 12.50% |
| Qwen3-ASR-0.6B (base) | 31.17% | 18.57% |
| Whisper large-v3 | 44.58% | 28.73% |
| Whisper medium | 113.53%* | 101.59%* |

*Whisper medium hallucinated on short utterances

## Usage

### 1. Prepare Datasets

```bash
# FLEURS Hindi
python scripts/prepare_fleurs_hindi.py \
    --output_dir data/benchmarks/fleurs_hindi

# IndicVoices Hindi
python scripts/prepare_commonvoice_hindi.py \
    --output_dir data/benchmarks/indicvoices_hindi
```

### 2. Evaluate Models

```bash
# Qwen3-ASR models
python scripts/benchmark_eval.py \
    --model_path ./Qwen3-ASR-0.6B \
    --eval_file data/benchmarks/fleurs_hindi/test.jsonl \
    --output results/qwen_base_fleurs.json

# Whisper models
python scripts/eval_whisper.py \
    --model large-v3 \
    --eval_file data/benchmarks/fleurs_hindi/test.jsonl \
    --output results/whisper_large_fleurs.json

# Azure Speech-to-Text
export AZURE_SPEECH_KEY="your-key"
export AZURE_SPEECH_REGION="centralindia"
python scripts/eval_azure_speech.py \
    --eval_file data/benchmarks/fleurs_hindi/test.jsonl \
    --output results/azure_speech_fleurs.json
```

### 3. Generate Comparison Report

```bash
python scripts/compare_results.py \
    --results_dir results/ \
    --format markdown \
    --output results/comparison_report.md
```

## Text Normalization

All evaluations use consistent Hindi text normalization (`hindi_normalizer.py`):
- Unicode normalization (NFC)
- Devanagari script standardization
- Punctuation removal
- Whitespace normalization
- Number handling

This ensures fair comparison across models with different output formats.

## Result File Format

Each evaluation produces a JSON file with:
```json
{
  "model_name": "whisper-large-v3",
  "model_id": "openai/whisper-large-v3",
  "eval_file": "data/benchmarks/fleurs_hindi/test.jsonl",
  "timestamp": "2026-02-12T09:30:57.446",
  "metrics": {
    "wer": 0.2690,
    "cer": 0.0936,
    "wer_percent": 26.90,
    "cer_percent": 9.36
  },
  "stats": {
    "total_samples": 418,
    "elapsed_seconds": 1234.5,
    "samples_per_second": 0.34
  },
  "per_sample": [
    {
      "id": "sample_001",
      "reference": "original text",
      "hypothesis": "predicted text",
      "wer": 0.15,
      "cer": 0.08
    }
  ]
}
```

## Key Findings

1. **Fine-tuning improves conversational Hindi**: WER improved from 31.17% to 24.75% on IndicVoices (20% relative improvement)

2. **Trade-off on read speech**: Fine-tuned model slightly regresses on FLEURS (21.62% vs 19.47%), which is expected when optimizing for conversational data

3. **Qwen3-ASR outperforms Whisper**: Even the 0.6B model beats Whisper large-v3 on Hindi

4. **Azure Speech competitive**: 20.12% WER on FLEURS, comparable to Qwen3-ASR base

5. **Whisper struggles with short utterances**: Medium model hallucinates badly on conversational data

## Dependencies

```bash
pip install datasets librosa soundfile jiwer tqdm transformers torch
pip install azure-cognitiveservices-speech  # For Azure evaluation
```

## Notes

- All audio is resampled to 16kHz mono for consistency
- GPU (CUDA) recommended for local model evaluation
- Azure Speech evaluation requires network connectivity and valid API key
- IndicVoices evaluation takes ~45 minutes per model on GPU, ~4+ hours for Azure API
