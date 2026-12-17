# ASR Model Comparison

| Model | WER | CER | Samples | Speed |
|-------|-----|-----|---------|-------|
| Qwen3-ASR-1.7B | 13.50% | 5.12% | 418 | 1.0 s/s |
| Qwen3-ASR-0.6B | 19.47% | 9.24% | 418 | 1.1 s/s |
| merged | 21.62% | 9.59% | 418 | 1.0 s/s |
| merged | 24.75% | 12.50% | 4740 | 1.7 s/s |
| whisper-large-v3 | 26.90% | 9.36% | 418 | 0.7 s/s |
| Qwen3-ASR-0.6B | 31.17% | 18.57% | 4740 | 1.8 s/s |
| whisper-medium | 39.49% | 16.63% | 418 | 0.9 s/s |
| whisper-large-v3 | 44.58% | 28.73% | 4740 | 1.0 s/s |
| whisper-medium | 113.53% | 101.59% | 4740 | 0.8 s/s |

**Best WER:** Qwen3-ASR-1.7B (13.50%)