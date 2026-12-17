# Qwen3-ASR Deep Dive: Architecture & Finetuning Guide

> A hands-on learning guide for understanding the Qwen3-ASR-0.6B model architecture before finetuning.

## Table of Contents

- [Overview](#overview)
- [Architecture Breakdown](#architecture-breakdown)
- [Key Components](#key-components)
- [Data Flow](#data-flow)
- [What Gets Finetuned](#what-gets-finetuned)
- [Hands-On Learning](#hands-on-learning)
- [Audio ML Fundamentals](#audio-ml-fundamentals)
- [Finetuning Decisions](#finetuning-decisions)
- [Resources](#resources)

---

## Overview

**Qwen3-ASR-0.6B** is a state-of-the-art ASR model from Alibaba's Qwen team.

| Component | Details |
|-----------|---------|
| Total Size | ~0.6B parameters (0.9B on HuggingFace due to tied weights) |
| Audio Encoder | AuT (180M params, hidden_size=896) |
| LLM Backbone | Qwen3-0.6B |
| Foundation | Based on Qwen3-Omni |
| Languages | 52 (30 languages + 22 Chinese dialects) |
| Output | Language ID + Transcription |
| License | Apache 2.0 |

### Key Features

- **All-in-one**: Language identification + ASR in single model
- **Streaming/Offline**: Unified inference with single model
- **Long-form**: Supports up to 20 minutes of audio
- **Robust**: Works with speech, singing voice, songs with BGM
- **Fast**: 2000x throughput at concurrency 128

---

## Architecture Breakdown

### Official Architecture Diagram

![Qwen3-ASR Architecture](https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-ASR-Repo/overview.jpg)

*Source: [Qwen3-ASR GitHub Repository](https://github.com/QwenLM/Qwen3-ASR)*

### Simplified Component View

```
┌─────────────────────────────────────────────────────────────────┐
│                    QWEN3-ASR ARCHITECTURE                       │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────────┐                                              │
│  │  Raw Audio   │                                              │
│  │  (16kHz)     │                                              │
│  └──────┬───────┘                                              │
│         │                                                       │
│         ▼                                                       │
│  ┌──────────────────────────────────────┐                      │
│  │     AuT ENCODER (180M params)        │  ◄── COMPONENT 1     │
│  │  ┌────────────────────────────────┐  │                      │
│  │  │ Fbank Features (128 dim)       │  │                      │
│  │  │         ↓                      │  │                      │
│  │  │ 8x Downsampling → 12.5Hz rate  │  │                      │
│  │  │         ↓                      │  │                      │
│  │  │ Dynamic Flash Attention        │  │                      │
│  │  │ (1s-8s window for streaming)   │  │                      │
│  │  │         ↓                      │  │                      │
│  │  │ Audio Embeddings               │  │                      │
│  │  └────────────────────────────────┘  │                      │
│  └──────────────┬───────────────────────┘                      │
│                 │                                               │
│                 ▼                                               │
│  ┌──────────────────────────────────────┐                      │
│  │         PROJECTOR                    │  ◄── COMPONENT 2     │
│  │   (Audio → Text embedding space)     │                      │
│  └──────────────┬───────────────────────┘                      │
│                 │                                               │
│                 ▼                                               │
│  ┌──────────────────────────────────────┐                      │
│  │     QWEN3-0.6B LLM (THINKER)        │  ◄── COMPONENT 3     │
│  │  ┌────────────────────────────────┐  │                      │
│  │  │ Transformer Decoder Layers     │  │                      │
│  │  │         ↓                      │  │                      │
│  │  │ Causal Self-Attention          │  │                      │
│  │  │         ↓                      │  │                      │
│  │  │ Text Token Generation          │  │                      │
│  │  └────────────────────────────────┘  │                      │
│  └──────────────┬───────────────────────┘                      │
│                 │                                               │
│                 ▼                                               │
│  ┌──────────────────────────────────────┐                      │
│  │           OUTPUT                      │                      │
│  │  "language English<asr_text>Hello"   │                      │
│  └──────────────────────────────────────┘                      │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### Understanding the Official Diagram

The official diagram shows:

1. **Left Side - AuT (Audio Transformer) Encoder**:
   - Takes Fbank features as input
   - Uses Conformer/Transformer blocks
   - Performs 8x downsampling
   - Outputs audio embeddings at 12.5Hz

2. **Right Side - Full Qwen3-ASR Pipeline**:
   - Audio input flows through AuT encoder
   - Projector maps audio to LLM embedding space
   - Qwen3 LLM generates text output
   - Supports both ASR and Forced Alignment tasks

---

## Key Components

### 1. AuT Encoder (Audio Transformer)

The AuT encoder is an Attention-Encoder-Decoder (AED) based audio encoder.

| Property | Value |
|----------|-------|
| Parameters | 180M (0.6B model) / 300M (1.7B model) |
| Hidden Size | 896 (0.6B) / 1024 (1.7B) |
| Input | 128-dim Fbank features |
| Downsampling | 8x |
| Output Rate | 12.5Hz (80ms per frame) |
| Attention Window | Dynamic 1s-8s (for streaming) |

**Purpose**: Converts raw audio waveform into a sequence of audio embeddings that capture acoustic information.

**Key Innovation**: Dynamic flash attention window allows the same model to perform both:
- Streaming inference (short chunks, low latency)
- Offline inference (long queries, higher accuracy)

### 2. Projector

A linear projection layer that maps audio embeddings from the encoder's space into the LLM's embedding space.

**Purpose**: Bridge between modalities - ensures audio representations are compatible with the text-based LLM.

### 3. Qwen3 LLM (Thinker)

The language model backbone based on Qwen3-0.6B.

| Property | Value |
|----------|-------|
| Architecture | Transformer Decoder |
| Attention | Causal Self-Attention |
| Training | Inherits from Qwen3-Omni pretraining |

**Purpose**: 
- Language modeling for text generation
- Leverages world knowledge from pretraining
- Handles language identification
- Generates transcription autoregressively

---

## Data Flow

### Input Processing

```
Raw Audio (16kHz WAV)
        ↓
Fbank Feature Extraction (128 dimensions)
        ↓
AuT Encoder (8x downsampling → 12.5Hz)
        ↓
Audio Embeddings
        ↓
Projector (map to LLM space)
        ↓
Combined with text prompt tokens
        ↓
Qwen3 LLM (autoregressive generation)
        ↓
Output: "language English<asr_text>Transcribed text here"
```

### Output Format

The model outputs in a specific template:

```
# For recognizable speech:
<|im_start|>assistant language English<asr_text>Today we release models including Qwen3-ASR.<|im_end|>

# For no speech detected:
<|im_start|>assistant language None<asr_text><|im_end|>
```

---

## What Gets Finetuned

### Full Model Finetuning (Default)

Looking at the official finetuning script (`qwen3_asr_sft.py`):

```python
# The entire model is loaded and trained
asr_wrapper = Qwen3ASRModel.from_pretrained(
    args_cli.model_path,
    dtype=torch.bfloat16,
)
model = asr_wrapper.model  # Full model
```

**All components are trained by default:**
- AuT Encoder
- Projector  
- Qwen3 LLM

### Loss Computation

Loss is computed **only on transcription tokens**, not the prefix/prompt:

```python
# Labels are masked for prefix tokens
for i, pl in enumerate(prefix_lens):
    labels[i, :pl] = -100  # Ignore prefix in loss

# Pad tokens are also ignored
pad_id = self.processor.tokenizer.pad_token_id
if pad_id is not None:
    labels[labels == pad_id] = -100
```

### Training Data Format

JSONL format with audio path and transcription:

```jsonl
{"audio":"/data/wavs/utt0001.wav","text":"language English<asr_text>This is a test sentence."}
{"audio":"/data/wavs/utt0002.wav","text":"language Chinese<asr_text>这是中文测试。"}
{"audio":"/data/wavs/utt0003.wav","text":"language None<asr_text>Unknown language text."}
```

**Language prefix options:**
- `language English<asr_text>...` - Known English
- `language Chinese<asr_text>...` - Known Chinese
- `language None<asr_text>...` - Unknown/skip language detection

---

## Hands-On Learning

### Phase 1: Load & Inspect Model Structure

```python
import torch
from qwen_asr import Qwen3ASRModel

# Load the model
model = Qwen3ASRModel.from_pretrained(
    "Qwen/Qwen3-ASR-0.6B",
    dtype=torch.bfloat16,
    device_map="cuda:0",
)

# Inspect the architecture
print("=== Full Model Structure ===")
print(model.model)

# Count parameters by component
def count_params(module):
    return sum(p.numel() for p in module.parameters())

def count_trainable_params(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)

print(f"\n=== Parameter Counts ===")
print(f"Total: {count_params(model.model):,}")
print(f"Trainable: {count_trainable_params(model.model):,}")

# Access internal components
inner_model = model.model
print(f"\nModel type: {type(inner_model)}")

# Print named modules to see structure
for name, module in inner_model.named_children():
    params = count_params(module)
    print(f"  {name}: {type(module).__name__} - {params:,} params")
```

### Phase 2: Run Inference & Trace

```python
# Basic inference
results = model.transcribe(
    audio="https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-ASR-Repo/asr_en.wav",
    language=None,  # Auto-detect
)

print(f"Detected Language: {results[0].language}")
print(f"Transcription: {results[0].text}")
```

### Phase 3: Examine the Processor

```python
# Access the processor
processor = model.processor

# Check tokenizer
print(f"Tokenizer: {type(processor.tokenizer)}")
print(f"Vocab size: {processor.tokenizer.vocab_size}")

# Check special tokens
print(f"Special tokens: {processor.tokenizer.special_tokens_map}")
```

### Phase 4: Understand Data Collation

```python
from dataclasses import dataclass
from typing import Any, Dict, List
import torch
import librosa

@dataclass
class DataCollatorForQwen3ASRFinetuning:
    processor: Any
    sampling_rate: int = 16000

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        audio_paths = [f["audio"] for f in features]
        prefix_texts = [f["prefix_text"] for f in features]
        targets = [f["target"] for f in features]

        # Build full text: prefix + target + EOS
        eos = self.processor.tokenizer.eos_token or ""
        full_texts = [pfx + tgt + eos for pfx, tgt in zip(prefix_texts, targets)]
        
        # Load audio files
        audios = [librosa.load(p, sr=self.sampling_rate, mono=True)[0] for p in audio_paths]

        # Process with tokenizer
        full_inputs = self.processor(
            text=full_texts,
            audio=audios,
            return_tensors="pt",
            padding=True,
            truncation=False,
        )
        
        # Create labels (mask prefix tokens)
        prefix_inputs = self.processor(
            text=prefix_texts,
            audio=audios,
            return_tensors="pt",
            padding=True,
        )
        
        prefix_lens = prefix_inputs["attention_mask"].sum(dim=1).tolist()
        labels = full_inputs["input_ids"].clone()
        
        for i, pl in enumerate(prefix_lens):
            labels[i, :pl] = -100  # Ignore prefix in loss

        full_inputs["labels"] = labels
        return full_inputs
```

---

## Audio ML Fundamentals

### Concepts to Study

| Concept | Description | Relevance to Qwen3-ASR |
|---------|-------------|------------------------|
| **Mel Filterbank (Fbank)** | Perceptually-motivated audio features | Input features - 128 dimensions |
| **Sampling Rate** | Audio samples per second | 16kHz standard for ASR |
| **Downsampling** | Reducing sequence length | 8x reduction in encoder |
| **Self-Attention** | Relating different positions | Core of both encoder and decoder |
| **Cross-Attention** | Relating two sequences | How audio guides text generation |
| **Autoregressive Decoding** | Token-by-token generation | How transcription is produced |
| **FlashAttention** | Memory-efficient attention | Enables long audio processing |
| **Causal Masking** | Preventing future token access | Standard in decoder-only models |

### Audio Preprocessing Pipeline

```
WAV file (any sample rate)
        ↓
Resample to 16kHz
        ↓
Short-Time Fourier Transform (STFT)
        ↓
Mel filterbank (128 filters)
        ↓
Log compression
        ↓
128-dim Fbank features (every 10ms)
        ↓
AuT encoder input
```

---

## Finetuning Decisions

### 1. Full vs Partial Finetuning

| Approach | What's Trained | Use Case |
|----------|---------------|----------|
| **Full Finetuning** | All parameters | Maximum adaptation, enough data |
| **LLM Only** | Freeze encoder, train LLM | Domain/style adaptation |
| **Encoder Only** | Freeze LLM, train encoder | Acoustic adaptation |
| **LoRA** | Low-rank adapters on LLM | Limited compute/data |

### 2. Which Layers Matter Most

| Goal | Focus On |
|------|----------|
| Domain adaptation (medical, legal) | LLM layers |
| Acoustic robustness (noise, accents) | Audio encoder |
| New languages | Both encoder and LLM |
| Output style/format | LLM layers |

### 3. Recommended Hyperparameters

From the official finetuning script:

```bash
python qwen3_asr_sft.py \
  --model_path Qwen/Qwen3-ASR-0.6B \
  --train_file ./train.jsonl \
  --output_dir ./qwen3-asr-finetuning-out \
  --batch_size 32 \
  --grad_acc 4 \           # Effective batch = 128
  --lr 2e-5 \              # Conservative LR
  --epochs 1 \             # Often sufficient
  --save_steps 200 \
  --save_total_limit 5
```

### 4. Multi-GPU Training

```bash
export CUDA_VISIBLE_DEVICES=0,1
torchrun --nproc_per_node=2 qwen3_asr_sft.py \
  --model_path Qwen/Qwen3-ASR-0.6B \
  --train_file ./train.jsonl \
  --output_dir ./output \
  --batch_size 32 \
  --grad_acc 4
```

---

## Training Pipeline (How the Model Was Built)

The Qwen3-ASR training consists of 4 stages:

### Stage 1: AuT Pretraining
- Train audio encoder separately under AED framework
- ~40 million hours of pseudo-labeled ASR data
- Majority Chinese and English
- Goal: General audio representations

### Stage 2: Omni Pretraining
- Use Qwen3-Omni as foundation
- 3 trillion tokens of multi-task data (audio, vision, text)
- Goal: Multi-modal understanding capability

### Stage 3: ASR Supervised Finetuning (SFT)
- Style transfer on ASR input/output format
- Multilingual data (disjoint from pretraining)
- Non-speech data, streaming data, context biasing data
- Goal: ASR-specific behavior

### Stage 4: Reinforcement Learning (RL)
- GSPO (Group Sequence Policy Optimization)
- ~50k utterances (35% EN/ZH, 35% multilingual, 30% functional)
- Goal: Noise robustness, transcription stability

---

## Resources

### Official Links

- **GitHub**: https://github.com/QwenLM/Qwen3-ASR
- **HuggingFace**: https://huggingface.co/Qwen/Qwen3-ASR-0.6B
- **Paper**: https://arxiv.org/abs/2601.21337
- **Blog**: https://qwen.ai/blog?id=qwen3asr

### Installation

```bash
# Basic installation
pip install -U qwen-asr

# With vLLM backend (faster inference)
pip install -U qwen-asr[vllm]

# FlashAttention (recommended)
pip install -U flash-attn --no-build-isolation
```

### Quick Test

```python
import torch
from qwen_asr import Qwen3ASRModel

model = Qwen3ASRModel.from_pretrained(
    "Qwen/Qwen3-ASR-0.6B",
    dtype=torch.bfloat16,
    device_map="cuda:0",
)

results = model.transcribe(
    audio="path/to/audio.wav",
    language=None,  # Auto-detect
)

print(results[0].language)
print(results[0].text)
```

---

## Comparison with Other Models

| Model | Size | Languages | Streaming | Timestamps |
|-------|------|-----------|-----------|------------|
| **Qwen3-ASR-0.6B** | 0.6B | 52 | Yes | Via ForcedAligner |
| **Qwen3-ASR-1.7B** | 1.7B | 52 | Yes | Via ForcedAligner |
| Whisper-large-v3 | 1.5B | 99 | No | Yes (built-in) |
| FunASR-MLT-Nano | ~0.5B | Multi | Yes | Yes |

### Key Differences from Whisper

| Aspect | Qwen3-ASR | Whisper |
|--------|-----------|---------|
| Architecture | Audio Encoder + LLM | Encoder-Decoder |
| Foundation | Qwen3-Omni (multimodal) | Audio-only pretraining |
| Streaming | Native support | Requires chunking |
| Timestamps | Separate ForcedAligner model | Built-in |
| Chinese dialects | 22 dialects | Limited |

---

## Next Steps

1. **Run the inspection code** - Understand actual layer structure
2. **Prepare sample data** - Create a small JSONL dataset
3. **Run a small finetuning experiment** - Validate the pipeline
4. **Evaluate on your domain** - Compare before/after finetuning
5. **Experiment with partial finetuning** - Try freezing encoder or LLM

---

*Document created for hands-on learning of Qwen3-ASR architecture before finetuning.*
