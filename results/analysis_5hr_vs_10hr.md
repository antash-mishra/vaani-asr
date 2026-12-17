# Analysis: Why 5hr Model Beats 10hr Models

Comparing 3 LoRA-finetuned Qwen3-ASR-0.6B models on 4,740 IndicVoices Hindi test samples.

- **5hr** (merged): WER 24.75%
- **10hr-linear** (hindi-10hr-optimized): WER 24.99%
- **10hr-cosine** (hindi-10hr-cosine): WER 24.85%

## 1. Summary Statistics

| Metric | 5hr | 10hr-linear | 10hr-cosine |
|--------|-----|-------------|-------------|
| Corpus WER | 24.75% | 24.99% | 24.85% |
| Corpus CER | 12.50% | 12.93% | 12.86% |
| Mean WER | 30.46% | 32.44% | 32.77% |
| Median WER | 21.05% | 22.22% | 21.95% |
| P25 WER | 7.14% | 7.69% | 7.69% |
| P75 WER | 40.00% | 41.67% | 41.94% |
| Perfect (WER=0) | 1018 | 955 | 945 |
| Samples | 4740 | 4740 | 4740 |

## 2. WER Distribution

| WER Bucket | 5hr | 10hr-linear | 10hr-cosine |
|------------|-----|-------------|-------------|
| 0%-5% | 1075 | 1020 | 1015 |
| 5%-10% | 268 | 291 | 295 |
| 10%-15% | 474 | 429 | 461 |
| 15%-20% | 398 | 408 | 395 |
| 20%-30% | 822 | 798 | 788 |
| 30%-50% | 788 | 774 | 745 |
| 50%-75% | 445 | 480 | 461 |
| 75%-100% | 115 | 105 | 127 |
| 100%-200% | 306 | 382 | 401 |
| 200%-inf | 49 | 53 | 52 |

## 3. Win/Loss/Tie Analysis (10hr vs 5hr)

### 10hr-linear vs 5hr

| Outcome | Count | % | Net WER delta |
|---------|-------|---|---------------|
| 10hr wins (lower WER) | 1227 | 25.9% | -231.62 |
| 10hr loses (higher WER) | 1338 | 28.2% | +325.55 |
| Tie (within 1% abs) | 2175 | 45.9% | - |
| **Total** | **4740** | | net=+93.93 |

### 10hr-cosine vs 5hr

| Outcome | Count | % | Net WER delta |
|---------|-------|---|---------------|
| 10hr wins (lower WER) | 1275 | 26.9% | -222.15 |
| 10hr loses (higher WER) | 1302 | 27.5% | +331.72 |
| Tie (within 1% abs) | 2163 | 45.6% | - |
| **Total** | **4740** | | net=+109.56 |

## 4. Duration-Based Analysis

| Duration | N | 5hr WER | 10hr-lin WER | 10hr-cos WER | Delta (lin-5hr) |
|----------|---|---------|--------------|--------------|-----------------|
| 0-2s | 1544 | 37.16% | 42.82% | 43.63% | +5.65% |
| 2-4s | 793 | 34.59% | 36.33% | 36.74% | +1.73% |
| 4-6s | 580 | 28.12% | 27.60% | 28.02% | -0.51% |
| 6-8s | 588 | 26.35% | 26.12% | 26.37% | -0.24% |
| 8-10s | 384 | 22.86% | 22.90% | 22.32% | +0.04% |
| 10-15s | 567 | 21.75% | 21.82% | 21.50% | +0.06% |
| 15-30s | 284 | 23.45% | 22.29% | 22.30% | -1.16% |

## 5. Reference Word-Count Analysis

| Ref Words | N | 5hr WER | 10hr-lin WER | 10hr-cos WER | Delta (lin-5hr) |
|-----------|---|---------|--------------|--------------|-----------------|
| 1 | 584 | 45.21% | 47.26% | 48.97% | +2.05% |
| 2 | 291 | 35.57% | 40.72% | 41.24% | +5.15% |
| 3 | 230 | 38.70% | 50.43% | 50.00% | +11.74% |
| 4-5 | 401 | 37.18% | 42.58% | 45.09% | +5.40% |
| 6-10 | 778 | 31.63% | 35.00% | 34.92% | +3.37% |
| 11-20 | 1051 | 26.42% | 26.10% | 26.03% | -0.32% |
| 21+ | 1405 | 22.38% | 22.06% | 21.81% | -0.33% |

## 6. Error Type Breakdown

| Scope | Model | Sub | Ins | Del | Total Errors | Words |
|-------|-------|-----|-----|-----|--------------|-------|
| All | 5hr | 13593 | 2495 | 2067 | 18155 | 75838 |
| All | 10hr-lin | 13679 | 2423 | 2227 | 18329 | 75766 |
| All | 10hr-cos | 13562 | 2480 | 2185 | 18227 | 75823 |
| Short (<=5 words) | 5hr | 1002 | 281 | 117 | 1400 | 3926 |
| Short (<=5 words) | 10hr-lin | 1151 | 305 | 160 | 1616 | 3950 |
| Short (<=5 words) | 10hr-cos | 1176 | 346 | 151 | 1673 | 3991 |

## 7. Training Data Characterization

- **5hr set**: 2215 samples
- **10hr set**: 4313 samples
- **Extra samples (10hr - 5hr)**: 2098

### Word Count Distribution

| Stat | 5hr set | Extra samples |
|------|---------|---------------|
| Mean | 20.5 | 21.5 |
| Median | 17.0 | 18.0 |
| Min | 1 | 1 |
| Max | 78 | 79 |
| Std | 12.6 | 12.8 |
| <=3 words | 22 (1.0%) | 26 (1.2%) |
| <=5 words | 86 (3.9%) | 62 (3.0%) |
| >20 words | 871 (39.3%) | 882 (42.0%) |

### Character Count Distribution

| Stat | 5hr set | Extra samples |
|------|---------|---------------|
| Mean | 92.5 | 97.2 |
| Median | 79.0 | 82.0 |
| Min | 5 | 5 |
| Max | 361 | 382 |

## 8. Top 20 Worst Regressions (10hr-linear vs 5hr)

### 1. `iv_2600` (ref: 1 words, delta: +400.00%)
- **5hr WER**: 0.00% → **10hr WER**: 400.00%
- **Reference**: unintelligible
- **5hr hypothesis**: unintelligible
- **10hr hypothesis**: हाँ अच्छा आप हम

### 2. `iv_1393` (ref: 2 words, delta: +350.00%)
- **5hr WER**: 0.00% → **10hr WER**: 350.00%
- **Reference**: नमस्ते मैम
- **5hr hypothesis**: नमस्ते मैम
- **10hr hypothesis**: दुनिया का सबसे बड़ा सबसे अच्छा स

### 3. `iv_2533` (ref: 1 words, delta: +300.00%)
- **5hr WER**: 1000.00% → **10hr WER**: 1300.00%
- **Reference**: unintelligible
- **5hr hypothesis**: मैं जान लूँ कि अल्मा रेट पर पर पर उस
- **10hr hypothesis**: मैं जा रही हूँ चीज़ चलना है बस थोड़ा सा दिन लोग लोग

### 4. `iv_3565` (ref: 1 words, delta: +300.00%)
- **5hr WER**: 0.00% → **10hr WER**: 300.00%
- **Reference**: असहमत
- **5hr hypothesis**: असहमत
- **10hr hypothesis**: अस्सलम अब तो

### 5. `iv_214` (ref: 1 words, delta: +200.00%)
- **5hr WER**: 0.00% → **10hr WER**: 200.00%
- **Reference**: क्या
- **5hr hypothesis**: क्या
- **10hr hypothesis**: ठीक है

### 6. `iv_791` (ref: 1 words, delta: +200.00%)
- **5hr WER**: 0.00% → **10hr WER**: 200.00%
- **Reference**: असहमत
- **5hr hypothesis**: असहमत
- **10hr hypothesis**: अस्सा हमार道德

### 7. `iv_805` (ref: 1 words, delta: +200.00%)
- **5hr WER**: 0.00% → **10hr WER**: 200.00%
- **Reference**: हैलो
- **5hr hypothesis**: हैलो
- **10hr hypothesis**: हाँ लोग

### 8. `iv_1105` (ref: 1 words, delta: +200.00%)
- **5hr WER**: 0.00% → **10hr WER**: 200.00%
- **Reference**: पीछे
- **5hr hypothesis**: पीछे
- **10hr hypothesis**: पीछ से

### 9. `iv_1169` (ref: 1 words, delta: +200.00%)
- **5hr WER**: 0.00% → **10hr WER**: 200.00%
- **Reference**: नमस्ते
- **5hr hypothesis**: नमस्ते
- **10hr hypothesis**: हाँ सर

### 10. `iv_1904` (ref: 1 words, delta: +200.00%)
- **5hr WER**: 100.00% → **10hr WER**: 300.00%
- **Reference**: नमस्ते
- **5hr hypothesis**: समस्ते
- **10hr hypothesis**: मसी खाना से

### 11. `iv_2101` (ref: 1 words, delta: +200.00%)
- **5hr WER**: 0.00% → **10hr WER**: 200.00%
- **Reference**: चलिए
- **5hr hypothesis**: चलिए
- **10hr hypothesis**: चाहे ली

### 12. `iv_2304` (ref: 1 words, delta: +200.00%)
- **5hr WER**: 0.00% → **10hr WER**: 200.00%
- **Reference**: कानपुर
- **5hr hypothesis**: कानपुर
- **10hr hypothesis**: कान पूल

### 13. `iv_3001` (ref: 2 words, delta: +200.00%)
- **5hr WER**: 0.00% → **10hr WER**: 200.00%
- **Reference**: नमस्ते मैम
- **5hr hypothesis**: नमस्ते मैम
- **10hr hypothesis**: मैं अस्सी में हूँ

### 14. `iv_3610` (ref: 1 words, delta: +200.00%)
- **5hr WER**: 0.00% → **10hr WER**: 200.00%
- **Reference**: सीखो
- **5hr hypothesis**: सीखो
- **10hr hypothesis**: सी कॉल

### 15. `iv_521` (ref: 4 words, delta: +150.00%)
- **5hr WER**: 0.00% → **10hr WER**: 150.00%
- **Reference**: क्या चाहती हैं हमसे
- **5hr hypothesis**: क्या चाहती हैं हमसे
- **10hr hypothesis**: क्या जा रहा है आपके यहाँ में

### 16. `iv_1324` (ref: 2 words, delta: +150.00%)
- **5hr WER**: 0.00% → **10hr WER**: 150.00%
- **Reference**: एक हज़ार
- **5hr hypothesis**: एक हज़ार
- **10hr hypothesis**: ठीक है सर

### 17. `iv_2860` (ref: 2 words, delta: +150.00%)
- **5hr WER**: 0.00% → **10hr WER**: 150.00%
- **Reference**: अनार है
- **5hr hypothesis**: अनार है
- **10hr hypothesis**: हाँ आ रहे

### 18. `iv_3885` (ref: 3 words, delta: +133.33%)
- **5hr WER**: 33.33% → **10hr WER**: 166.67%
- **Reference**: हाँ साड़ी चाहिएगा
- **5hr hypothesis**: हाँ साड़ी भी चाहिएगा
- **10hr hypothesis**: हाँ फलियों के जैसे ही है

### 19. `iv_3165` (ref: 3 words, delta: +133.33%)
- **5hr WER**: 0.00% → **10hr WER**: 133.33%
- **Reference**: क्या लेना है
- **5hr hypothesis**: क्या लेना है
- **10hr hypothesis**: याद नहीं ना हो

### 20. `iv_4609` (ref: 3 words, delta: +133.33%)
- **5hr WER**: 0.00% → **10hr WER**: 133.33%
- **Reference**: फिर अगर सर
- **5hr hypothesis**: फिर अगर सर
- **10hr hypothesis**: ठीक है आप नुसाहरत
