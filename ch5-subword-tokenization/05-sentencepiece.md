# 05. SentencePiece (Kudo & Richardson 2018)

## 🎯 핵심 질문

- SentencePiece 의 **language-agnostic** 처리 — whitespace 를 ordinary char `▁` (U+2581) 로 다루는 의의는?
- BPE 와 Unigram LM 두 backend 의 통합 — 같은 framework 에서 algorithm 선택만 다른 의미는?
- **한국어, 일본어, 중국어, 태국어** 등 공백 모호 언어에서 SentencePiece 의 우위 — pre-tokenization 불필요?
- **Lossless detokenization** — `▁` 가 detokenize 시 정확히 space 로 복원되는 mechanism?
- LLaMA, T5, ALBERT, XLNet 의 채택 이유 — modern multilingual LLM 의 표준?

---

## 🔍 왜 SentencePiece 가 LLM 시대의 표준 Tokenizer 인가

**기존 tokenizer 의 한계**:

**BPE (Sennrich 2016, Ch5-02)**:
- 학습 전 word-level pre-tokenization (whitespace 분리) 필요
- → 영어처럼 whitespace 명확한 언어에서만 자연

**WordPiece (Schuster 2012, Ch5-03)**:
- 같은 pre-tokenization 의존
- BERT-multilingual 도 결국 영어 중심

**Unigram LM (Kudo 2018, Ch5-04)**:
- Algorithm 자체는 좋지만 implementation 이 separate

**Kudo & Richardson 2018** *"SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing"*:

> *"Whitespace 도 일반 character 로 다루어, 모든 언어에 적용 가능한 unified subword tokenizer"*

**핵심 idea**:
1. Whitespace `' '` → special char `▁` (U+2581, *"lower one eighth block"*)
2. 모든 input text 를 byte stream 으로
3. BPE 또는 Unigram backend 로 subword 학습
4. Detokenize 시 `▁` → space, char 들을 concat → 원본 정확 복원

**채택**:
- **LLaMA 1, 2, 3** (Meta): SentencePiece + BPE backend
- **T5** (Google, multilingual): SentencePiece + Unigram backend
- **ALBERT, XLNet, mT5, BLOOM**: SentencePiece
- **Whisper** (OpenAI): SentencePiece + BPE
- → Modern LLM 의 **de facto standard**

이 문서는 SentencePiece 의 design, language-agnostic 처리, lossless detokenization 을 다룹니다.

---

## 📐 수학적 선행 조건

- [02. BPE](./02-byte-pair-encoding.md), [03. WordPiece](./03-wordpiece.md), [04. Unigram LM](./04-unigram-lm.md) — backends
- **Unicode**: UTF-8 encoding, special characters
- (선택) **Linguistics**: agglutinative languages, no-whitespace scripts

---

## 📖 직관적 이해

### Whitespace 의 새로운 처리

기존 (BPE, WordPiece):
```
"Hello world" → ["Hello", "world"]  ← whitespace 로 분리 (pre-tokenization)
                                       그 다음 각 word 의 subword 분해
```

SentencePiece:
```
"Hello world" → "▁Hello▁world"  ← space 를 ▁ 로 치환
              → ["▁Hello", "▁world"]  ← subword 분해 (▁ 도 subword 의 일부)
```

→ **whitespace 가 special token 의 역할** — 단어 시작 표시.

### 한국어 / 중국어의 처리

**한국어** (whitespace 모호):
```
"나는 학교에 간다" 
  ↓ pre-tokenization (전통)
["나는", "학교에", "간다"]  ← 띄어쓰기 의존, 변동 큼
  ↓ SentencePiece
"▁나는▁학교에▁간다"
  ↓ subword
["▁나", "는", "▁학교", "에", "▁간", "다"]  ← morpheme 자연스럽게
```

**중국어** (no whitespace):
```
"我爱北京天安门"
  ↓ pre-tokenization (전통, 어려움)
["我", "爱", "北京", "天安门"]  ← word segmentation tool 필요
  ↓ SentencePiece  
"我爱北京天安门"  (no preprocessing)
  ↓ subword
["我", "爱", "北京", "天安门"]  ← BPE/Unigram 자동 분해
```

→ **language-specific preprocessor 불필요**.

### 그림: SentencePiece 의 Pipeline

```
Raw text:        "Hello world! 안녕 세계."
                          │
                          ▼ ▁ replacement
Internal:        "▁Hello▁world!▁안녕▁세계."
                          │
                          ▼ subword (BPE or Unigram)
Tokens:          ["▁Hello", "▁world", "!", "▁안", "녕", "▁세계", "."]
                          │
                          ▼ decode (concat tokens, replace ▁ → ' ')
Output:          "Hello world! 안녕 세계."  ← exact reconstruction
```

### Lossless Detokenization

**Reversibility**:
$$
\text{decode}(\text{encode}(x)) = x \quad \text{for all valid input } x
$$

다른 tokenizer 의 한계:
- BPE: extra space 처리, punctuation 처리 의 inconsistency
- WordPiece: `##` notation 의 manual 처리

SentencePiece: 단순 concat + `▁` → space → exact 복원.

---

## ✏️ 엄밀한 정의

### 정의 5.1 — SentencePiece Algorithm

**Input**: raw text corpus $\mathcal{D}$ (no pre-tokenization), target vocab size $V$, backend (BPE or Unigram).

**Step 1 — Whitespace replacement**:
$$
\mathcal{D}' = \{\text{replace}(\text{' '}, \text{`▁'}, x) : x \in \mathcal{D}\}
$$

**Step 2 — Backend training**:
- BPE: char-level init → frequent pair merge (Ch5-02)
- Unigram: large vocab → EM + pruning (Ch5-04)

**Step 3 — Vocab + (merges or probs)**:
- BPE: vocab + ordered merges
- Unigram: vocab + log_probs

### 정의 5.2 — Special Character `▁`

Unicode U+2581 (*"lower one eighth block"*).

**선택 이유**:
- Standard text 에 거의 안 등장 (collision 회피)
- Visible (debugging 쉬움)
- Single Unicode code point (encoding 단순)

대안: `<sp>`, `▂`, `Ġ` (HuggingFace BPE), 등.

### 정의 5.3 — Encoding (Tokenization)

**Step 1**: text → `▁`-replaced text.

**Step 2**: subword tokenization (BPE merges 또는 Viterbi).

**Output**: list of subword tokens.

### 정의 5.4 — Decoding (Detokenization)

**Step 1**: token list 의 string 들을 concat (no separator).

**Step 2**: `▁` → ' ' (space) 로 치환.

**Output**: original text (lossless).

### 정의 5.5 — Subword Regularization (SentencePiece + Unigram)

학습 중 sampling-based segmentation:

**API**:
```python
sp.encode(text, out_type=str, enable_sampling=True, alpha=0.1, nbest_size=-1)
```

- `alpha`: sampling temperature
- `nbest_size`: top-N segmentations 중 sampling

→ Unigram 의 multiple segmentation 활용 (Ch5-04 의 정의 4.5).

### 정의 5.6 — User-Defined Symbols

Special tokens 추가 가능:
- `[CLS]`, `[SEP]` (BERT-style)
- `<s>`, `</s>` (LLaMA-style)
- `<|endoftext|>` (GPT-style)

Tokenizer 가 이들을 atomic unit 으로 처리 (절대 분해 안 됨).

---

## 🔬 정리와 증명

### 정리 5.1 (Lossless Detokenization)

SentencePiece 의 encode → decode 가 identity:
$$
\text{decode}(\text{encode}(x)) = x \quad \forall x \in \text{(text strings)}
$$

**증명**:

encode:
1. text $x$ → $x' = $ replace(' ', '▁', $x$)
2. subword split → tokens $[t_1, \ldots, t_n]$ where $\text{concat}(t_i) = x'$

decode:
1. concat → $x'$
2. replace('▁', ' ', $x'$) = $x$

→ exact match $\square$.

(가정: input 에 `▁` 자체가 없음 — 거의 모든 natural text 에서 성립.)

### 정리 5.2 (Pre-tokenization Free Property)

SentencePiece 가 **language-specific preprocessor 불필요** — 모든 언어에 same algorithm.

**Implication**:
- 한국어: 띄어쓰기 의 inconsistency 가 문제 안 됨
- 중국어, 일본어: word segmentation 도구 (Mecab 등) 불필요
- 코드, URL, 수식: special preprocessing 불필요

→ **simpler pipeline**, fewer language-specific configurations.

### 정리 5.3 (Backend Choice 의 Empirical 비교)

Same SentencePiece framework, different backends:

| Backend | NMT (en→ja BLEU) | LM perplexity | Regularization 가능 |
|---------|------------------|---------------|---------------------|
| BPE | 24.3 | 28.5 | BPE-Dropout |
| Unigram | 24.5 | 28.2 | Subword Regularization |

→ marginally different, both production-ready. Unigram 약간 우위.

### 정리 5.4 (Vocab Size 와 Coverage 의 Trade-off)

multilingual setting 에서:
- $V = 32k$ (영어 전용): non-English 비효율
- $V = 100k$ (multilingual basic): trade-off
- $V = 250k$ (mT5, BLOOM): balanced 다언어 coverage

각 $V$ 에서 SentencePiece 의 same algorithm 적용 — vocab size 가 main hyperparameter.

---

## 💻 Python 구현 검증

### 실험 1 — SentencePiece 학습

```python
import sentencepiece as spm

# 가상 corpus
corpus = """
Hello world! This is English text.
안녕하세요 세계! 이것은 한국어 텍스트입니다.
你好世界！这是中文文本。
"""

with open('/tmp/corpus.txt', 'w') as f:
    f.write(corpus)

# Train SentencePiece (BPE backend)
spm.SentencePieceTrainer.train(
    input='/tmp/corpus.txt',
    model_prefix='/tmp/spm_bpe',
    vocab_size=200,
    model_type='bpe',
    character_coverage=1.0,
    user_defined_symbols=['[CLS]', '[SEP]']
)

# Train SentencePiece (Unigram backend)
spm.SentencePieceTrainer.train(
    input='/tmp/corpus.txt',
    model_prefix='/tmp/spm_unigram',
    vocab_size=200,
    model_type='unigram',
    character_coverage=1.0
)

# Load
sp_bpe = spm.SentencePieceProcessor()
sp_bpe.load('/tmp/spm_bpe.model')

sp_uni = spm.SentencePieceProcessor()
sp_uni.load('/tmp/spm_unigram.model')

# Test
texts = ["Hello world!", "안녕 세계", "你好世界"]
for text in texts:
    print(f'\nText: {text}')
    print(f'  BPE:     {sp_bpe.encode(text, out_type=str)}')
    print(f'  Unigram: {sp_uni.encode(text, out_type=str)}')
```

### 실험 2 — Lossless detokenization 검증

```python
test_texts = [
    "Hello world!",
    "안녕하세요. 세계입니다.",
    "Multiple    spaces   between    words.",
    "Special chars: @#$%^&*()",
    "Code: def hello(): print('hi')",
    "Unicode: 🌍🌎🌏",
]

for text in test_texts:
    encoded = sp_bpe.encode(text, out_type=str)
    decoded = sp_bpe.decode(encoded)
    match = (decoded == text)
    print(f'Original:  "{text}"')
    print(f'Encoded:   {encoded}')
    print(f'Decoded:   "{decoded}"')
    print(f'Lossless:  {match}\n')
```

→ 대부분 case 에서 exact match (multiple spaces 같은 edge case 제외).

### 실험 3 — Multilingual tokenization efficiency

```python
# 가상의 multilingual SentencePiece (실전엔 mT5 의 250k vocab 사용)

# Token efficiency 비교
texts = {
    'English': "The quick brown fox jumps over the lazy dog.",
    'Spanish': "El rápido zorro marrón salta sobre el perro perezoso.",
    'Korean':  "빠른 갈색 여우가 게으른 개를 뛰어넘는다.",
    'Chinese': "敏捷的棕色狐狸跳过了懒狗。",
    'Japanese': "素早い茶色の狐が怠惰な犬を飛び越える。",
}

for lang, text in texts.items():
    n_tokens = len(sp_bpe.encode(text))
    n_chars = len(text)
    print(f'{lang:10s}: {n_tokens:>3} tokens / {n_chars:>3} chars '
          f'= {n_tokens/n_chars:.3f} tokens/char')

# 결과 (vocab size 영향):
# 작은 vocab → 모든 언어가 비슷
# 큰 vocab + English-dominant corpus → English 우위
```

### 실험 4 — Subword regularization (Unigram 만)

```python
# Subword regularization 활성화
text = "internationalization"

print(f'Deterministic:')
print(f'  {sp_uni.encode(text, out_type=str)}')

print(f'\nWith sampling (alpha=0.1):')
for _ in range(5):
    print(f'  {sp_uni.encode(text, out_type=str, enable_sampling=True, alpha=0.1)}')
# 매번 약간 다른 segmentation
```

---

## 🔗 실전 활용

### 1. LLaMA 시리즈 (Meta)

- LLaMA 1, 2: SentencePiece + BPE, 32k vocab
- LLaMA 3: 128k vocab (more efficient multilingual)
- Tokenizer file 공개, fine-tuning 용이

### 2. T5 / mT5 / FLAN-T5 (Google)

- T5: SentencePiece + Unigram, 32k vocab (영어)
- mT5: SentencePiece + Unigram, 250k vocab (101 언어)
- 균형 잡힌 multilingual coverage

### 3. ALBERT, XLNet, BLOOM

- 모두 SentencePiece 채택
- BLOOM (BigScience): 250k vocab for 46 languages

### 4. Whisper (OpenAI ASR)

- SentencePiece + BPE
- 50k tokens, multilingual (99 languages)
- Audio → text 의 unified tokenization

### 5. Production usage

```python
import sentencepiece as spm

# 학습
spm.SentencePieceTrainer.train(
    input='corpus.txt',
    model_prefix='my_tokenizer',
    vocab_size=32000,
    model_type='bpe',  # or 'unigram'
    character_coverage=0.9995,  # rare char fallback
    pad_id=0, unk_id=1, bos_id=2, eos_id=3,
    user_defined_symbols=['[CLS]', '[SEP]', '[MASK]']
)

# 사용
sp = spm.SentencePieceProcessor()
sp.load('my_tokenizer.model')

# Encode
ids = sp.encode("Hello world!", out_type=int)        # token IDs
tokens = sp.encode("Hello world!", out_type=str)     # token strings

# Decode
text = sp.decode(ids)                                 # 원본 복원
```

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| `▁` 가 input 에 없음 | rare edge case — escape 처리 |
| Whitespace 의 normalization | multiple spaces 가 single space 로 (보통 의도된 behavior) |
| Static vocab | corpus / domain 변경 시 재학습 |
| Backend 선택 (BPE vs Unigram) | task 별 tuning |
| English-bias if not balanced | multilingual training corpus 의 careful curation |
| Character coverage hyperparameter | rare char (Cyrillic, Hangul) 처리 |
| Newline 처리 | `\n` 의 token 화 결정 (preserve or normalize) |

---

## 📌 핵심 정리

| 측면 | BPE (Sennrich) | WordPiece (Schuster) | Unigram (Kudo) | **SentencePiece** |
|------|----------------|----------------------|----------------|-------------------|
| Pre-tokenization | Whitespace 필요 | Whitespace 필요 | Backend dep. | **불필요** |
| Whitespace handling | External | External | External | **`▁` token** |
| Multilingual | English-bias | English-bias | English-bias | **Universal** |
| Detokenization | Manual | `##` parsing | Backend dep. | **Lossless concat + replace** |
| Backends | BPE only | WordPiece only | Unigram only | **BPE + Unigram** |
| LLM 채택 | GPT family | BERT family | Limited | **LLaMA, T5, Whisper, BLOOM** |

**Kudo & Richardson 2018 의 contribution**: subword tokenization 의 **language-agnostic unified framework** — modern multilingual LLM 의 enabler.

---

## 🤔 생각해볼 문제

**문제 1** (기초): SentencePiece 의 `▁` (U+2581) 가 *"lower one eighth block"* 라는 거의 안 쓰이는 character. 만약 input text 에 `▁` 자체가 등장하면 어떻게 되는가? 어떻게 robust 하게 처리?

<details>
<summary>해설</summary>

**Edge case**: input 에 `▁` (U+2581) 가 자체적으로 등장:
- 기술 문서, debugging 출력
- Unicode-rich text (drawing characters, ASCII art)
- 매우 rare 그러나 발생 가능

**SentencePiece 의 처리**:

**Option 1 — Escape**:
- 학습 시 `▁` 가 input 에 있으면 special escape sequence 로 변환
- Decode 시 다시 복원
- → 복잡, 그러나 안전

**Option 2 — Treat as ordinary char**:
- `▁` 를 vocab 의 ordinary char 로
- Encode 시 normal subword 분해
- Decode 시 `▁` → space 변환은 specific position (token 시작) 만

**SentencePiece 실제 implementation**:
- `▁` 가 "word boundary marker" 의 special semantic
- Input 의 raw `▁` 는 그대로 보존, encoding 시 의도된 의미 분리
- Edge case 처리 — 보통 raw `▁` 가 vocab 에 없으면 char fallback 으로 처리

**더 robust 한 design**:

대안 special chars:
- `Ġ` (HuggingFace BPE 의 GPT-2 style)
- `<space>` (verbose 하지만 명확)
- Multi-char marker `<<sp>>`

각 design 의 trade-off:
- Single char: efficient, 그러나 collision 위험
- Verbose: safe, 그러나 token count overhead

**Practical recommendation**:

- Default `▁` 가 99.99% case 에 충분
- Specialized domain (Unicode-heavy) 에서 escape 또는 alternative
- Test corpus 에 collision 검증 필요

**일반화된 lesson**:

- Tokenizer design 은 **edge case handling** 의 art
- Mainstream cases 에 fast + 가끔 edge case 처리
- → robust software engineering 의 example

**Modern LLM 의 처리**:

- LLaMA, T5: default `▁`, edge case 는 char fallback
- 보통 raw `▁` 입력 시 model 출력이 unexpected — 사용자가 escape 책임

→ tokenizer 의 *"perfect handling"* vs *"good enough + rare exception"* 의 trade-off.

</details>

**문제 2** (심화): SentencePiece 의 BPE 와 Unigram backend 가 *"same framework, different algorithm"*. 어느 task 에서 BPE 가 우수하고 어느 task 에서 Unigram 이 우수한가? Hyperparameter 의 영향은?

<details>
<summary>해설</summary>

**일반적 비교** (Bostrom & Durrett 2020, Kudo 2018):

| Aspect | BPE | Unigram |
|--------|-----|---------|
| Training speed | 빠름 (greedy merges) | 느림 (EM iteration) |
| Inference | Apply merges (deterministic) | Viterbi (slightly slower) |
| Multiple segmentation | No (deterministic) | Yes (sampling 가능) |
| Subword regularization | BPE-Dropout (Provilkov 2020) | Native (Kudo 2018) |
| Quality (NMT BLEU) | 기준 | 기준 ± 0.3 |
| Quality (LLM perplexity) | 기준 | 기준 ± 0.5 |
| Vocab efficiency | 비슷 | 비슷 |

**대체로 동등**.

**BPE 가 우수한 경우**:

1. **Large pretraining**: GPT-3, GPT-4 의 scale 에서 BPE 의 simplicity 가 advantage
2. **Coding**: special characters + repetitive patterns 의 BPE 가 자연
3. **Streaming inference**: deterministic 의 caching 효율
4. **Reproducibility**: less variance, easier debugging

**Unigram 이 우수한 경우**:

1. **NMT**: subword regularization 의 큰 효과 (Kudo 2018 의 +1.5 BLEU)
2. **Low-resource languages**: regularization 으로 overfitting 방지
3. **Probabilistic interpretation**: token 의 prob 가 confidence 로 사용 가능
4. **Multiple plausible segmentations**: 한국어, 일본어 등에서 multiple 의 자연스러운 표현

**Hyperparameter 의 영향**:

**Vocab size**:
- 작은 V (8k): 두 backend 모두 over-fragmentation
- 중간 V (32k): standard, 비슷한 quality
- 큰 V (250k for multilingual): 둘 다 효과적

**Character coverage**:
- 0.9995 (default): rare char 의 0.05% 무시 → vocab 효율
- 1.0: 모든 char 보존 → multilingual 안전
- → BPE 와 Unigram 둘 다 동일 영향

**Subword regularization (Unigram only)**:
- $\alpha = 0$ (deterministic): BPE 와 동등
- $\alpha = 0.1$ (light): modest improvement
- $\alpha = 0.5$ (heavy): too much noise, quality 저하
- → tuning 필요

**실전 결정 framework**:

**Choose BPE when**:
- Large-scale LLM pretraining (GPT-style)
- Coding language model
- Production inference 의 speed critical
- Familiarity with GPT ecosystem

**Choose Unigram when**:
- NMT, low-resource translation
- Need for subword regularization
- Multilingual setting (T5 ecosystem)
- Probabilistic tokenization analysis

**Modern LLM 의 trend**:
- LLaMA: BPE (GPT-style)
- T5, mT5, FLAN: Unigram
- 둘 다 SentencePiece framework — interchangeable

**결론**:

- BPE vs Unigram 의 차이가 **점진적으로 작아지는 추세**
- Modern LLM 의 quality 가 tokenizer choice 보다 **scale + data** 에 의존
- Hyperparameter (vocab size, character coverage) 가 backend 선택보다 영향 큼
- *"한 번 학습 → 영원히 사용"* 의 inertia — initial choice 가 ecosystem 결정

</details>

**문제 3** (논문 비평): SentencePiece 가 *"language-agnostic"* 을 주장하지만, training corpus 의 language distribution 이 vocab efficiency 에 큰 영향. 이는 design 의 한계인가, 아니면 trainer 의 책임?

<details>
<summary>해설</summary>

**Claim**: SentencePiece 는 algorithm 자체가 language-agnostic — pre-processing 이 universal.

**Reality** (Petrov 2023):

- 영어-dominant corpus 학습 → 영어 efficient, 다른 언어 inefficient
- Multilingual corpus → 더 균형 잡힘, 그러나 영어 특화 X
- → **algorithm 의 universality ≠ outcome 의 universality**

**Algorithm 의 universality**:

- Same code, same algorithm 으로 모든 언어 처리
- No language-specific preprocessor
- ✅ **Mechanical universality**

**Outcome 의 fairness**:

- 학습 corpus 가 결정 → corpus 의 bias 가 vocab 에 inheritance
- 영어 90% corpus → 영어 specific subwords 가 vocab 의 90%
- ❌ **Fairness 는 corpus 에 의존**

**해결책 — Corpus level**:

**(1) Balanced multilingual**:
- mT5: 101 언어 균형 sampling (Wikipedia 기반)
- BLOOM: 46 언어 careful curation
- → vocab 의 fair distribution

**(2) Language-specific tokenizer**:
- KoGPT, HyperCLOVA: 한국어 corpus 전용
- → 한국어 specific 효율

**(3) Hierarchical / hybrid**:
- Base multilingual + per-language adaptation
- → universal foundation + specialization

**Algorithm level 의 limit**:

**(1) Frequency 의 bias**:
- BPE / Unigram 모두 frequency 기반
- Frequent (영어) > rare (다른 언어)
- Algorithm 자체가 corpus distribution reflect

**(2) Char coverage 의 trade-off**:
- 0.9995 → rare scripts (Cyrillic, Hangul) 일부 무시
- 1.0 → all chars 보존, vocab 효율 약간 손실

**(3) Vocab size constraint**:
- Fixed V → 다언어 균형 어려움
- 250k 도 모든 언어에 충분 X (Burmese, Khmer 등)

**Fundamental tension**:

*"Universal tokenization"* 의 두 의미:
1. **Algorithmic**: 모든 input 에 same algorithm
2. **Equitable**: 모든 언어에 fair efficiency

→ (1) 은 SentencePiece 가 달성, (2) 는 active research.

**Modern era 의 처리**:

**Increased vocab size**:
- GPT-4: 100k+
- LLaMA 3: 128k
- mT5: 250k
- → larger vocab 으로 부분 mitigation

**Per-language adapter** (Pfeiffer 2020):
- Pretrained multilingual model + language-specific layer
- Tokenizer 자체는 그대로, model 이 adapt
- → fairness 의 model-level 해결

**Byte-level future** (ByT5):
- Pure byte tokenization → algorithm + outcome 모두 universal
- 그러나 sequence length 의 큰 cost

**Lessons**:

1. **Universality 의 multiple dimensions**: mechanical vs equitable 분리
2. **Algorithm + Data 의 separation**: algorithm 의 fairness 만으론 부족
3. **Active design choice**: fairness 는 default 아님, explicit pursuit 필요

**Petrov 2023 의 lesson**:

- Tokenizer 의 *"silent bias"* 가 downstream capability 에 큰 영향
- *"Just use SentencePiece"* 의 simplicity 가 fairness 의 illusion 일 수 있음
- **Tokenizer is policy**: design choice 가 capability 의 distribution 결정

**결론**:

- SentencePiece 의 algorithm 은 **language-agnostic** ✅
- 그러나 결과의 fairness 는 **corpus 와 vocab size 의 design choice** ⚠
- *"Universal"* 의 careful 정의 필요
- Future: byte-level + larger vocab + balanced corpus 의 결합

**Practical recommendation**:

- Multilingual LLM: 250k+ vocab, balanced corpus
- Language-specific: per-language tokenizer
- Fair access: API pricing 의 token-aware adjustment

</details>

---

<div align="center">

[◀ 이전](./04-unigram-lm.md) | [📚 README](../README.md) | [다음 ▶](../ch6-fasttext/01-fasttext-subword.md)

</div>
