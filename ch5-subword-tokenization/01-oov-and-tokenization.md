# 01. OOV 문제와 Tokenization 의 필요성

## 🎯 핵심 질문

- Closed vocabulary 의 한계 — 새 단어 (proper noun, 신조어, 숫자, URL) 가 모두 `<UNK>` 처리되는 문제는 얼마나 critical 한가?
- 형태소 풍부 언어 (한국어, 터키어, 핀란드어) 에서 word-level vocabulary 가 왜 폭발하는가?
- Word vs character vs subword 의 trade-off — 각 접근의 sequence length, semantic content, OOV 처리?
- 왜 *"subword"* 가 LLM 시대의 universal 답인가 — BPE, WordPiece, Unigram, SentencePiece 의 공통 motivation?
- Multilingual 환경에서 tokenization 의 challenge — 한국어, 중국어, 코드, 이모지의 처리?

---

## 🔍 왜 Tokenization 이 NLP 의 첫 결정인가

NLP pipeline 의 첫 단계: 텍스트를 model 의 input unit 으로 변환.

**Word-level (전통적)**:
- *"the cat sat"* → `[the, cat, sat]`
- 직관적, 의미 단위 명확
- ❌ **OOV 문제**: 학습 시 못 본 단어는 `<UNK>` 처리 → 정보 손실
- ❌ **Vocabulary 폭발**: 한국어, 터키어 등 형태소 풍부 언어에서 수백만 단어

**Character-level**:
- *"the cat sat"* → `[t, h, e, _, c, a, t, _, s, a, t]`
- ❌ Sequence 매우 길어짐 (10x)
- ❌ 의미 단위 약함 — *cat* 의 의미가 `[c, a, t]` 의 sequential composition 으로
- ✅ OOV 없음 (모든 단어가 char 의 조합)

**Subword (현대 표준)**:
- *"the cat sat"* → `[the, cat, sat]` (frequent words intact)
- *"unhappiness"* → `[un, happi, ness]` (rare → subword 분해)
- ✅ OOV 처리 가능 (rare/new word 도 subword 조합)
- ✅ Vocabulary 작음 (BPE: 32k–50k subwords)
- ✅ 의미 단위 적절히 보존

이 문서는 OOV 문제의 본질, vocabulary 폭발의 정량화, 그리고 subword 의 motivation 을 다룹니다. Ch5-02 ~ Ch5-05 에서 각 subword algorithm (BPE, WordPiece, Unigram, SentencePiece) 의 자세한 derivation.

---

## 📐 수학적 선행 조건

- **NLP basics**: tokenization, vocabulary, type vs token
- **Probability**: Heaps' law (vocabulary 성장)
- **Information theory**: entropy, compression — subword 와의 연결
- (선택) Linguistics — morphology, agglutinative languages

---

## 📖 직관적 이해

### OOV 의 구체적 사례

train corpus: Wikipedia 2017 dump.
test: 2025 의 새 article.

새 단어들:
- *"COVID-19"*, *"ChatGPT"*, *"Bitcoin"* — 신조어
- *"@elonmusk"*, *"#MeToo"* — 소셜 미디어
- *"https://example.com"* — URL
- 숫자 *"123,456,789"* — 다양한 형식
- *"unfollow"*, *"selfie"*, *"adulting"* — 신조어

→ Word-level model 은 모두 `<UNK>` → 의미 무관, 정보 0.

### 한국어의 vocabulary 폭발

한국어는 **agglutinative**: 어간 + 여러 어미 결합.

*"먹"* (eat 의 어간):
- *먹다, 먹어, 먹으니, 먹어서, 먹으면, 먹었다, 먹을, 먹을 것이다, 먹어 보았다, ...*
- 단일 어간에서 **수백 개 word forms**.

전체 한국어 vocabulary:
- Word-level: 수천만 → tractable 하지 않음
- 형태소 분석기 (Mecab, Khaiii): 수십만 morpheme → 가능
- Subword (SentencePiece): 32k subwords 로 충분

### 그림: Subword 의 sweet spot

```
                  Sequence length     Vocab size    OOV
Word-level:           1x              ~1M           Many
Subword (BPE):        ~1.5x           32k-50k       None
Character:            ~5x             ~100          None
Byte:                 ~10x            256           None

                  Semantic clarity
Word:               High  ████████████
Subword:            Med   ██████████
Character:          Low   ███
Byte:               Very low █

→ Subword: balanced trade-off 의 sweet spot
```

### Tokenization 이 LLM scaling 에 미치는 영향

GPT-3 (175B params):
- BPE 50k vocab
- Average 1.3 tokens per English word
- → 1B word corpus = 1.3B tokens

만약 character-level 이라면:
- 5x more tokens = 6.5B tokens
- 5x more compute, 5x slower
- → infeasible

→ **Subword tokenization 이 LLM 의 enabler**.

---

## ✏️ 엄밀한 정의

### 정의 1.1 — Tokenization

text → sequence of *"tokens"* (units used by model).

formal: $t: \Sigma^* \to \mathcal{T}^*$

여기서:
- $\Sigma$: input character set (Unicode, UTF-8 bytes)
- $\mathcal{T}$: token vocabulary
- $\Sigma^*, \mathcal{T}^*$: respective string sets

### 정의 1.2 — Vocabulary 의 종류

**Word vocabulary** $\mathcal{T}_w$: whitespace + punctuation 로 분리된 단위.

**Character vocabulary** $\mathcal{T}_c$: Unicode characters (또는 BMP 의 65536).

**Byte vocabulary** $\mathcal{T}_b$: 256 bytes (UTF-8 encoding).

**Subword vocabulary** $\mathcal{T}_s$: word 와 character 사이 — 자주 쓰는 word 는 single token, rare word 는 subword 분해.

### 정의 1.3 — OOV (Out-of-Vocabulary)

train corpus 의 vocabulary $\mathcal{T}_{\text{train}}$, test 의 단어 $w$:
$$
w \notin \mathcal{T}_{\text{train}} \Rightarrow w \text{ is OOV}
$$

**OOV rate**: $\lvert \{w \in \mathcal{T}_{\text{test}} : w \notin \mathcal{T}_{\text{train}}\} \rvert / \lvert \mathcal{T}_{\text{test}} \rvert$.

### 정의 1.4 — Heaps' Law (Vocabulary 성장)

corpus 크기 $N$ tokens, vocabulary 크기 $V(N)$:
$$
V(N) \approx K \cdot N^\beta, \quad \beta \in [0.5, 0.7]
$$

→ vocabulary 가 corpus 의 sub-linear 성장 — 그러나 plateau 안 함, 새 corpus 마다 새 vocabulary.

### 정의 1.5 — Compression Rate

tokenization 의 효율:
$$
\text{Compression rate} = \frac{\text{# of tokens}}{\text{# of words}}
$$

- Word-level: 1.0 (single word = single token)
- Subword: 1.0 ~ 2.0 (rare word 가 multiple tokens)
- Character: 4.5 ~ 6.0 (English word avg 5 chars)
- Byte: 4.5 ~ 8.0 (UTF-8 dependent on language)

### 정의 1.6 — Subword 의 General Principle

**Bottom-up (BPE, Ch5-02)**: char 부터 시작 → frequent pair merge → vocab 만들기.

**Top-down (Unigram, Ch5-04)**: large vocab → low-prob token 제거 → target size.

**Likelihood-based (WordPiece, Ch5-03)**: PMI-style merge — likelihood gain 큰 pair.

---

## 🔬 정리와 증명

### 정리 1.1 (OOV Rate 의 정량화 — Heaps' Law)

corpus 크기 $N$, vocabulary $V(N) = K N^\beta$. test set 의 OOV rate:
$$
\text{OOV}_{\text{test}}(N_{\text{train}}, N_{\text{test}}) \approx 1 - \frac{V(N_{\text{train}})}{V(N_{\text{train}} + N_{\text{test}})}
$$

$N_{\text{train}} \gg N_{\text{test}}$ 면:
$$
\text{OOV} \approx 1 - \left(\frac{N_{\text{train}}}{N_{\text{train}} + N_{\text{test}}}\right)^\beta \approx \beta \cdot \frac{N_{\text{test}}}{N_{\text{train}}}
$$

(small ratio approximation.)

**의미**: OOV rate 가 train corpus 크기에 inversely scale. **However, never zero** — 어떤 corpus 도 충분한 vocabulary coverage 보장 불가.

### 정리 1.2 (Subword 가 OOV 를 0 으로 환원)

subword vocabulary $\mathcal{T}_s$ 가 character (또는 byte) 를 모두 포함하면, 모든 word 가 (worst case) character sequence 로 표현 가능 → **OOV = 0**.

**증명**: 어떤 word $w \in \Sigma^*$ 도 character 들의 concatenation. character 가 vocab 에 있으면 always tokenizable $\square$.

### 정리 1.3 (Vocabulary Size 의 LLM Trade-off)

LLM 의 embedding matrix $E \in \mathbb{R}^{V \times d}$. parameter count = $V \cdot d$.

**작은 V** ($V = 256$ for byte):
- 작은 embedding matrix
- 그러나 sequence 길어 → context length 더 큼 필요
- Total compute = $O(\text{seq\_len}^2 \cdot d)$ for self-attention
- → 작은 $V$ 가 항상 좋은 게 아님

**큰 V** ($V = 100k$ for word):
- 큰 embedding matrix
- 짧은 sequence
- 그러나 OOV 처리 어려움

**Sweet spot** ($V = 32k \sim 50k$ for subword):
- Embedding matrix 적절
- Sequence length 적절
- OOV 처리

### 정리 1.4 (한국어 등 형태소 풍부 언어의 vocabulary 폭발)

agglutinative language 의 word vocabulary $V$ 와 morpheme vocabulary $V_m$:
$$
V \approx V_m^{(\text{avg morphemes per word})}
$$

한국어: avg 2–4 morphemes per word, $V_m \approx 50k$ → $V \approx 10^9 \sim 10^{15}$ — **infeasible**.

→ subword tokenization 이 한국어 의 **유일한 실용적 답**.

---

## 💻 NumPy 구현 검증

### 실험 1 — Brown corpus 의 Heaps' law 검증

```python
import nltk, numpy as np
import matplotlib.pyplot as plt
nltk.download('brown', quiet=True)
from nltk.corpus import brown

tokens = [w.lower() for w in brown.words() if w.isalpha()]
N_total = len(tokens)
print(f'Total tokens: {N_total:,}')

# Vocabulary growth as function of corpus size
checkpoints = [10**3, 10**4, 10**5, 10**6]
V_list = []
for N in checkpoints:
    if N > N_total: break
    V = len(set(tokens[:N]))
    V_list.append((N, V))
    print(f'N = {N:>10,}: V = {V:>7,}')

# Fit Heaps' law: V = K * N^beta
N_arr, V_arr = zip(*V_list)
log_N = np.log(N_arr)
log_V = np.log(V_arr)
beta, log_K = np.polyfit(log_N, log_V, 1)
K = np.exp(log_K)
print(f'\nHeaps law fit: V = {K:.2f} * N^{beta:.3f}')
# β ≈ 0.6 for English text — vocabulary 의 sub-linear 성장
```

### 실험 2 — OOV rate 의 corpus 크기 의존성

```python
test = tokens[800_000:1_000_000]
test_vocab = set(test)

for N_train in [10_000, 100_000, 500_000, 800_000]:
    train = tokens[:N_train]
    train_vocab = set(train)
    oov = test_vocab - train_vocab
    oov_rate = len(oov) / len(test_vocab)
    print(f'N_train = {N_train:>8,}: OOV types = {len(oov):>5}, rate = {oov_rate:.2%}')
# Train corpus 클수록 OOV rate 감소, 그러나 0 은 안 됨
```

### 실험 3 — Word vs Subword vs Character 의 sequence length

```python
sample = "The unprecedented COVID-19 pandemic affected globalization significantly."

# Word
word_tokens = sample.split()
print(f'Word ({len(word_tokens):>2} tokens): {word_tokens}')

# Character
char_tokens = list(sample.replace(' ', '_'))
print(f'Char ({len(char_tokens):>2} tokens, {len(char_tokens)/len(word_tokens):.1f}x): {char_tokens[:20]}...')

# Naive subword (heuristic split for demo)
subword_tokens = []
for w in word_tokens:
    if w.lower() in {'the', 'and', 'of', 'in'}: subword_tokens.append(w)
    elif len(w) > 8:
        # 가상의 subword 분해
        subword_tokens.extend([w[:4], w[4:]])
    else:
        subword_tokens.append(w)
print(f'Subword ({len(subword_tokens):>2} tokens, {len(subword_tokens)/len(word_tokens):.1f}x): {subword_tokens}')
```

### 실험 4 — 한국어 vocabulary 폭발 시뮬레이션

```python
# 한국어 어간 + 어미 조합 시뮬레이션
stems = ['먹', '가', '오', '하', '보', '읽', '쓰', '듣', '말하', '걷']  # 10 stems
endings = ['다', '었다', '겠다', '어', '어서', '으니', '으면', '을', '을것이다',
           '어보', '어보았다', '어보겠다', '으세요', '습니다', '습니까',
           '었습니다', '겠습니다', '어요', '어요?', '어주세요', '어보십시오']  # 21 endings

# Word vocabulary
korean_words = set()
for s in stems:
    for e in endings:
        korean_words.add(s + e)

print(f'Stems: {len(stems)}, endings: {len(endings)}')
print(f'Korean word combinations: {len(korean_words)} (= {len(stems) * len(endings)})')

# 실제 한국어:
# 어간 ~ 50,000개, 어미 + 조사 ~ 100+ → 5,000,000+ word forms
# Subword (32k vocab) 로 환원 가능
```

---

## 🔗 실전 활용

### 1. NLP Pipeline 의 첫 결정

Pretrained LM 사용 시:
- BERT: WordPiece (Ch5-03)
- GPT: BPE (Ch5-02)
- T5, LLaMA: SentencePiece (Ch5-05)

**같은 model 의 다른 tokenizer 사용 X** — embedding 호환 안 됨.

### 2. Multilingual NLP

multilingual BERT: 100+ languages 를 single tokenizer (WordPiece 110k vocab) 로.
mT5: SentencePiece 250k vocab.

→ subword 가 multilingual 의 enabler.

### 3. Code LM (Codex, GPT-4-code)

코드의 special characters (`{`, `}`, `=`, ...) + variable names → BPE 가 자동 처리.
Specialized tokenizer (e.g., GitHub Copilot 의 BPE 변형) 가 코드 효율 향상.

### 4. Domain-specific Tokenizer

biomedical (BioBERT): PubMed 로 fine-tune 된 WordPiece.
법률, 금융 등 specialized vocabulary 의 best representation.

### 5. Modern era 의 byte-level 부활

GPT-2/3/4: BPE on UTF-8 bytes — 모든 언어 (이모지 포함) 처리 가능.
ByT5 (2021): pure byte-level — universality 대신 sequence length cost.

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Whitespace 가 word boundary | 한국어, 일본어, 중국어, 태국어 어려움 — SentencePiece (Ch5-05) |
| Static tokenizer | corpus 변경 시 재학습 필요 — adaptive tokenization 연구 중 |
| Subword 의 의미 단위 | morpheme 과 다를 수 있음 — *"un + happiness"* vs *"unhappy + ness"* |
| Vocabulary 의 sweet spot | task / language 별 다름 — 32k 영어, 250k multilingual |
| Tokenizer 와 model 의 coupling | tokenizer 변경 시 model 재학습 |
| English-bias | non-English 의 token efficiency 낮음 (Petrov 2023) |

---

## 📌 핵심 정리

| 측면 | Word | Char | Byte | Subword |
|------|------|------|------|---------|
| Vocab size | $10^5 \sim 10^7$ | ~100 | 256 | $10^4 \sim 10^5$ |
| Sequence length | 1x | ~5x | ~5–10x | 1.3–1.5x |
| OOV | Many | None | None | None |
| Semantic clarity | High | Low | Very low | Medium-high |
| Korean/CJK | 폭발 | 작동 | 작동 | **표준** |
| LLM 사용 | X | rare | GPT-2/3/4 (BPE on byte) | **표준** (BPE, WordPiece, SentencePiece) |

---

## 🤔 생각해볼 문제

**문제 1** (기초): Brown corpus 1M tokens 에서 Heaps' law 의 $\beta \approx 0.6$. 100M token corpus 의 vocabulary 는 약 몇 개일까? 1B 는?

<details>
<summary>해설</summary>

**Heaps' law**: $V(N) = K N^\beta$.

Brown 의 fit: $V(10^6) \approx 50{,}000 \Rightarrow K = 50{,}000 / (10^6)^{0.6} \approx 50{,}000 / 3{,}981 \approx 12.6$.

**Predict for larger N**:
- $V(10^8) = 12.6 \cdot (10^8)^{0.6} \approx 12.6 \cdot 6.3 \cdot 10^4 \approx 8 \cdot 10^5$ (800k)
- $V(10^9) = 12.6 \cdot (10^9)^{0.6} \approx 12.6 \cdot 2.5 \cdot 10^5 \approx 3 \cdot 10^6$ (3M)
- $V(10^{12}) = 12.6 \cdot (10^{12})^{0.6} \approx 12.6 \cdot 4 \cdot 10^7 \approx 5 \cdot 10^8$ (500M)

**현실 비교**:
- Common Crawl ~1T tokens → predicted V ≈ 100M+
- 그러나 cleaning 후 unique words ~ 10–100M (Heaps 의 idealization 과 일부 차이)

**Implications for LLM**:

- Word-level vocabulary 가 1M+ → embedding matrix $V \cdot d$ 가 huge
- $V = 10^6, d = 768$: 768M params just for embedding (BERT 의 entire model)
- → **infeasible** for large corpora

**Subword 의 해결**:

- BPE / WordPiece: 32k–50k vocab → bounded embedding size
- Heaps law 적용 안 됨 (algorithm 으로 vocab cap)
- 새 단어도 subword 조합으로 표현 → coverage 100%

**Multilingual 시**:

- mBERT: 110k WordPiece for 100+ languages
- mT5: 250k SentencePiece
- → 큰 vocab 이지만 word-level 의 polynomial blowup 회피

**Lesson**: Heaps' law 가 word-level tokenization 의 fundamental limit — subword 가 필수적 alternative.

</details>

**문제 2** (심화): Character-level vs Subword 의 trade-off — 한국어 처리에서 어느 게 더 효율적일까? 이유와 함께 설명하라.

<details>
<summary>해설</summary>

**한국어의 특수성**:

1. **Hangul Syllabic Block**: 각 character (음절) 가 자모 (jamo) 의 조합 — *가* = ㄱ + ㅏ
2. **Agglutination**: 어간 + 여러 어미 결합 → 단일 word 가 multiple morphemes
3. **Whitespace 의 특수성**: 영어처럼 명확하지 않음 (조사 분리 ambiguous)

**Character-level 한국어**:

option A: Hangul syllable level (각 음절이 1 char):
- *"먹었다"* → `[먹, 었, 다]` (3 chars)
- Vocab ~ 11,172 Hangul syllable + 한자 + 영문 + ... ≈ 30k
- Sequence length: 단어 평균 2–3 chars

option B: Jamo level (자모 단위):
- *"먹었다"* → `[ㅁ, ㅓ, ㄱ, ㅇ, ㅓ, ㅆ, ㄷ, ㅏ]` (8 chars)
- Vocab ~ 70 jamo + 영문 + ... ≈ 100
- Sequence length: 단어 평균 6–8 chars

**Subword (SentencePiece) 한국어**:

- *"먹었다"* → `[먹, 었다]` (2 subwords)
- Vocab ~ 32k (한국어 corpus 학습)
- Sequence length: 단어 평균 1.5–2 subwords

**비교**:

| 측면 | Char (syllable) | Char (jamo) | Subword |
|------|-----------------|-------------|---------|
| Vocab | 30k | 100 | 32k |
| Seq len | 2–3x | 6–8x | 1.5–2x |
| Morpheme awareness | Low | Very low | **High** |
| OOV (한자, 신조어) | None | None | None |
| LLM 효율 | Medium | Low | **High** |

**Subword 의 우위**:

1. **Morpheme alignment**: SentencePiece 가 자주 쓰는 어간 (*"먹"*) 과 어미 (*"었다"*) 를 별도 token 으로 → linguistic structure 일치
2. **Sequence length**: subword 가 가장 짧음 → Transformer 의 self-attention $O(n^2)$ 에서 결정적
3. **Semantic clarity**: 어간 *"먹"* 의 의미가 token 자체에 — character split 보다 정보 풍부

**Empirical evidence**:

- KoBERT: WordPiece (한국어 + 영어 = 8k subwords)
- KoGPT: BPE 한국어 corpus
- HuggingFace Korean models: SentencePiece 표준
- → 모두 subword 채택, character-level 사용 X

**Char-level 의 제한적 use case**:
- Char-CNN (Kim 2016): char + word hybrid
- 음운 modeling, 시 분석 등 specialized

**결론**:

- 한국어 (CJK 일반) 에서 **subword 가 압도적**
- Character-level 은 specialized 또는 byte-level 의 형태로만 잔존
- SentencePiece 가 한국어 처리의 **de facto standard**

**Practical recommendation**:
- 한국어 LM 학습: SentencePiece 32k–64k vocab
- Multilingual: mT5 250k vocab 사용
- Character-level: avoid (special task 외)

</details>

**문제 3** (논문 비평): **Petrov 2023** *"Language Model Tokenizers Introduce Unfairness"* 가 BPE/WordPiece 가 non-English 언어에 inefficient (more tokens per char) 함을 보고. 이는 distributional learning 의 본질적 bias 인가, 아니면 fixable engineering 문제인가?

<details>
<summary>해설</summary>

**Petrov 2023 의 발견**:

GPT-3.5 / GPT-4 의 BPE tokenizer 분석:
- English: 1 word ≈ 1.3 tokens (효율적)
- Spanish, French: 1 word ≈ 1.5 tokens (조금 더)
- Korean, Chinese: 1 word ≈ 2–3 tokens (덜 효율적)
- Burmese, Khmer: 1 char ≈ 4–10 bytes per token (매우 inefficient)

**Implications**:
- 같은 prompt 가 언어 별로 다른 token 수 → API cost 차이
- Context length 의 effective use 가 다름 → 한국어 LLM 이 영어보다 더 적은 정보 처리
- → **economic + capability inequality**

**원인 분석**:

**(1) Training corpus bias**:
- Common Crawl 의 50%+ 가 영어
- BPE 학습 시 frequent pair → 영어 의 byte 조합이 dominant
- 다른 언어의 char 들은 BPE merge 의 priority 낮음
- → 다른 언어가 multiple token 으로 분해

**(2) Byte-level encoding overhead**:
- UTF-8 의 multi-byte 문자: 한국어 1 char = 3 bytes, 이모지 = 4 bytes
- BPE on bytes 는 단순 ASCII 의 자연스러운 우위

**(3) Vocabulary 의 fixed size**:
- GPT-3 의 50k vocab 이 영어로 saturated
- 다른 언어의 special tokens 적음

**Fixable engineering**:

**Solution 1 — Multilingual tokenizer**:
- mT5: 250k SentencePiece — 다양한 언어 균형
- BLOOM: 250k tokenizer for 46 languages
- → vocab 키워서 해결

**Solution 2 — Per-language tokenizer**:
- 한국어 LLM 은 한국어 corpus 로 별도 학습 (KoGPT, HyperCLOVA)
- 영어 LLM 의 한국어 부족 보완

**Solution 3 — Byte-level fallback**:
- ByT5: pure byte tokenization — language-agnostic
- 그러나 sequence length 의 큰 cost

**Solution 4 — Adaptive tokenization**:
- 학습 중 vocab 동적 조정 — research 단계
- Universal tokenizer (Yu 2023) 같은 시도

**Distributional learning 의 본질적 bias**:

- BPE 는 **frequency-based** — corpus 의 대표 비율이 결과 좌우
- 영어가 corpus 다수 → BPE bias 자연스러운 결과
- 균등 sample 으로 mitigate 가능, 그러나 quality vs equity trade-off

**Modern era 의 awareness**:

**Anthropic, OpenAI** 의 multilingual model:
- Claude, GPT-4 가 다양한 언어 지원
- 그러나 token efficiency 의 inequality 잔존
- → API pricing 의 fairness issue

**Open-source multilingual**:
- BLOOM, mT5: 균형 잡힌 multilingual training
- Quality 가 specialized model (GPT-4 영어) 보다 낮음

**Future direction**:

**Per-language fine-tuning**:
- Base multilingual model + language-specific adaptation
- Korean-specific tokenizer + base LLM 의 hybrid

**Byte-level future**:
- Compute scaling 으로 ByT5 등 byte-level LLM 가능
- Universality 의 cost 가 sustainable 할 수도

**Equity-focused training**:
- Down-sampling 영어 corpus, up-sampling minority languages
- *"Fair"* tokenizer 학습 (Limisiewicz 2024 등 research)

**결론**:

- Tokenizer bias 는 **distributional learning 의 inherent + corpus 의 reflection**
- Engineering 으로 부분적 mitigation 가능, 그러나 trade-off 존재
- Multilingual fairness 가 NLP 의 active research 영역
- *"Universal tokenizer"* 는 still open challenge

**Lesson**:
- ML system 의 fairness 가 algorithm 의 부산물이 아닌 **explicit design choice**
- Tokenization 의 deceptively simple 한 step 이 downstream equity 에 큰 영향
- *"한 곳의 bias 가 모든 곳에 propagate"* — careful design 필요

</details>

---

<div align="center">

[◀ 이전](../ch4-glove/04-vector-arithmetic.md) | [📚 README](../README.md) | [다음 ▶](./02-byte-pair-encoding.md)

</div>
