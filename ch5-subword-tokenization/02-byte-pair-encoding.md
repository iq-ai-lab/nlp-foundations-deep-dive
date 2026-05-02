# 02. Byte-Pair Encoding (Sennrich 2016)

## 🎯 핵심 질문

- BPE 의 **greedy bottom-up algorithm** — character 부터 시작해서 most frequent pair 반복적으로 merge — 의 정확한 단계는?
- Sennrich 2016 의 NMT 활용이 왜 NLP 에 BPE 를 표준화했는가 — Gage 1994 의 compression 효시와 차이는?
- BPE 의 **greedy 가 globally optimal 보장 X** — counterexample 과 그럼에도 실전 작동하는 이유?
- Target vocabulary size $T$ (= number of merges) 의 trade-off — 작으면 많은 subwords, 크면 word-level 에 가까움?
- GPT-2/3/4 가 채택한 **byte-level BPE** — UTF-8 바이트로 작동하는 의의와 multilingual coverage?

---

## 🔍 왜 BPE 가 LLM 시대의 표준 Tokenizer 인가

**Byte-Pair Encoding (BPE)** 의 역사:
- **Gage 1994**: 간단한 데이터 압축 algorithm — frequent byte pair 반복적 merge
- **Sennrich et al. 2016**: *"Neural Machine Translation of Rare Words with Subword Units"* — BPE 를 NMT tokenization 으로 재구성
- **GPT-2** (2019): byte-level BPE — 모든 UTF-8 byte 처리 (multilingual + 이모지)
- **GPT-3, GPT-4, BART, RoBERTa**: BPE 표준 채택

**핵심 idea**:
1. character (또는 byte) 부터 시작
2. corpus 에서 most frequent pair 찾음
3. 그 pair 를 single new symbol 로 merge → vocab 추가
4. target vocab size 까지 반복

**장점**:
- ✅ 단순한 algorithm (~10 lines of code)
- ✅ OOV 없음 (worst case = byte sequence)
- ✅ Vocab size 직접 control
- ✅ Multilingual + special character 자연스럽게

**단점**:
- ❌ Greedy — globally optimal 보장 X
- ❌ Hand-crafted heuristic (frequency only, no semantic awareness)
- ❌ Pre-tokenization (whitespace) 에 의존

이 문서는 BPE 의 정확한 algorithm, Sennrich 2016 의 NMT 응용, byte-level 변형을 다룹니다.

---

## 📐 수학적 선행 조건

- [01. OOV 와 Tokenization](./01-oov-and-tokenization.md) — subword 의 motivation
- **Algorithm**: greedy algorithm, frequency counting
- (선택) **Information theory** — compression 과의 관계
- **Programming**: efficient pair counting (hash map)

---

## 📖 직관적 이해

### Toy 예시

**Input corpus**: `"low low low low low lower lower newer newer newer newer newer newer widest widest widest"`

**Step 0 — Init**: 각 word 를 char + `</w>` 로 분리:
```
low</w>:    5 occurrences  → l o w </w>
lower</w>:  2              → l o w e r </w>
newer</w>:  6              → n e w e r </w>
widest</w>: 3              → w i d e s t </w>
```

vocab: `{l, o, w, </w>, e, r, n, i, d, s, t}` (11 chars)

**Step 1 — Pair count**:
- `(l, o)`: 5 + 2 = 7
- `(o, w)`: 5 + 2 = 7
- `(w, </w>)`: 5
- `(w, e)`: 2 + 6 = 8 ← largest
- `(e, r)`: 2 + 6 = 8 ← tie
- `(r, </w>)`: 2 + 6 = 8 ← tie
- ...

Most frequent: `(w, e)` (또는 tie). Merge → new symbol `we`.

**Step 1 후 vocab**: `{..., we}` (12 symbols).

**Words update**:
```
low</w>:    l o w </w>          (no change)
lower</w>:  l o we r </w>
newer</w>:  n e we r </w>
widest</w>: w i d e s t </w>    (no change)
```

**Step 2 — Pair count**:
- `(we, r)`: 2 + 6 = 8 ← largest

Merge `(we, r)` → `wer`.

**Words**:
```
low</w>:    l o w </w>
lower</w>:  l o wer </w>
newer</w>:  n e wer </w>
widest</w>: w i d e s t </w>
```

**계속 반복** (target vocab size 또는 max merges 까지).

**Final vocab** (after 10 merges, 예시):
```
{l, o, w, </w>, e, r, n, i, d, s, t,
 we, wer, low, low</w>, newer, ...}
```

→ **frequent word 가 single token, rare/new word 는 subword 의 조합**.

### 그림: BPE 의 학습 과정

```
Iteration 0 (chars): l o w </w>
                     l o w e r </w>
                     n e w e r </w>

Iteration 1 (merge w+e):   ── pair (w,e) is most frequent ──
                     l o w </w>           ← unchanged (no w-e adjacent)
                     l o we r </w>        ← w+e → we
                     n e we r </w>        ← e+w → unchanged (e-w 다른 순서)
                                             but second w+e → we

Iteration 2 (merge we+r):
                     l o w </w>
                     l o wer </w>
                     n e wer </w>

Iteration 3 (merge n+e):
                     l o w </w>
                     l o wer </w>
                     ne wer </w>

→ vocabulary 가 chars + frequent subwords + 일부 full words
```

### Inference 단계: 새 word 의 tokenization

학습된 merges 의 list (정해진 순서) 대로 새 word 에 적용:

input: `"newest"`
- char split: `n e w e s t </w>`
- apply merges in order:
  - `(w, e)` → `n e we s t </w>`? — 두 군데 적용 가능 (e-w-e 의 양옆) — 보통 left-to-right
  - 결과: `n e we s t </w>`
  - `(we, r)` → no change (no `we r` adjacent)
  - ... 계속
- final tokens: `n e we s t </w>` (또는 학습된 다른 merges 결과)

→ **OOV 처리**: 모든 word 가 char 의 sequence 로 분해 가능 → 항상 tokenizable.

---

## ✏️ 엄밀한 정의

### 정의 2.1 — BPE Algorithm (Sennrich 2016)

**Input**:
- Corpus $\mathcal{D}$
- Target vocabulary size $T$ (또는 max merges $T_{\text{merges}}$)

**Init**:
1. Tokenize $\mathcal{D}$ to words (whitespace 분리)
2. Word count: $\text{wc}(w) = $ corpus 의 word $w$ 빈도
3. Init vocab $V = \{\text{all unique characters}\} \cup \{</w>\}$
4. Init word representation: $w$ 의 tokens = `[c_1, c_2, ..., c_n, </w>]`

**Loop until $|V| \geq T$ or $T_{\text{merges}}$ iterations**:

1. **Pair counts**:
$$
\text{pc}(a, b) = \sum_{w \in \mathcal{D}} \text{wc}(w) \cdot \text{count of consecutive } (a, b) \text{ in tokens of } w
$$

2. **Best pair**:
$$
(a^*, b^*) = \arg\max_{(a, b)} \text{pc}(a, b)
$$

3. **Merge**: 새 token `ab` 생성, $V \leftarrow V \cup \{ab\}$. 모든 word 의 tokens 에서 인접 `(a, b)` 를 `ab` 로 대체.

4. **Record merge**: ordered list `merges` 에 $(a, b)$ 추가.

**Output**: vocab $V$, merge list `merges`.

### 정의 2.2 — BPE Inference (Encoding)

새 word $w$ 의 tokenization:

1. char split: tokens = `[c_1, ..., c_n, </w>]`
2. For each $(a, b)$ in `merges` (in order):
   - tokens 에서 모든 인접 `(a, b)` 를 `ab` 로 대체
3. Return tokens

(BPE 의 inference 는 **deterministic** — merges order 가 결정.)

### 정의 2.3 — Byte-Level BPE (GPT-2 변형)

char 대신 byte (UTF-8 encoding) 부터 시작:
- Init vocab: 256 bytes
- Pair merging 은 동일

**장점**:
- Unicode 모두 처리 가능 (한국어, 중국어, 이모지)
- Pre-tokenization 의 단순화
- Universal across languages

**단점**:
- non-ASCII 문자가 multiple bytes (예: 한글 1 char = 3 bytes)
- → token efficiency 낮음 (Petrov 2023 의 fairness issue)

### 정의 2.4 — End-of-Word Marker `</w>`

word boundary 표시:
- Sennrich: `</w>` (word 끝)
- Hugging Face BPE: `Ġ` (word 시작, leading space)
- Byte-level GPT-2: leading space 가 별도 byte

목적: tokenization 의 reversibility (detokenize 시 원본 복원).

---

## 🔬 정리와 증명

### 정리 2.1 (BPE 의 Computational Complexity)

corpus $\mathcal{D}$, vocab size $V$, max merges $T$.

각 merge 단계:
- Pair count 계산: $O(N)$ where $N = $ total tokens
- Best pair 선택: $O(\#\text{pairs}) = O(V^2)$ in worst case, 그러나 실전 sparse
- Word update: $O(N)$

**Total**: $O(T \cdot N \cdot V)$ in worst case.

**Sennrich 의 efficient impl**: $O(T \cdot N)$ with priority queue + sparse pair counts.

**예** ($N = 10^9, T = 32{,}000$): ~10–100 분 (modern CPU).

### 정리 2.2 (BPE 의 Greedy Suboptimality)

**Counterexample**: corpus $= \{\text{"abcde"}, \text{"abcde"}\}$.

**BPE의 Greedy**:
- Iteration 1: pair counts — $(a, b), (b, c), (c, d), (d, e), (e, </w>)$ 모두 2.
- Tie-break (alphabetical or arbitrary): $(a, b)$ merge → `ab`.
- Iteration 2: $(ab, c), (c, d), (d, e), ...$ 모두 2. Merge $(ab, c)$ → `abc`.
- 계속: `abcd`, `abcde`.

**Globally optimal** for this toy: 같은 결과 (whole word `abcde` 가 best).

**다른 corpus** 에서 greedy 가 suboptimal 가능 — frequent pair 의 즉각 merge 가 더 큰 pattern 을 놓치는 case.

**실전**: Greedy 의 suboptimality 가 marginal — 실제 corpus 에서 충분히 좋은 결과.

### 정리 2.3 (BPE Vocabulary 의 Coverage Property)

BPE 의 vocab 이 모든 character (또는 byte) 를 포함하면, **모든 input 이 tokenizable** — OOV 없음.

**증명**: worst case, char-level fallback 이 항상 가능 $\square$.

→ BPE 의 fundamental advantage over word-level tokenization.

### 정리 2.4 (Vocab Size $T$ 의 Trade-off)

$T$ 작으면:
- Average tokens per word $\uparrow$ (sequence 길어짐)
- Subword 가 char 에 가까움 → 의미 단위 약함
- Coverage 100% (always)

$T$ 클수록:
- Average tokens per word $\downarrow$ (1 에 수렴)
- Frequent words 가 single token
- Embedding matrix 큼 ($V \cdot d$)

**Sweet spot**: $T = 32k \sim 50k$ for English (BPE), $T = 250k$ for multilingual (mT5).

---

## 💻 NumPy 구현 검증

### 실험 1 — BPE 직접 구현

```python
from collections import Counter, defaultdict
import re

def get_vocab(corpus):
    """corpus → dict[word, freq] with char split."""
    vocab = Counter()
    for line in corpus:
        for word in line.split():
            vocab[' '.join(list(word)) + ' </w>'] += 1
    return vocab

def get_pairs(vocab):
    """현재 vocab 의 모든 인접 pair 의 frequency."""
    pairs = defaultdict(int)
    for word, freq in vocab.items():
        symbols = word.split()
        for i in range(len(symbols) - 1):
            pairs[(symbols[i], symbols[i+1])] += freq
    return pairs

def merge_vocab(pair, vocab):
    """vocab 에서 인접 pair 를 merged symbol 로 대체."""
    new_vocab = {}
    bigram = re.escape(' '.join(pair))
    pattern = re.compile(r'(?<!\S)' + bigram + r'(?!\S)')
    for word, freq in vocab.items():
        new_word = pattern.sub(''.join(pair), word)
        new_vocab[new_word] = freq
    return new_vocab

def train_bpe(corpus, num_merges=10):
    """BPE 학습."""
    vocab = get_vocab(corpus)
    merges = []
    for i in range(num_merges):
        pairs = get_pairs(vocab)
        if not pairs: break
        best_pair = max(pairs, key=pairs.get)
        merges.append(best_pair)
        vocab = merge_vocab(best_pair, vocab)
        print(f'Merge {i+1:3d}: {best_pair} (count = {pairs[best_pair]})')
    return merges, vocab

# Sennrich 2016 의 example
corpus = ["low low low low low lower lower newer newer newer newer newer newer widest widest widest"]
merges, final_vocab = train_bpe(corpus, num_merges=10)

print(f'\nFinal vocabulary:')
for word in final_vocab:
    print(f'  {word:<25} (freq = {final_vocab[word]})')
```

**예상 출력**:
```
Merge   1: ('e', 'r') (count = 8)
Merge   2: ('er', '</w>') (count = 8)
Merge   3: ('w', 'er</w>') (count = 8)
Merge   4: ('l', 'o') (count = 7)
Merge   5: ('lo', 'w') (count = 5)
Merge   6: ('low', '</w>') (count = 5)
Merge   7: ('n', 'e') (count = 6)
...

Final vocabulary:
  lo w </w>                    (freq = 5)
  lo wer</w>                   (freq = 2)
  ne wer</w>                   (freq = 6)
  ...
```

### 실험 2 — BPE 의 inference (encoding)

```python
def bpe_encode(word, merges):
    """학습된 merges 로 새 word 를 tokenize."""
    tokens = list(word) + ['</w>']
    
    # Apply merges in order
    for pair in merges:
        new_tokens = []
        i = 0
        while i < len(tokens):
            if i < len(tokens) - 1 and tokens[i] == pair[0] and tokens[i+1] == pair[1]:
                new_tokens.append(pair[0] + pair[1])
                i += 2
            else:
                new_tokens.append(tokens[i])
                i += 1
        tokens = new_tokens
    return tokens

# Test on new words
test_words = ['lowest', 'newer', 'unwidely', 'newlyminted']
for w in test_words:
    tokens = bpe_encode(w, merges)
    print(f'{w} → {tokens}')
```

### 실험 3 — Brown corpus 의 BPE 학습

```python
import nltk
nltk.download('brown', quiet=True)
from nltk.corpus import brown

# Subset for speed
sentences = brown.sents()[:1000]
corpus = [' '.join(w.lower() for w in sent if w.isalpha()) for sent in sentences]

# Train BPE with target vocab size
merges, vocab = train_bpe(corpus, num_merges=200)

print(f'\nFinal subword vocab size: {len(set(t for w in vocab for t in w.split()))}')

# Tokenize a few sentences
for w in ['unprecedented', 'globalization', 'pandemic', 'COVID-19']:
    tokens = bpe_encode(w.lower(), merges)
    print(f'{w} → {tokens}')
```

### 실험 4 — Vocab size $T$ 의 효과

```python
import nltk
nltk.download('brown', quiet=True)
tokens = [w.lower() for w in brown.words()[:50000] if w.isalpha()]
corpus = [' '.join(tokens)]

avg_tokens_per_word = []
for T in [100, 500, 1000, 5000]:
    merges, _ = train_bpe(corpus, num_merges=T)
    
    # Test: tokenize 100 random words from corpus
    test_words = list(set(tokens))[:1000]
    total_subwords = sum(len(bpe_encode(w, merges)) - 1 for w in test_words)  # -1 for </w>
    avg = total_subwords / len(test_words)
    avg_tokens_per_word.append((T, avg))
    print(f'T = {T:>5}: avg subwords per word = {avg:.2f}')

# T 클수록 frequent word 가 single token → avg 감소
```

---

## 🔗 실전 활용

### 1. GPT 시리즈 (OpenAI)

- **GPT-2**: byte-level BPE, 50,257 vocab
- **GPT-3**: same tokenizer
- **GPT-4**: cl100k_base (100,256 vocab) — 더 큰 vocab, 더 효율
- `tiktoken` library 로 사용 가능

### 2. RoBERTa, BART (Facebook AI)

byte-level BPE, 50,265 vocab. BERT 의 WordPiece 보다 더 효율적이라고 보고.

### 3. Hugging Face `tokenizers` library

```python
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer

tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
trainer = BpeTrainer(vocab_size=32000, special_tokens=["[UNK]", "[CLS]", "[SEP]"])
tokenizer.train_from_iterator(corpus, trainer)

encoded = tokenizer.encode("Hello world!")
print(encoded.tokens)
```

### 4. Multilingual NMT (Sennrich 2016 의 원래 응용)

각 언어 별 BPE 또는 joint BPE → NMT 의 OOV 문제 해결, BLEU 향상.

### 5. Code LLM (Codex, CodeLlama)

코드 (Python, JavaScript, ...) 의 special characters + variable names → BPE 자동 처리. 일부는 specialized BPE (e.g., GitHub Copilot 의 customization).

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Greedy merge 가 충분 | globally optimal 보장 X — 실전 OK |
| Frequency-only signal | semantic awareness 무시 — WordPiece (Ch5-03) 가 PMI |
| Pre-tokenization (whitespace) | CJK 어려움 — SentencePiece (Ch5-05) 가 byte-level |
| Static vocab | 새 corpus / domain 시 재학습 |
| Token boundary 가 morpheme 과 일치 X | linguistically suboptimal |
| Tie-breaking 의 arbitrariness | 알파벳 order 또는 random — minor 차이 |
| OOV 의 fallback (char) | 비효율적 sequence |

---

## 📌 핵심 정리

| 단계 | Action | Output |
|------|--------|--------|
| **Init** | char + `</w>` | starting vocab (~chars) |
| **Pair count** | $(a, b) \to \sum_w \text{wc}(w) \cdot \#(a, b \text{ in } w)$ | most frequent pair |
| **Merge** | $V \leftarrow V \cup \{ab\}$, words update | new vocab |
| **Loop** | until $|V| = T$ | final vocab + merges list |
| **Inference** | apply merges in order | deterministic tokenization |

**Sennrich 2016 의 NMT 응용 → GPT-2/3/4, RoBERTa, BART 의 표준**.

**Byte-level variant** (GPT-2): UTF-8 byte 부터 → multilingual + 이모지 + universal.

---

## 🤔 생각해볼 문제

**문제 1** (기초): BPE 의 inference 가 *"deterministic"* 인 이유는? 같은 word 가 항상 같은 tokenization 을 받는가?

<details>
<summary>해설</summary>

**Deterministic property**:

학습된 BPE 의 `merges` list 는 **ordered**. Inference 시:
1. char split
2. for each $(a, b)$ in merges (in learned order):
   - 현재 tokens 에서 인접 $(a, b)$ 모두 `ab` 로 대체

→ 같은 input + 같은 merges → 항상 같은 output.

**왜 ordered 가 중요?**:

다른 순서는 다른 결과 가능. 예: corpus 가 `"abc"` 만 있고 merges 가 `[(a, b), (b, c)]`:
- Order 1 ($(a, b)$ 먼저): `a b c` → `ab c` → `(ab, c)` 적용 안 됨 → `[ab, c]`
- Order 2 ($(b, c)$ 먼저): `a b c` → `a bc` → `(a, b)` 적용 안 됨 → `[a, bc]`

→ 다른 결과! 학습된 merges 의 순서가 critical.

**Sennrich 의 deterministic ordering**:
- 학습 중 가장 frequent pair 부터 merge → ordered list
- Inference 시 같은 order 적용
- → 학습-inference 일관성

**예외 — Subword Regularization (Kudo 2018, Ch5-04)**:
- BPE-Dropout (Provilkov 2020): 학습 중 random 으로 일부 merge skip
- → 같은 word 의 다양한 tokenization 가능 (regularization 효과)
- 그러나 base BPE 자체는 deterministic

**실용적 의의**:
- Reproducibility: 같은 input 이 같은 token sequence
- Caching: tokenized cache 활용 가능
- Debugging: tokenization 확인이 deterministic

**Counterexample** — *non-deterministic* tokenization:
- Unigram LM (Ch5-04): probabilistic, multiple segmentation 가능
- BPE-Dropout: random masking
- 그러나 default BPE 는 deterministic.

</details>

**문제 2** (심화): BPE 의 *"greedy suboptimality"* 의 구체적 예를 만들어라. globally optimal vocab 이 BPE 가 학습한 vocab 와 다른 corpus 는?

<details>
<summary>해설</summary>

**Counterexample 구성**:

Corpus: `["abab", "abab", "ababx", "ababx", "abx", "abx", "abx", "abx", "abx"]`

**BPE 의 greedy**:

Step 1 - pair counts:
- (a, b): in `abab` × 2 (2 occurrences per word) × 2 = 4, in `ababx` × 2 × 2 = 4, in `abx` × 1 × 5 = 5
- 총 (a, b): 13
- (b, a): in `abab` × 1 × 2 = 2, in `ababx` × 1 × 2 = 2 → 4
- (b, x): in `ababx` × 1 × 2 = 2, in `abx` × 1 × 5 = 5 → 7

Most frequent: (a, b) — count 13.

Merge → `ab`.

Step 2 - 새 representation:
- `abab</w>`: `ab ab </w>` × 2
- `ababx</w>`: `ab ab x </w>` × 2
- `abx</w>`: `ab x </w>` × 5

Pair counts:
- (ab, ab): 2 + 2 = 4
- (ab, x): 2 + 5 = 7
- (x, </w>): 2 + 5 = 7

Merge → (ab, x) → `abx`.

Step 3:
- `abab</w>`: `ab ab </w>` × 2
- `ababx</w>`: `ab abx </w>` × 2
- `abx</w>`: `abx </w>` × 5

→ 계속 (ab, ab), (abx, </w>) 등 merge.

**Globally optimal** (가정: vocab size = 4):

만약 vocab 이 `{a, b, x, ab, abx, abab, ababx}` 의 best 4 subset.

Optimal 일 수 있는 다른 선택:
- `{abx, ab, x, </w>}` (BPE 의 결과와 비슷)
- 또는 `{abab, x, </w>, ab}` — `abab` 가 단일 token

**더 좋은 vocab 일까?**:

- BPE: `abab` → `ab ab` (2 tokens), `ababx` → `ab ab x` (3 tokens)
- Alternative: `abab` → `abab` (1 token), `ababx` → `abab x` (2 tokens)

후자가 average sequence length 짧음 → 더 효율적 vocabulary.

→ BPE 가 (ab, x) 를 (ab, ab) 보다 먼저 merge 함으로써 `abab` 단일 token 의 기회 놓침.

**Globally optimal 알고리즘**:

- **Optimal subword tokenization** 은 NP-hard 일반적
- Dynamic programming 또는 ILP 로 small vocab 에서 가능
- 실전: BPE 의 greedy approximation 충분히 좋음 (large corpus 에서 frequency 가 dominant signal)

**왜 그래도 BPE 가 표준?**

1. **Scalability**: greedy 가 $O(N \cdot T)$, optimal 은 NP-hard
2. **Empirical 충분**: large corpus 에서 greedy 와 optimal 의 차이 marginal
3. **Simplicity**: 이해 쉬움, 구현 쉬움
4. **Modern alternatives**: Unigram LM (Ch5-04) 이 EM 으로 더 *"optimization-aware"*

**Lessons**:
- ML 의 "good enough" greedy 가 종종 optimal 한 alternative 보다 practical
- 이론적 suboptimality 가 implementation simplicity 와 trade-off
- 실전에선 hyperparameter (vocab size) 가 algorithm 의 micro-optimization 보다 큰 영향

</details>

**문제 3** (논문 비평): GPT-2 의 *"byte-level BPE"* 가 *"universal tokenizer for all languages"* 라고 주장. 그러나 Petrov 2023 (Ch5-01 문제 3) 가 non-English 에서 inefficient 함을 보였다. byte-level 의 trade-off 와 한계를 분석하라.

<details>
<summary>해설</summary>

**Byte-level BPE (GPT-2)**:

- Init vocab: 256 bytes (UTF-8)
- BPE merge on bytes
- → 모든 Unicode character 가 byte sequence 로 표현 가능

**장점 (universal)**:
- ✅ OOV 없음 (worst case = byte sequence)
- ✅ Pre-tokenization 단순 (whitespace 정도만)
- ✅ 모든 언어, 이모지, special character 지원
- ✅ Consistency: 모든 input 이 같은 mechanism

**단점 (multilingual inefficiency)**:

UTF-8 의 multi-byte 인코딩:
- ASCII (영어): 1 byte / char
- Latin extended (스페인어, 프랑스어): 2 bytes / char
- 한국어, 중국어: 3 bytes / char
- 일부 이모지: 4 bytes / char

→ **same character costs different bytes**.

**BPE 의 영어 bias**:

학습 corpus 가 영어 dominant (Common Crawl 50%+ 영어):
- BPE 의 frequent pair 가 영어 byte 조합
- *the, of, and* 같은 영어 word 가 single token
- 한국어 *한* (3 bytes) 이 별도 token 또는 분할

**구체적 예** (cl100k_base, GPT-4 tokenizer):

```python
import tiktoken
enc = tiktoken.get_encoding("cl100k_base")

# 영어
print(len(enc.encode("Hello world")))   # 2 tokens
# 한국어
print(len(enc.encode("안녕 세계")))      # 8 tokens (4x more)
# 중국어
print(len(enc.encode("你好世界")))        # 4 tokens (2x more)
```

→ **token efficiency 의 inequality** — Petrov 2023 의 발견.

**Implications**:

1. **API cost inequality**:
- 같은 prompt → 한국어가 영어보다 5x cost (token 단위 pricing)
- → 비영어 사용자에게 불공정

2. **Context length 의 effective use**:
- GPT-4 의 8k context: 영어 ~6000 words, 한국어 ~1500 words
- → 비영어 LLM 의 effective capability 제한

3. **Performance**:
- Token 적게 본 언어가 generation quality 낮음 (training data 부족)
- → bias 의 cascading effect

**해결책**:

**(1) Per-language tokenizer**:
- 한국어 LLM (KoGPT, HyperCLOVA): 한국어 corpus 로 BPE 별도 학습
- → 한국어 efficiency 향상, 그러나 cross-lingual 손실

**(2) Multilingual balance**:
- mT5, BLOOM: corpus 균형 + larger vocab (250k)
- → 모든 언어 적당히 efficient
- 그러나 specialized model (영어 GPT-4) 보다 quality 낮음

**(3) Adaptive tokenization** (research 단계):
- Universal tokenizer with language-aware preprocessing
- Online vocabulary update

**(4) Beyond BPE**:
- ByT5 (Xue 2022): pure byte-level — *"진짜"* universal
- Sequence length 의 큰 cost (영어도 5x 길어짐)
- Compute scaling 으로 가능, 그러나 inefficient

**Modern lesson**:

- *"Universal tokenizer"* 의 claim 은 부분적
- **Byte-level 의 mechanical universality** ≠ **language-fair efficiency**
- Multilingual fairness 는 explicit design choice 필요

**Future direction**:

- **Larger vocabularies**: GPT-4 이 100k → 미래 200k+ 가능
- **Per-language adapter**: base tokenizer + language-specific adjustment
- **Compute equity**: API pricing 의 fairness adjustment

**결론**:

- Byte-level BPE 가 *"mechanical universality"* — 모든 input 처리 가능
- 그러나 *"economic / capability universality"* 와 다름
- Multilingual NLP 의 fairness 가 active research area
- *"Universal"* 의 multiple meanings 의 careful 구분 필요

**Petrov 2023 의 lesson**:
- Tokenization 의 deceptively simple step 이 **fairness 의 큰 영향**
- ML system design 의 implicit bias 의 explicit awareness
- *"Tokenizer is policy"* — tokenizer choice 가 capability distribution 에 영향

</details>

---

<div align="center">

[◀ 이전](./01-oov-and-tokenization.md) | [📚 README](../README.md) | [다음 ▶](./03-wordpiece.md)

</div>
