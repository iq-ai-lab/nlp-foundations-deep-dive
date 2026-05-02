# 03. WordPiece (Schuster & Nakajima 2012, BERT)

## 🎯 핵심 질문

- WordPiece 의 **likelihood-based merge** $\arg\max_{(a, b)} P(ab) / (P(a) P(b))$ 가 BPE 의 **frequency-based merge** $\arg\max_{(a, b)} c(ab)$ 와 어떻게 다른가?
- WordPiece 의 merge criterion 이 정확히 **PMI** 와 같은 식인 이유 — *"likelihood gain"* 의 정보이론적 의미는?
- BERT, ELECTRA, T5 (영어) 가 채택한 이유 — BPE 대비 어떤 task 에서 우수한가?
- `##prefix` notation 의 의의 — word continuation marker 의 역할?
- Modern era 에서 WordPiece vs BPE — Hugging Face tokenizers 의 dual 지원, 사용 시점은?

---

## 🔍 왜 WordPiece 가 BPE 와 다른가

**BPE** (Ch5-02): frequent pair merge — *"가장 자주 나타나는 pair 를 합친다"*.

**WordPiece** (Schuster & Nakajima 2012): **likelihood gain** 기반 merge — *"merge 후 corpus likelihood 가 가장 많이 증가하는 pair"*.

수식:
$$
\text{score}(a, b) = \frac{P(ab)}{P(a) \cdot P(b)} = \frac{c(ab) \cdot N}{c(a) \cdot c(b)}
$$

→ **PMI 와 정확히 같은 식**! (Ch2-03 정의 3.1).

**Motivation**:
- BPE 의 frequency 만으로는 *the of* 같은 *"공동 출현 자주, 그러나 의미 X"* pair 가 우선
- WordPiece 의 PMI: independence 대비 association 측정 — semantic 한 association 우선
- → frequent functional pair 회피, semantic compound 우선

**채택**:
- Schuster & Nakajima 2012: Japanese / Korean voice search
- BERT (Devlin 2019): English subword
- ELECTRA, T5 (English version): same tokenizer
- Hugging Face: BertTokenizer 의 default

이 문서는 WordPiece 의 정확한 algorithm, BPE 와의 비교, BERT 의 사용 사례를 다룹니다.

---

## 📐 수학적 선행 조건

- [02. Byte-Pair Encoding](./02-byte-pair-encoding.md) — BPE 의 frequency-based merge
- [Ch2-03 PMI · PPMI](../ch2-distributional-semantics/03-pmi-ppmi.md) — PMI 정의
- **Probability**: likelihood, MLE
- (선택) Information theory — KL divergence, mutual information

---

## 📖 직관적 이해

### Likelihood Gain 의 idea

corpus 의 unigram LM:
$$
P(\text{corpus}) = \prod_i P(t_i), \quad t_i \in \text{tokens}
$$

WordPiece 의 question: *"어떤 pair 를 merge 하면 corpus likelihood 가 가장 증가하는가"*.

merge $(a, b) \to ab$ 후:
- $c(ab)$ 의 새 token 등장
- $c(a), c(b)$ 의 일부가 reassign

likelihood gain:
$$
\Delta \log P = \log P_{\text{new}} - \log P_{\text{old}}
$$

이 $\Delta$ 가 가장 큰 pair 를 merge.

### PMI 와의 동일성

derivation (정리 3.2):
$$
\Delta \log P \approx c(ab) \cdot \log \frac{P(ab)}{P(a) P(b)} = c(ab) \cdot \mathrm{PMI}(a, b)
$$

→ **likelihood gain ∝ count × PMI**.

→ WordPiece 의 ranking criterion ≈ PMI (high-frequency tie-breaking 으로 count 도 영향).

### BPE vs WordPiece 의 비교

```
Corpus: "the of and the of and the cat sat the dog ran"

BPE merge candidates:
  (the, of):  3 occurrences  ← frequent, high count
  (the, cat): 1
  (cat, sat): 1
  (the, dog): 1

  → BPE merges (the, of) 먼저

WordPiece merge candidates (PMI-style):
  P(the) = 0.4, P(of) = 0.2
  P(the, of) = 0.2 (3/15 pairs)
  PMI(the, of) = log[0.2 / (0.4 × 0.2)] = log(2.5) = 0.92
  
  P(cat) = 0.07, P(sat) = 0.07
  P(cat, sat) = 0.07
  PMI(cat, sat) = log[0.07 / (0.07 × 0.07)] = log(14.3) = 2.66
  
  → WordPiece merges (cat, sat) 먼저 — semantic association 강함
```

→ WordPiece 가 functional pair (*the of*) 보다 semantic compound (*cat sat*) 우선.

### `##prefix` notation

BERT 의 WordPiece tokenization:
- *"unhappiness"* → `[un, ##happi, ##ness]`
- `##` 가 *"이 token 은 이전 token 에 이어진다"* 표시
- → detokenize 시 word boundary 복원

비교 — BPE 의 `</w>` (Sennrich) 또는 `Ġ` (HF):
- 같은 목적, 다른 표기
- WordPiece: continuation 표시
- BPE: word 끝 또는 시작 표시

---

## ✏️ 엄밀한 정의

### 정의 3.1 — WordPiece Algorithm

**Input**: corpus $\mathcal{D}$, target vocab size $T$.

**Init**:
1. Tokenize $\mathcal{D}$ to words
2. Init vocab: characters + `[UNK]`, etc.
3. Word representation: char split

**Loop until $|V| = T$**:

1. **Compute scores** for all candidate pairs $(a, b)$:
$$
\text{score}(a, b) = \frac{c(ab)}{c(a) \cdot c(b)}
$$

(corpus counts.)

2. **Best pair**:
$$
(a^*, b^*) = \arg\max_{(a, b)} \text{score}(a, b)
$$

3. **Merge**: $V \leftarrow V \cup \{ab\}$, words update.

**Output**: vocab $V$, merge list (또는 vocab only — inference 시 maximum-matching).

### 정의 3.2 — Likelihood Gain Derivation

unigram LM corpus log-likelihood:
$$
\log P(\mathcal{D}) = \sum_t c(t) \log P(t) = \sum_t c(t) \log \frac{c(t)}{N}
$$

merge $(a, b)$ 의 영향: $c(a), c(b) \to c(a) - c(ab), c(b) - c(ab)$, 새 token $ab$ 의 $c(ab)$.

$\Delta \log P$ 의 first-order approximation 이 PMI 형태 (정리 3.2 에서 자세히).

### 정의 3.3 — Score Function 의 Variant

원래 식 $c(ab) / (c(a) c(b))$ 의 대안 forms:

**Normalized**:
$$
\text{score} = \frac{P(ab)}{P(a) P(b)}
$$
(PMI 의 exponential.)

**Log-PMI**:
$$
\text{score} = \log \frac{P(ab)}{P(a) P(b)} = \mathrm{PMI}(a, b)
$$

세 form 모두 monotonic 하므로 ranking 은 동일.

### 정의 3.4 — Inference (Maximum Matching)

새 word $w$ 의 tokenization:

**Greedy longest match**:
1. Find longest prefix of $w$ in vocab → first token
2. 나머지 string 을 `##prefix` 로 표시
3. 반복

예: *"unaffable"*, vocab = `{un, aff, ##able, ##aff, a, b, ...}`:
- "unaffable" → "un" (longest match) + "##affable"
- "affable" → "##aff" + "##able"
- → `[un, ##aff, ##able]`

(BPE 의 ordered merges 와 다른 mechanism — WordPiece 는 vocab 만 저장.)

### 정의 3.5 — `##prefix` Notation

word 의 비-첫 subword 에 `##` prefix:
- *"playing"* → `[play, ##ing]`
- *"unhappiness"* → `[un, ##happi, ##ness]`

**역할**:
- Detokenize: `##` 가 있으면 prev token 에 attach (no space)
- 첫 token (no `##`): word 시작
- → reversible tokenization

---

## 🔬 정리와 증명

### 정리 3.1 (WordPiece Score = PMI)

$$
\text{score}_{\text{WP}}(a, b) = \frac{c(ab)}{c(a) c(b)} = \frac{P(ab) / N}{P(a) \cdot P(b) / N} \cdot N = \frac{P(ab)}{P(a) P(b)} \cdot N
$$

$N$ 은 모든 pair 에 같으므로 ranking 무관:
$$
\arg\max_{(a, b)} \text{score}_{\text{WP}} = \arg\max_{(a, b)} \frac{P(ab)}{P(a) P(b)} = \arg\max_{(a, b)} \mathrm{PMI}(a, b)
$$

→ **WordPiece 의 merge criterion = PMI maximization** $\square$.

### 정리 3.2 (Likelihood Gain ∝ PMI)

unigram LM 의 log-likelihood:
$$
\log P(\mathcal{D}) = \sum_t c(t) \log P(t)
$$

merge $(a, b) \to ab$:

**Before**:
- $c(a) \log P(a) + c(b) \log P(b)$

**After**:
- $(c(a) - c(ab)) \log P'(a) + (c(b) - c(ab)) \log P'(b) + c(ab) \log P'(ab)$

여기서 $P'$ 는 new probabilities. 단순화 (large corpus 에서 $P'(a) \approx P(a)$):

$$
\Delta \log P \approx c(ab) [\log P(ab) - \log P(a) - \log P(b)] = c(ab) \cdot \mathrm{PMI}(a, b)
$$

→ **maximizing $\Delta \log P$ ≡ maximizing $c(ab) \cdot \mathrm{PMI}(a, b)$** — count 와 PMI 의 product.

(WordPiece 의 정확한 score 는 $c(ab)/(c(a) c(b))$ — PMI 의 exponential, 비슷한 ranking 이지만 frequency factor 약간 다름.) $\square$

### 정리 3.3 (BPE vs WordPiece 의 Differential Ranking)

**Frequent functional pair** (the, of):
- $c(\text{the, of}) = 100$, $c(\text{the}) = 10000, c(\text{of}) = 5000$
- BPE: count 100 — high
- WordPiece: $100 / (10000 \cdot 5000) = 2 \cdot 10^{-6}$ — low

**Semantic compound** (San, Francisco):
- $c(\text{San, Francisco}) = 50$, $c(\text{San}) = 60, c(\text{Francisco}) = 55$
- BPE: count 50 — lower
- WordPiece: $50 / (60 \cdot 55) = 0.015$ — high

→ **WordPiece 가 strong association (high PMI) 을 우선** — semantic 의미 있는 merge.

### 정리 3.4 (Inference 의 Greedy Optimality)

WordPiece 의 maximum matching inference 가 **deterministic** 이지만 **globally optimal 보장 X**.

**Counterexample**: vocab = `{a, ab, b, c, abc}`, input = `"abc"`.

Maximum matching greedy:
- Longest prefix in vocab: `abc` (whole word) → `[abc]` (1 token)
- Optimal — single token.

다른 vocab = `{a, ab, b, c}` (no `abc`):
- Longest prefix: `ab` → `[ab, ##c]` (2 tokens)
- Alternative: `[a, ##b, ##c]` (3 tokens) — suboptimal
- → greedy 가 옳은 답.

**일반화**: maximum matching 이 **token count 최소화** 에는 optimal, **likelihood maximize** 에는 부분적 (다른 segmentation 가능).

---

## 💻 Python 구현 검증

### 실험 1 — WordPiece 의 score 계산 비교

```python
from collections import Counter, defaultdict

def get_pair_scores(vocab):
    """vocab: dict[word, freq] with char split (' ' separated)."""
    pair_count = defaultdict(int)
    char_count = defaultdict(int)
    
    for word, freq in vocab.items():
        symbols = word.split()
        for s in symbols:
            char_count[s] += freq
        for i in range(len(symbols) - 1):
            pair_count[(symbols[i], symbols[i+1])] += freq
    
    return pair_count, char_count

def bpe_score(pair, pair_count, char_count):
    """BPE: just count."""
    return pair_count[pair]

def wordpiece_score(pair, pair_count, char_count):
    """WordPiece: PMI-style."""
    a, b = pair
    if char_count[a] == 0 or char_count[b] == 0: return 0
    return pair_count[pair] / (char_count[a] * char_count[b])

# Toy example
corpus = "the of the of the of the cat sat cat sat cat sat the dog ran the dog ran"
vocab = Counter(corpus.split())
vocab = {' '.join(list(w)) + ' </w>': c for w, c in vocab.items()}

pair_count, char_count = get_pair_scores(vocab)

# 비교 top pairs
print('Top 5 by BPE (frequency):')
for pair, _ in sorted(pair_count.items(), key=lambda x: -x[1])[:5]:
    print(f'  {pair}: count = {pair_count[pair]}, '
          f'WP score = {wordpiece_score(pair, pair_count, char_count):.4e}')

print('\nTop 5 by WordPiece (PMI-style):')
top_wp = sorted(pair_count.keys(), key=lambda p: -wordpiece_score(p, pair_count, char_count))
for pair in top_wp[:5]:
    print(f'  {pair}: WP = {wordpiece_score(pair, pair_count, char_count):.4e}, '
          f'count = {pair_count[pair]}')
```

### 실험 2 — WordPiece 학습

```python
def train_wordpiece(corpus, num_merges=50):
    """간단한 WordPiece 학습."""
    # Init
    vocab = Counter()
    for sent in corpus:
        for word in sent.split():
            vocab[' '.join(list(word))] += 1
    
    merges = []
    for it in range(num_merges):
        pair_count, char_count = get_pair_scores(vocab)
        if not pair_count: break
        
        # WordPiece score: c(ab) / (c(a) * c(b))
        scores = {p: pair_count[p] / max(char_count[p[0]] * char_count[p[1]], 1)
                  for p in pair_count}
        best = max(scores, key=scores.get)
        merges.append(best)
        
        # Merge
        new_vocab = {}
        a, b = best
        merged = a + b
        for word, freq in vocab.items():
            new_word = word.replace(f'{a} {b}', merged)
            new_vocab[new_word] = freq
        vocab = new_vocab
        
        if it < 5 or it % 10 == 0:
            print(f'Merge {it+1:3d}: {best} (score = {scores[best]:.4e})')
    
    return merges, vocab

# Brown corpus subset
import nltk
nltk.download('brown', quiet=True)
from nltk.corpus import brown

sentences = [' '.join(w.lower() for w in s if w.isalpha())
             for s in brown.sents()[:500]]

merges, vocab = train_wordpiece(sentences, num_merges=100)
```

### 실험 3 — Maximum Matching Inference

```python
def wordpiece_tokenize(word, vocab_set):
    """Greedy longest match."""
    tokens = []
    is_first = True
    while word:
        # Find longest prefix in vocab
        for end in range(len(word), 0, -1):
            candidate = word[:end] if is_first else '##' + word[:end]
            if candidate in vocab_set:
                tokens.append(candidate)
                word = word[end:]
                is_first = False
                break
        else:
            # No match — fall back to UNK
            tokens.append('[UNK]')
            break
    return tokens

# (실험은 vocab_set 가 정확한 형식이어야 — 구현 단순화 생략)
```

### 실험 4 — BPE vs WordPiece 의 학습 결과 비교

```python
# Same corpus, both algorithms
# (위의 train_bpe 와 train_wordpiece 사용)

# Test on common compounds vs functional pairs
test_pairs = [('san', 'francisco'), ('the', 'of'), ('new', 'york'),
              ('and', 'the'), ('cat', 'dog')]

for a, b in test_pairs:
    pc = pair_count.get((a, b), 0)
    if char_count.get(a, 0) > 0 and char_count.get(b, 0) > 0:
        wp = pc / (char_count[a] * char_count[b])
        print(f'({a}, {b}): BPE count = {pc:>3}, WordPiece score = {wp:.4e}')
```

---

## 🔗 실전 활용

### 1. BERT 와 변형들 (Devlin 2019)

- **BERT-base**: WordPiece 30,522 vocab
- **BERT-multilingual**: WordPiece 110k vocab (100+ 언어)
- **ELECTRA, ALBERT, DistilBERT**: 같은 WordPiece tokenizer

### 2. T5 (영어 version)

T5-small/base/large: WordPiece 32k. 단 multilingual mT5 는 SentencePiece (Ch5-05).

### 3. Hugging Face `tokenizers`

```python
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.trainers import WordPieceTrainer

tokenizer = Tokenizer(WordPiece(unk_token="[UNK]"))
trainer = WordPieceTrainer(vocab_size=32000, special_tokens=["[UNK]", "[CLS]", "[SEP]"])
tokenizer.train_from_iterator(corpus, trainer)
```

### 4. WordPiece vs BPE 의 선택

- **Pretrained model 호환**: tokenizer 는 model 과 함께 (BERT → WordPiece, GPT → BPE)
- **From scratch 학습**: WordPiece 가 PMI-based 로 약간 의미적이지만 차이 작음
- **Production**: tokenizers library 의 어느 backend 도 production-ready

### 5. CJK 의 WordPiece

Schuster & Nakajima 2012 의 원래 motivation: Japanese / Korean voice search.
한국어 BERT (KoBERT, KR-BERT) 가 WordPiece 사용. SentencePiece 와 큰 차이 없음.

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Greedy maximum matching | globally optimal X (그러나 실전 충분) |
| Pre-tokenization (whitespace) | CJK 어려움 — SentencePiece 가 byte-level |
| Vocab-only (no merges list) | learning 시 merge 순서 정보 손실 |
| `##prefix` overhead | 메모리 약간 증가 |
| Static vocab | corpus 변경 시 재학습 |
| Frequency 와 PMI 의 hybrid | pure PMI 또는 pure count 보다 약간 hybrid |

---

## 📌 핵심 정리

| 측면 | BPE | WordPiece |
|------|-----|-----------|
| Merge criterion | $c(ab)$ — frequency | $c(ab) / (c(a) c(b))$ — PMI |
| Notation | `</w>`, `Ġ`, etc. | `##prefix` |
| Inference | Apply merges in order | Greedy longest match |
| Storage | Vocab + merge list | Vocab only |
| 채택 | GPT-2/3/4, RoBERTa, BART | BERT, ELECTRA, T5 (영어) |
| Functional pair | 우선 (frequent) | 회피 (low PMI) |
| Semantic compound | 일반 priority | 우선 (high PMI) |

**핵심 식**: $\arg\max_{(a, b)} \dfrac{c(ab)}{c(a) c(b)} \equiv \arg\max \mathrm{PMI}(a, b)$.

---

## 🤔 생각해볼 문제

**문제 1** (기초): WordPiece 의 score $c(ab) / (c(a) c(b))$ 가 PMI 와 동등 ranking 인 이유를 정확히 설명하라. PMI = $\log[P(ab) / (P(a) P(b))]$ 인데 score 식에 log 가 없는데도?

<details>
<summary>해설</summary>

**Score**:
$$
\text{score}(a, b) = \frac{c(ab)}{c(a) c(b)}
$$

**PMI**:
$$
\mathrm{PMI}(a, b) = \log \frac{P(ab)}{P(a) P(b)} = \log \frac{c(ab) / N}{(c(a)/N) \cdot (c(b)/N)} = \log \frac{c(ab) \cdot N}{c(a) c(b)}
$$

→ 두 식은:
$$
\mathrm{PMI}(a, b) = \log[\text{score}(a, b) \cdot N]
$$

**Ranking equivalence**:

$\log$ 와 multiplication by constant $N$ 은 monotonic — order preserving:
$$
\arg\max_{(a, b)} \text{score} = \arg\max_{(a, b)} \log(\text{score} \cdot N) = \arg\max_{(a, b)} \mathrm{PMI}
$$

→ **세 형태가 모두 같은 best pair 선택**.

**직관**:
- $\text{score} = c(ab) / (c(a) c(b))$ 가 큼 ↔ co-occurrence 가 individual frequency 의 product 보다 큼
- 이는 정확히 *"independence 대비 association strong"* 의 정의
- → PMI 의 raw form

**왜 log 안 쓰나?**:

- Computational efficiency: division 이 log 보다 빠름
- Numerical stability: 작은 score 에서 log 가 -∞ 위험
- Equivalent ranking — log 의 monotonic preservation
- → engineering choice

**실용적 차이**:

만약 score 의 magnitude 가 중요하면 (e.g., threshold 설정), log 형태가 더 직관적:
- PMI = 1 → 약 2.7x more frequent than independent
- PMI = 5 → 약 150x more frequent
- raw score 의 magnitude 는 corpus size 에 의존

**결론**:

- WordPiece score 와 PMI 가 **mathematically equivalent ranking**
- Implementation 의 simplicity 차이만
- 두 framework 모두 *"frequent functional pair 회피, semantic compound 우선"* 의 같은 효과

</details>

**문제 2** (심화): WordPiece 가 BERT, BPE 가 GPT 의 표준이 된 이유 — algorithmic difference 가 model 의 성능에 영향을 미치는가, 아니면 단순 historical accident?

<details>
<summary>해설</summary>

**Historical timeline**:
- 2012: Schuster & Nakajima — WordPiece for voice search
- 2016: Sennrich — BPE for NMT
- 2018: Devlin (Google) — BERT chose WordPiece (Google 의 internal preference)
- 2019: GPT-2 (OpenAI) — chose byte-level BPE
- 2020+: 두 contrast 가 *"BERT family vs GPT family"* 의 cultural marker

**Algorithmic 차이의 영향**:

**(1) Tokenization quality**:
- WordPiece: PMI-based, semantic compound 우선
- BPE: frequency-based, functional pair 우선
- Empirical: differences are **marginal** (Bostrom & Durrett 2020)

**(2) Vocab efficiency**:
- 같은 vocab size 에서 평균 tokens per word 거의 동일
- WordPiece 가 morphologically interpretable subword 약간 더 많음

**(3) Inference speed**:
- WordPiece: greedy longest match — O(N · max_len) per word
- BPE: apply merges — O(N · #merges) per word
- 둘 다 fast, negligible difference

**(4) Multilingual support**:
- WordPiece: pre-tokenization (whitespace) 의존 → CJK 약함
- BPE: byte-level (GPT-2) 가 CJK 더 자연
- → byte-level BPE 가 universal 에 우위

**Model 의 final 성능 영향**:

- Same model architecture, 다른 tokenizer → 비슷한 quality
- Bostrom & Durrett 2020: WordPiece vs BPE 의 BLEU/perplexity 차이 < 1%
- 결정적 영향: corpus quality, model size, training duration

**결론**: **historical accident** 의 측면이 큼.

**왜 culture 가 형성?**:

1. **Compatibility**: BERT 의 weights 사용하려면 WordPiece tokenizer 필요
2. **Ecosystem**: HF library 가 두 family 모두 지원하지만 default 가 다름
3. **Branding**: *"BERT-style"* vs *"GPT-style"* 의 implicit association

**Modern era 의 합류**:

- **LLaMA** (Meta): SentencePiece (BPE backend) — Google 의 BERT 와 OpenAI 의 GPT 사이
- **Claude**: 자체 tokenizer (BPE-style)
- **Gemini**: SentencePiece
- → 새 model 들이 더 universal tokenizer 채택

**Practical recommendation**:

- Pretrained model 사용: model 과 함께 제공된 tokenizer 사용 (호환성)
- From scratch: SentencePiece (Ch5-05) 권장 — multilingual + 둘 다 backend
- Specialized domain: BPE 또는 WordPiece, corpus 에 따라 grid search

**결론**:

- Algorithm 차이 < model architecture / corpus / scale 차이
- *"Right tokenizer for right model"* 의 ecosystem coupling 이 더 중요
- WordPiece vs BPE 의 *"war"* 는 modern era 에 점진적 deprecation
- SentencePiece 와 byte-level 이 future direction

</details>

**문제 3** (논문 비평): Schuster & Nakajima 2012 의 WordPiece 가 *"Japanese/Korean voice search"* 의 motivation 으로 시작. 그러나 BERT 영어에서 채택. CJK 의 specific 한 challenges 가 영어 BERT 에 어떻게 transferred 되었는가?

<details>
<summary>해설</summary>

**Schuster & Nakajima 2012 의 motivation**:

- Japanese / Korean: agglutinative + no spaces (Japanese), agglutinative + spaces (Korean)
- Voice recognition: speech-to-text 에서 word boundary 모호
- → fixed vocab 의 OOV 가 critical
- WordPiece: subword 로 OOV 회피

**Specific CJK challenges**:

1. **No / ambiguous whitespace**: Japanese 는 space 없음, Korean 의 띄어쓰기 의 variation
2. **Morphological richness**: agglutination 이 word vocab 폭발
3. **Mixed script**: Hiragana/Katakana/Kanji + 영문/숫자
4. **Compound words**: long compound 의 분해 필요

**WordPiece 의 적용**:
- Char-level init → 모든 script 처리
- PMI-based merge → semantic compound 우선
- → CJK 에 잘 적합

**BERT 의 영어 채택 (Devlin 2019)**:

Google 의 internal experience (Schuster 등) → BERT 도 WordPiece 자연스러운 선택. 그러나 영어 의 challenges 는 다름:

- 영어: clear whitespace, 비교적 적은 morphology
- WordPiece 의 PMI motivation 은 CJK 만큼 critical 하지 않음

**그렇다면 BPE 도 OK 였을까?**

Bostrom & Durrett 2020: BERT-base 를 BPE 로 재학습:
- GLUE 점수 거의 동등 (within noise)
- 일부 task 에서 BPE 약간 우위
- → algorithm 차이가 영어에서 marginal

**결론**: Google internal 의 WordPiece 친숙함 + ecosystem inertia 가 BERT 의 선택 이유.

**그러나 WordPiece 의 lasting influence**:

1. **`##prefix` notation**: detokenization 의 standard pattern
2. **PMI-based tokenization**: 다른 algorithms (Unigram LM, Ch5-04) 도 likelihood 기반 — WordPiece 의 inheritance
3. **Subword regularization**: BPE-Dropout 등이 WordPiece 의 다양한 segmentation 을 inheritance

**Modern era 의 unification**:

- Hugging Face: BPE, WordPiece, Unigram, SentencePiece 의 unified API
- 사용자가 algorithm 선택 — 거의 transparent
- → algorithm war 의 obsolescence

**Lessons**:

1. **Origins matter less than scale**: tokenizer algorithm 의 origin (CJK vs NMT) 보다 modern adoption 이 표준 결정
2. **Empirical equivalence**: 비슷한 motivation 의 algorithms 가 large-scale 에서 비슷한 quality
3. **Community gravity**: 한 model family 의 tokenizer 채택이 ecosystem standard 형성

**Future direction**:

- Universal tokenizer (SentencePiece 의 multilingual evolution)
- Byte-level for true language-agnostic
- Adaptive tokenization (learning during pretraining)

→ WordPiece 와 BPE 의 distinction 이 점진적으로 historical curiosity 로.

</details>

---

<div align="center">

[◀ 이전](./02-byte-pair-encoding.md) | [📚 README](../README.md) | [다음 ▶](./04-unigram-lm.md)

</div>
