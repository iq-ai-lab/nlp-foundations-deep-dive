# 01. FastText (Bojanowski 2017)

## 🎯 핵심 질문

- FastText 의 **subword decomposition** $\vec{w} = \sum_{g \in G_w} \vec{g}$ 가 어떻게 OOV 와 형태소 풍부 언어 문제를 동시에 해결하는가?
- char n-gram (n = 3 ~ 6) 의 선택 — 왜 이 range 가 sweet spot 인가?
- Skip-gram 위에 subword 를 추가한 architecture — 학습 objective 와 inference 의 차이?
- *"hash bucketing"* — vocabulary 크기 폭발 방지의 engineering trick?
- FastText 가 BPE/WordPiece (Ch5) 와 다른 의미의 *"subword"* — char n-gram vs learned subword 의 비교?

---

## 🔍 왜 FastText 가 Word2Vec 의 후속 evolution 인가

**Word2Vec (Ch3)** 의 한계:
1. **OOV 처리 안 됨**: 학습 시 못 본 단어 = `<UNK>`, 정보 0
2. **Morphology 무시**: *write, writer, writing, written, writes* 가 모두 별도 word — 형태소 정보 잃음
3. **Rare word 의 quality 낮음**: 통계 부족

**Bojanowski et al. 2017** *"Enriching Word Vectors with Subword Information"*:

> *"단어를 char n-gram 의 합으로 표현 — OOV, morphology, rare word 동시 해결"*

**핵심 idea**:
$$
\vec{w} = \sum_{g \in G_w} \vec{g}
$$

여기서 $G_w$ 는 word $w$ 의 char n-gram 집합 (+ whole word).

**예** *"where"*, $n = 3 \sim 5$:
- 3-grams: `<wh, whe, her, ere, re>`
- 4-grams: `<whe, wher, here, ere>`
- 5-grams: `<wher, where, here>`
- whole word: `<where>`

→ all subwords 의 vector 합이 *"where"* 의 vector.

**장점**:
- ✅ **OOV**: 새 word 도 char n-grams 로 분해 → vector 가능
- ✅ **Morphology**: *write* 와 *writer* 가 공통 char n-grams (`writ`, `wri`, ...) → 비슷한 vector
- ✅ **Rare word**: subword 의 통계가 word 의 통계보다 풍부

이 문서는 FastText 의 architecture, training, inference 를 다룹니다. Ch6-02 의 morphology-rich language 분석, Ch6-03 의 classification, Ch6-04 의 char-CNN/ELMo bridge 의 출발점.

---

## 📐 수학적 선행 조건

- [Ch3 Word2Vec](../ch3-word2vec/01-skipgram-cbow.md) — Skip-gram 의 base architecture
- [Ch3-04 Negative Sampling](../ch3-word2vec/04-negative-sampling.md) — FastText 의 학습 loss
- [Ch5-01 OOV](../ch5-subword-tokenization/01-oov-and-tokenization.md) — character-level 처리
- (선택) **Linguistics**: morphology, agglutination

---

## 📖 직관적 이해

### Word vs Char n-gram

**Word-level (Word2Vec)**:
- *"writer"* → `[writer]` (single token)
- *"writers"* → `[writers]` — 다른 token, 별도 학습
- → 두 word 의 vector 가 *"동시에 비슷"* 학습되어야 — 통계 의존

**FastText**:
- *"writer"* → `<wri, writ, rite, iter, ter>` + `<writer>`
- *"writers"* → `<wri, writ, rite, iter, ters, ers>` + `<writers>`
- → **공통 char n-grams** (`wri, writ, rite`) 이 자동으로 비슷한 vector
- → morphological similarity 가 자동 학습

### 그림: Subword 의 sharing

```
"write" 의 char n-grams (n=3,4):
  <wr, wri, rit, ite, te>, <wri, writ, rite, ite>

"writer" 의 char n-grams:
  <wr, wri, rit, ite, ter, er>, <wri, writ, rite, iter>

"writing" 의 char n-grams:
  <wr, wri, rit, iti, tin, ing>, <wri, writ, riti, itin, ting>

공통 subwords: <wr, wri, writ
              → 모든 *"write"* family 의 vector 가 비슷
              
→ Morphological structure 자동 학습
```

### OOV 처리

새 word *"unprecedentedness"*:
- char n-grams: `<un, unp, npr, ..., ess>` 등
- 학습된 subword vectors 의 합 → reasonable estimation
- → Word2Vec 은 `<UNK>` 였을 새 word 도 *"의미 있는"* vector

---

## ✏️ 엄밀한 정의

### 정의 1.1 — Char N-gram Set

word $w$ (양옆에 `<` 와 `>` 추가, boundary marker) 의 char n-grams ($n = n_{\min}$ to $n_{\max}$):
$$
G_w = \{g : g \text{ is contiguous substring of length } n_{\min} \leq |g| \leq n_{\max} \text{ in } w\} \cup \{w\}
$$

예: *"where"* with `<>` → `<where>`. n = 3 to 6:
- 3-grams: `<wh, whe, her, ere, re>`
- ...
- whole word: `<where>` (마지막 `<>` 인 것이 distinguish)

**Boundary marker `<>`**: prefix/suffix 와 internal 을 구별 (*"er"* in *"better"* vs *"er"* at end of *"writer"*).

### 정의 1.2 — Word Vector 의 Subword Sum

$$
\boxed{\vec{w} = \sum_{g \in G_w} \vec{g}}
$$

각 $\vec{g} \in \mathbb{R}^d$ 가 char n-gram 의 embedding.

### 정의 1.3 — FastText Architecture (Skip-gram + Subword)

**Word2Vec Skip-gram** 과 same structure, 차이는 input embedding:

**Per-pair score**:
$$
s(w, c) = \vec{w} \cdot \vec{c}' = \left(\sum_{g \in G_w} \vec{g}\right)^{\top} \vec{c}'
$$

여기서 $\vec{c}'$ 는 context word 의 output embedding (Word2Vec 와 동일).

**Loss (Negative Sampling, Ch3-04)**:
$$
\ell(w, c) = -\log \sigma(s(w, c)) - \sum_{i=1}^k \mathbb{E}_{c_i \sim P_n}[\log \sigma(-s(w, c_i))]
$$

→ training 은 Word2Vec NS 와 동일, gradient 가 모든 subword $\vec{g} \in G_w$ 에 분배.

### 정의 1.4 — Hash Bucketing

char n-grams 의 vocab 폭발 방지:
- 모든 n-grams 의 unique 수가 $10^7$ 이상 가능
- → hash function $h: \text{n-gram} \to \{0, 1, \ldots, B-1\}$, $B \approx 2 \cdot 10^6$
- 같은 hash bucket 에 매핑된 n-grams 가 **share embedding**

**Trade-off**:
- Memory ↓ ($B \cdot d$ embedding parameters)
- Quality ↓ (collision noise)
- → Bojanowski 2017: $B = 2M$ 으로 quality 거의 보존, memory 적당

### 정의 1.5 — Inference (OOV 포함)

새 word $w$:
1. char n-grams $G_w$ 계산
2. 각 n-gram 의 embedding (hash 통해) lookup
3. 합 → $\vec{w}$
4. 학습 안 된 n-gram 은 random embedding (또는 hash collision 의 영향)

→ 모든 word 가 vector 가능 (true OOV-free).

---

## 🔬 정리와 증명

### 정리 1.1 (FastText 의 Morphological Sharing)

두 word $w_1, w_2$ 가 char n-grams $G_{w_1} \cap G_{w_2} \neq \emptyset$:

$$
\vec{w_1} - \vec{w_2} = \sum_{g \in G_{w_1} \setminus G_{w_2}} \vec{g} - \sum_{g \in G_{w_2} \setminus G_{w_1}} \vec{g}
$$

→ vector difference 가 **non-shared n-grams** 만으로 결정. 공통 부분은 cancel.

**Cosine similarity**:
$$
\cos(\vec{w_1}, \vec{w_2}) = \frac{\sum_{g \in G_{w_1} \cap G_{w_2}} \lVert \vec{g} \rVert^2 + \text{cross-terms}}{\lVert \vec{w_1} \rVert \lVert \vec{w_2} \rVert}
$$

→ **shared subwords 가 클수록 similarity 높음** — morphological cousin 의 자연스러운 grouping.

### 정리 1.2 (Hash Collision 의 영향)

$|G_w|$ unique n-grams, $B$ hash buckets. expected collision rate:
$$
\Pr(\text{collision in } G_w) \approx \frac{|G_w|^2}{2B}
$$

(birthday paradox.)

$|G_w| = 100$, $B = 2 \cdot 10^6$ → collision rate ≈ 0.0025 → 매우 낮음.

→ Hash bucketing 이 quality 손실 거의 없이 memory 절약.

### 정리 1.3 (OOV Coverage)

word $w_{\text{OOV}}$ 가 학습 vocab 에 없어도:
- char n-grams $G_{w_{\text{OOV}}}$ 의 일부 또는 전부가 학습되었을 가능성 큼
- → FastText vector 가 의미 있는 estimation

**Bojanowski 2017 의 실험**: OOV word 의 cosine similarity 가 random embedding 보다 훨씬 우수.

### 정리 1.4 (Char N-gram Range 의 Trade-off)

$n_{\min}, n_{\max}$ 의 영향:

- $n = 1$ (unigram char): 너무 generic, 의미 신호 없음
- $n = 2$ (bigram): 약간의 신호
- $n = 3 \sim 6$ (Bojanowski default): morphology 의 sweet spot
- $n > 6$: word-level 에 가까움, OOV 효과 감소

→ $3 \sim 6$ 이 morpheme size 와 비슷 → linguistic intuition 과 일치.

---

## 💻 Python 구현 검증

### 실험 1 — Char n-gram 추출

```python
def get_char_ngrams(word, n_min=3, n_max=6):
    """word + boundary markers + char n-grams + whole word."""
    word_with_bounds = '<' + word + '>'
    ngrams = set()
    for n in range(n_min, n_max + 1):
        for i in range(len(word_with_bounds) - n + 1):
            ngrams.add(word_with_bounds[i:i+n])
    ngrams.add('<' + word + '>')   # whole word marker
    return ngrams

for word in ['where', 'writer', 'writing', 'unprecedented']:
    ngrams = get_char_ngrams(word, 3, 5)
    print(f'{word} ({len(ngrams)} n-grams):')
    print(f'  {sorted(ngrams)[:10]}...')
```

### 실험 2 — FastText embedding 의 morphology

```python
import numpy as np
import torch
import torch.nn as nn

class FastText(nn.Module):
    def __init__(self, num_buckets, d):
        super().__init__()
        self.subword_emb = nn.Embedding(num_buckets, d)
        self.context_emb = nn.Embedding(num_buckets, d)  # 단순화
    
    def hash_ngram(self, ngram, B):
        return hash(ngram) % B
    
    def word_vector(self, word, B, n_min=3, n_max=6):
        ngrams = get_char_ngrams(word, n_min, n_max)
        ngram_ids = [self.hash_ngram(g, B) for g in ngrams]
        embs = self.subword_emb(torch.tensor(ngram_ids))
        return embs.sum(dim=0)

# Toy 학습 (skip 학습 자체, 임의 embedding 사용)
torch.manual_seed(0)
B = 10000
d = 100
model = FastText(num_buckets=B, d=d)

# Test: morphological cousins
words = ['write', 'writer', 'writing', 'written', 'writes', 'unrelated']
vectors = {w: model.word_vector(w, B).detach().numpy() for w in words}

print('Cosine similarity matrix:')
def cos_sim(v1, v2):
    return v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10)

print(f'{"":12s}', end='')
for w in words: print(f'{w:>12s}', end='')
print()
for w1 in words:
    print(f'{w1:12s}', end='')
    for w2 in words:
        print(f'{cos_sim(vectors[w1], vectors[w2]):>12.3f}', end='')
    print()

# 학습 안 한 random init 에서도 morphological cousins 가 비슷한 vector
# (subword overlap 때문에)
```

### 실험 3 — gensim FastText 사용

```python
from gensim.models import FastText

# 가상 corpus
sentences = [
    ['the', 'cat', 'sits', 'on', 'mat'],
    ['the', 'dog', 'runs', 'fast'],
    ['cats', 'and', 'dogs', 'are', 'pets'],
    ['running', 'jumping', 'walking', 'sitting'],
] * 100   # repeat for stable training

model = FastText(sentences, vector_size=100, window=5, min_count=1,
                 sg=1, negative=5, min_n=3, max_n=6,
                 epochs=10, workers=2)

# Word vectors
for w in ['cat', 'cats', 'dog', 'dogs', 'running', 'walks']:
    if w in model.wv.key_to_index:
        v = model.wv[w]
    else:
        # OOV — FastText 가 char n-gram 의 합으로 vector 생성
        v = model.wv[w]   # FastText 의 special: OOV 도 처리
    print(f'{w:>10s}: vector norm = {np.linalg.norm(v):.3f}')

# OOV test
for w in ['walking', 'walked', 'sleeping']:   # may not be in training
    if w in model.wv:
        sims = model.wv.most_similar(w, topn=3)
        print(f'\n{w} (OOV?) similar: {sims}')
```

### 실험 4 — Hash bucketing 의 collision 분석

```python
from collections import Counter

def collision_analysis(words, B, n_min=3, n_max=6):
    all_ngrams = set()
    for w in words:
        all_ngrams.update(get_char_ngrams(w, n_min, n_max))
    
    bucket_counts = Counter()
    for ng in all_ngrams:
        bucket_counts[hash(ng) % B] += 1
    
    n_collisions = sum(c - 1 for c in bucket_counts.values() if c > 1)
    print(f'Unique n-grams: {len(all_ngrams):,}')
    print(f'Buckets used: {len(bucket_counts):,} / {B:,}')
    print(f'Collisions (n-grams sharing bucket): {n_collisions:,}')
    print(f'Collision rate: {n_collisions / len(all_ngrams):.2%}')

# 가상 vocab
sample_words = ['the', 'a', 'cat', 'dog', 'run', 'walk', 'write', 'writer',
                'writing', 'unprecedented', 'globalization'] * 100
for B in [1000, 10000, 100000, 2000000]:
    print(f'\nB = {B:,}:')
    collision_analysis(sample_words, B)
```

---

## 🔗 실전 활용

### 1. Pretrained FastText vectors

Facebook AI Research 의 release:
- `crawl-300d-2M.vec` (Common Crawl 600B tokens, 2M words, 300d)
- 다언어: `cc.{ko,en,zh,...}.300.vec` (157 언어)
- → CSV format, 직접 사용 가능

### 2. gensim 사용

```python
from gensim.models import FastText
model = FastText(sentences, vector_size=300, window=5,
                 min_n=3, max_n=6, sg=1, negative=5)

# OOV handling 자동
print(model.wv['previously_unseen_word'])
```

### 3. Morphologically Rich Languages

한국어, 터키어, 핀란드어 등에서 Word2Vec 보다 우수 (Ch6-02 자세히).

### 4. Domain-specific OOV

biomedical, legal corpus 의 specialized terms — char n-gram 으로 robust embedding.

### 5. Modern alternatives

- BPE / SentencePiece (Ch5): learned subwords, more efficient
- BERT, GPT 의 contextual embedding 이 FastText 의 후속

→ FastText 는 production 에서 점진적 deprecation, 그러나 educational 가치 유지.

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Char n-gram 이 morphology 의 좋은 proxy | 일부 언어 (logographic Chinese) 에서 weaker |
| Sum aggregation | weighted sum, attention 등 alternatives |
| Hash collision 의 noise | $B$ 키우거나 explicit vocab |
| Learning 시 morphology aware X | NN 의 implicit learning 의존 |
| Static word vector | polysemy — contextual (BERT) |
| Pre-tokenization (whitespace) | SentencePiece 같은 universal X |

---

## 📌 핵심 정리

$$\boxed{\vec{w} = \sum_{g \in G_w} \vec{g}, \quad G_w = \{n\text{-grams of } w\} \cup \{w\}}$$

| 측면 | Word2Vec | **FastText** |
|------|----------|--------------|
| Input unit | Word | **Char n-gram (sum)** |
| OOV | `<UNK>` | **자동 처리** |
| Morphology | 무시 | **자동 capture** |
| Rare word | 약함 | **subword 통계로 강함** |
| Architecture | Same Skip-gram | Same + subword sum |
| Memory | $V \cdot d$ | $B \cdot d$ (with hash bucketing) |

---

## 🤔 생각해볼 문제

**문제 1** (기초): FastText 의 word vector 가 char n-gram 의 sum 인 이유 — average, max-pool, 또는 attention 대신 sum 의 trade-off?

<details>
<summary>해설</summary>

**Sum 의 단점과 장점**:

**장점**:
- **Computational simplicity**: addition 만, no learnable parameter
- **Backprop 단순**: gradient 가 모든 n-gram 에 동등 분배
- **No additional capacity**: model size 절약

**단점**:
- **Magnitude 의존**: 긴 word 가 더 많은 n-grams → 큰 norm
- **Position 무시**: prefix vs suffix 같은 위치 정보 손실
- **All n-grams equal weight**: rare informative n-gram 과 frequent n-gram 동등

**Alternatives 의 trade-off**:

**(1) Average**:
$$
\vec{w} = \frac{1}{|G_w|} \sum_g \vec{g}
$$
- 장: magnitude normalization
- 단: long word 의 unique signal 약화 (averaging dilution)

**(2) Max-pool**:
$$
\vec{w}_d = \max_g \vec{g}_d \quad \text{(per dimension)}
$$
- 장: dominant features 보존
- 단: information loss 큼, 약한 features 무시

**(3) Attention**:
$$
\vec{w} = \sum_g \alpha_g \vec{g}, \quad \alpha_g = \text{learned weights}
$$
- 장: most informative n-grams 강조
- 단: extra parameters, training complexity

**FastText 의 Sum 선택 이유**:

1. **Simplicity**: 학습 fast, memory efficient
2. **Empirical**: average 와 비슷한 quality (Bojanowski 2017 의 ablation)
3. **Backprop locality**: gradient 가 모든 subword 에 fairly 분배
4. **Compatibility with Skip-gram**: same training framework

**Modern 비교**:

- BERT (subword + position embedding): position 정보 명시적
- ELMo (char-CNN + bi-LSTM): n-gram 의 contextual 활용
- GPT (BPE + position): subword + position embedding

→ FastText 의 *"simple sum"* 이 effective baseline 이지만, 더 강력한 aggregation 이 modern 표준.

**Lessons**:

- Aggregation choice 가 representation quality 의 영향 모듈러
- Simple choice (sum) 이 large-scale 에서 충분히 좋은 경우 많음
- Engineering trade-off vs theoretical optimality

**FastText specific**:

- $\vec{w}$ 의 magnitude 가 $|G_w|$ 에 비례 → cosine 사용 시 normalize
- 일부 implementation 이 average 사용 (lossless, 의미 동일)

**결론**:

- Sum 은 **"good enough" simple choice**
- Production 에선 sum 또는 average 차이 negligible
- Modern era 에선 attention-based aggregation 으로 진화

</details>

**문제 2** (심화): FastText 의 hash bucketing ($B = 2M$) 이 collision 의 noise 가 quality 에 미치는 영향. 더 큰 $B$ 가 항상 좋은가, 아니면 trade-off?

<details>
<summary>해설</summary>

**Hash collision 의 noise**:

두 unrelated n-grams 가 같은 bucket → embedding share → 학습 시 confused signal.

**Empirical effect**:

Bojanowski 2017 의 ablation:
- $B = 100k$: noticeable quality 저하
- $B = 1M$: 작은 영향
- $B = 2M$ (default): negligible
- $B = 10M$: marginal improvement

→ **2M 이 sweet spot**.

**더 큰 $B$ 의 trade-off**:

**Pros**:
- ✅ Lower collision rate
- ✅ More distinctive embeddings

**Cons**:
- ❌ Memory: $B \cdot d \cdot 4$ bytes (e.g., 2M * 300 * 4 = 2.4GB)
- ❌ Slower indexing (cache misses)
- ❌ More parameters to learn — sample inefficient

**Specific cases**:

**Small corpus** (< 100M tokens):
- 작은 $B$ (500k) 충분 — limited unique n-grams
- Larger $B$ 의 marginal value 적음

**Large corpus** (> 1B tokens):
- $B = 2M$ default 적절
- Even larger 가능 (5M) for marginal gains

**Multilingual** (157 languages, FastText cc):
- $B = 2M$ 이 모든 언어 cover
- 일부 collision but acceptable

**Alternative: Explicit vocab**:

Hash bucketing 대신 explicit n-gram dictionary:
- 정확 (no collision)
- 그러나 dynamic OOV 처리 복잡

**Modern era 의 처리**:

**BPE/SentencePiece**:
- Hash 사용 X — explicit subword vocab
- $V = 32k \sim 250k$ 의 manageable size
- → no collision, but higher computational cost

**Subword vs Hash trade-off**:

- FastText (hash + char n-gram): fast, memory efficient, slight noise
- BPE (explicit subword): cleaner, more memory, more compute

**Modern direction**:

- Hash 기반 tokenization 거의 사라짐
- Explicit subword (BPE/SentencePiece) 가 표준
- FastText 의 hash bucketing 이 historical artifact

**FastText 의 사용 가치**:

- Quick prototyping (no SentencePiece training)
- Domain-specific OOV (specialized terms)
- Multilingual (157 languages pretrained)

**결론**:

- Hash bucketing $B = 2M$ 이 FastText 의 reasonable default
- 더 큰 $B$ 의 marginal gain
- Modern alternative (BPE) 가 cleaner solution
- FastText 의 design choice 가 *"engineering vs theoretical purity"* 의 example

**Lesson**:

- Approximate solutions (hash) 이 exact (explicit vocab) 만큼 좋은 경우 많음
- Memory ↔ quality trade-off 의 careful tuning
- Modern trend 가 explicit + larger memory (compute scaling)

</details>

**문제 3** (논문 비평): FastText 의 *"char n-gram"* 이 Mikolov 2013 의 word 와 BPE 의 learned subword 사이의 *"middle ground"*. Modern era 에서 BPE/SentencePiece 가 압도적으로 우세 — FastText 의 char n-gram 이 obsolete 인가, 아니면 specific niche 가 있는가?

<details>
<summary>해설</summary>

**FastText의 distinctive properties**:

1. **No training needed for tokenization**: char n-gram 은 fixed (n=3-6)
   - BPE: tokenizer 학습 필요
   - FastText: 즉시 사용

2. **OOV 의 자동 graceful handling**:
   - BPE: 새 word 도 subword 분해 가능, 그러나 학습 안 된 subword 의 random init
   - FastText: 학습된 char n-grams 의 합 → smooth degradation

3. **Morphological transparency**:
   - BPE 의 subwords 가 morpheme 과 일치 X (frequency-based)
   - FastText 의 char n-grams 이 character 단위 — morphology 의 raw signal

**Modern era 의 우열**:

**BPE/SentencePiece 우위**:
- LLM 시대의 dominant tokenization
- Learned subwords 가 더 efficient (fewer tokens per word)
- Production-grade tooling (HuggingFace, SentencePiece)

**FastText 의 잔존 niche**:

**(1) Specialized embedding tasks**:
- Document classification (Joulin 2017, Ch6-03)
- Quick prototyping
- → 작은 model, 빠른 학습

**(2) Multilingual baseline**:
- 157 언어 pretrained vectors (FastText cc)
- Low-resource language 에 useful
- BERT 등 contextual model 이 너무 heavy 일 때

**(3) Morphology research**:
- Char n-gram 의 morphology 학습 의 explicit
- BPE 는 implicit, less interpretable

**(4) Static embedding 의 specific use**:
- Information retrieval (BM25 + embedding hybrid)
- Word similarity 의 static metric
- Modern dense retrieval (DPR, ColBERT) 이 BERT 기반이지만 FastText 도 baseline

**Obsolescence 의 측면**:

- LLM era 의 dominant model 이 contextual
- Static embedding 자체가 점진적 deprecation
- BPE/SentencePiece 가 tokenization 의 표준

**그러나 lessons 의 lasting value**:

1. **OOV graceful handling**: BPE 도 같은 idea (different mechanism)
2. **Subword sharing for morphology**: BERT 의 WordPiece 도 비슷
3. **Sum/average aggregation**: GPT 의 final embedding 도 비슷

**FastText 의 현대적 위치**:

- Production: 거의 사라짐
- Education: distributional embedding 의 좋은 example
- Research baseline: 새 method 의 비교 baseline
- Specialized: low-resource, fast prototyping

**Recommendation**:

**Choose BPE/SentencePiece when**:
- LLM pretraining
- Production NLP pipeline
- Standard tasks (NER, QA, MT)
- Multilingual at scale

**Choose FastText when**:
- Quick prototyping (no tokenizer training)
- Document classification (Ch6-03 의 simple yet effective)
- Morphology-rich language 의 baseline
- Educational / research comparison

**Future direction**:

- Char-aware models (ByT5): char-level 부활
- Token-free LLMs: tokenizer 자체 우회
- → FastText 의 *"char-aware"* idea 의 inheritance

**결론**:

- FastText 의 char n-gram 이 **historically pivotal** — Word2Vec → BERT 의 bridge
- Modern era 에서 BPE/SentencePiece 가 우세
- 그러나 *"subword sharing for morphology"* 의 idea 가 modern model 에 inheritance
- FastText 자체는 specialized niche 와 educational role

**Lesson**:
- Algorithm 의 explicit form 이 deprecated 되어도 underlying ideas 가 inheritance
- ML 의 progress 가 *"better implementations of similar ideas"* 의 측면
- Historical context 의 understanding 이 modern design 의 informed choice

</details>

---

<div align="center">

[◀ 이전](../ch5-subword-tokenization/05-sentencepiece.md) | [📚 README](../README.md) | [다음 ▶](./02-morphology-rich-languages.md)

</div>
