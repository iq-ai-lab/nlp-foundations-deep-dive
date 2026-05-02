# 01. GloVe 의 동기 (Pennington 2014)

## 🎯 핵심 질문

- **LSA** (global matrix factorization) 와 **Word2Vec** (local context window) 의 두 흐름이 왜 *"통합 필요"* 한가 — 각각의 장단점은?
- GloVe 가 *"global statistics + local context"* 를 어떻게 결합하는가 — word-word co-occurrence matrix $X_{ij}$ 의 직접 분해?
- 왜 Pennington et al. 2014 가 *"ratio of co-occurrence probabilities $P_{ik}/P_{jk}$"* 를 출발점으로 삼았는가?
- LSA, Word2Vec, GloVe 의 representation 비교 — 같은 distributional 신호의 다른 추출?
- GloVe 가 modern era 에서 (BERT/GPT 등장 후) 어떤 위치를 차지하는가?

---

## 🔍 왜 GloVe 가 두 패러다임의 통합인가

2014 년 distributional embedding 의 두 진영:

**Count-based (LSA-style)**:
- corpus 의 **global** co-occurrence matrix → SVD
- 장점: 모든 통계 한 번에 활용, sample efficient
- 단점: SVD 의 $O(VD^2)$ — 대용량 corpus 에서 비현실적, *"vector arithmetic"* 약함

**Prediction-based (Word2Vec)**:
- **Local** context window 의 sliding prediction → SGD
- 장점: scalable, vector arithmetic (king - man + woman = queen) 강함
- 단점: 매 token 별 stochastic — global statistics 부분적 활용

**Pennington et al. 2014** *"GloVe: Global Vectors for Word Representation"*:
> *"Word-word co-occurrence matrix 를 명시적으로 만들고, ratio formulation 으로 vector arithmetic 까지 정당화하는 objective 로 분해"*

→ **두 진영의 lessons 통합**:
1. Global matrix (LSA 의 강점)
2. Vector arithmetic 자연스러운 objective (Word2Vec 의 강점)
3. Scalable training (SGD on matrix entries)

이 문서는 GloVe 의 **동기**, ratio formulation 의 직관, 그리고 후속 문서 (Ch4-02 의 한 줄 유도, Ch4-03 의 weighting, Ch4-04 의 vector arithmetic) 의 출발점을 다룹니다.

---

## 📐 수학적 선행 조건

- [Ch2-02 LSA · SVD](../ch2-distributional-semantics/02-lsa-svd.md) — global matrix factorization
- [Ch2-03 PMI](../ch2-distributional-semantics/03-pmi-ppmi.md) — co-occurrence statistics
- [Ch3-05 Implicit MF](../ch3-word2vec/05-implicit-mf.md) — Word2Vec = PMI factorization
- **Linear algebra**: matrix factorization, low-rank approximation
- (선택) **ML**: SGD, weighted least squares

---

## 📖 직관적 이해

### LSA 의 한계 vs Word2Vec 의 한계

**LSA (term-document matrix + SVD)**:
```
X (V × D)  →  SVD  →  W = U Σ^0.5
```
- Document-level context — 너무 coarse-grained
- Vector arithmetic 약함: *king - man + woman ≠ queen*
- 큰 corpus 에서 SVD 비싸다

**Word2Vec (sliding window + SGD)**:
```
(center, context) pairs → NN → W
```
- Local window context — fine-grained
- Vector arithmetic 강함
- 그러나 매 step 1 pair 만 — global statistics 활용 부족

### GloVe 의 idea: Word-Word Co-occurrence Matrix

GloVe 의 첫 단계:
```
1. corpus 전체 sliding window 로 word-word co-occurrence
   X_{ij} = "단어 i 와 j 가 함께 등장한 (가중) 횟수"
2. X 를 전체 한꺼번에 활용 (LSA 처럼) 
   하지만 **ratio formulation** 으로 분해 (Word2Vec 의 vector arithmetic 학습)
```

→ Global matrix + Vector arithmetic-friendly objective.

### Ratio Formulation 의 idea

**핵심 통찰** (Pennington 2014): 두 단어 *ice* 와 *steam* 의 의미 차이는 어떻게 표현되는가?

| Probe word $k$ | $P(k \mid \text{ice})$ | $P(k \mid \text{steam})$ | Ratio |
|----------------|------------------------|--------------------------|-------|
| solid | 1.9 × 10⁻⁴ | 2.2 × 10⁻⁵ | **8.9** (ice 와 더 관련) |
| gas | 6.6 × 10⁻⁵ | 7.8 × 10⁻⁴ | **0.085** (steam 과 더 관련) |
| water | 3.0 × 10⁻³ | 2.2 × 10⁻³ | **1.36** (둘 다 관련) |
| fashion | 1.7 × 10⁻⁵ | 1.8 × 10⁻⁵ | **0.96** (둘 다 무관) |

→ **Ratio $P_{ik}/P_{jk}$** 가 두 단어의 의미 차이를 잘 반영. *Probability* 자체보다 *ratio* 가 더 informative.

→ GloVe 의 objective: $w_i - w_j$ 의 dot product 가 $P_{ik}/P_{jk}$ 의 log 와 일치하도록 학습 → vector arithmetic 자동.

### 그림: Three approaches

```
LSA (global, document-level):
  Term-Doc matrix X (V × D)
       ↓ SVD
  Word embedding (latent topic)
  - Strong synonymy
  - Weak vector arithmetic

Word2Vec (local, prediction):
  (center, context) pairs
       ↓ SGD
  Word embedding (PMI factorization, Ch3-05)
  - Strong vector arithmetic
  - Local stats only

GloVe (global, ratio):
  Word-Word matrix X (V × V)
       ↓ ratio formulation
       ↓ SGD on matrix entries
  Word embedding (log co-occurrence)
  - Both strengths combined
```

---

## ✏️ 엄밀한 정의

### 정의 1.1 — Word-Word Co-occurrence Matrix

corpus, sliding window size $L$:
$$
X_{ij} = \sum_{t : w_t = w_i} \sum_{d=1}^{L} \frac{1}{d} \cdot \mathbb{1}[w_{t \pm d} = w_j]
$$

(거리 $d$ 의 inverse weighting — Word2Vec 의 dynamic window 와 비슷, GloVe 의 default.)

대안: uniform weighting (raw count) 또는 다른 weighting.

### 정의 1.2 — Co-occurrence Probability

$$
P_{ij} = P(w_j \mid w_i) = \frac{X_{ij}}{X_i}, \quad X_i = \sum_k X_{ik}
$$

→ word $i$ 의 context 분포 (단어 $j$ 가 등장할 conditional probability).

### 정의 1.3 — Co-occurrence Ratio

두 단어 $w_i, w_j$ 의 ratio 를 probe $k$ 별로:
$$
R_{ijk} = \frac{P_{ik}}{P_{jk}}
$$

**Pennington 2014 의 motivating example** (Figure 1):
- $w_i = \text{ice}, w_j = \text{steam}$
- $k = \text{solid}$: $R \approx 8.9$ (ice associated)
- $k = \text{gas}$: $R \approx 0.085$ (steam associated)
- $k = \text{water}$: $R \approx 1.36$ (양쪽 모두)

→ ratio 가 **discriminative meaning** 인코딩.

### 정의 1.4 — GloVe Embedding (목표)

word $i$, $j$, probe $k$ 에 대해 함수 $F$:
$$
F(\boldsymbol{w}_i, \boldsymbol{w}_j, \tilde{\boldsymbol{w}}_k) = \frac{P_{ik}}{P_{jk}}
$$

$\boldsymbol{w}, \tilde{\boldsymbol{w}}$ 는 두 embedding (Word2Vec 의 input/output 분리와 비슷).

→ 자세한 derivation 은 Ch4-02 에서.

### 정의 1.5 — Final GloVe Objective (미리보기)

$$
J = \sum_{i, j} f(X_{ij}) \left(\boldsymbol{w}_i^{\top} \tilde{\boldsymbol{w}}_j + b_i + \tilde{b}_j - \log X_{ij}\right)^2
$$

- $f(X_{ij})$: weighting function (Ch4-03)
- $\boldsymbol{w}_i, \tilde{\boldsymbol{w}}_j$: word + context embedding
- $b_i, \tilde{b}_j$: bias terms
- $\log X_{ij}$: target = log co-occurrence

---

## 🔬 정리와 증명

### 정리 1.1 (Ratio 가 PMI 와 등가)

co-occurrence ratio 의 log 는 PMI 의 difference:
$$
\log \frac{P_{ik}}{P_{jk}} = \mathrm{PMI}(i, k) - \mathrm{PMI}(j, k)
$$

**증명**:
$$
\log \frac{P_{ik}}{P_{jk}} = \log \frac{X_{ik}/X_i}{X_{jk}/X_j} = \log \frac{X_{ik}}{X_i} - \log \frac{X_{jk}}{X_j}
$$

PMI 정의 (Ch2-03):
$$
\mathrm{PMI}(i, k) = \log \frac{P(i, k)}{P(i) P(k)} = \log \frac{X_{ik} \cdot \lvert D \rvert}{X_i \cdot X_k}
$$

$$
\mathrm{PMI}(i, k) - \mathrm{PMI}(j, k) = \log \frac{X_{ik}}{X_i} - \log \frac{X_{jk}}{X_j} \quad (\log \lvert D \rvert, \log X_k \text{ cancel}) \qquad \square
$$

→ Ratio formulation 이 PMI difference 를 학습. 이것이 **vector arithmetic 의 수학적 토대** (Ch4-04).

### 정리 1.2 (LSA, Word2Vec, GloVe 의 통합)

세 방법 모두 본질적으로 **PMI 또는 PMI-like statistics** 의 low-rank factorization:

| Method | Target matrix | Factorization |
|--------|--------------|----------------|
| LSA | TF-IDF (term-doc) | SVD |
| Word2Vec (SGNS) | shifted PMI (Ch3-05) | implicit (NN+SGD) |
| GloVe | log co-occurrence | weighted least squares |

→ Levy 2014, 2015 의 통합 framework 의 GloVe 도 포함.

### 정리 1.3 (GloVe 의 Vector Arithmetic 정당화 — preview)

GloVe objective 에서 학습된 embedding:
$$
\boldsymbol{w}_i^{\top} \tilde{\boldsymbol{w}}_k \approx \log P_{ik}
$$

(approximation, 자세한 유도는 Ch4-02).

→ vector difference $\boldsymbol{w}_i - \boldsymbol{w}_j$ 의 dot product:
$$
(\boldsymbol{w}_i - \boldsymbol{w}_j)^{\top} \tilde{\boldsymbol{w}}_k \approx \log P_{ik} - \log P_{jk} = \log \frac{P_{ik}}{P_{jk}} \square
$$

→ vector difference 가 **conditional probability ratio** 인코딩 → king - man = queen - woman 같은 analogy.

---

## 💻 NumPy 구현 검증

### 실험 1 — Brown corpus 의 word-word co-occurrence matrix

```python
import nltk, numpy as np
from collections import Counter, defaultdict
nltk.download('brown', quiet=True)
from nltk.corpus import brown

tokens = [w.lower() for w in brown.words() if w.isalpha()]
unigram_cnt = Counter(tokens)
V_words = [w for w, _ in unigram_cnt.most_common(3000)]
w2i = {w: i for i, w in enumerate(V_words)}
i2w = {i: w for w, i in w2i.items()}
V_size = len(V_words)

# Word-word co-occurrence with distance weighting
window = 5
X = np.zeros((V_size, V_size))
for t, w in enumerate(tokens):
    if w not in w2i: continue
    i = w2i[w]
    for dt in range(1, window + 1):
        for sign in [-1, 1]:
            if 0 <= t + sign * dt < len(tokens):
                c = tokens[t + sign * dt]
                if c in w2i:
                    X[i, w2i[c]] += 1.0 / dt          # distance weighting

print(f'X shape: {X.shape}')
print(f'X sparsity: {(X == 0).mean():.2%}')
print(f'X total: {X.sum():,.0f}')
```

### 실험 2 — Co-occurrence ratio for "ice" vs "steam"

```python
# (Brown corpus 가 작아 토픽 단어가 적을 수 있음 — manual lookup)
def ratio_test(w1, w2, probes):
    if w1 not in w2i or w2 not in w2i:
        print(f'words not in vocab')
        return
    i, j = w2i[w1], w2i[w2]
    X_i, X_j = X[i].sum(), X[j].sum()
    for k_word in probes:
        if k_word not in w2i: continue
        k = w2i[k_word]
        P_ik = X[i, k] / X_i if X_i > 0 else 0
        P_jk = X[j, k] / X_j if X_j > 0 else 0
        ratio = (P_ik + 1e-10) / (P_jk + 1e-10)
        print(f"  {k_word:<12} P_{w1}={P_ik:.2e}, P_{w2}={P_jk:.2e}, ratio={ratio:.2f}")

# 'cat' vs 'dog' 비교 (ice/steam 이 brown 에 적음)
print("cat vs dog ratio (probe 단어):")
ratio_test('cat', 'dog', ['fish', 'bark', 'pet', 'animal', 'water'])
```

### 실험 3 — LSA, Word2Vec-style, GloVe 의 비교 (toy)

```python
from scipy.sparse.linalg import svds
from scipy.sparse import csr_matrix

# (1) LSA: SVD of TF-IDF (or co-occurrence)
d = 50
U_lsa, s_lsa, _ = svds(csr_matrix(X), k=d)
W_lsa = U_lsa[:, ::-1] * np.sqrt(s_lsa[::-1])

# (2) Word2Vec-style: SVD of PPMI (Ch3-05 baseline)
def ppmi(X, k=1):
    D = X.sum()
    w_count, c_count = X.sum(1), X.sum(0)
    PMI = np.log((X * D + 1e-10) / (w_count[:, None] * c_count[None, :] + 1e-10))
    return np.maximum(PMI - np.log(k), 0)

PPMI = ppmi(X, k=5)
U_w2v, s_w2v, _ = svds(csr_matrix(PPMI), k=d)
W_w2v = U_w2v[:, ::-1] * np.sqrt(s_w2v[::-1])

# (3) GloVe (Ch4-02 의 한 줄 유도 후) — 일단 실험적 baseline 으로 log X factorization
log_X = np.log(X + 1e-10)
U_glove_naive, s_glove_naive, _ = svds(csr_matrix(np.where(X > 0, log_X, 0)), k=d)
W_glove_naive = U_glove_naive[:, ::-1] * np.sqrt(s_glove_naive[::-1])

# 비교: cat 의 nearest neighbors
def cos_sim(v1, v2):
    return v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10)

def nearest(W, word, top=5):
    if word not in w2i: return []
    i = w2i[word]
    sims = [(i2w[j], cos_sim(W[i], W[j])) for j in range(V_size) if j != i]
    return sorted(sims, key=lambda x: -x[1])[:top]

for name, W in [('LSA', W_lsa), ('PPMI+SVD', W_w2v), ('GloVe-naive', W_glove_naive)]:
    print(f"\n{name} — 'cat' nearest:")
    for n, s in nearest(W, 'cat', 5):
        print(f'  {n:<15} ({s:.4f})')
```

### 실험 4 — Sample efficiency 비교 (corpus size)

```python
# 작은 corpus 와 큰 corpus 에서의 비교
for n_tokens in [10000, 100000, len(tokens)]:
    sub_tokens = tokens[:n_tokens]
    sub_X = np.zeros((V_size, V_size))
    for t, w in enumerate(sub_tokens):
        if w not in w2i: continue
        i = w2i[w]
        for dt in range(1, window + 1):
            for sign in [-1, 1]:
                if 0 <= t + sign * dt < len(sub_tokens):
                    c = sub_tokens[t + sign * dt]
                    if c in w2i:
                        sub_X[i, w2i[c]] += 1.0 / dt
    
    nonzero = (sub_X > 0).sum()
    print(f'n_tokens={n_tokens:>7}: nonzero entries = {nonzero:,} '
          f'({nonzero / V_size**2:.4%})')
# corpus 작을 때 sparse → SGD-based 이 SVD 보다 robust
```

---

## 🔗 실전 활용

### 1. Pretrained GloVe Vectors

Stanford NLP 의 공식 release:
- glove.6B (Wikipedia + Gigaword 6B tokens, 50d/100d/200d/300d)
- glove.42B (Common Crawl 42B tokens, 300d)
- glove.840B (Common Crawl 840B tokens, 300d)

다운로드: https://nlp.stanford.edu/projects/glove/

### 2. Word2Vec 과의 비교 사용

- **GloVe**: global statistics, sometimes 더 stable
- **Word2Vec**: local, 매 batch 의 stochastic noise 에 robust
- 보통 비슷한 quality, task-specific 차이

### 3. ELMo, BERT 의 토대

ELMo (2018) 는 BiLSTM + character-CNN, 그러나 input embedding 으로 GloVe 사용. BERT 의 등장 전 "static + contextual" hybrid.

### 4. 한국어 GloVe (학습된 모델)

KoGloVe — 한국어 corpus 로 학습된 GloVe. KoBERT 등의 보조 자료.

### 5. Domain-specific embedding

PubMed (의학), Legal corpus, code corpus 의 GloVe 가 general Word2Vec/GloVe 보다 specialized task 우수.

### 6. Modern era 의 위치

- LLM 시대 GloVe 사용 빈도 감소
- 그러나 작은 corpus, fast prototyping, embedding analysis 의 baseline 으로 유용

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Word-word co-occurrence matrix 의 storage | $V^2$ — 대용량 vocab 에선 sparse representation 필수 |
| Distance weighting (1/d) | window 의 finest 처리 — adaptive 가능 |
| Static embedding | polysemy — contextual (BERT) |
| Window-based context | syntactic dependency context (Levy 2014) 가 대안 |
| English-centric tuning | 형태소 풍부 언어에서 다른 hyperparameter |
| Vocab fixed | OOV — FastText (Ch6) 의 subword |
| 학습된 embedding 의 anisotropy | post-processing (BERT-flow, all-but-the-top) 필요할 수 있음 |

---

## 📌 핵심 정리

| 양 | 정의 | 역할 |
|----|------|------|
| Co-occurrence $X_{ij}$ | distance-weighted count | global statistics |
| Probability $P_{ij}$ | $X_{ij} / X_i$ | conditional |
| Ratio $P_{ik}/P_{jk}$ | discriminative meaning | vector arithmetic 토대 |
| Log ratio | $\mathrm{PMI}(i, k) - \mathrm{PMI}(j, k)$ | PMI 의 difference |
| GloVe (preview) | $\boldsymbol{w}_i^{\top} \tilde{\boldsymbol{w}}_k \approx \log P_{ik}$ | weighted least squares |
| 통합 framework | LSA + Word2Vec | global + local |

---

## 🤔 생각해볼 문제

**문제 1** (기초): 정리 1.1 의 *"log ratio = PMI difference"* 를 GloVe 의 *"vector arithmetic"* 가 가능한 이유로 어떻게 연결하는가?

<details>
<summary>해설</summary>

**연결 chain**:

**Step 1** (Ratio = PMI difference, 정리 1.1):
$$
\log \frac{P_{ik}}{P_{jk}} = \mathrm{PMI}(i, k) - \mathrm{PMI}(j, k)
$$

**Step 2** (GloVe objective, Ch4-02 미리보기):

GloVe 학습 후:
$$
\boldsymbol{w}_i^{\top} \tilde{\boldsymbol{w}}_k \approx \log P_{ik}
$$

**Step 3** (Vector difference 의 의미):

두 단어 $i, j$ 의 vector 차이 $\boldsymbol{w}_i - \boldsymbol{w}_j$ 가 probe $\tilde{\boldsymbol{w}}_k$ 와의 dot product:
$$
(\boldsymbol{w}_i - \boldsymbol{w}_j)^{\top} \tilde{\boldsymbol{w}}_k = \boldsymbol{w}_i^{\top} \tilde{\boldsymbol{w}}_k - \boldsymbol{w}_j^{\top} \tilde{\boldsymbol{w}}_k \approx \log P_{ik} - \log P_{jk} = \log \frac{P_{ik}}{P_{jk}}
$$

→ vector difference 가 **conditional probability ratio** 의 log 를 인코딩.

**Step 4** (Analogy):

*king - man + woman ≈ queen* 의 의미:

$$
\boldsymbol{w}_{\text{king}} - \boldsymbol{w}_{\text{man}} + \boldsymbol{w}_{\text{woman}}
$$

이 vector 의 의미:
- *king - man*: *"royal but not male"* — 왕족 dimension
- *+ woman*: 여성 dimension 추가
- → *queen* 의 vector 와 비슷

**수학적**: 모든 probe $k$ 에 대해:
$$
(\boldsymbol{w}_{\text{king}} - \boldsymbol{w}_{\text{man}})^{\top} \tilde{\boldsymbol{w}}_k \approx \log \frac{P_{\text{king}, k}}{P_{\text{man}, k}}
$$

이 ratio 가 *"royal-related"* dimension 에서 큼, 다른 dimension 에서 작음.

비슷하게:
$$
(\boldsymbol{w}_{\text{queen}} - \boldsymbol{w}_{\text{woman}})^{\top} \tilde{\boldsymbol{w}}_k \approx \log \frac{P_{\text{queen}, k}}{P_{\text{woman}, k}}
$$

만약 이 두 ratio 가 비슷 (즉 "royal-related" 의 정의가 male/female 에 invariant) → vector difference 도 비슷:
$$
\boldsymbol{w}_{\text{king}} - \boldsymbol{w}_{\text{man}} \approx \boldsymbol{w}_{\text{queen}} - \boldsymbol{w}_{\text{woman}}
$$

→ rearrange:
$$
\boldsymbol{w}_{\text{king}} - \boldsymbol{w}_{\text{man}} + \boldsymbol{w}_{\text{woman}} \approx \boldsymbol{w}_{\text{queen}}
$$

**의미**:
- Vector arithmetic 은 *"PMI ratio 의 invariance"* 가 vector space 의 linear structure 로 학습됨
- *"royal"*, *"gender"* 등의 semantic dimension 이 vector space 의 axes 처럼 동작
- 이는 GloVe 의 ratio formulation 의 **자연스러운 결과**

**Word2Vec 도 같은 결과**:
- Levy 2014 (Ch3-05): SGNS 도 PMI factorization
- 같은 mathematics → 같은 vector arithmetic
- GloVe 가 이를 **명시적 objective** 로 만든 것이 차이

</details>

**문제 2** (심화): GloVe 의 word-word matrix $X \in \mathbb{R}^{V \times V}$ 의 메모리는 $V = 50{,}000$ 에서 $20$ GB. 어떻게 sparse representation 으로 저장하고 학습하는가?

<details>
<summary>해설</summary>

**Memory analysis**:

- $V = 50{,}000$, dense matrix: $V^2 \cdot 8$ bytes = $20$ GB (float64)
- 보통 sparsity > 99% — 대부분 entry = 0

**Sparse representation**:

**(1) COO (Coordinate format)**:
- (row, col, value) tuples 만 저장
- nonzero entries 만
- Memory: ~$3 \cdot N_{\text{nz}} \cdot 8$ bytes
- $N_{\text{nz}} = 0.001 \cdot V^2 = 2.5 \cdot 10^6$ → $60$ MB — 충분

**(2) CSR (Compressed Sparse Row)**:
- More efficient for row-wise access
- Standard for SVD, matrix-vector product

**(3) Hashing (LSH)**:
- $X_{ij}$ 를 hash 로 lookup — $O(1)$ access
- gensim, fast.ai 의 implementation

**GloVe 의 학습**:

**Pennington 2014 의 implementation**:
```
1. Phase 1: Build co-occurrence
   - Read corpus once, store sparse X
   - "shuffle" 으로 random access 가능하게
   
2. Phase 2: SGD on nonzero entries
   - 매 step: random (i, j) with X_{ij} > 0 sample
   - Update w_i, w_j, b_i, b_j
   - O(d) per update
```

**병렬화**:
- AdaGrad (per-parameter learning rate) 사용
- 다양한 thread 가 다른 (i, j) update — embedding 의 lock-free update (HogWild!)
- 1 epoch ~ 수 시간 (Common Crawl 42B)

**Modern alternatives**:

**(1) Hierarchical SGD**:
- frequent words 의 update 더 자주 (importance sampling)
- frequent (i, j) pair 우선 → 빠른 수렴

**(2) GPU implementation**:
- TensorFlow, PyTorch 의 GloVe variant
- Sparse tensor 직접 처리
- 학습 시간 ~ 1 시간 (단일 GPU)

**(3) Approximate matrix factorization**:
- Randomized SVD (Halko 2011): $O(V^2 \log d + d^2 V)$
- Deep matrix factorization (Trouillon 2016)

**Production**:
- gensim Word2Vec 더 자주 (GloVe 보다 더 mature implementation)
- HuggingFace 의 pretrained GloVe vectors 다운로드 (학습 우회)

**Trade-off**:
- GloVe: matrix 한 번 build → SGD 빠름
- Word2Vec: streaming corpus → matrix 없음, 그러나 매 sample 별 update

→ 큰 corpus 에서 GloVe 가 약간 느릴 수 있음 (matrix building 의 overhead).

</details>

**문제 3** (논문 비평): Pennington 2014 의 *"GloVe 가 Word2Vec 을 능가"* 라는 주장은 Levy 2015 의 *"hyperparameter 차이"* 발견 (Ch2-04) 이후 어떻게 재평가 되었는가? GloVe 의 진정한 contribution 은?

<details>
<summary>해설</summary>

**Pennington 2014 의 claim**:
- Analogy task: GloVe > Word2Vec (75% vs 73%)
- Word similarity: GloVe ≈ Word2Vec
- Speed: GloVe 빠름 (작은 corpus)

**Levy 2015 의 발견** (Ch2-04):
- 같은 hyperparameter 에서 GloVe ≈ Word2Vec ≈ PPMI+SVD
- 알고리즘 차이 < hyperparameter 차이
- Pennington 의 GloVe 우위는 *"better hyperparameter, not better algorithm"*

**재평가**:

**Pennington 의 실제 contribution**:

**(1) Theoretical clarity**:
- Vector arithmetic 의 explicit derivation (Ch4-02 의 한 줄 유도)
- *"왜 king - man + woman = queen 이 작동하는가"* 의 mathematical answer
- Word2Vec 의 implicit MF (Ch3-05) 보다 transparent

**(2) Algorithmic engineering**:
- Sparse SGD on co-occurrence matrix
- 작은 corpus 에서 빠른 수렴
- Production-ready (Stanford NLP 의 release)

**(3) Pretrained vectors**:
- glove.6B, 42B, 840B 의 high-quality release
- Community 의 standard baseline
- Word2Vec 의 GoogleNews 와 함께 distributional embedding 의 standard

**(4) Research influence**:
- Vector arithmetic 의 systematic 연구 (Mikolov 의 발견을 정형화)
- Subword embedding (FastText, Ch6) 등 후속 연구의 토대
- Bias/debias research 의 출발점 (Bolukbasi 2016)

**Word2Vec vs GloVe 의 차이 (수정된 view)**:

| 측면 | Word2Vec | GloVe |
|------|----------|-------|
| Algorithm | NN + NS | Matrix factorization |
| Optimization | online SGD per pair | SGD on matrix entries |
| Memory | streaming | $O(V^2)$ matrix |
| Small corpus | sample efficient | matrix sparse, 약함 |
| Large corpus | scalable | matrix building bottleneck |
| Theoretical analysis | implicit (Ch3-05) | explicit (Ch4-02) |
| Vector arithmetic | empirical | theoretically motivated |

**Modern era 의 위치**:

- 둘 다 BERT/GPT 시대에 거의 사라짐
- 그러나 **distributional embedding 의 두 prototype** 으로 영원한 lesson:
  - Word2Vec: efficient online learning of distributional signal
  - GloVe: explicit matrix factorization with theoretical motivation

**Lessons for modern research**:

- 알고리즘 novelty 의 가치가 작을 수도 있음 (engineering, hyperparameter, recipe 가 더 중요)
- Theoretical clarity 가 long-term impact 에 결정적 (Pennington 의 derivation 이 modern literature 에 자주 인용)
- Open release (pretrained vectors) 가 community adoption 의 multiplier

**결론**:
- Pennington 2014 의 *"우위 주장"* 은 부정확하지만 contribution 은 중요
- Levy 2015 가 *"공정한 비교"* 의 중요성 입증, 그러나 GloVe 의 가치 부정 X
- *"같은 distributional 신호의 다른 알고리즘적 추출"* 이라는 통합 view 가 modern understanding

</details>

---

<div align="center">

[◀ 이전](../ch3-word2vec/05-implicit-mf.md) | [📚 README](../README.md) | [다음 ▶](./02-glove-derivation.md)

</div>
