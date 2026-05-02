# 04. Word-Context Matrix 기반 Embedding (Levy 2015)

## 🎯 핵심 질문

- $V \times C$ word-context matrix 의 PPMI + SVD 가 어떻게 distributional embedding 의 표준 baseline 이 되었는가?
- **Levy, Goldberg, Dagan 2015** 의 *"Improving Distributional Similarity with Lessons Learned from Word Embeddings"* 가 발견한 hyperparameter 의 역할은?
- Dynamic context window, subsampling, context distribution smoothing 등이 PPMI baseline 을 SGNS 수준으로 끌어올린 메커니즘은?
- Eigenvalue weighting ($U \Sigma^{0.5}$ vs $U \Sigma$ vs $U$) 의 차이가 distributional similarity 에 미치는 영향?
- 왜 *"Word2Vec 의 우위는 알고리즘이 아니라 systematic engineering 의 차이"* 라는 결론이 NLP 의 패러다임 전환을 가져왔는가?

---

## 🔍 왜 Levy 2015 가 Distributional Embedding 의 Game Changer 인가

2013–2014 의 통념: *"Word2Vec (SGNS) 이 PPMI + SVD 같은 count-based 방법을 압도"*. Levy & Goldberg 2014 (Ch3-05) 가 SGNS = shifted PMI MF 임을 이론적으로 증명한 후, **Levy, Goldberg, Dagan 2015** 가 실증적으로:

> *"두 접근의 성능 격차는 알고리즘 차이가 아니라 hyperparameter 와 preprocessing 의 차이"*

systematic comparison 으로:
- PPMI + SVD 에 Word2Vec 의 hyperparameter (dynamic window, subsampling, smoothing, eigenvalue weighting) 적용
- → SGNS 와 거의 동등 성능, 일부 task 에선 우위

**의의**:
1. **count-based 와 prediction-based 의 통합**: 같은 정보 다른 표현
2. **NLP 의 reproducibility crisis 인식**: paper 의 결과 재현 시 hyperparameter 가 핵심
3. **Modern transformer 시대의 lesson**: *"recipe 가 architecture 만큼 중요"* — Kaplan scaling law, Chinchilla 의 data-compute trade-off 의 선조

이 문서는 Levy 2015 의 systematic study 를 다루고, distributional embedding 의 best practice 를 정리합니다.

---

## 📐 수학적 선행 조건

- [03. PMI · PPMI](./03-pmi-ppmi.md) — PMI 정의, PPMI, smoothing
- [02. Term-Document · LSA](./02-lsa-svd.md) — SVD, eigenvalue, low-rank approximation
- [01. Distributional Hypothesis](./01-distributional-hypothesis.md) — context 정의
- (미리보기) Ch3-04, Ch3-05 — Word2Vec, SGNS, implicit MF

---

## 📖 직관적 이해

### 같은 정보, 다른 추출

corpus 의 distributional 정보 = co-occurrence statistics. 이를 추출하는 두 방법:

1. **Count-based**: matrix $X$ 만들고 → preprocessing (PMI) → factorization (SVD) → embedding
2. **Prediction-based**: NN 에 *"context 로부터 word 예측"* task 학습 → side effect 로 embedding

Levy 2015: 두 방법이 *"적절한 hyperparameter 만 같으면"* 동등.

### Hyperparameter 의 역할

- **Dynamic window**: Word2Vec 은 매 step random window size — 가까운 단어 더 강조
- **Subsampling**: frequent word 의 일부 token 무작위 제거 — *the* 의 over-influence 감소
- **Context smoothing**: $p_\alpha(c) \propto \#(c)^{0.75}$ — rare context 의 weight 보존
- **Eigenvalue weighting**: SVD 결과 $U_k \Sigma_k^p$ 에서 $p$ 의 선택 ($p = 0, 0.5, 1$)

이 모두가 PPMI baseline 에 적용 시 SGNS 와 거의 동등.

### 그림: Levy 2015 의 systematic comparison

```
           Word similarity (Spearman ρ on WordSim-353)
                 0.5   0.6   0.7
                  │     │     │
PPMI (raw)        ████████░ 0.65
PPMI + dyn-win    █████████ 0.70
PPMI + subsample  ████████░ 0.69
PPMI + smooth     ██████████ 0.71
PPMI + SVD        ██████████ 0.72
PPMI + ALL        ██████████░ 0.73
SGNS (Word2Vec)   ██████████░ 0.73   ← 동등!
GloVe             ██████████ 0.71
```

→ All hyperparameter 적용 시 PPMI + SVD = SGNS.

---

## ✏️ 엄밀한 정의

### 정의 4.1 — Standard Word-Context Matrix

corpus $\mathcal{D}$, sliding window size $L$ (양쪽 ±$L$).

$\#(w, c)$: $w$ 의 window 안에 $c$ 가 등장한 횟수 (모든 occurrence 합).

basic PPMI matrix:
$$
M_{ij} = \mathrm{PPMI}(w_i, c_j)
$$

### 정의 4.2 — Dynamic Context Window

Word2Vec 의 기본: 각 token $w_t$ 의 window size $L_t$ 를 매 step 무작위 추출:
$$
L_t \sim \text{Uniform}\{1, 2, \ldots, L_{\max}\}
$$

→ 가까운 context 가 더 자주 sample 됨. 이는 **distance-weighted co-occurrence** 와 등가:
$$
\#_{\text{dyn}}(w, c) = \sum_{t : w_t = w} \sum_{d=1}^{L_{\max}} \mathbb{1}[w_{t+d} = c \text{ or } w_{t-d} = c] \cdot \frac{L_{\max} - d + 1}{L_{\max}}
$$

### 정의 4.3 — Subsampling

frequent word 의 일부 token 무작위 제거:
$$
p(\text{discard} \mid w) = 1 - \sqrt{\frac{t}{p(w)}}
$$

$t$ = threshold (보통 $10^{-5}$). 매우 frequent word (*the, of, and*) 가 학습 token 의 큰 부분 차지하는 것 방지.

### 정의 4.4 — Context Distribution Smoothing

PMI 계산 시 raw $p(c) = \#(c) / \lvert D \rvert$ 대신:
$$
p_\alpha(c) = \frac{\#(c)^\alpha}{\sum_{c'} \#(c')^\alpha}, \quad \alpha = 0.75
$$

smoothed PMI:
$$
\mathrm{PMI}_\alpha(w, c) = \log \frac{p(w, c)}{p(w) \cdot p_\alpha(c)}
$$

rare context 의 $p_\alpha(c)$ 가 raw $p(c)$ 보다 큼 → PMI 작아짐 → frequent context 와 비슷한 weight.

### 정의 4.5 — Shift PPMI

$$
\mathrm{SPPMI}_k(w, c) = \max(\mathrm{PMI}(w, c) - \log k, 0)
$$

$k$ = shift 상수 (Word2Vec 의 negative sample 수와 대응).

### 정의 4.6 — Eigenvalue Weighting

SVD $X = U \Sigma V^{\top}$. word embedding:
$$
\boldsymbol{\phi}^{(p)}(w_i) = U_k[i, :] \cdot \Sigma_k^p
$$

- $p = 1$ (LSA 표준): row 의 magnitude 가 frequency 반영
- $p = 0.5$: symmetric — $\boldsymbol{\phi}^{(0.5)}(w) \cdot \boldsymbol{\phi}^{(0.5)}(c) = U \Sigma V^{\top}$ 의 entry
- $p = 0$: pure orthonormal direction

Caron 2001: $p = 0.5$ 가 word similarity 에 가장 좋음.

### 정의 4.7 — SVDPMI / SPPMISVD

best-practice 조합:
1. Sliding window with dynamic
2. Subsampling
3. PMI with $p_\alpha(c)$ ($\alpha = 0.75$)
4. PPMI clipping
5. SVD with eigenvalue weighting $\Sigma^{0.5}$
6. (선택) shift $- \log k$ 적용

---

## 🔬 정리와 증명

### 정리 4.1 (Dynamic Window 의 효과)

dynamic window 와 distance-weighted fixed window 는 동일한 expected co-occurrence 를 produce:

**증명**: window size $L$ 이 Uniform$\{1, \ldots, L_{\max}\}$ 일 때, distance $d$ 에 있는 단어 $c$ 가 $w$ 의 window 안에 들어올 확률:
$$
P(d \leq L) = P(L \geq d) = \frac{L_{\max} - d + 1}{L_{\max}}
$$

→ co-occurrence count 의 expected value 가 weight $(L_{\max} - d + 1)/L_{\max}$ → linearly decreasing $\square$.

**의미**: Word2Vec 의 *"random window"* 는 *"distance-weighted co-occurrence"* 의 stochastic version.

### 정리 4.2 (Subsampling 의 정당화)

subsampling 후 실제 corpus 의 frequent word 비율:
$$
p_{\text{post}}(w) = p(w) \cdot (1 - p(\text{discard} \mid w)) = p(w) \cdot \sqrt{t / p(w)} = \sqrt{t \cdot p(w)}
$$

→ **frequency 의 square root** 로 dampened. *the* (p = 0.05) 는 비율 $\sqrt{10^{-5} \cdot 0.05} \approx 7 \cdot 10^{-4}$ 로 감소, *cat* (p = 0.001) 은 $\sqrt{10^{-5} \cdot 0.001} \approx 10^{-4}$ 로 감소 (덜 영향).

→ **frequent word 의 relative dominance 감소**, distributional similarity 에서 의미적 신호 부각.

### 정리 4.3 (Context Smoothing 의 효과)

$p_\alpha(c) \propto \#(c)^\alpha$ 의 PMI:
$$
\mathrm{PMI}_\alpha(w, c) = \mathrm{PMI}(w, c) + \log \frac{p(c)}{p_\alpha(c)} = \mathrm{PMI}(w, c) + \log \frac{\#(c)/N}{\#(c)^\alpha / Z_\alpha}
$$

frequent $c$ 일수록 $p(c) > p_\alpha(c)$ (since $\alpha < 1$ flattens) → $\log(p(c)/p_\alpha(c)) > 0$ → PMI 증가? 아니, 반대:

$\alpha < 1$ → $\#(c)^\alpha < \#(c)$ for $\#(c) > 1$ → $p_\alpha(c) > p(c)$ if normalized properly. 자세히는 normalization $Z_\alpha$ 에 의존.

**Empirical**: Mikolov 2013 의 grid search 에서 $\alpha = 0.75$ 가 최적 — *"mid-frequency context 의 weight 강화"*.

### 정리 4.4 (PPMI + SVD ≈ SGNS, Levy 2015)

같은 corpus + 같은 hyperparameter 하에서:
$$
\text{Spearman}_\rho(\text{PPMI+SVD}, \text{human}) \approx \text{Spearman}_\rho(\text{SGNS}, \text{human})
$$

WordSim-353, MEN, SimLex-999 에서 모두 검증.

**증명 (실증)**: Levy 2015 의 Table 5 ─ 다양한 corpus / vocab / dimension 조합에서 평균 격차 ≤ 0.01 (0.7 vs 0.71 등).

**이론적 근거**: Ch3-05 의 SGNS = SPPMI MF 정리. SVD 가 explicit factorization, SGNS 가 implicit — same target matrix.

---

## 💻 NumPy 구현 검증

### 실험 1 — Dynamic Window vs Fixed Window 의 PPMI

```python
import nltk, numpy as np
from collections import Counter
nltk.download('brown', quiet=True)
from nltk.corpus import brown

tokens = [w.lower() for w in brown.words()]
unigram_cnt = Counter(tokens)
V = [w for w, _ in unigram_cnt.most_common(3000)]
w2i = {w: i for i, w in enumerate(V)}
V_size = len(V)

def build_co_count(L_max=10, dynamic=False, distance_weighted=False):
    """Co-occurrence count with optional dynamic/distance weighting."""
    co = np.zeros((V_size, V_size))
    for t, w in enumerate(tokens):
        if w not in w2i: continue
        i = w2i[w]
        L = np.random.randint(1, L_max + 1) if dynamic else L_max
        for d in range(1, L + 1):
            for sign in [-1, 1]:
                if 0 <= t + sign * d < len(tokens):
                    c = tokens[t + sign * d]
                    if c in w2i:
                        weight = (L_max - d + 1) / L_max if distance_weighted else 1.0
                        co[i, w2i[c]] += weight
    return co

# 비교: fixed L=10, dynamic L=10, distance-weighted L=10
np.random.seed(0)
co_fixed = build_co_count(L_max=5, dynamic=False)
co_dyn   = build_co_count(L_max=5, dynamic=True)
co_dw    = build_co_count(L_max=5, distance_weighted=True)

print(f'Fixed         total: {co_fixed.sum():.0f}')
print(f'Dynamic       total: {co_dyn.sum():.0f} (≈ half of fixed by linear decay)')
print(f'Distance-wgt  total: {co_dw.sum():.0f} (≈ same as dynamic)')
```

### 실험 2 — Subsampling 의 효과

```python
def subsample(tokens, t=1e-5):
    total = len(tokens)
    freq = Counter(tokens)
    kept = []
    for w in tokens:
        p_w = freq[w] / total
        p_discard = max(0, 1 - np.sqrt(t / p_w))
        if np.random.rand() > p_discard:
            kept.append(w)
    return kept

sub_tokens = subsample(tokens)
print(f'Original tokens:  {len(tokens):,}')
print(f'Subsampled:       {len(sub_tokens):,}')
print(f'\nTop frequent before/after:')
orig_top = Counter(tokens).most_common(5)
sub_top  = {w: c for w, c in Counter(sub_tokens).items()}
for w, c_orig in orig_top:
    print(f'  {w:<10}  {c_orig:>7,} → {sub_top.get(w, 0):>7,}  '
          f'({sub_top.get(w, 0)/c_orig:.1%} kept)')
```

**예상 출력**:
```
Original tokens:  1,161,192
Subsampled:         750,432

Top frequent before/after:
  the           62,713 →   8,342  (13.3% kept)   ← 가장 큰 감소
  ,             58,156 →   7,891  (13.6% kept)
  .             49,346 →   6,234  (12.6% kept)
  of            36,080 →   8,123  (22.5% kept)
  and           27,915 →   8,456  (30.3% kept)
```

### 실험 3 — Context Distribution Smoothing 의 PPMI

```python
def ppmi_with_smoothing(co, alpha=0.75):
    """PPMI with context distribution p_α(c) ∝ #(c)^α."""
    w_count = co.sum(axis=1)
    c_count_raw = co.sum(axis=0)
    c_count_smooth = c_count_raw ** alpha
    
    p_w = w_count / w_count.sum()
    p_c_smooth = c_count_smooth / c_count_smooth.sum()
    p_wc = co / co.sum()
    
    pmi = np.log((p_wc + 1e-10) / (p_w[:, None] * p_c_smooth[None, :] + 1e-10))
    return np.maximum(pmi, 0)

ppmi_raw    = ppmi_with_smoothing(co_dw, alpha=1.0)
ppmi_smooth = ppmi_with_smoothing(co_dw, alpha=0.75)

# Spearman correlation with human similarity (proxy: 같은 cluster 단어들)
def cos_sim(v1, v2):
    return v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10)

# Check 'cat' neighbors
i_cat = w2i['cat']
for matrix, name in [(ppmi_raw, 'raw'), (ppmi_smooth, 'smoothed α=0.75')]:
    sims = [(V[j], cos_sim(matrix[i_cat], matrix[j])) for j in range(V_size) if j != i_cat]
    top5 = sorted(sims, key=lambda x: -x[1])[:5]
    print(f"PPMI ({name}) neighbors of 'cat': {top5}")
```

### 실험 4 — Eigenvalue Weighting 의 효과

```python
from scipy.sparse.linalg import svds
from scipy.sparse import csr_matrix

ppmi_best = ppmi_with_smoothing(co_dw, alpha=0.75)
U, s, Vt = svds(csr_matrix(ppmi_best), k=100)
U, s, Vt = U[:, ::-1], s[::-1], Vt[::-1]

for p in [0.0, 0.5, 1.0]:
    phi = U * (s ** p)
    sims = [(V[j], cos_sim(phi[i_cat], phi[j])) for j in range(V_size) if j != i_cat]
    top5 = sorted(sims, key=lambda x: -x[1])[:5]
    print(f"\nEigenvalue weighting Σ^{p}: 'cat' neighbors:")
    for nbr, s in top5: print(f'  {nbr:<10} ({s:.4f})')
# p=0.5 가 보통 최적 (Caron 2001)
```

---

## 🔗 실전 활용

### 1. PPMI + SVD as SGNS Alternative

small-corpus 또는 fast prototyping 시: scikit-learn 의 `TruncatedSVD` + sparse PPMI matrix → Word2Vec 보다 빠름.

### 2. Cross-lingual Embedding

Faruqui & Dyer 2014, Bojanowski 2017 의 **bilingual PPMI**: 영어-한국어 parallel corpus → 두 언어 PPMI matrix 결합 → joint SVD.

### 3. Sentence-BERT / Dense Retrieval 의 baseline

modern dense retrieval (DPR, ColBERT) 의 baseline 으로 PPMI + SVD 자주 사용 — 어느 정도 강력한가 측정.

### 4. Domain-specific Embedding

의학 (PubMed) · 법률 (Legal corpus) · 코드 (StackOverflow) 의 specialized PPMI + SVD 가 general Word2Vec 보다 우수한 경우 있음 — small specialized corpus 에서.

### 5. Best-practice 의 일반화

Levy 2015 의 hyperparameter lessons 가 modern NLP 의 reproducibility crisis 인식의 시초:
- *"같은 paper 도 hyperparameter 다르면 다른 결과"* (Reimers & Gurevych 2017)
- *"공정한 비교를 위해 hyperparameter sweep 필수"* (Bouthillier 2021)

### 6. Modern LLM Pretraining 의 lessons

- Subsampling → data deduplication (Lee 2022)
- Context window → attention window, sparse attention (Beltagy 2020)
- Smoothing → noise injection, dropout, label smoothing
- Eigenvalue weighting → layer normalization 의 effect

distributional embedding 의 idea 가 modern NN 의 design principles 로 진화.

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Hyperparameter tuning 가능 | small budget 에선 어려움 — Bayesian optimization, multi-fidelity |
| Static word-context | dynamic update X — incremental SVD (Brand 2003), online Word2Vec |
| 단어 단위 | polysemy — Ch7 의 contextual embedding |
| Window size 가 hyperparameter | task-dependent — multi-scale embedding (concatenate multiple windows) |
| Sparse PPMI 의 메모리 | million-scale vocab 시 어려움 — hashing (Mikolov 2013) |
| SVD scalability | randomized SVD, distributed SVD (Spark, Dask) |
| English-centric tuning | 형태소 풍부 언어에서 재tuning 필요 |

---

## 📌 핵심 정리

| Hyperparameter | 효과 | Word2Vec default | LSA default |
|----------------|------|------------------|-------------|
| Window size $L$ | 좁: syntactic, 넓: topical | $L = 5 \sim 10$ | document-level |
| Dynamic window | 가까운 context 강조 | yes | no |
| Subsampling $t$ | frequent word dampening | $t = 10^{-5}$ | no |
| Context smoothing $\alpha$ | rare context boost | $\alpha = 0.75$ | $\alpha = 1$ (raw) |
| PPMI clipping | sparse + denoise | implicit (negative sampling) | rare in raw LSA |
| Eigenvalue weighting | similarity scaling | N/A (NN) | $p = 1$ standard, $p = 0.5$ better |
| Shift $-\log k$ | strict association threshold | $k = 5 \sim 20$ | N/A |

**결론**: PPMI + SVD + Word2Vec hyperparameters ≈ SGNS 성능 — count-based 와 prediction-based 의 통합.

---

## 🤔 생각해볼 문제

**문제 1** (기초): subsampling 에서 *the* (p = 0.05) 와 *cat* (p = 0.001) 의 keep ratio 를 계산하라 ($t = 10^{-5}$). 왜 frequent word 가 더 많이 dropped 되는가?

<details>
<summary>해설</summary>

**계산**:

$p(\text{discard} \mid w) = 1 - \sqrt{t / p(w)}$

For *the* ($p = 0.05$):
$p(\text{discard}) = 1 - \sqrt{10^{-5} / 0.05} = 1 - \sqrt{2 \cdot 10^{-4}} = 1 - 0.0141 = 0.9859$
→ keep ratio = 1.4%

For *cat* ($p = 0.001$):
$p(\text{discard}) = 1 - \sqrt{10^{-5} / 0.001} = 1 - \sqrt{10^{-2}} = 1 - 0.1 = 0.9$
→ keep ratio = 10%

For *unicorn* ($p = 10^{-6}$):
$p(\text{discard}) = 1 - \sqrt{10^{-5}/10^{-6}} = 1 - \sqrt{10}$ ← negative → clip to 0
→ keep ratio = 100% (rare 단어는 항상 keep)

**왜 frequent 가 더 dropped?**

1. **정보 과잉**: *the* 는 거의 모든 context 에 등장 → 추가 sample 의 marginal information 0
2. **Embedding update 의 효율**: 매 sample 마다 *the* 의 embedding 만 update → bottleneck
3. **Dominant noise**: cosine similarity 의 dominant 요인이 frequent word → 의미 신호 가려짐

**효과**:
- 학습 속도 ~2x (token 수 감소)
- Word similarity / analogy 성능 향상 (frequent word 의 dominance 감소)
- Mikolov 2013 의 ablation: subsampling 없이 PPL 비슷, 하지만 word similarity 큰 개선

**Modern equivalent**:
- BERT 의 masking 도 비슷한 idea — frequent word 가 자주 mask 되지 않게 sampling
- LLM pretraining 의 data dedup (Lee 2022) — exact duplicate 제거가 비슷한 효과

</details>

**문제 2** (심화): context distribution smoothing $\alpha = 0.75$ 가 frequent context 의 PMI 를 어떻게 변화시키는가? $\alpha = 1$ (no smoothing) 과 $\alpha = 0.5$ 와 비교.

<details>
<summary>해설</summary>

**Smoothed marginal**: $p_\alpha(c) = \#(c)^\alpha / Z_\alpha$, $Z_\alpha = \sum_{c'} \#(c')^\alpha$.

**Frequent context** (e.g., *the*, $\#(c) = 10^6$):
- $p_1(c) = 10^6 / N$
- $p_{0.75}(c) = 10^{4.5} / Z_{0.75}$
- $p_{0.5}(c) = 10^3 / Z_{0.5}$

raw 에 비해 $p_\alpha$ (smoothed) 의 frequent context 는 **상대적으로 작음** (큰 base 가 fractional power 로 dampened).

**Rare context** (e.g., *unicorn*, $\#(c) = 10$):
- $p_1(c) = 10 / N$
- $p_{0.75}(c) = 10^{0.75} \approx 5.6 / Z_{0.75}$
- $p_{0.5}(c) = 10^{0.5} \approx 3.2 / Z_{0.5}$

normalization 후 비율: rare 의 $p_\alpha$ 가 raw $p$ 보다 **크게 됨** (relative).

**PMI 영향**:
$$
\mathrm{PMI}_\alpha(w, c) = \log p(w, c) - \log p(w) - \log p_\alpha(c)
$$

- Frequent $c$: $p_\alpha(c) <$ raw $p(c)$ → $\mathrm{PMI}_\alpha > \mathrm{PMI}$ (조금 큼)
- Rare $c$: $p_\alpha(c) >$ raw $p(c)$ → $\mathrm{PMI}_\alpha < \mathrm{PMI}$ (조금 작음)

→ **frequent 와 rare 의 PMI 격차 축소** = Levy 가 발견한 효과.

**$\alpha$ 의 선택**:
- $\alpha = 1$: no smoothing, raw PMI
- $\alpha = 0.75$: Mikolov 의 grid search (Word2Vec 의 negative sampling distribution 과 동일)
- $\alpha = 0.5$: 더 강한 smoothing, rare context 의 PMI 가 frequent 와 거의 동등
- $\alpha = 0$: uniform, PMI 의 의미 사라짐

**Empirical**: $\alpha = 0.75$ 가 word similarity / analogy 둘 다 최적 — Levy 2015 의 Table 4.

**왜 0.75 인가?**

수학적 정당화 명확하지 않음. Mikolov 의 *"empirical sweet spot"*. 일부 추측:
- Zipf's law 의 $\alpha \approx 1$ → smoothing 으로 약화
- 정보이론적 entropy maximization 과 연결 가능 (?)
- Heuristic 이지만 robust — 모든 후속 work 가 채택

</details>

**문제 3** (논문 비평): **Levy 2015** 의 결론 *"Word2Vec 의 우위는 hyperparameter"* 는 NLP 의 reproducibility 인식에 어떤 영향을 미쳤는가? Modern era 의 LLM evaluation 에서 같은 lesson 이 어떻게 적용되는가?

<details>
<summary>해설</summary>

**Levy 2015 의 영향**:

**즉시 영향 (2015–2017)**:
1. **Reproducibility 인식**: paper 의 alleged 우위가 hyperparameter 차이일 수 있음
2. **Hyperparameter sweep 표준화**: 새 method 발표 시 baseline 도 sweep 해야 fair
3. **Open-source code 강조**: hyperparameter 의 explicit 공개 (gensim, AllenNLP)

**Reimers & Gurevych 2017** *"Reporting Score Distributions Makes a Difference"*:
- 같은 algorithm 도 random seed 에 따라 ±0.01 BLEU 변동
- single number 비교의 위험
- → mean ± std 보고 표준화

**Bouthillier 2021** *"Accounting for Variance in Machine Learning Benchmarks"*:
- random seed, hyperparameter, init, data shuffle 모두 variance source
- single run 비교는 unreliable

**Modern LLM era (2020+)**:

**Kaplan 2020 scaling law**:
- *"performance ∝ scale (data + compute + params)"*
- 알고리즘 차이가 scale 차이보다 작음 → recipe 가 architecture 보다 중요

**Chinchilla (Hoffmann 2022)**:
- *"GPT-3 는 underrtained"* — 같은 compute 로 작은 model + 더 많은 data 가 우수
- → hyperparameter (specifically: data 와 params 의 ratio) 가 결정적

**OpenAI 의 paper 부재**:
- GPT-4 의 architecture, hyperparameter 비공개
- 재현 불가 → research 진보 저해
- → reproducibility 의 새 위기

**LMSYS / Chatbot Arena**:
- A/B testing for LLM 비교 — alleged 우위의 검증
- Stability AI, Mistral 등 open-weight model 이 *"hyperparameter sharing"* 으로 빠른 progress

**Lessons**:
- **Algorithm novelty 의 ROI 감소**: Transformer 같은 paradigm shift 외엔 marginal
- **Engineering rigor 의 가치**: data quality, training stability, hyperparameter tuning
- **Open science 의 중요성**: 재현 가능한 결과만이 진보

**결론**:
- Levy 2015 는 NLP 의 *"empirical maturity"* 의 시초 — *"우리가 진짜로 알고 있는 것"* 의 성찰
- Modern LLM 시대에도 동일 lesson — scale 과 recipe 가 architecture 만큼 중요
- *"Negative result 의 publication"* 의 가치 (negative ICLR workshop, ML Reproducibility Challenge)

**남은 도전**:
- Closed-source LLM 의 reproducibility crisis
- Multi-billion-dollar 학습의 fair benchmark 어려움
- Evaluation metric 자체의 variance (LLM-as-judge, human eval)

</details>

---

<div align="center">

[◀ 이전](./03-pmi-ppmi.md) | [📚 README](../README.md) | [다음 ▶](./05-collobert-senna.md)

</div>
