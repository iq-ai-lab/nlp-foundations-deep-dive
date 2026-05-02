# 03. PMI — Pointwise Mutual Information

## 🎯 핵심 질문

- $\mathrm{PMI}(w, c) = \log[p(w, c) / (p(w) p(c))]$ 의 정보이론적 의미는 무엇인가 — independence 대비 association 의 정량화?
- 왜 raw co-occurrence count 보다 PMI 가 distributional similarity 의 좋은 신호인가 — frequent word bias 제거?
- PMI 가 음수가 되는 경우 (anti-correlated) 의 의미와 PPMI ($\max(\mathrm{PMI}, 0)$) 가 standard 인 이유?
- PMI 가 어떻게 Word2Vec (Ch3-05 의 Levy & Goldberg 정리), GloVe (Ch4) 와 직접 연결되는가?
- *Smoothed PMI*, *context distribution smoothing*, *shifted PPMI* 등 PMI 변형의 동기?

---

## 🔍 왜 PMI 가 Distributional Embedding 의 핵심인가

Ch2-01 의 word-context matrix 의 raw count $X_{ij} = c(w_i, c_j)$ 는 두 문제:

1. **Frequent word bias**: *the* 는 모든 단어와 자주 등장 → $X_{i, \text{the}}$ 가 모든 $i$ 에 대해 큼 → similarity 의 dominant 요인이지만 의미 정보 없음
2. **Indirect signal**: $c(w, c)$ 자체는 *"$w$ 가 $c$ 와 함께 나타날 frequency"* — 그러나 *"기대보다 얼마나 더 자주 나타나는가"* (association strength) 가 의미적 신호의 본질

**Pointwise Mutual Information (PMI)** (Church & Hanks 1990) 가 답:
$$
\mathrm{PMI}(w, c) = \log \frac{p(w, c)}{p(w) p(c)}
$$

$p(w, c) = p(w) p(c)$ (independence) 면 PMI = 0. 함께 자주 등장 ($p(w, c) \gg p(w) p(c)$) 이면 PMI > 0. 거의 안 함께 ($p(w, c) \ll p(w) p(c)$) 이면 PMI < 0.

**핵심 통찰**: *the* 는 모든 단어와 자주 등장하지만 그 비율이 *the* 의 marginal 만큼 — PMI ≈ 0. 반면 *San* 과 *Francisco* 는 둘 다 그렇게 frequent 하지 않지만 거의 항상 함께 → PMI 매우 높음. **Frequency-corrected association**.

이 문서는 PMI 의 정의, 정보이론적 의미, PPMI 의 정당화, 그리고 Word2Vec/GloVe 와의 연결을 다룹니다. **Ch3-05 의 Levy & Goldberg (2014) 정리** — *"SGNS = shifted PMI matrix factorization"* — 의 토대.

---

## 📐 수학적 선행 조건

- [01. Distributional Hypothesis](./01-distributional-hypothesis.md) — word-context matrix
- [02. Term-Document Matrix · LSA](./02-lsa-svd.md) — TF-IDF 와 PMI 의 관계 (Ch2-02 문제 2)
- **Information Theory Deep Dive**: mutual information $I(X; Y) = \mathbb{E}[\log(p(X, Y)/(p(X) p(Y)))]$
- **Probability**: joint, marginal, conditional distribution

---

## 📖 직관적 이해

### Independence baseline

두 사건이 독립이면:
$$
p(A \cap B) = p(A) p(B)
$$

→ 함께 등장한 횟수 = $N \cdot p(A) p(B)$ (expected count under independence).

**PMI** 는 이 baseline 으로부터의 deviation 의 log:
$$
\mathrm{PMI}(w, c) = \log \frac{\text{actual co-occurrence}}{\text{expected under independence}}
$$

### Frequent Word Correction

*the* 는 corpus 의 5% 차지 ($p(\text{the}) = 0.05$). *cat* 은 0.01%. 
- *the cat* 의 co-occurrence: $p(\text{the}, \text{cat}) \approx ?$
- Expected under independence: $0.05 \cdot 0.0001 = 5 \cdot 10^{-6}$
- Actual: $\approx 5 \cdot 10^{-6}$ (실제로 *the* 다음에 *cat* 이 와도 *cat* 의 marginal 만큼만)

→ **PMI(the, cat) ≈ 0** — 의미적 association 없음.

반면 *San Francisco*:
- $p(\text{San}) = 10^{-5}$, $p(\text{Francisco}) = 10^{-5}$
- Expected: $10^{-10}$
- Actual: $10^{-5}$ (거의 항상 함께)
- PMI = $\log(10^{-5}/10^{-10}) = \log(10^5) \approx 11.5$ — 매우 강한 association

### 그림: PMI 의 정량적 해석

```
          actual / expected
PMI = log ─────────────────
                1
                
   PMI = +∞ : 완벽한 collocation (Francisco 는 항상 San 다음)
   PMI = +5 : 32 배 더 자주 (32 = e^5)
   PMI = +1 : 2.7 배 더 자주
   PMI =  0 : independent
   PMI = -1 : 2.7 배 덜 자주
   PMI = -∞ : 절대 함께 안 나타남

PPMI = max(PMI, 0):
   negative PMI 는 sparse data 에서 noisy → 0 으로 clip
```

---

## ✏️ 엄밀한 정의

### 정의 3.1 — Pointwise Mutual Information (PMI)

word-context pair $(w, c)$ 에 대해:
$$
\boxed{\mathrm{PMI}(w, c) = \log \frac{p(w, c)}{p(w) p(c)}}
$$

probabilities 는 corpus 에서 estimate:
- $p(w, c) = \#(w, c) / \lvert D \rvert$ — total context pairs
- $p(w) = \#(w) / \lvert D \rvert = \sum_c \#(w, c) / \lvert D \rvert$
- $p(c) = \#(c) / \lvert D \rvert = \sum_w \#(w, c) / \lvert D \rvert$

(여기서 $\lvert D \rvert$ 는 corpus 의 word-context pair 총 수, sliding window 의 경우 $T \cdot 2m$ 정도.)

### 정의 3.2 — Mutual Information (Aggregate)

PMI 의 기대값 = mutual information:
$$
I(W; C) = \sum_{w, c} p(w, c) \mathrm{PMI}(w, c)
$$

**의미**: $W$ 와 $C$ 가 평균적으로 얼마나 dependent. $I(W; C) = 0 \iff$ independent. $I(W; C) > 0$ → 의미 있는 association.

### 정의 3.3 — Positive PMI (PPMI)

$$
\boxed{\mathrm{PPMI}(w, c) = \max(\mathrm{PMI}(w, c), 0)}
$$

negative PMI 를 0 으로 clip. 정당화:
- Negative association 은 sparse data 에서 unreliable
- Sparse matrix 유지 (대부분 entry 가 0)
- Empirically PPMI 가 PMI 보다 distributional similarity 우수

### 정의 3.4 — PMI 의 식 변형

$$
\mathrm{PMI}(w, c) = \log p(w, c) - \log p(w) - \log p(c)
$$

또는:
$$
\mathrm{PMI}(w, c) = \log p(c \mid w) - \log p(c) = \log p(w \mid c) - \log p(w)
$$

(symmetric 형태.)

count form:
$$
\mathrm{PMI}(w, c) = \log \frac{\#(w, c) \cdot \lvert D \rvert}{\#(w) \cdot \#(c)}
$$

### 정의 3.5 — Shifted PMI (Levy & Goldberg 2014)

$$
\mathrm{SPPMI}_k(w, c) = \max(\mathrm{PMI}(w, c) - \log k, 0)
$$

$k$ 는 shift 상수. **Ch3-05** 에서 SGNS 의 implicit MF 가 정확히 이 형태임이 증명됨.

### 정의 3.6 — Context Distribution Smoothing

raw $p(c)$ 대신 smoothed:
$$
p_\alpha(c) = \frac{\#(c)^\alpha}{\sum_{c'} \#(c')^\alpha}, \quad \alpha = 0.75
$$

PMI:
$$
\mathrm{PMI}_\alpha(w, c) = \log \frac{p(w, c)}{p(w) p_\alpha(c)}
$$

frequent context 의 weight 감소 — Levy 2015 의 best-practice.

---

## 🔬 정리와 증명

### 정리 3.1 (PMI = 0 ⇔ Independence)

$$
\mathrm{PMI}(w, c) = 0 \iff p(w, c) = p(w) p(c)
$$

**증명**: $\log(p(w, c)/p(w) p(c)) = 0 \iff p(w, c)/p(w) p(c) = 1 \iff p(w, c) = p(w) p(c)$ — 정의에 의해 두 random variable 이 independent $\square$.

### 정리 3.2 (PMI 의 정보이론적 분해)

$$
\mathrm{PMI}(w, c) = \log p(c \mid w) - \log p(c) = -\log p(c) - (-\log p(c \mid w)) = h(c) - h(c \mid w)
$$

여기서 $h(\cdot) = -\log p(\cdot)$ 는 self-information.

**의미**: PMI 는 *"$w$ 를 알았을 때 $c$ 의 surprise (self-information) 가 얼마나 줄어드는가"*. 큰 PMI = $w$ 가 $c$ 의 강한 predictor.

### 정리 3.3 (PMI 의 기대값 = Mutual Information)

$$
I(W; C) = \mathbb{E}_{(w, c) \sim p}[\mathrm{PMI}(w, c)] = \sum_{w, c} p(w, c) \log \frac{p(w, c)}{p(w) p(c)}
$$

**증명**: 직접 정의 비교 $\square$.

**의미**: PMI 는 mutual information 의 *"pointwise"* version — 특정 pair 의 contribution.

### 정리 3.4 (PMI 의 Sparse Data 한계)

$\#(w, c) = 0$ (unseen pair) 일 때:
$$
\mathrm{PMI}(w, c) = \log 0 = -\infty
$$

이는 *"absolute negative association"* 으로 해석 가능하지만, sparse corpus 에선 **단지 sample size 부족** 일 가능성 — *"unobserved ≠ impossible"*.

**해결**:
- **PPMI**: $\max(\mathrm{PMI}, 0) = 0$ for unseen
- **Smoothing**: Add-α 또는 Bayesian prior
- **Shifted PMI**: $-\log k$ shift — Word2Vec 의 implicit smoothing

### 정리 3.5 (PMI Matrix Factorization 과 Word2Vec)

(미리보기, Ch3-05 의 자세한 증명) Skip-gram with Negative Sampling (SGNS) 의 optimal solution 은 다음과 등가:
$$
\boldsymbol{w}^{\top} \boldsymbol{c} = \mathrm{PMI}(w, c) - \log k
$$

여기서 $k$ 는 negative sample 수. → **PMI matrix 의 implicit low-rank factorization**.

**의의**: distributional embedding 의 **두 시각** (count-based PMI, prediction-based NN) 이 통합 — 이론적으로 같은 것.

---

## 💻 NumPy 구현 검증

### 실험 1 — Brown corpus 에서 PMI matrix

```python
import nltk, numpy as np
from collections import Counter
nltk.download('brown', quiet=True)
from nltk.corpus import brown

tokens = [w.lower() for w in brown.words()]

# Vocabulary: top 5000
unigram_cnt = Counter(tokens)
V = [w for w, _ in unigram_cnt.most_common(5000)]
w2i = {w: i for i, w in enumerate(V)}
V_size = len(V)
N_total = sum(unigram_cnt[w] for w in V)

# Co-occurrence with sliding window ±5
window = 5
co_count = np.zeros((V_size, V_size))
for t, w in enumerate(tokens):
    if w not in w2i: continue
    i = w2i[w]
    for dt in range(-window, window + 1):
        if dt == 0 or t + dt < 0 or t + dt >= len(tokens): continue
        c = tokens[t + dt]
        if c in w2i:
            co_count[i, w2i[c]] += 1

D_total = co_count.sum()
print(f'Total context pairs: {D_total:,.0f}')

# PMI = log[ p(w, c) / (p(w) p(c)) ]
#     = log[ #(w, c) * D / (#(w) * #(c)) ]
w_counts = co_count.sum(axis=1)                       # marginal of w
c_counts = co_count.sum(axis=0)                       # marginal of c
PMI = np.log((co_count * D_total + 1e-10) / (w_counts[:, None] * c_counts[None, :] + 1e-10))
PPMI = np.maximum(PMI, 0)
print(f'PPMI sparsity: {(PPMI == 0).mean():.2%}')     # ~80% — sparse 유지
```

### 실험 2 — PPMI 로 word similarity

```python
def cos_sim(v1, v2):
    return v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10)

def most_similar_ppmi(word, top=5):
    if word not in w2i: return []
    i = w2i[word]
    sims = [(V[j], cos_sim(PPMI[i], PPMI[j])) for j in range(V_size) if j != i]
    return sorted(sims, key=lambda x: -x[1])[:top]

for w in ['cat', 'computer', 'happy', 'water']:
    if w in w2i:
        print(f"\nPPMI neighbors of '{w}':")
        for nbr, sim in most_similar_ppmi(w, 5):
            print(f'  {nbr:<15} ({sim:.4f})')
```

raw count 보다 의미적으로 더 깨끗한 cluster — *the, a, of* 등 frequent word 의 noise 제거.

### 실험 3 — PMI vs raw count (frequent word bias)

```python
# 'the' 는 모든 단어와 함께 나타남 → raw count 큼
# PMI 는 0 에 가까움 → independence
i_cat = w2i['cat']
i_the = w2i['the']

print(f'Raw co-occurrence cat-the: {co_count[i_cat, i_the]:.0f}')
print(f'PMI cat-the:    {PMI[i_cat, i_the]:.4f}   (≈ 0, independent)')
print(f'PPMI cat-the:   {PPMI[i_cat, i_the]:.4f}')

# 'San' 와 'Francisco' (소문자 san, francisco)
i_s, i_f = w2i.get('san'), w2i.get('francisco')
if i_s is not None and i_f is not None:
    print(f'\nRaw san-francisco: {co_count[i_s, i_f]:.0f}')
    print(f'PMI  san-francisco: {PMI[i_s, i_f]:.4f}   (큼, strong collocation)')
    print(f'PPMI san-francisco: {PPMI[i_s, i_f]:.4f}')
```

**예상 출력**:
```
Raw co-occurrence cat-the:    24
PMI cat-the:                  0.32        ← 거의 0 (the 는 모든 단어와 자주)
Raw san-francisco:            12
PMI  san-francisco:           7.85        ← 매우 큼 (collocation)
```

### 실험 4 — Shifted PPMI (Word2Vec 미리보기)

```python
def shifted_ppmi(PMI, k=5):
    return np.maximum(PMI - np.log(k), 0)

SPPMI_5 = shifted_ppmi(PMI, k=5)
print(f'Shifted PPMI (k=5) sparsity: {(SPPMI_5 == 0).mean():.2%}')
# k 클수록 sparse — 더 strict 한 association threshold

# Word2Vec (k=5, 표준) 의 implicit factorization 이 정확히 이 matrix
# Ch3-05 에서 자세히
```

---

## 🔗 실전 활용

### 1. Word2Vec 의 이론적 기반 (Ch3-05)

Levy & Goldberg 2014: SGNS = SPPMI matrix factorization. PMI 가 distributional embedding 의 **본질적 신호**.

### 2. GloVe 의 동기 (Ch4-02)

Pennington 2014: GloVe objective $w_i^{\top} \tilde{w}_j = \log P_{ik}$ 가 PMI 의 ratio formulation 에서 도출. PMI 와 직접 연결.

### 3. WordPiece Tokenizer (Ch5-03)

Schuster 2012: subword merge 기준으로 PMI 사용 — $\arg\max_{(a, b)} P(ab)/(P(a) P(b))$ 가 PMI 와 동일 식. 정보이론적 merge.

### 4. Collocation Extraction

natural language processing 의 고전 task — *"strong collocation"* 발견 (e.g., *crystal clear, bitter cold*). PMI threshold 기반.

### 5. Information Retrieval 의 query expansion

query 의 단어와 PMI 높은 단어를 자동 추가 → recall 향상.

### 6. Cross-lingual / cross-modal alignment

영어-한국어 parallel corpus 에서 PMI(영어 단어, 한국어 단어) 로 alignment — 초기 statistical MT (IBM Model 1, Brown 1993).

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Sparse data → unseen pair = 0 | $\log 0 = -\infty$ → PPMI 의 max(·, 0) |
| Frequent word bias 미해결 | $p(c)$ smoothing ($\alpha = 0.75$, Levy 2015) |
| 단어 단위 vector | polysemy — contextual (BERT) |
| Bag-of-context (순서 무시) | syntactic context (dependency parsing, Levy 2014) |
| 선형 분해 (PPMI + SVD) | NN 의 비선형성 — Word2Vec, GloVe |
| Single granularity | subword PMI (BPE, WordPiece) — Ch5 |
| Stationary | corpus 의 시간·domain 변동 무시 |

---

## 📌 핵심 정리

$$\boxed{\mathrm{PMI}(w, c) = \log \frac{p(w, c)}{p(w) p(c)}, \qquad \mathrm{PPMI}(w, c) = \max(\mathrm{PMI}(w, c), 0)}$$

| 양 | 정의 | 의미 |
|----|------|------|
| $\mathrm{PMI}(w, c)$ | $\log[p(w,c)/(p(w)p(c))]$ | independence 대비 association |
| $\mathrm{PPMI}(w, c)$ | $\max(\mathrm{PMI}, 0)$ | sparse-friendly, distributional 표준 |
| Mutual info $I(W; C)$ | $\mathbb{E}[\mathrm{PMI}]$ | aggregate dependency |
| Shifted PMI | $\mathrm{PMI} - \log k$ | Word2Vec implicit factorization |
| Smoothed PMI ($\alpha$) | $p_\alpha(c) \propto \#(c)^{0.75}$ | frequent context 보정 |

---

## 🤔 생각해볼 문제

**문제 1** (기초): corpus 에서 *the* 와 *cat* 의 marginal probability 가 각각 0.05 와 0.001 이고, 함께 나타날 expected count (under independence) 는 $N \cdot 0.05 \cdot 0.001 = 5 \cdot 10^{-5} N$. 만약 actual count 가 정확히 이 값이라면 PMI 는?

<details>
<summary>해설</summary>

**계산**:
$$
\mathrm{PMI}(\text{the, cat}) = \log \frac{p(\text{the, cat})}{p(\text{the}) p(\text{cat})}
$$

actual count = expected count → $p(\text{the, cat}) = p(\text{the}) p(\text{cat})$ → PMI = $\log 1 = 0$.

**의미**: *the* 는 *cat* 과 함께 자주 나타나지만 (raw count 크지만), 그 비율이 *the* 의 일반적 frequency 와 정확히 같음 → **independence**, 의미적 association 없음.

**일반화**: PMI 는 *"$w$ 의 marginal frequency 를 통제한 association"*. 모든 단어와 함께 자주 나타나는 *the, a, of* 등의 **frequent word bias** 를 제거.

이것이 raw count matrix 의 row 가 *"the column 의 dominance"* 로 dominated 되는 반면, PMI matrix 가 **clean distributional similarity** 를 제공하는 이유.

</details>

**문제 2** (심화): **negative PMI** 는 *"두 단어가 expected 보다 덜 함께 나타남"* — 의미적으로 어떤 pair 가 negative PMI 일까? 왜 negative PMI 가 sparse corpus 에서 unreliable 하고, PPMI ($\max$) 가 표준이 되었는가?

<details>
<summary>해설</summary>

**Negative PMI 의 의미**:
- $p(w, c) < p(w) p(c)$ → *"기대보다 덜"*
- 예: *"the"* 와 *"of"* — 둘 다 frequent 이지만 같은 syntactic position (둘 다 functional word). corpus 에서 직접 인접 적음 → PMI < 0
- 또는 의미적으로 antonym 이지만 같은 context 에 안 나타남 — 그러나 흔히 antonym 도 같은 context (*"hot"* 과 *"cold"* 둘 다 *"weather is ___"* context) → PMI > 0

**Sparse data 에서의 unreliability**:
- corpus 에 한 번도 안 나타남 ($\#(w, c) = 0$) → PMI $= -\infty$
- corpus 작으면 unseen 이 sample 부족 때문일 가능성, 진짜 negative 인지 모름
- → **negative PMI 는 noise 가 압도적**

**PPMI 의 정당화**:
1. **Sparse 유지**: 대부분 unseen → 0 → matrix 의 95%+ sparsity → 효율적 저장·계산
2. **Empirical 우위**: Bullinaria & Levy 2007 의 systematic comparison — PPMI 가 raw PMI 보다 word similarity, analogy 모두 우수
3. **Theoretical**: ReLU 같은 nonlinearity — *"negative association 은 noise"* 의 가정

**Levy & Goldberg 2014** (Ch3-05) 의 발견:
- SGNS 의 implicit factorization = **shifted PMI** ($\mathrm{PMI} - \log k$), $k$ = negative samples 수
- $k = 5 \sim 20$ → shift $\log 5 \approx 1.6$ → PMI 의 약한 association 자동 탈락
- → SGNS 는 **PPMI 의 NN 버전**

**예외 (negative 가 의미 있는 경우)**:
- antonym detection: 진정한 antonym 은 sometimes negative PMI
- semantic differential: *good-bad*, *light-dark* 같은 dimension
- → 특수 task 에선 raw PMI 사용

**결론**: PPMI 는 *"general distributional embedding 을 위한 합리적 default"*. Word2Vec, GloVe 모두 implicit 으로 같은 truncation.

</details>

**문제 3** (논문 비평): **Levy 2015** *"Improving Distributional Similarity with Lessons Learned from Word Embeddings"* 는 PPMI + SVD 가 SGNS 와 동등 성능임을 보였다. 이는 *"Word2Vec 의 magic 은 사실 PMI"* 라는 의미인가, 아니면 두 접근이 본질적으로 다른가? Hyperparameter (window, negative sampling, smoothing) 의 역할은?

<details>
<summary>해설</summary>

**Levy 2015 의 주요 결과**:

| Method | Word similarity | Analogy |
|--------|----------------|---------|
| Raw PPMI | 0.65 | 0.30 |
| PPMI + SVD | 0.72 | 0.55 |
| SGNS (Word2Vec) | 0.73 | 0.58 |
| GloVe | 0.71 | 0.60 |

→ **거의 동등 성능**, hyperparameter 만 같으면.

**"Word2Vec 의 magic 은 PMI 인가"**?

**Yes (주된 입장)**:
- Levy & Goldberg 2014 의 정리: SGNS optimal = shifted PMI MF
- → SGNS 는 PMI matrix 의 SGD-based factorization
- LSA + PMI 가 같은 정보 가지면 같은 결과

**No (반대 입장)**:
- SGNS 의 NN 학습이 SVD 와 다른 inductive bias
- SGD 의 implicit regularization (Gunasekar 2017): low-rank, low-norm bias
- Negative sampling 의 stochastic 성질이 SVD 의 deterministic 과 다른 noise 처리

**Hyperparameter 의 역할 (Levy 2015 의 핵심)**:

같은 PMI 신호 다루더라도 hyperparameter 가 결과 좌우:
1. **Context window**: 좁을수록 syntactic, 넓을수록 topical
2. **Dynamic context window** (Word2Vec 의 default): random sub-window, position-weighted
3. **Subsampling** ($p(\text{discard}|w) = 1 - \sqrt{t/p(w)}$): frequent word downweighting
4. **Context distribution smoothing** ($p_\alpha(c) \propto \#(c)^{0.75}$): rare context boost
5. **Eigenvalue weighting** (SVD 의 $U \Sigma^{0.5}$ vs $U \Sigma$): symmetric vs asymmetric

이 모든 hyperparameter 가 **두 접근 간 격차의 대부분을 설명**.

**결론** (Levy 2015 의 통찰):
- *"Word2Vec is not a magic algorithm"* — PMI-based count + SVD 도 비슷한 결과
- 두 접근의 차이는 **알고리즘이 아니라 hyperparameter 와 preprocessing**
- → distributional embedding 은 **PMI 의 다른 implementation**

**현대적 의의**:
- Pretrained LM (BERT, GPT) 도 비슷한 통찰: scale + recipe 가 구체적 architecture 보다 중요 (Kaplan 2020 scaling law)
- 알고리즘 novelty 대신 careful tuning 의 가치
- *"Negative results 의 가치"* — *"이것도 안 되더라"* 보다 *"이것도 됨"* 이 통찰

**결론**: PMI 는 distributional embedding 의 **최소공통분모** — 모든 알고리즘이 결국 이 신호를 다른 방법으로 추출. *"Word2Vec 의 magic"* 은 알고리즘이 아니라 ① PMI 신호의 활용 + ② SGD 의 efficient training + ③ careful hyperparameter tuning 의 결합.

</details>

---

<div align="center">

[◀ 이전](./02-lsa-svd.md) | [📚 README](../README.md) | [다음 ▶](./04-word-context-embedding.md)

</div>
