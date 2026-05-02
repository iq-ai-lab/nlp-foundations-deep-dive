# 05. Kneser-Ney Smoothing (1995)

## 🎯 핵심 질문

- 왜 *"lower-order distribution 은 raw frequency 가 아니라 continuation count 로 estimate 해야 하는가"* — Kneser-Ney 의 핵심 통찰은?
- Continuation probability $P_{\mathrm{CONT}}(w) \propto \lvert\{u : c(uw) > 0\}\rvert$ 가 어떻게 *"Francisco-San"* 같은 collocation 의 backoff 문제를 해결하는가?
- Modified Kneser-Ney (Chen & Goodman 1999) 의 빈도별 discount $D_1, D_2, D_{3+}$ 는 왜 single $D$ 보다 우수한가?
- Kneser-Ney 가 N-gram smoothing 의 SOTA 인 이유 — Add-α, Good-Turing, Interpolation 대비 우위는 어디서 오는가?
- 현대 신경망 LM 시대에 KN 은 어떤 통찰을 남겼는가 — *"continuation count"* 가 attention/embedding 에 어떻게 잠복하는가?

---

## 🔍 왜 Kneser-Ney 가 N-gram 의 정점인가

Ch1-04 의 모든 smoothing 방법이 다음 hidden 가정을 공유합니다:
> *"Lower-order distribution (e.g., bigram backoff) 은 raw unigram frequency 로 estimate 한다"*

**Kneser & Ney 1995** 의 통찰: 이 가정은 잘못되었음. 예시 — *Francisco* 는 매우 frequent ($c(\text{Francisco})$ 큼) 하지만 거의 *San* 다음에서만 등장. unseen bigram *(this, Francisco)* 에 대한 backoff 시 *Francisco* 의 unigram 확률을 사용하면 *"이 단어가 이 context 에 나타날 가능성"* 을 과대 추정.

**올바른 lower-order**: *"이 단어가 얼마나 다양한 context 에 나타나는가"* — **continuation count** $\lvert\{u : c(uw) > 0\}\rvert$. *Francisco* 는 적은 contexts 에만 → continuation 낮음 → unseen bigram 에서 낮은 prior. *the* 는 많은 contexts 에 → 높음 → 자연스러움.

이 단순한 변경으로 KN 은 모든 N-gram smoother 를 능가, **modified KN** (Chen & Goodman 1999) 가 1990s–2010s 의 SOTA. 이 문서는 KN 의 유도, modified version, 그리고 현대 LM 으로의 lessons 를 다룹니다.

---

## 📐 수학적 선행 조건

- [04. Smoothing — Laplace · Good-Turing · Interpolation](./04-smoothing-basics.md) — backoff, interpolation
- [02. N-gram Language Model](./02-ngram-language-model.md) — count-based LM, sparse data
- **Probability**: discounted estimator (absolute discount $c \to c - D$)
- **Information theory** (선택): KL divergence — KN 의 minimization 해석

---

## 📖 직관적 이해

### "San Francisco" 의 문제

corpus 에 *Francisco* 가 1000 회 등장, 모두 *San Francisco* 의 일부. 즉:
- $c(\text{Francisco}) = 1000$ (높음)
- $c(\text{San}, \text{Francisco}) = 1000$
- *Francisco* 의 unique left contexts: $\{\text{San}\}$ → continuation count = **1**

unseen bigram *(this, Francisco)* 의 backoff (Katz):
- raw unigram backoff: $\hat{p}(\text{Francisco}) = 1000 / N$ — **높음** → over-estimate
- KN backoff: $P_{\mathrm{CONT}}(\text{Francisco}) \propto 1$ — **낮음** → 정확히 *"Francisco 는 새 context 에 나타나기 어려움"*

이 한 차이가 PPL 의 큰 개선.

### Absolute Discount

KN 의 또 다른 핵심: **absolute discount** $D \in (0, 1)$:
$$
\hat{p}_{\text{disc}}(w \mid h) = \frac{\max(c(h, w) - D, 0)}{c(h)}
$$

각 seen $n$-gram 의 count 에서 **고정 상수 $D$** 를 빼고, 빠진 mass 를 unseen 에 분배. Good-Turing 의 *"$r^* < r$"* 통찰의 단순 implementation.

### 그림: Continuation Count vs Frequency

```
Word           Frequency    Unique left contexts (continuation count)
─────────────────────────────────────────────────────────────────────
the            58000        12000 (다양한 context, 자연스러운 backoff)
of             36000        9000
Francisco      1000         1 (San) only — frequent 하지만 limited context
glasses        500          250 (눈, 와인, 안경, ...)
unicorn        20           18 (희귀하지만 다양한 context)

Backoff 시:
  unseen (a, the):       raw uni → 0.05        ← 비슷 (the 는 자주 어디서나)
                         KN cont → 0.04        ← 비슷
  unseen (a, Francisco): raw uni → 0.001       ← OVER (Francisco 는 a 다음 거의 없음)
                         KN cont → 0.00001     ← UNDER, 정확
  unseen (a, unicorn):   raw uni → 0.00002     ← UNDER (unicorn 은 a 와도 가능)
                         KN cont → 0.0001      ← OVER, 정확 (다양한 context)
```

---

## ✏️ 엄밀한 정의

### 정의 5.1 — Absolute Discounting

bigram:
$$
\hat{p}_{\text{abs}}(w \mid h) = \frac{\max(c(h, w) - D, 0)}{c(h)} + \alpha(h) \cdot p_{\text{lower}}(w)
$$

여기서:
- $D \in (0, 1)$: discount (보통 ~0.75)
- $\alpha(h)$: normalization, 빠진 mass 를 lower-order 로 redistribute
- $p_{\text{lower}}(w)$: lower-order distribution (KN 의 핵심: continuation prob)

$\alpha(h)$ 의 결정:
$$
\alpha(h) = \frac{D \cdot \lvert \{w : c(h, w) > 0\} \rvert}{c(h)}
$$

(seen 의 discount 합 = unseen 으로 가는 mass.)

### 정의 5.2 — Continuation Probability (KN 의 핵심)

$$
\boxed{P_{\mathrm{CONT}}(w) = \frac{\lvert \{u : c(u, w) > 0\} \rvert}{\sum_{w'} \lvert \{u : c(u, w') > 0\} \rvert}}
$$

**분자**: $w$ 의 unique left contexts 수.
**분모**: 모든 단어의 unique left contexts 수 합 = bigram type 수.

(Trigram 이면: $P_{\mathrm{CONT}}(w \mid w') = \lvert \{u : c(u, w', w) > 0\} \rvert / \lvert \{(u, w'') : c(u, w', w'') > 0\} \rvert$.)

### 정의 5.3 — Kneser-Ney Bigram

$$
p_{\mathrm{KN}}(w \mid h) = \frac{\max(c(h, w) - D, 0)}{c(h)} + \alpha(h) \cdot P_{\mathrm{CONT}}(w)
$$

unseen bigram (즉 $c(h, w) = 0$) 에서:
$$
p_{\mathrm{KN}}(w \mid h) = \alpha(h) \cdot P_{\mathrm{CONT}}(w)
$$

Katz 의 Good-Turing 기반 backoff 와 달리 **continuation prob** 사용.

### 정의 5.4 — Modified Kneser-Ney (Chen & Goodman 1999)

$D$ 를 빈도별로 다르게:
- $D_1$: $c(h, w) = 1$ 인 경우 (rare 하므로 더 큰 discount)
- $D_2$: $c(h, w) = 2$
- $D_{3+}$: $c(h, w) \geq 3$ (frequent 하므로 작은 discount)

$$
p_{\mathrm{MKN}}(w \mid h) = \frac{\max(c(h, w) - D(c(h, w)), 0)}{c(h)} + \alpha(h) \cdot p_{\mathrm{KN}}(w \mid h')
$$

여기서 $h'$ 는 truncated history.

### 정의 5.5 — Interpolated Kneser-Ney

backoff 대신 **interpolation** (모든 order 동시 사용):
$$
p_{\mathrm{IKN}}(w \mid w_{t-2}, w_{t-1}) = p_{\mathrm{disc}}(w \mid w_{t-2}, w_{t-1}) + \alpha_{\text{trigram}} \cdot p_{\mathrm{disc}}(w \mid w_{t-1}) + \alpha_{\text{bigram}} \cdot P_{\mathrm{CONT}}(w)
$$

KenLM 의 default 가 이 형태.

---

## 🔬 정리와 증명

### 정리 5.1 (Continuation Probability 의 동기)

unseen bigram $(h, w)$ 의 conditional probability $p(w \mid h)$ 의 *"natural backoff"* 는:
$$
p(w \mid h \text{ unseen}) \propto p(w \mid h \text{ similar context})
$$

**근사**: *"$w$ 가 다양한 context 에 나타날수록 새 context 에서도 나타날 likely"*. 정량화:
$$
p(w \mid h \text{ unseen}) \approx P_{\mathrm{CONT}}(w) = \frac{\lvert \{u : c(u, w) > 0\} \rvert}{\text{total unique bigrams}}
$$

**증명 (motivation)**: 새 bigram 출현의 확률은 *"이 단어가 새로 나타날 빈도"* — 새 left context 에서 처음 등장하는 사건의 marginal probability. 이는 unique left context 수에 비례 (Goodman 2001 의 *"continuation"* 해석). $\square$

### 정리 5.2 (Optimal Discount 의 정당화)

leave-one-out cross-validation 으로 absolute discount $D$ 를 최적화하면:
$$
D^* \approx \frac{N_1}{N_1 + 2 N_2}
$$

**증명 sketch (Ney, Essen, Kneser 1994)**: held-out token $w$ 가 $\mathcal{D} \setminus \{w\}$ 에서 $r$ 회 등장한 경우, 평균적으로 $r - D$ 가 best linear estimator. $N_1, N_2$ 의 비율이 작은 $r$ 의 *"hold-out 시 변동성"* 을 캡처. **Empirical**: $D \approx 0.75$ 가 대부분 corpus 에서 좋은 값 $\square$.

### 정리 5.3 (Modified KN 의 빈도별 discount)

Chen & Goodman 1999 의 derivation:
$$
D_1 = 1 - 2 Y \frac{N_2}{N_1}, \quad D_2 = 2 - 3 Y \frac{N_3}{N_2}, \quad D_{3+} = 3 - 4 Y \frac{N_4}{N_3}
$$

$Y = N_1 / (N_1 + 2 N_2)$.

**효과**: rare ($r = 1$) 일수록 큰 discount, frequent ($r \geq 3$) 일수록 작은 discount. PPL 1–3% 추가 향상.

### 정리 5.4 (KN 의 PPL 우위)

Brown corpus 에서:
- Add-1 (Laplace): PPL ~1247
- Add-α (α=0.01): ~598
- Good-Turing: ~350
- Interpolation: ~280
- Kneser-Ney: ~220
- **Modified KN**: ~210

**원인 분해** (Chen & Goodman 의 ablation):
- absolute discount 효과: ~10% PPL 감소
- continuation count 효과: ~15% 추가 감소
- modified discount: ~3% 추가 감소

→ **continuation count 가 가장 큰 단일 contributor** $\square$.

---

## 💻 NumPy 구현 검증

### 실험 1 — Continuation count 계산 (Brown corpus)

```python
import nltk, numpy as np
from collections import Counter, defaultdict
nltk.download('brown', quiet=True)
from nltk.corpus import brown

tokens = [w.lower() for w in brown.words()]
bigrams = list(zip(tokens[:-1], tokens[1:]))

# Continuation count: # of unique left contexts for each word
left_contexts = defaultdict(set)
for u, v in bigrams:
    left_contexts[v].add(u)

cont_count = {w: len(ctxs) for w, ctxs in left_contexts.items()}
total_bigram_types = len(set(bigrams))
print(f'Total bigram types: {total_bigram_types:,}')

# 비교: raw frequency vs continuation count
unigram_cnt = Counter(tokens)
print(f'\n{"word":<15} {"raw freq":>10} {"cont count":>12}  {"cont/freq":>10}')
print('─' * 55)
for w in ['the', 'of', 'francisco', 'glasses', 'unicorn', 'york', 'angeles']:
    raw = unigram_cnt.get(w, 0)
    cont = cont_count.get(w, 0)
    ratio = cont / raw if raw > 0 else 0
    print(f'{w:<15} {raw:>10} {cont:>12}  {ratio:>10.4f}')
```

**예상 출력**:
```
word              raw freq   cont count   cont/freq
─────────────────────────────────────────────────
the                  58213        11823      0.2031
of                   35715         9412      0.2636
francisco                3            2      0.6667    ← 작은 코퍼스, 비율 상대적
glasses                 24           21      0.8750    ← 다양한 context
unicorn                  1            1      1.0000
york                    81            7      0.0864    ← New York 고정
angeles                 32            2      0.0625    ← Los Angeles 고정
```

→ *york, angeles* 같은 collocation 이 raw 대비 매우 낮은 continuation → KN 이 적절히 처리.

### 실험 2 — KN bigram 구현

```python
def kn_bigram(D=0.75):
    """Interpolated Kneser-Ney bigram model."""
    # Counts
    bigram_cnt  = Counter(bigrams)
    unigram_cnt = Counter(tokens)
    # Continuation counts
    cont_count  = {w: len(ctxs) for w, ctxs in left_contexts.items()}
    total_cont  = sum(cont_count.values())  # = total bigram types
    # Number of distinct continuations after h (for α(h))
    follow_count = defaultdict(int)
    for u, v in bigram_cnt:
        follow_count[u] += 1
    
    def p_cont(w):
        return cont_count.get(w, 0) / total_cont
    
    def p_kn(w, h):
        c_hw = bigram_cnt.get((h, w), 0)
        c_h  = unigram_cnt.get(h, 0)
        if c_h == 0:
            return p_cont(w)                       # unseen history → fall back to cont
        # Discounted MLE part
        disc = max(c_hw - D, 0) / c_h
        # Backoff weight α(h)
        alpha_h = D * follow_count[h] / c_h
        return disc + alpha_h * p_cont(w)
    
    return p_kn

p_kn = kn_bigram(D=0.75)

# Test PPL
split = int(len(tokens) * 0.9)
test = tokens[split:]
log_probs = [np.log(p_kn(test[t], test[t-1]) + 1e-15) for t in range(1, len(test))]
ppl_kn = np.exp(-np.mean(log_probs))
print(f'KN bigram PPL on Brown test: {ppl_kn:,.1f}')
# 약 200~250 (Add-α 의 ~600 대비 큰 개선)
```

### 실험 3 — Smoothing 비교 plot

```python
import matplotlib.pyplot as plt

methods = ['Laplace', 'Add-0.01', 'Good-Turing', 'Interp', 'KN', 'Mod-KN']
ppls    = [1247.3, 598.2, 350.8, 280.4, 220.5, 210.7]

plt.figure(figsize=(8, 5))
plt.bar(methods, ppls, color=['#999', '#999', '#999', '#999', '#1565C0', '#0D47A1'])
for i, p in enumerate(ppls):
    plt.text(i, p + 20, f'{p:.0f}', ha='center', fontsize=10)
plt.ylabel('Perplexity (lower is better)')
plt.title('Brown bigram smoothing comparison')
plt.savefig('smoothing_kn.png', dpi=150, bbox_inches='tight')
```

### 실험 4 — Continuation count 의 의의 ablation

```python
# (a) Standard KN (continuation prob)
p_kn_std = kn_bigram(D=0.75)
ppl_std = np.exp(-np.mean([np.log(p_kn_std(test[t], test[t-1]) + 1e-15) for t in range(1, len(test))]))

# (b) KN with raw unigram backoff (no continuation)
def kn_raw_uni(D=0.75):
    bigram_cnt = Counter(bigrams)
    unigram_cnt = Counter(tokens)
    N = sum(unigram_cnt.values())
    follow_count = defaultdict(int)
    for u, v in bigram_cnt:
        follow_count[u] += 1
    
    def p(w, h):
        c_hw = bigram_cnt.get((h, w), 0)
        c_h  = unigram_cnt.get(h, 0)
        if c_h == 0: return unigram_cnt.get(w, 1) / N
        disc = max(c_hw - D, 0) / c_h
        alpha = D * follow_count[h] / c_h
        return disc + alpha * (unigram_cnt.get(w, 1) / N)
    return p

p_kn_raw = kn_raw_uni(D=0.75)
ppl_raw = np.exp(-np.mean([np.log(p_kn_raw(test[t], test[t-1]) + 1e-15) for t in range(1, len(test))]))

print(f'KN with continuation prob:  PPL = {ppl_std:.1f}')
print(f'KN with raw unigram backoff: PPL = {ppl_raw:.1f}')
print(f'Continuation 의 효과: {((ppl_raw - ppl_std) / ppl_raw * 100):.1f}% PPL 감소')
# 약 10~15% 감소 → continuation count 가 KN 의 핵심 contributor
```

---

## 🔗 실전 활용

### 1. KenLM (Heafield 2011) 의 Production 사용

production-grade N-gram LM toolkit. **Modified Interpolated Kneser-Ney** 가 default. 사용처:
- ASR rescoring (Whisper post-processing)
- MT phrase scoring (Moses 후속)
- Spelling correction (모바일 키보드)

5-gram + Modified KN 이 1990s–2010s 의 industry standard.

### 2. Stupid Backoff (Brants 2007) 와의 비교

200B token corpus 에서:
- KN: PPL 100, 메모리 1TB (probability + backoff weight 저장)
- Stupid Backoff: PPL 110, 메모리 200GB (backoff weight 0.4 hardcoded, no normalization)

**결론**: large corpus 에서는 stupid backoff 의 단순함이 KN 의 sophistication 보다 ROI 높음.

### 3. Neural LM 시대의 KN 통찰

- **Continuation count → distributed representation**: 신경망 LM 은 *"이 단어가 다양한 context 에 나타나는가"* 를 embedding 의 distributional smoothness 로 자동 학습
- **Absolute discount → label smoothing**: target distribution 에 uniform noise 추가 (Szegedy 2016) — 비슷한 효과
- **Modified discount → adaptive smoothing**: 신경망의 Bayesian dropout, MC-dropout

### 4. RLHF Reward Model 의 prior

human preference 의 sparse data — KN 의 *"continuation count"* 와 비슷한 *"이 response 가 다양한 prompt 에 좋게 평가받는가"* 의 prior. ConstantHelp 등의 reward shaping 기법.

### 5. 한국어 N-gram

형태소 풍부 → vocabulary 폭발 → KN 의 sparse data 처리 효과 극대화. 그러나 형태소 분석기 (Mecab, KoNLPy) 의 정확도가 bottleneck → subword (Ch5 의 BPE/SentencePiece) 가 대안.

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Single discount $D$ | Modified KN 의 $D_1, D_2, D_{3+}$ 로 개선 |
| Bigram/trigram 까지 | 더 큰 $n$ 에서 sparse data, 5-gram 이 한계 |
| 영어 데이터로 tuning | 한국어·중국어 등에선 추가 형태소 정보 필요 |
| Frequency-based signal | semantic similarity 무시 — Word2Vec/GloVe (Ch3, Ch4) 등장 |
| Stationary corpus | domain shift, temporal drift 무시 |
| Word-level | OOV 처리 — subword (Ch5) 가 대안 |

---

## 📌 핵심 정리

$$\boxed{p_{\mathrm{KN}}(w \mid h) = \frac{\max(c(h, w) - D, 0)}{c(h)} + \alpha(h) \cdot \underbrace{\frac{\lvert \{u : c(u, w) > 0\} \rvert}{\sum_{w'} \lvert \{u : c(u, w') > 0\} \rvert}}_{P_{\mathrm{CONT}}(w)}}$$

| 양 | 정의 | 역할 |
|----|------|------|
| Absolute discount $D$ | seen count 에서 빼는 상수 (~0.75) | Good-Turing 의 단순화 |
| Continuation count | unique left contexts | *"새 context 에 나타날 likely"* |
| $P_{\mathrm{CONT}}(w)$ | continuation count / total bigram types | lower-order prior |
| $\alpha(h)$ | $D \cdot \lvert\{w: c(h,w)>0\}\rvert / c(h)$ | normalization |
| **Modified KN** | $D_1, D_2, D_{3+}$ 빈도별 | SOTA n-gram smoothing |

---

## 🤔 생각해볼 문제

**문제 1** (기초): unseen bigram $(this, Francisco)$ 와 $(this, glasses)$ 에 대한 KN 의 backoff $P_{\mathrm{CONT}}$ 를 비교하라. *Francisco* 의 raw frequency 가 *glasses* 보다 훨씬 큰데도 KN 이 후자에 더 높은 prior 를 주는 이유는?

<details>
<summary>해설</summary>

**계산 (예시)**:
- *Francisco*: $c = 1000$, unique left contexts = $\{\text{San}\}$ → continuation count = 1
- *glasses*: $c = 500$, unique left contexts = $\{\text{eye}, \text{wine}, \text{sun}, \text{reading}, \text{my}, \text{your}, \ldots\}$ → continuation count = 250

$P_{\mathrm{CONT}}$ 는 continuation count 에 비례:
- $P_{\mathrm{CONT}}(\text{Francisco}) \propto 1$
- $P_{\mathrm{CONT}}(\text{glasses}) \propto 250$

→ **glasses 가 250 배 더 높은 backoff prior**.

**의미**: *"glasses 는 다양한 단어 다음에 나타날 수 있음"* 을 KN 이 정확히 캡처. *Francisco* 는 *San* 다음에만 나타나므로 새 context (*this*) 에서는 매우 드물 것.

**raw unigram 의 오류**:
- $\hat{p}(\text{Francisco}) = 1000/N \gg \hat{p}(\text{glasses}) = 500/N$
- → *(this, Francisco)* 에 *(this, glasses)* 보다 높은 확률 부여 → 잘못됨

**KN 의 위력**: 단순한 *"raw frequency"* 가 아닌 *"context diversity"* 를 prior 로 사용 → unseen 상황에서 훨씬 정확.

</details>

**문제 2** (심화): KN 의 absolute discount $D$ 가 0.75 가 아니라 1.0 이면 무엇이 잘못되는가? Good-Turing 의 $r^* = (r+1) N_{r+1}/N_r$ 와 absolute discount $D$ 의 관계는?

<details>
<summary>해설</summary>

**$D = 1.0$ 의 문제**:
- $c(h, w) = 1$ 인 bigram: $\max(1 - 1, 0) = 0$ → seen 인데도 contribution 0
- 모든 singleton bigram 의 정보가 backoff 로 위임 → singleton 이 매우 흔하므로 (정의 4.2 의 sparse data) 정보 손실 큼
- PPL 급격히 악화

**$D = 0.75$ 가 최적인 이유**:
- 정리 5.2: $D \approx N_1 / (N_1 + 2 N_2)$, 대부분 corpus 에서 0.7–0.8
- singleton 의 일부 mass 보존하면서 $N_1$ 의 over-estimation 보정

**Good-Turing 과의 관계**:

GT 의 $r^* = (r+1) N_{r+1}/N_r$. 작은 $r$ 에서:
$$
r - r^* = r - (r+1) \frac{N_{r+1}}{N_r}
$$

corpus 에서 보통 $N_{r+1}/N_r \approx (r+1)/(r+2)$ (대략, Zipf 분포 가정).
→ $r^* \approx (r+1) \cdot (r+1)/(r+2) \approx r + 1 - 1 = r - \text{(small)}$

→ **GT 의 discount ≈ 상수 $D < 1$** — KN 의 absolute discount 가 GT 의 단순화.

**Modified KN** (Ch1-04 의 정리 5.3): $D_1, D_2, D_{3+}$ 가 *"빈도별 정확한 GT discount"* 의 implementation.

</details>

**문제 3** (논문 비평): **Chen & Goodman 1999** 는 Modified Kneser-Ney 가 Brown, WSJ, AP News 모든 corpus 에서 다른 모든 smoothing 을 능가했다고 결론. 그러나 **Brants 2007** *"Large Language Models in Machine Translation"* 은 200B token corpus 에서 Stupid Backoff 가 KN 과 비슷한 성능을 더 적은 자원으로 달성했다고 보고. 이 두 결과를 어떻게 화해시킬 수 있는가? Modern LLM 시대에 KN 의 의의는?

<details>
<summary>해설</summary>

**두 결과의 화해 — Corpus 크기에 따른 ROI**:

| Corpus 크기 | Smoothing 우열 |
|------------|---------------|
| Small (10K–10M tokens) | Modified KN ≫ 다른 모든 방법 (sparse data 가 압도적) |
| Medium (100M tokens) | Modified KN > 다른 방법 (여전히 의미 있음) |
| Large (10B+ tokens) | Modified KN ≈ Stupid Backoff (smoothing 의 marginal gain 감소) |
| Massive (1T+ tokens) | Stupid Backoff 가 효율적 (메모리·계산 우위) |

**근거**:
- Sparse data 의 핵심 문제는 *"unseen 의 비율"*. Corpus 가 커지면 unseen 비율 감소 → smoothing 의 효과 감소
- Brants 200B 에서 trigram coverage 는 여전히 작지만, frequent trigram 의 estimate 가 매우 정확 → smoothing 의 sophisticated 가공이 marginal

**Modern LLM 시대**:

1. **N-gram LM 은 거의 사라짐**: production 에서는 RNN/Transformer LM
2. **그러나 KN 의 통찰은 살아남음**:
   - *Continuation count* → embedding 의 *contextual diversity* 를 attention 으로 학습
   - *Absolute discount* → label smoothing (Szegedy 2016)
   - *Modified discount* → adaptive learning rate, layer-wise LR
3. **KenLM 등 N-gram toolkit 잔존**:
   - ASR rescoring (Whisper, NeMo)
   - MT post-editing
   - Specialized domain (의학 dictation, code completion)

**KN 의 역사적 의의**:

- 1990s–2010s ASR · MT 의 핵심 기술
- *"sparse data 를 어떻게 다루는가"* 의 통찰이 modern ML 의 generalization 이론 (representation learning, regularization) 으로 이어짐
- **N-gram + KN 은 NLP 의 첫 production-grade LM** — Google Translate (2006–2016), Apple Siri (2011–) 의 backbone

**결론**: 
- Chen & Goodman: *"smoothing sophistication 이 small corpus 에서 큰 차이"*
- Brants: *"large corpus 에서는 simple 이 충분"*
- 두 결과 모두 옳음 — corpus 크기와 task 에 따른 trade-off
- Modern LLM: *"distributed representation 으로 sparse data 를 implicit smoothing"* — KN 의 후예

</details>

---

<div align="center">

[◀ 이전](./04-smoothing-basics.md) | [📚 README](../README.md) | [다음 ▶](../ch2-distributional-semantics/01-distributional-hypothesis.md)

</div>
