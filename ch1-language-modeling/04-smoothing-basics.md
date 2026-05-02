# 04. Smoothing — Laplace · Good-Turing · Interpolation

## 🎯 핵심 질문

- MLE 의 sparse data 문제 ($p = 0$ for unseen $n$-grams) 를 어떻게 해결하는가 — **smoothing** 의 일반 원리는?
- Add-1 (Laplace) smoothing 의 단순성과 한계 ($\lvert V \rvert$ 큰 경우 mass 과대 분배) 는?
- Good-Turing estimation 의 *"$r$ 회 본 사건의 진짜 확률은 $(r+1) N_{r+1}/N_r$"* 통찰의 정당화는?
- Interpolation 과 backoff 의 차이 — 두 접근의 장단점은?
- 왜 이 기법들이 모두 Kneser-Ney (Ch1-05) 의 step-stones 인가?

---

## 🔍 왜 Smoothing 이 N-gram 의 핵심 문제인가

Ch1-02 의 **MLE 의 한계**:
$$
\hat{p}_{\text{MLE}}(w \mid h) = \frac{c(h, w)}{c(h)}
$$

count $c(h, w) = 0$ 이면 $p = 0$ → sentence 전체 likelihood = 0. test sentence 의 거의 모든 trigram 이 unseen (Ch1-02 정리 2.2) 이므로 **MLE 는 실용 불가**.

**Smoothing 의 일반 원리**:
> *"Seen events 의 probability mass 를 약간 줄이고, 줄인 만큼 unseen events 에 분배"*

이는 **Bayesian prior** 의 frequentist 해석 — Dirichlet prior 를 multinomial likelihood 에 추가 → posterior 가 자동으로 smoothed.

이 문서는 세 classic smoothing — Laplace, Good-Turing, Interpolation — 을 다루고 각각의 이론적 정당화와 한계를 분석합니다. Ch1-05 의 Kneser-Ney 가 이들의 lessons 를 종합한 결과.

---

## 📐 수학적 선행 조건

- [02. N-gram Language Model](./02-ngram-language-model.md) — MLE, sparse data, sentence probability
- [03. Perplexity 와 Cross-Entropy](./03-perplexity-cross-entropy.md) — PPL 비교
- **Probability**: Dirichlet distribution, conjugate prior, posterior
- **Probability**: Good-Turing 의 hold-out estimator
- (선택) **Information theory** — KL divergence (interpolation 의 EM 학습)

---

## 📖 직관적 이해

### Smoothing 의 비유: 음식 나누기

100 명에게 100 개의 사과를 나눠주는 상황. **MLE**: 본 사람은 봐서 그만큼 받음 (50 명이 1 개씩, 50 명이 2 개씩 본 적 있다 → 정확히 그만큼). 새 사람이 오면 0 개. **Laplace**: 모두에게 1 개씩 더 줘서 시작 (101 명이 모두 최소 1 개) → 본 사람도 약간 줄지만, 새 사람도 받음.

### Add-1 vs Add-α

Add-1 은 vocabulary $V = 50{,}000$ 에서 너무 강함 — bigram 의 unseen pair 에 너무 많은 mass. Add-$\alpha$ ($0 < \alpha < 1$) 가 일반 형태:
$$
\hat{p}(w \mid h) = \frac{c(h, w) + \alpha}{c(h) + \alpha V}
$$

$\alpha$ 작을수록 MLE 에 가까움.

### Good-Turing 의 통찰

*"$r$ 번 본 사건의 진짜 확률은 $r$ 보다 약간 작다"* — 그 차이를 $r+1$ 번 본 사건의 수 $N_{r+1}$ 로 추정.

직관: corpus 를 두 번 sample → 한 번에 $r$ 회 본 사건이 다음에 평균 몇 번 보일지. **Held-out estimator**: hold-out 의 평균 빈도 = $r^* = (r+1) N_{r+1}/N_r$.

### 그림: Smoothing 의 mass redistribution

```
MLE:                    Smoothed (Laplace):
  ████████              ███████  ▒
  ████                  ████  ▒▒
  ████                  ███▒▒▒▒
  ██                    ██▒▒▒▒▒
  ██                    ██▒▒▒▒▒
                        ▒▒▒▒▒▒▒  (unseen, gets some mass)
                        ▒▒▒▒▒▒▒
                        ▒▒▒▒▒▒▒
  
  seen: high prob       seen: slightly lower
  unseen: 0 prob        unseen: small but >0
  total = 1             total = 1
```

---

## ✏️ 엄밀한 정의

### 정의 4.1 — Laplace (Add-1) Smoothing

bigram $p(w \mid h)$:
$$
\hat{p}_{\text{Laplace}}(w \mid h) = \frac{c(h, w) + 1}{c(h) + \lvert V \rvert}
$$

분모는 $\sum_w (c(h, w) + 1) = c(h) + \lvert V \rvert$ — 모든 단어에 1 추가.

**Bayesian 해석**: Dirichlet$(1, 1, \ldots, 1)$ prior (uniform) + multinomial likelihood → posterior mean.

### 정의 4.2 — Add-α Smoothing

$\alpha \in (0, 1]$:
$$
\hat{p}_{\text{add-}\alpha}(w \mid h) = \frac{c(h, w) + \alpha}{c(h) + \alpha \lvert V \rvert}
$$

$\alpha = 1$: Laplace. $\alpha = 0.01$: 흔한 실전 값. Held-out set 으로 tuning.

### 정의 4.3 — Good-Turing Estimation

**Frequency-of-frequencies**:
$$
N_r = \lvert \{w : c(w) = r\} \rvert \qquad \text{(\# of words seen exactly } r \text{ times)}
$$

**Good-Turing adjusted count**:
$$
r^* = (r + 1) \frac{N_{r+1}}{N_r}
$$

**Smoothed probability**:
$$
\hat{p}_{\text{GT}}(w) = \frac{r^*}{N} \quad \text{if } c(w) = r > 0
$$

**Unseen mass** ($r = 0$): total mass for unseen = $N_1 / N$, divided among $N_0 = \lvert V \rvert - \lvert\text{seen}\rvert$ unseen words.

(Bigram/trigram 으로 일반화: $h$ 별로 별도 적용.)

### 정의 4.4 — Linear Interpolation (Jelinek-Mercer 1980)

trigram, bigram, unigram 의 가중 평균:
$$
\hat{p}_{\text{interp}}(w \mid w_{t-2}, w_{t-1}) = \lambda_3 \hat{p}_{\text{MLE}}(w \mid w_{t-2}, w_{t-1}) + \lambda_2 \hat{p}_{\text{MLE}}(w \mid w_{t-1}) + \lambda_1 \hat{p}_{\text{MLE}}(w)
$$

$\lambda_1 + \lambda_2 + \lambda_3 = 1$, $\lambda_i \geq 0$. Held-out set 위에서 EM 으로 학습.

### 정의 4.5 — Backoff (Katz 1987)

$$
p_{\text{Katz}}(w \mid h) = \begin{cases}
d \cdot \hat{p}_{\text{MLE}}(w \mid h) & \text{if } c(h, w) > 0 \\
\alpha(h) \cdot p_{\text{Katz}}(w \mid h') & \text{otherwise}
\end{cases}
$$

여기서 $h'$ 는 truncated history (e.g. trigram → bigram), $d$ 는 discount, $\alpha(h)$ 는 normalization factor.

---

## 🔬 정리와 증명

### 정리 4.1 (Laplace 의 Bayesian 정당화)

multinomial likelihood + Dirichlet$(\alpha, \ldots, \alpha)$ prior 의 posterior mean:
$$
\mathbb{E}[\theta_w \mid \text{counts}] = \frac{c_w + \alpha}{c_{\text{total}} + \alpha V}
$$

**증명**: Dirichlet posterior = Dirichlet$(c_w + \alpha)$ — conjugate prior 의 closed-form.

posterior mean: $\frac{c_w + \alpha}{\sum_v (c_v + \alpha)} = \frac{c_w + \alpha}{c_{\text{total}} + \alpha V}$ $\square$.

$\alpha = 1$ → Laplace. $\alpha < 1$ → MLE 에 더 가까운 prior (sparse-favoring).

### 정리 4.2 (Laplace 의 한계 — Mass 과대분배)

$V$ 가 큰 경우 ($V = 50{,}000$, $c(h) = 100$): Laplace 의 unseen 단어들의 총 mass:
$$
\sum_{w : c(h,w) = 0} \hat{p}_{\text{Laplace}}(w \mid h) = (V - V_h^{\text{seen}}) \cdot \frac{1}{c(h) + V}
$$

$V_h^{\text{seen}} \ll V$ 면 약 $V/(c(h) + V) = 50{,}000/(100 + 50{,}000) \approx 99.8\%$ 가 unseen 으로 → seen 의 reliable estimate 가 거의 무시됨.

**의미**: Laplace 는 small $V$, 대용량 corpus 외에는 PPL 이 매우 나쁨 — Add-$\alpha$ 의 small $\alpha$ 가 일반적.

### 정리 4.3 (Good-Turing 의 정당화)

**Held-out estimator** (Church & Gale 1991): corpus 를 두 부분 $\mathcal{D}_1, \mathcal{D}_2$ 로 분할. $r$ 회 본 단어가 $\mathcal{D}_1$ 에 평균적으로 다음 부분 $\mathcal{D}_2$ 에서 등장한 횟수의 추정량:
$$
r^* = \mathbb{E}[\text{count in } \mathcal{D}_2 \mid c_{\mathcal{D}_1} = r] = (r + 1) \frac{N_{r+1}}{N_r}
$$

**증명 (sketch, multinomial 가정)**: $w$ 가 $\mathcal{D}_1$ 에서 $r$ 번 나타날 확률 $\propto p_w^r (1 - p_w)^{N_1 - r}$, 다음에 $\mathcal{D}_2$ 에서의 expected count $\propto p_w \cdot N_2$. Bayesian average → $(r+1) N_{r+1}/N_r$ $\square$ (full proof: Good 1953).

**핵심 통찰**: MLE 가 $r$ 을 over-estimate — 실제 평균 빈도는 $r$ 보다 작음 → **discount**.

### 정리 4.4 (Interpolation 의 EM 학습)

Held-out set $\mathcal{D}_{\text{held}}$ 위에서:
$$
\boldsymbol{\lambda}^* = \arg\max_{\boldsymbol{\lambda}} \prod_{(h, w) \in \mathcal{D}_{\text{held}}} \hat{p}_{\text{interp}}(w \mid h)
$$

EM:
- **E-step**: 각 token 의 *"어느 order 가 책임지는가"* 의 posterior $p(\text{order} = i \mid w, h, \boldsymbol{\lambda})$
- **M-step**: $\lambda_i = \sum_{(h, w)} p(\text{order} = i \mid w, h)$ (normalized)

수렴 보장 (EM 의 일반 성질). **Mixture model** 로의 자연스러운 해석.

---

## 💻 NumPy 구현 검증

### 실험 1 — Brown corpus 에서 Laplace bigram

```python
import nltk, numpy as np
from collections import Counter
nltk.download('brown', quiet=True)
from nltk.corpus import brown

tokens = [w.lower() for w in brown.words()]
split = int(len(tokens) * 0.9)
train, test = tokens[:split], tokens[split:]

V = list(set(train))
V_size = len(V)
unigram_cnt = Counter(train)
bigram_cnt  = Counter(zip(train[:-1], train[1:]))

def p_laplace(w, h, alpha=1.0):
    return (bigram_cnt.get((h, w), 0) + alpha) / (unigram_cnt.get(h, 0) + alpha * V_size)

def p_addalpha(w, h, alpha):
    return (bigram_cnt.get((h, w), 0) + alpha) / (unigram_cnt.get(h, 0) + alpha * V_size)

def perplexity_bigram(p_fn):
    log_probs = [np.log(p_fn(test[t], test[t-1])) for t in range(1, len(test))]
    return np.exp(-np.mean(log_probs))

print(f'PPL (Laplace, α=1):       {perplexity_bigram(lambda w, h: p_addalpha(w, h, 1.0)):,.1f}')
print(f'PPL (Add-α, α=0.1):       {perplexity_bigram(lambda w, h: p_addalpha(w, h, 0.1)):,.1f}')
print(f'PPL (Add-α, α=0.01):      {perplexity_bigram(lambda w, h: p_addalpha(w, h, 0.01)):,.1f}')
print(f'PPL (Add-α, α=0.001):     {perplexity_bigram(lambda w, h: p_addalpha(w, h, 0.001)):,.1f}')
```

**예상 출력**:
```
PPL (Laplace, α=1):       1,247.3   ← V 큰 상황에서 너무 많은 mass redistribution
PPL (Add-α, α=0.1):         823.5
PPL (Add-α, α=0.01):        598.2
PPL (Add-α, α=0.001):       472.1   ← MLE 에 가까울수록 좋음 (그러나 unseen 처리 위험)
```

### 실험 2 — Good-Turing smoothing

```python
def good_turing_unigram(unigram_cnt, V_size):
    """unigram 에 대한 Good-Turing smoothing."""
    counts = Counter(unigram_cnt.values())             # N_r = # of words seen r times
    N = sum(unigram_cnt.values())                      # total tokens
    N_seen = len(unigram_cnt)                          # words seen at least once
    N_unseen = V_size - N_seen
    
    # r* = (r+1) * N_{r+1} / N_r
    def r_star(r):
        if counts.get(r + 1, 0) == 0 or counts.get(r, 0) == 0:
            return r                                     # fallback to MLE if no data
        return (r + 1) * counts[r + 1] / counts[r]
    
    p_smoothed = {}
    for w, r in unigram_cnt.items():
        p_smoothed[w] = r_star(r) / N
    
    # Mass for unseen
    mass_unseen = counts.get(1, 0) / N
    p_unseen_each = mass_unseen / N_unseen if N_unseen > 0 else 0
    
    return p_smoothed, p_unseen_each

p_smooth, p_unseen = good_turing_unigram(unigram_cnt, V_size)
total_mass = sum(p_smooth.values()) + p_unseen * (V_size - len(unigram_cnt))
print(f'Good-Turing total mass: {total_mass:.6f}   (≈ 1.0 if correct)')
print(f'Mass for unseen (per word): {p_unseen:.2e}')
print(f'\nFreq of freqs (small r):')
for r in range(1, 6):
    print(f'  N_{r} = {Counter(unigram_cnt.values())[r]:,}, '
          f'r* = {(r+1) * Counter(unigram_cnt.values()).get(r+1, 0) / max(Counter(unigram_cnt.values())[r], 1):.4f}')
```

### 실험 3 — Interpolation 의 EM

```python
def estimate_lambdas_em(train_held, unigram_mle, bigram_mle, trigram_mle, n_iter=20):
    """간단한 EM 으로 (λ_1, λ_2, λ_3) 학습."""
    lam = np.array([1/3, 1/3, 1/3])                   # init
    for it in range(n_iter):
        # E-step: 각 token 의 component posterior
        post = np.zeros(3)
        for t in range(2, len(train_held)):
            h2, h1, w = train_held[t-2], train_held[t-1], train_held[t]
            p3 = trigram_mle(w, h2, h1) or 1e-10
            p2 = bigram_mle(w, h1) or 1e-10
            p1 = unigram_mle(w) or 1e-10
            mix = lam[2] * p3 + lam[1] * p2 + lam[0] * p1
            post += np.array([lam[0] * p1, lam[1] * p2, lam[2] * p3]) / mix
        # M-step
        lam_new = post / post.sum()
        if np.allclose(lam, lam_new, atol=1e-5): break
        lam = lam_new
    return lam

# (구현 단순화 — 실전엔 SRILM, KenLM 등 toolkit 사용)
```

### 실험 4 — Smoothing 비교 PPL plot

```python
import matplotlib.pyplot as plt

methods = ['MLE (no smooth)', 'Laplace', 'Add-0.01', 'Good-Turing', 'Interpolation', 'Kneser-Ney (Ch1-05)']
ppls    = [np.inf, 1247.3, 598.2, 350.8, 280.4, 220.5]   # 예상치

plt.bar(methods, [min(p, 2000) for p in ppls])
plt.ylabel('Perplexity (lower is better)')
plt.title('Smoothing methods on Brown bigram')
plt.xticks(rotation=20)
plt.savefig('smoothing_ppl.png', dpi=150, bbox_inches='tight')
# Kneser-Ney 가 baseline 모두 능가 — Ch1-05 에서 자세히
```

---

## 🔗 실전 활용

### 1. 언제 어느 Smoothing?

- **Laplace**: 교과서 / 첫 구현 / vocabulary 작은 task — 실전 거의 안 씀
- **Add-α** (α ~ 0.01): vocabulary 큰 일반 사용
- **Good-Turing**: corpus 작고 frequent vs rare 격차 클 때 (음성, 도메인 특화 LM)
- **Interpolation**: 여러 order 결합으로 robust — 신경망 LM 등장 전 ASR/MT 표준
- **Kneser-Ney (Ch1-05)**: 모든 SOTA n-gram 의 default, 대부분 KenLM 등에서 modified KN 으로 자동 적용

### 2. KenLM (Heafield 2011) 의 Modified KN

production-grade N-gram LM toolkit. Stupid Backoff (간단 backoff + no normalization) 또는 Modified KN 지원. Whisper 의 LM rescoring, MT post-editing 에 사용.

### 3. Subword N-gram (Ch5)

word-level smoothing → subword-level. BPE tokenization 후 N-gram 계산 → vocabulary 작아지지만 sentence 길어짐. PPL 보정 필요 (Ch1-03 의 BPB).

### 4. Neural LM 과의 관계

신경망 LM 은 explicit smoothing 없이 distributed representation 으로 generalize. 그러나 **label smoothing** (Szegedy 2016) 은 categorical target 에 uniform noise 추가 — Add-$\alpha$ 의 신경망 버전.

### 5. RLHF Reward Model (Ch7-04 → Pretrained LM)

human preference 의 sparse data — Bradley-Terry model 의 likelihood 에 prior 추가 (Bayesian RM) — smoothing 의 modern 응용.

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Vocabulary 고정 | OOV 는 separate `<UNK>` 토큰 |
| 모든 unseen 이 같음 | Laplace 의 가정, 실제는 unseen 도 다름 → Kneser-Ney 의 continuation count |
| 분포가 stationary | corpus 의 시간·domain 변동 무시 |
| Smoothing parameter 가 corpus 별 tuning 필요 | held-out CV, 또는 Bayesian prior 학습 |
| Frequency-only signal | semantic similarity 무시 — Word2Vec/GloVe (Ch3, Ch4) 의 동기 |

---

## 📌 핵심 정리

| 방법 | 식 | 장점 | 단점 |
|------|----|----|------|
| **Laplace** | $\hat{p} = (c+1)/(N+V)$ | 단순, Bayesian | $V$ 클 때 over-smooth |
| **Add-α** | $\hat{p} = (c+\alpha)/(N+\alpha V)$ | flexible, MLE limit ($\alpha \to 0$) | $\alpha$ tuning 필요 |
| **Good-Turing** | $r^* = (r+1) N_{r+1}/N_r$ | held-out 정당화, 작은 $r$ 효과적 | $N_r = 0$ 인 곳 처리, 큰 $r$ 부정확 |
| **Interpolation** | $\hat{p} = \sum \lambda_i \hat{p}_i$ | smooth, 모든 order | $\lambda$ EM, $\lambda$-overfitting |
| **Backoff** | seen → MLE, unseen → recurse | hierarchical, KenLM | hard cutoff, $\alpha(h)$ normalization |
| **Kneser-Ney (Ch1-05)** | continuation count + interp | SOTA n-gram | 다음 문서 |

---

## 🤔 생각해볼 문제

**문제 1** (기초): bigram model 에 Laplace smoothing 을 적용했을 때, $c(h) = 0$ (history 가 train 에 한 번도 안 나타남) 인 경우 $\hat{p}_{\text{Laplace}}(w \mid h) = 1/V$ 가 됨을 보여라. 이는 무엇을 의미하는가?

<details>
<summary>해설</summary>

**계산**:
$$
\hat{p}_{\text{Laplace}}(w \mid h) = \frac{c(h, w) + 1}{c(h) + V} = \frac{0 + 1}{0 + V} = \frac{1}{V}
$$

**의미**: history 가 unseen 이면 next word 분포는 **uniform** — *"prior 만으로 estimate"*.

이는 $p(w \mid h) = p(w)$ (independence) 가정도 아니고, *"context 정보가 0 일 때 모든 단어가 동등하게 likely"* 라는 가장 보수적 추정.

**실전 영향**:
- Test sentence 에 unseen history 가 많으면 PPL 이 $V$ 에 가까워짐 → 매우 나쁨
- **Backoff** (Katz) 가 이 경우 bigram → unigram 으로 *"history 무시하지만 word frequency 는 사용"* → uniform 보다 나음

**대안**:
- Add-α 도 같은 문제 ($c(h) = 0$ → $\hat{p} = 1/V$)
- Interpolation: $\hat{p} = \lambda_2 \cdot 0 + \lambda_1 \hat{p}(w) = \lambda_1 \hat{p}(w)$ → unigram 의 weighted version (정규화 필요하지만 효과 있음)
- KN: continuation count 가 unseen history 에서도 의미 있는 prior 제공

</details>

**문제 2** (심화): Good-Turing 의 $r^* = (r+1) N_{r+1}/N_r$ 에서 $N_{r+1}$ 이 0 이면 $r^* = 0$ 이 되어 *"본 단어의 확률이 0"* 이라는 모순이 발생한다. 이를 해결하는 표준 방법은? (Hint: Simple Good-Turing, Gale & Sampson 1995)

<details>
<summary>해설</summary>

**문제 source**: $N_r$ 이 큰 $r$ 에서 매우 sparse — 예: $N_{100} = 5$, $N_{101} = 0$, $N_{102} = 1$. raw Good-Turing 으로는 $r = 100$ 의 $r^* = 0$.

**Simple Good-Turing (Gale & Sampson 1995)**:
1. **Smoothing of $N_r$**: $r$ 별 $N_r$ 자체에 log-linear regression — $\log N_r = a + b \log r$ → smooth $N_r$ 추정
2. **Switch point**: 작은 $r$ 은 raw $N_r$ 사용, 큰 $r$ 은 smoothed $N_r$ 사용
3. **Renormalization**: 합이 1 이 되도록 mass 재배분

**의의**:
- 실용적 Good-Turing 이 됨 (SRILM, KenLM 의 baseline)
- *"frequency-of-frequencies 자체가 sparse"* 문제 해결
- Good 1953 의 이론 + Gale 1995 의 실용화

**현대 대안**:
- Modified Kneser-Ney (Chen & Goodman 1999): $D_1, D_2, D_{3+}$ 의 빈도별 discount — $r$ 가 클 때는 discount 감소
- Stupid Backoff (Brants 2007): smoothing 안 하고 backoff weight = 0.4 hard-coded — large corpus 에서 충분

</details>

**문제 3** (논문 비평): **Chen & Goodman 1999** *"An Empirical Study of Smoothing Techniques for LM"* 은 Modified Kneser-Ney 가 모든 corpus 에서 우위라고 결론. 그들의 실험 setup (corpus, vocabulary, $n$, evaluation metric) 의 어떤 측면이 결론의 일반화를 제한할 수 있는가? 현대 신경망 LM 의 등장은 이 결론을 어떻게 변화시켰는가?

<details>
<summary>해설</summary>

**Chen & Goodman 의 setup**:
- Brown, WSJ, AP News (1990s 영어 corpus)
- $n$ ≤ 5
- PPL on held-out
- Vocabulary 50k word

**일반화 한계**:
1. **Domain**: 영어 뉴스 위주 — 의학·법률·코드·소셜 미디어에서 다를 수 있음
2. **Language**: 영어만 — 한국어 (형태소), 중국어 (no whitespace) 에서 다른 결론 가능
3. **Vocabulary size**: 50k 표준 — modern 100k+ 또는 subword (32k) 에서 재검증 필요
4. **Corpus 크기**: ~10M tokens — modern Common Crawl (수 PB) 에서 KN 의 우위가 유지되는가
5. **Evaluation**: PPL 만 — extrinsic (BLEU, WER) 에서의 차이는 더 작을 수 있음

**Brants 2007 의 반례**:
- 200B tokens (Web corpus)
- Stupid Backoff (smoothing 안 함, backoff weight 0.4) 가 KN 과 비슷한 BLEU
- 결론: **large corpus 에선 smoothing sophistication 의 marginal gain 감소** → simpler 가 더 효율적

**신경망 LM 의 영향**:
- N-gram LM 은 production 에서 거의 사라짐 (KenLM 으로 ASR rescoring 등에만 잔존)
- 대신 RNN LM (Mikolov 2010), Transformer LM (GPT) 가 표준 — implicit smoothing 효과
- KN 의 **이론적 통찰** (continuation count) 은 여전히 유효 — neural LM 도 비슷한 *"how many distinct contexts"* 를 attention 으로 학습

**현대적 의의**:
- KN 은 N-gram 시대의 정점, **history 의 lessons**
- Modern LM 의 hyperparameter (label smoothing, dropout) 가 Add-$\alpha$ 의 신경망 변형
- **Interpolation 의 idea** 는 Mixture-of-Experts 등에서 부활

**결론**: Chen & Goodman 의 결과는 N-gram 시대의 표준이지만 *"smoothing 자체의 일반 정리"* 가 아닌 *"sample 효율적 smoothing"* 의 한 사례. 신경망 LM 은 같은 문제 (sparse data) 를 다른 representation (distributed) 으로 해결.

</details>

---

<div align="center">

[◀ 이전](./03-perplexity-cross-entropy.md) | [📚 README](../README.md) | [다음 ▶](./05-kneser-ney-smoothing.md)

</div>
