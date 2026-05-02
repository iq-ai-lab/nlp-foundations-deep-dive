# 03. Perplexity 와 Cross-Entropy 의 관계

## 🎯 핵심 질문

- Perplexity (PPL) 의 정확한 정의 $\mathrm{PPL} = 2^{H(p, q)} = \exp(-\frac{1}{T}\sum_t \log q(w_t \mid w_{<t}))$ 는 어디서 오는가?
- Cross-entropy $H(p, q)$ 와 entropy $H(p)$ 의 관계 $H(p, q) = H(p) + D_{\mathrm{KL}}(p \,\Vert\, q)$ 가 왜 PPL 의 절대 한계를 결정하는가?
- "단어당 평균 branching factor" 라는 PPL 의 직관적 해석은 어떻게 도출되는가?
- 왜 $\log_2$ vs $\ln$ 의 base 선택에 따라 PPL 의 base 가 결정되며, 비교 시 일관성 유지가 중요한가?
- PPL 이 낮으면 항상 좋은 LM 인가 — extrinsic evaluation (Ch7) 과의 gap?

---

## 🔍 왜 Perplexity 가 LM 의 표준 척도인가

LM 의 quality 를 측정하려면 *"이 모델이 새 문장을 얼마나 잘 예측하는가"* 를 정량화해야 합니다. 직관적 후보:
1. **Accuracy of next-word prediction**: top-1 정확도 — 실패는 "정답" 이 categorical 이 아니라 분포라는 점 (다음 단어가 *"the"* 일 수도 *"a"* 일 수도 있음)
2. **Held-out likelihood** $\sum \log p(w_{1:T})$ — sentence 길이에 의존, 비교 어려움
3. **Per-word log-likelihood** — 길이 정규화, 비교 가능
4. **Perplexity** = $\exp$(per-word negative log-likelihood) — **정보이론적으로 의미 있는 척도**

PPL 은 (4) 의 형태이며, **information theory 의 cross-entropy 와 직접 연결** 되어 있습니다. Shannon (1948, 1951) 의 *"Prediction and Entropy of Printed English"* 가 효시 — 영어의 entropy 를 약 1.3 bit/letter 로 추정 (이론적 LM 한계).

이 문서는 PPL 의 정의를 cross-entropy 로 환원하고, $H(p, q) = H(p) + D_{\mathrm{KL}}(p \,\Vert\, q)$ 분해로 PPL 의 **절대 한계** ($p$ 의 true entropy) 와 **모델 부정확성** ($D_{\mathrm{KL}}$) 을 분리합니다. 이는 모든 LM 비교 (N-gram, RNN, Transformer) 의 이론적 토대.

---

## 📐 수학적 선행 조건

- [01. Language Modeling 의 정식화](./01-language-modeling-formulation.md) — chain rule, log-likelihood, MLE
- [02. N-gram Language Model](./02-ngram-language-model.md) — sentence probability under N-gram
- **Information Theory Deep Dive**: entropy $H(p) = -\sum p \log p$, cross-entropy $H(p, q) = -\sum p \log q$, KL divergence $D_{\mathrm{KL}}(p \,\Vert\, q) = \sum p \log(p/q)$
- 미적분: $\log$, $\exp$, base 변환 ($\log_2 = \ln/\ln 2$)

---

## 📖 직관적 이해

### Branching Factor 해석

trigram model 을 가정. *"on the"* 다음에 올 수 있는 단어가 $V = 50{,}000$ 개 — 그러나 실제로 자연스러운 것은 *mat, table, road, ground, ...* 등 100 개 정도. 즉 모델이 잘 학습되었다면 다음 단어의 **effective choices** 가 100 개.

**Perplexity** 는 정확히 이 *"effective choices"* 의 평균. PPL = 100 이라면 *"매 단어마다 100 개 후보 중에서 고르는 것 같다"*.

- Uniform LM ($p(w \mid \cdot) = 1/V$): PPL = $V$
- 완벽한 LM (deterministic, $p$ 가 0 또는 1): PPL = 1
- 실제 신경망 LM (Brown corpus): PPL $\approx 100 \sim 200$

### Information Theory 와의 연결

PPL 은 **per-word cross-entropy 의 지수**:
$$
\mathrm{PPL} = 2^{H(p, q)} = \exp(\ln 2 \cdot H(p, q))
$$

cross-entropy $H(p, q)$ 는 *"$p$ 가 진짜 분포일 때 $q$ 로 encoding 한 평균 bit 수"*. → **PPL 은 그 encoding 의 effective dictionary size**.

### 그림: PPL 의 분해

```
        PPL (perplexity)
        =  2^{H(p, q)}
        =  2^{H(p) + KL(p||q)}
        ┌───────────────────┐
        │ H(p)              │  ← 절대 한계 (intrinsic uncertainty)
        │ "true entropy"    │     model 이 아무리 좋아도 못 줄임
        │                   │     영어: ~1.3 bit/letter ≈ 5 bit/word
        │                   │     PPL 하한 ≈ 2^5 = 32
        ├───────────────────┤
        │ KL(p || q)        │  ← model 부정확성
        │ "modeling error"  │     줄일 수 있는 부분
        │                   │     trigram → RNN → Transformer 가 이 부분 감소
        └───────────────────┘
        
        목표: KL → 0 → PPL → 2^{H(p)}
```

---

## ✏️ 엄밀한 정의

### 정의 3.1 — Per-word Negative Log-Likelihood

corpus $\mathcal{D}$ 의 token 수 $T$, model $q_\theta$:
$$
\mathrm{NLL}(q_\theta; \mathcal{D}) = -\frac{1}{T} \sum_{t=1}^{T} \log q_\theta(w_t \mid w_{<t})
$$

(base 는 보통 $\ln$, 그러나 $\log_2$ 도 가능 — 이후 PPL base 결정.)

### 정의 3.2 — Perplexity

$$
\boxed{\mathrm{PPL}(q_\theta; \mathcal{D}) = \exp\!\left(-\frac{1}{T}\sum_{t=1}^{T}\log q_\theta(w_t \mid w_{<t})\right) = \exp(\mathrm{NLL})}
$$

base $e$ (natural log) 사용. base 2 라면 $2^{\mathrm{NLL}_2}$.

equivalent expression:
$$
\mathrm{PPL} = \left(\prod_{t=1}^T q_\theta(w_t \mid w_{<t})\right)^{-1/T}
$$

geometric mean of $1/q$ — 직관적으로 *"평균 surprise factor"*.

### 정의 3.3 — Entropy, Cross-Entropy, KL Divergence

이산 분포 $p, q$ over $V$:
$$
H(p) = -\sum_{w \in V} p(w) \log p(w) \qquad \text{(entropy)}
$$
$$
H(p, q) = -\sum_{w \in V} p(w) \log q(w) \qquad \text{(cross-entropy)}
$$
$$
D_{\mathrm{KL}}(p \,\Vert\, q) = \sum_{w \in V} p(w) \log \frac{p(w)}{q(w)} \qquad \text{(KL divergence)}
$$

base 통일 시 모두 같은 단위 (bit if $\log_2$, nat if $\ln$).

### 정의 3.4 — Conditional Entropy and Cross-Entropy (LM context)

LM 의 진짜 분포 $p$, 모델 $q$. **Per-token cross-entropy** (true distribution 대해):
$$
H(p, q) = \mathbb{E}_{w_{1:T} \sim p}\!\left[-\frac{1}{T}\sum_{t=1}^T \log q(w_t \mid w_{<t})\right]
$$

empirical estimate 는 NLL (정의 3.1) 의 large $T$ 극한.

---

## 🔬 정리와 증명

### 정리 3.1 (Perplexity 와 Cross-Entropy)

$$
\mathrm{PPL}(q; \mathcal{D}) = b^{H_b(p, q)}
$$

여기서 $b$ 는 log base, $H_b$ 는 base-$b$ cross-entropy. base 와 무관하게:
$$
\boxed{\mathrm{PPL} = 2^{H_2(p, q)} = e^{H_e(p, q)}}
$$

**증명**: NLL 의 정의를 expand. corpus $\mathcal{D}$ 가 $p$ 에서 i.i.d. sample 이면 large $T$ 극한:
$$
-\frac{1}{T}\sum_{t=1}^T \log q(w_t \mid w_{<t}) \xrightarrow{T \to \infty} -\mathbb{E}_{w \sim p}[\log q(w \mid h)] = H(p, q)
$$

(law of large numbers). 따라서 $\mathrm{PPL} = \exp(\mathrm{NLL}) \to \exp(H(p, q))$. base 변환 $\exp(x) = 2^{x/\ln 2}$ 로 base 통일 $\square$.

### 정리 3.2 (Cross-Entropy 분해)

$$
\boxed{H(p, q) = H(p) + D_{\mathrm{KL}}(p \,\Vert\, q)}
$$

**증명**:
$$
H(p, q) = -\sum_w p(w) \log q(w)
$$
$$
= -\sum_w p(w) \log p(w) + \sum_w p(w) \log p(w) - \sum_w p(w) \log q(w)
$$
$$
= H(p) + \sum_w p(w) \log \frac{p(w)}{q(w)} = H(p) + D_{\mathrm{KL}}(p \,\Vert\, q) \qquad \square
$$

### 따름 정리 3.3 (Perplexity 의 절대 하한)

$D_{\mathrm{KL}}(p \,\Vert\, q) \geq 0$ (Gibbs inequality) → $H(p, q) \geq H(p)$ → 
$$
\mathrm{PPL} \geq 2^{H(p)}
$$

**의미**: 어떤 LM 도 진짜 분포 $p$ 의 entropy 보다 낮은 PPL 을 달성할 수 없음 — **information theoretic limit**. 영어의 추정 entropy ~5 bit/word → PPL 하한 ~32. 등호는 $q = p$ 일 때.

### 정리 3.4 (PPL 의 길이 정규화 성질)

길이 $T$ 의 sentence 의 NLL 은 $-\sum \log q$, 길이 $2T$ 면 $-\sum \log q$ 가 평균적으로 두 배. 그러나 **PPL 은 길이에 독립** (geometric mean):
$$
\mathrm{PPL} = \left(\prod q\right)^{-1/T}
$$

→ 짧은 문장과 긴 문장의 LM quality 를 같은 척도로 비교 가능. corpus 크기에 robust.

---

## 💻 NumPy 구현 검증

### 실험 1 — Uniform LM 의 PPL

```python
import numpy as np

V = 50_000  # vocabulary size
# Uniform LM: q(w | ·) = 1/V for all w
# NLL per token = -log(1/V) = log V
# PPL = exp(log V) = V

T = 1000
log_q_per_token = np.log(1.0 / V)
nll = -np.mean([log_q_per_token] * T)
ppl = np.exp(nll)
print(f'Uniform LM:  NLL = {nll:.4f},  PPL = {ppl:,.1f}')
print(f'Theoretical: PPL = V = {V:,}')
# 일치 ✓ — uniform LM 의 PPL 은 정확히 V
```

### 실험 2 — Bigram MLE 의 PPL on Brown corpus

```python
import nltk
from collections import Counter
nltk.download('brown', quiet=True)
from nltk.corpus import brown

tokens = [w.lower() for w in brown.words()]
split = int(len(tokens) * 0.9)
train, test = tokens[:split], tokens[split:]

# Train bigram MLE
bigram_cnt  = Counter(zip(train[:-1], train[1:]))
unigram_cnt = Counter(train)
V_train     = len(unigram_cnt)

def p_bigram(w, h):
    if unigram_cnt[h] == 0: return 1e-10
    c = bigram_cnt.get((h, w), 0)
    if c == 0: return 1e-10                          # MLE 의 0 회피 (조잡한 fallback)
    return c / unigram_cnt[h]

# Test PPL
log_probs = [np.log(p_bigram(test[t], test[t-1])) for t in range(1, len(test))]
nll = -np.mean(log_probs)
ppl = np.exp(nll)
print(f'Bigram MLE on Brown: PPL = {ppl:,.1f}')
# ≈ 수백 (조잡한 fallback 으로 over-estimated)
# 적절한 smoothing (Ch1-04, Ch1-05) 후 약 100~200
```

### 실험 3 — Cross-entropy 분해 검증 (toy)

```python
# True p, model q on V = 4
np.random.seed(0)
p = np.random.dirichlet(np.ones(4))
q = np.random.dirichlet(np.ones(4))

H_p   = -np.sum(p * np.log(p))                       # entropy
H_pq  = -np.sum(p * np.log(q))                       # cross-entropy
KL_pq = np.sum(p * np.log(p / q))                    # KL

print(f'H(p)        = {H_p:.6f}')
print(f'H(p, q)     = {H_pq:.6f}')
print(f'KL(p || q)  = {KL_pq:.6f}')
print(f'H(p) + KL   = {H_p + KL_pq:.6f}   (= H(p, q) ✓)')
print(f'Difference  = {abs(H_pq - (H_p + KL_pq)):.2e}')
```

**출력**:
```
H(p)        = 1.184568
H(p, q)     = 1.402117
KL(p || q)  = 0.217549
H(p) + KL   = 1.402117   (= H(p, q) ✓)
Difference  = 2.22e-16
```

### 실험 4 — Shannon 의 영어 entropy 추정 시뮬레이션

```python
# Brown corpus 의 character-level entropy
char_corpus = ' '.join(tokens).replace(' ', '_')[:1_000_000]
char_cnt    = Counter(char_corpus)
total       = sum(char_cnt.values())
p_char      = np.array([c / total for c in char_cnt.values()])
H_char      = -np.sum(p_char * np.log2(p_char))
print(f'Unigram char entropy: {H_char:.3f} bit/char')
# ~4.5 bit/char (Shannon estimate: ~4.1 with all 27 chars)

# Bigram char entropy (conditional)
bigram_char = Counter(zip(char_corpus[:-1], char_corpus[1:]))
H_bigram = 0.0
for prev_char in char_cnt:
    if char_cnt[prev_char] == 0: continue
    p_prev = char_cnt[prev_char] / total
    next_dist = {nxt: bigram_char.get((prev_char, nxt), 0) / char_cnt[prev_char]
                 for nxt in char_cnt}
    h_cond = -sum(p * np.log2(p) for p in next_dist.values() if p > 0)
    H_bigram += p_prev * h_cond
print(f'Bigram char entropy:  {H_bigram:.3f} bit/char')
# ~3.5 bit/char — context 추가로 entropy 감소
# Shannon (1951): Ngram + human prediction 으로 ~1.3 bit/char 추정
```

---

## 🔗 실전 활용

### 1. LM 비교의 표준

논문에서 LM 비교 시 *"PPL on Penn Treebank / WikiText-103"* 가 표준 metric.
- AWD-LSTM (Merity 2018): PTB PPL ~57
- Transformer-XL (Dai 2019): WT-103 PPL ~24
- GPT-2 (Radford 2019): WT-103 PPL ~17

**낮을수록 좋음**, 그러나 같은 corpus·tokenization 으로 비교해야 의미 있음.

### 2. Tokenization 과 PPL 의 관계 (Ch5 와 연결)

word-level vs subword-level tokenization 은 *T* 가 다름 → PPL 직접 비교 불가. 보정:
$$
\mathrm{PPL}_{\text{word-norm}} = \exp\!\left(\frac{T_{\text{subword}}}{T_{\text{word}}} \log \mathrm{PPL}_{\text{subword}}\right)
$$

또는 **bits-per-byte (BPB)** — character/byte 단위로 정규화.

### 3. ASR/MT 의 LM Score

$\arg\max_y \log p_{\text{acoustic}}(x \mid y) + \lambda \log p_{\text{LM}}(y)$. $\lambda$ 가 LM 의 영향 조절. PPL 낮은 LM 은 보통 BLEU/WER 에도 도움.

### 4. Generation Quality 와의 한계

낮은 PPL 이 *"좋은 generation"* 을 보장하지 않음:
- **Mode collapse**: $p$ 의 high-mass region 에 집중 → repetitive
- **Lack of diversity**: nucleus sampling, temperature 조절 필요
- **Hallucination**: PPL 낮아도 fact 가 틀릴 수 있음

→ Ch7-02 의 extrinsic evaluation (BLEU, ROUGE, human eval) 이 필수.

### 5. Calibration Check

$-\log q$ 의 reliability — model confidence 와 실제 정확도. miscalibrated 하면 PPL 은 의미 손실.

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| 같은 tokenization · vocabulary | 다른 vocab 끼리 PPL 비교 무의미 — BPB normalization |
| i.i.d. sample (large $T$) | small test set 은 variance 큼 — bootstrap CI |
| LM 의 calibration | over-confident model 은 PPL 낮아도 generation 품질 X |
| corpus 의 distribution shift | train · test domain 차이 시 PPL 부풀려짐 — perplexity gap |
| Per-token average | sentence 길이 분포의 영향 — sentence-level evaluation 도 보완 필요 |
| Scalar metric | task-specific quality 무시 — extrinsic eval (Ch7) 필수 |

---

## 📌 핵심 정리

$$\boxed{\mathrm{PPL}(q) = 2^{H(p, q)} = 2^{H(p) + D_{\mathrm{KL}}(p \,\Vert\, q)}}$$

| 양 | 정의 | 역할 |
|----|------|------|
| Cross-entropy $H(p, q)$ | $-\mathbb{E}_p[\log q]$ | LM 의 NLL 의 expectation |
| Entropy $H(p)$ | $-\mathbb{E}_p[\log p]$ | true distribution 의 intrinsic uncertainty |
| KL $D_{\mathrm{KL}}(p \,\Vert\, q)$ | $\mathbb{E}_p[\log(p/q)]$ | model 부정확성, $\geq 0$ (Gibbs) |
| PPL | $\exp(H(p, q))$ | branching factor, LM 의 표준 metric |
| PPL 하한 | $2^{H(p)}$ | 영어 ~32 (Shannon estimate) |

---

## 🤔 생각해볼 문제

**문제 1** (기초): PPL = 100 인 trigram model 과 PPL = 50 인 RNN model 을 같은 corpus 에서 비교했다. RNN 이 *"두 배 더 좋다"* 고 말할 수 있는가? 정보이론적으로 정확히 무엇이 두 배 향상되었는가?

<details>
<summary>해설</summary>

**정확한 해석**: PPL 100 → 50 은 *"branching factor 절반"* — 평균적으로 다음 단어의 effective choices 가 절반.

정보이론:
- Trigram: $H(p, q_{\text{trigram}}) = \log_2 100 \approx 6.64$ bit/word
- RNN: $H(p, q_{\text{RNN}}) = \log_2 50 \approx 5.64$ bit/word
- **차이**: 1 bit/word

즉 RNN 은 *"단어당 평균 1 bit 더 정확히 예측"*. 이는 KL 의 1 bit 감소와 직접 동치 (assuming $H(p)$ 가 두 모델 비교에서 동일 — 같은 corpus 이므로).

**"두 배" 표현의 위험**:
- PPL 은 exponential → 50 → 25 도 1 bit 향상, 25 → 12.5 도 1 bit
- linear improvement 아님, 작은 PPL 에서 1 bit 향상이 더 어려움
- **실용적**: PPL 50 → 25 가 100 → 50 보다 generation quality 차이가 더 클 수 있음 (Shannon limit 에 가까울수록)

**올바른 표현**:
- "1 bit/word 더 정확"
- "branching factor 절반"
- *"두 배 좋다"* 는 부정확

</details>

**문제 2** (심화): 두 LM $q_1, q_2$ 가 같은 corpus 에서 같은 PPL 을 달성했다. 이들이 같은 model 인가? 어떤 경우에 **다른 prediction** 을 하면서도 같은 PPL 을 가질 수 있는가?

<details>
<summary>해설</summary>

**같은 PPL ≠ 같은 model**.

PPL 은 corpus 평균 $-\sum_t \log q(w_t \mid w_{<t})$ 만 의존. 다른 token 의 prediction 이 다르더라도 **합이 같으면** 같은 PPL.

**구체 예**:
- $q_1$: token $w_a$ 에 정확 ($\log q_1(w_a \mid h) = -1$), $w_b$ 에 부정확 ($-3$)
- $q_2$: token $w_a$ 에 부정확 ($-3$), $w_b$ 에 정확 ($-1$)

corpus 에 $w_a, w_b$ 가 같은 빈도면 평균 $-2$ bit, 같은 PPL = 4.

**의미**:
- PPL 은 **mean** measure, distribution 의 variance 무시
- $q_1, q_2$ 의 generation 결과는 다를 수 있음 ($q_1$ 은 $w_a$ context 에서 더 confident, $q_2$ 는 $w_b$ context 에서)
- **fine-grained evaluation**: per-context PPL, conditional PPL on subsets (rare words, technical terms, etc.)

**실전**: 같은 PPL 의 모델도 specific task (NER, sentiment) 에서 차이 — extrinsic evaluation 필수.

**응용**: ensemble 의 효과 — 여러 model 의 평균 prediction 이 individual 보다 PPL 낮을 수 있음 (Jensen's inequality + log convexity).

</details>

**문제 3** (논문 비평): **Brown 1992** *"An Estimate of an Upper Bound for the Entropy of English"* 는 multiple human predictors 로 영어의 entropy 를 1.75 bit/character (per word ~5 bit) 로 추정했다. 현대 LLM 의 PPL 이 이 한계에 얼마나 가까운가? Shannon (1951) 의 1.3 bit/char 추정과 차이는?

<details>
<summary>해설</summary>

**Shannon 1951** 의 방법: human guessing experiment — 100 글자 알아맞히기 게임으로 entropy 추정. 결론: **0.6–1.3 bit/char**. 그러나 sample 작음 (소수 인간 + 짧은 텍스트).

**Brown 1992** 의 방법: trigram + cache LM + human input → upper bound **1.75 bit/char** (또는 ~5–6 bit/word, vocabulary depending).

**현대 LLM**:
- GPT-2 (1.5B): PTB PPL ~17.5, WT-103 ~17.5
- GPT-3 (175B): WT-103 PPL ~9.0
- Chinchilla (70B): ~7.2
- 추정 entropy ~3 bit/word — Shannon 의 1.3 bit/char × 4–5 char/word ≈ 5–6 bit/word 와 정합

**Gap 분석**:
- 현재 LLM 은 Shannon limit 의 ~1–2x → 이론적 한계에 접근 중
- 그러나 **calibration · diversity · long-range coherence** 는 여전히 한계
- *"PPL 의 절대 한계 도달"* ≠ *"AGI"* — generation, reasoning, factuality 는 다른 metric

**Open questions**:
1. **Shannon estimate 자체의 한계** — human predictor 가 진짜 entropy 의 좋은 estimator 인가
2. **Domain dependence** — 영어 일반 vs 의학·법률·코드 의 entropy 다름
3. **Multilingual** — 한국어·중국어 등 다른 언어의 entropy 비교 (subword ambiguity 영향)
4. **Beyond text** — multimodal LM (이미지 + 텍스트) 의 entropy 정의

**결론**: PPL 은 이론적으로 잘 정의된 metric 이지만, *"좋은 LM"* 의 모든 차원을 커버 못함. Ch7 의 extrinsic evaluation, fact-checking, alignment metric 으로 보완해야.

</details>

---

<div align="center">

[◀ 이전](./02-ngram-language-model.md) | [📚 README](../README.md) | [다음 ▶](./04-smoothing-basics.md)

</div>
