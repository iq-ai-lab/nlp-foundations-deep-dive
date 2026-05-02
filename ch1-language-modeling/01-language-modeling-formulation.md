# 01. Language Modeling 의 정식화

## 🎯 핵심 질문

- 언어 모델 (LM) 의 수학적 정의 $p(w_{1:T}) = \prod_t p(w_t \mid w_{<t})$ 는 어디서 오는가? **chain rule of probability** 와 어떤 관계인가?
- "좋은 LM" 을 어떻게 정량화하는가 — perplexity 가 왜 자연스러운 척도인가?
- 왜 모든 NLP task (번역, 요약, 음성인식, QA, 생성) 가 결국 **conditional LM** $p(\text{output} \mid \text{input})$ 의 estimation 으로 환원되는가?
- LM 의 input space 는 무한 (모든 가능한 문장) 인데 어떻게 유한 모델로 근사하는가 — Markov 가정의 동기?
- Generative model vs discriminative model 관점에서 LM 은 어디에 위치하는가?

---

## 🔍 왜 Language Modeling 이 NLP 의 출발점인가

NLP 의 거의 모든 task — 기계 번역, 음성 인식, 요약, 질의 응답, 텍스트 생성, 심지어 spelling correction — 는 결국 **"이 문장이 얼마나 자연스러운가"** 또는 **"주어진 input 에 대해 어떤 output 이 가장 그럴듯한가"** 라는 질문으로 환원됩니다. 이를 수식으로 표현하면:

$$
\hat{y} = \arg\max_y p(y \mid x)
$$

여기서 $x$ 는 input (소스 언어 문장, 음성 신호, 질문), $y$ 는 output (타겟 언어 문장, 텍스트, 답변). **conditional language model** $p(y \mid x)$ 의 정확한 estimation 이 곧 좋은 NLP 시스템.

순수한 **unconditional LM** $p(w_{1:T})$ 은 그 자체로도 (a) 텍스트 생성, (b) speech recognition 의 prior, (c) machine translation 의 fluency model, (d) anomaly detection (낮은 likelihood = 비정상) 등에 활용. 더 중요한 것은, **modern pretrained LM (BERT, GPT)** 가 모두 이 unconditional LM objective 의 변형으로 학습된다는 점 — 즉 Ch7 의 contextual embedding 으로 가는 직접적 경로.

이 문서에서는 LM 을 **확률론적으로 엄밀하게 정의** 하고, chain rule 로부터 표준 형태를 유도합니다. 이후 문서 (Ch1-02 의 N-gram, Ch1-03 의 perplexity, Ch3 의 word2vec, Ch7 의 pretrained LM) 의 출발점입니다.

---

## 📐 수학적 선행 조건

- **Probability Theory Deep Dive**: 조건부 확률 $p(A \mid B) = p(A, B)/p(B)$, joint distribution, chain rule
- **Information Theory Deep Dive**: entropy $H(p) = -\mathbb{E}[\log p]$ — Ch1-03 에서 perplexity 로 직접 연결
- 이산 확률 공간의 기초 — vocabulary $V$ 위의 categorical distribution
- (선택) Bayes rule — generative vs discriminative 의 비교에서 사용

---

## 📖 직관적 이해

### 문장의 확률이란 무엇인가

문장 $w_{1:T} = (w_1, w_2, \ldots, w_T)$ 의 "확률" 은 모든 가능한 길이 $T$ 의 단어 시퀀스 위의 확률 분포의 한 점. 예를 들어 *"the cat sat on the mat"* 와 *"mat the on sat cat the"* 는 같은 단어 집합이지만 자연스러운 영어 문장 분포에서 전자가 훨씬 높은 확률.

### Chain rule 의 자연스러움

joint $p(w_1, w_2, \ldots, w_T)$ 를 한꺼번에 modeling 하기는 어려움 — vocabulary $V = 50{,}000$, 길이 $T = 20$ 이면 $50000^{20} \approx 10^{94}$ 개 가능한 문장. **순차적 분해**:

$$
p(w_{1:T}) = p(w_1) \cdot p(w_2 \mid w_1) \cdot p(w_3 \mid w_1, w_2) \cdots p(w_T \mid w_{1:T-1})
$$

각 항은 *"앞의 단어가 주어졌을 때 다음 단어의 분포"* — autoregressive 한 구조. 이는 GPT 의 학습 objective 와 정확히 같음.

### 그림: LM 의 두 시각

```
1. Unconditional LM (생성)
       p(w_{1:T})
            │
            ↓ sampling
   "The cat sat on the mat."

2. Conditional LM (변환)
       p(y_{1:T} | x_{1:S})
            │
            ↓
   x: "Le chat est sur le tapis." (French)
   y: "The cat is on the mat."   (English)

3. Chain Rule 분해
   p(w₁, w₂, w₃, w₄)
       = p(w₁)         "The"
       × p(w₂|w₁)      "cat" given "The"
       × p(w₃|w₁,w₂)   "sat" given "The cat"
       × p(w₄|w₁:₃)    "on"  given "The cat sat"
   ─────────────────────
   각 항: V-차원 categorical
```

---

## ✏️ 엄밀한 정의

### 정의 1.1 — Vocabulary 와 문장 공간

$V$: 유한 vocabulary, $\lvert V \rvert$ 개의 token 으로 구성. 일반적으로 special tokens 포함:
- `<BOS>` (begin of sentence)
- `<EOS>` (end of sentence)
- `<UNK>` (unknown, OOV 처리)
- `<PAD>` (padding)

**문장 공간**: $V^* = \bigcup_{T=0}^{\infty} V^T$ — 모든 유한 길이 시퀀스의 합집합.

### 정의 1.2 — Language Model

Language model 은 $V^*$ 위의 확률 분포 $p$:
$$
p: V^* \to [0, 1], \qquad \sum_{w_{1:T} \in V^*} p(w_{1:T}) = 1
$$

(엄밀히는 $V^*$ 의 measurable subset 위, 그러나 이산이므로 합으로 충분.)

### 정의 1.3 — Chain Rule of Probability

이산 확률 공간에서 임의의 joint distribution 은 다음과 같이 분해 가능:
$$
\boxed{p(w_1, w_2, \ldots, w_T) = \prod_{t=1}^{T} p(w_t \mid w_1, \ldots, w_{t-1}) = \prod_{t=1}^{T} p(w_t \mid w_{<t})}
$$

여기서 $w_{<t} := w_{1:t-1}$, $w_{<1} := \emptyset$ (즉 $p(w_1 \mid w_{<1}) = p(w_1)$).

### 정의 1.4 — Conditional LM

source $x$ 와 target $y$ 가 주어졌을 때:
$$
p(y_{1:T_y} \mid x_{1:T_x}) = \prod_{t=1}^{T_y} p(y_t \mid y_{<t}, x_{1:T_x})
$$

기계 번역, 요약, 대화 시스템, instruction-following LLM 모두 이 형태.

### 정의 1.5 — Likelihood 와 Log-Likelihood

corpus $\mathcal{D} = \{w^{(i)}_{1:T_i}\}_{i=1}^{N}$ 에 대해:
$$
\mathcal{L}(\theta; \mathcal{D}) = \prod_{i=1}^{N} p_\theta(w^{(i)}_{1:T_i}) = \prod_{i=1}^{N} \prod_{t=1}^{T_i} p_\theta(w^{(i)}_t \mid w^{(i)}_{<t})
$$

**log-likelihood**:
$$
\ell(\theta; \mathcal{D}) = \sum_i \sum_t \log p_\theta(w^{(i)}_t \mid w^{(i)}_{<t})
$$

**MLE**: $\hat\theta = \arg\max_\theta \ell(\theta; \mathcal{D})$.

---

## 🔬 정리와 증명

### 정리 1.1 (Chain Rule 의 유도)

이산 random variables $W_1, \ldots, W_T$ 의 joint distribution 은 다음을 만족:
$$
p(w_1, \ldots, w_T) = \prod_{t=1}^{T} p(w_t \mid w_{<t})
$$

**증명**: 조건부 확률의 정의 $p(A \mid B) = p(A, B)/p(B)$ 를 반복 적용:

$$
p(w_1, w_2) = p(w_1) p(w_2 \mid w_1)
$$
$$
p(w_1, w_2, w_3) = p(w_1, w_2) p(w_3 \mid w_1, w_2) = p(w_1) p(w_2 \mid w_1) p(w_3 \mid w_1, w_2)
$$

귀납으로:
$$
p(w_1, \ldots, w_T) = p(w_1, \ldots, w_{T-1}) p(w_T \mid w_{<T}) = \prod_{t=1}^T p(w_t \mid w_{<t}) \qquad \square
$$

### 정리 1.2 (LM 은 모든 NLP task 의 sufficient representation)

임의의 conditional task $p(y \mid x)$ 는 joint LM $p(x, y)$ 와 marginal $p(x)$ 로 표현 가능:
$$
p(y \mid x) = \frac{p(x, y)}{p(x)}
$$

**증명**: Bayes rule 의 직접 적용. $p(x, y)$ 가 정확하면 conditional 도 정확 $\square$.

**의미**: theoretically 정확한 unconditional LM 이 있으면 모든 conditional task 해결 가능. 실전에서는 conditional 을 직접 modeling 이 sample efficient 하지만, GPT-3+ 의 in-context learning 이 이 정리의 부활.

### 정리 1.3 (MLE 의 KL Divergence 해석)

empirical distribution $\hat{p}_{\text{data}}$ 에 대한 MLE 는 다음과 같이 KL divergence 최소화와 등가:
$$
\arg\max_\theta \ell(\theta; \mathcal{D}) = \arg\min_\theta D_{\text{KL}}(\hat{p}_{\text{data}} \,\Vert\, p_\theta)
$$

**증명**: $D_{\text{KL}}(\hat{p}_{\text{data}} \,\Vert\, p_\theta) = \mathbb{E}_{w \sim \hat{p}_{\text{data}}}[\log \hat{p}_{\text{data}}(w) - \log p_\theta(w)]$. 첫 항은 $\theta$ 에 무관, 두 번째 항은 $-\frac{1}{N} \ell(\theta)$ 에 비례 $\square$.

이는 Ch1-03 의 **perplexity = exp(cross-entropy) ↔ KL divergence + true entropy** 분해의 토대.

---

## 💻 NumPy 구현 검증

### 실험 1 — Chain rule 의 수치 검증

```python
import numpy as np
from collections import Counter
from itertools import product

# Tiny vocab: V = {a, b, c}, 길이 T = 3 의 모든 sequence
V = ['a', 'b', 'c']
T = 3

# Random joint p(w_1, w_2, w_3) 정의
np.random.seed(0)
joint = np.random.dirichlet(np.ones(len(V) ** T)).reshape([len(V)] * T)
# joint[i, j, k] = p(w_1=V[i], w_2=V[j], w_3=V[k])
print(f'Joint sums to: {joint.sum():.10f}')   # 1.0

# Chain rule 로 분해
def conditional(joint, axis_history, axis_target):
    """p(w_target | w_history) 를 marginal 로 계산."""
    # joint over all axes -> sum out future
    pass

# p(w_1)
p_w1 = joint.sum(axis=(1, 2))                                # [V]
# p(w_2 | w_1)
p_w1w2 = joint.sum(axis=2)                                   # [V, V]
p_w2_given_w1 = p_w1w2 / p_w1[:, None]
# p(w_3 | w_1, w_2)
p_w3_given_w12 = joint / p_w1w2[:, :, None]

# Verify: p(w_1) * p(w_2|w_1) * p(w_3|w_1,w_2) = joint
reconstructed = p_w1[:, None, None] * p_w2_given_w1[:, :, None] * p_w3_given_w12
print(f'Max |joint - reconstructed| = {np.abs(joint - reconstructed).max():.2e}')
# 1.4e-17 — chain rule 정확히 성립
```

### 실험 2 — MLE 추정과 likelihood 계산

```python
# 가짜 corpus 생성 (joint 에서 sample)
n_samples = 100_000
flat_idx = np.random.choice(len(V) ** T, size=n_samples, p=joint.flatten())
sentences = np.array([np.unravel_index(i, [len(V)] * T) for i in flat_idx])

# Empirical conditional 추정
def empirical_conditional(sentences, target_t, history_len):
    """p̂(w_t | w_{t-history:t-1}) 를 count ratio 로."""
    cond = {}
    for s in sentences:
        ctx = tuple(s[max(0, target_t - history_len):target_t])
        tok = s[target_t]
        cond.setdefault(ctx, Counter())[tok] += 1
    # Normalize
    probs = {ctx: {tok: c / sum(cnts.values()) for tok, c in cnts.items()}
             for ctx, cnts in cond.items()}
    return probs

p_hat_w1     = empirical_conditional(sentences, 0, 0)
p_hat_w2_w1  = empirical_conditional(sentences, 1, 1)
p_hat_w3_w12 = empirical_conditional(sentences, 2, 2)

# Sample size 충분하면 true distribution 에 수렴
print(f'p(w_1=0) true={p_w1[0]:.4f}, est={p_hat_w1[()][0]:.4f}')
```

### 실험 3 — Log-likelihood 계산

```python
def sentence_log_prob(sentence, p_w1, p_w2_w1, p_w3_w12):
    """log p(w_1, w_2, w_3) = log p(w_1) + log p(w_2|w_1) + log p(w_3|w_1,w_2)."""
    i, j, k = sentence
    return (np.log(p_w1[i])
            + np.log(p_w2_given_w1[i, j])
            + np.log(p_w3_given_w12[i, j, k]))

corpus_log_lik = sum(sentence_log_prob(s, p_w1, p_w2_given_w1, p_w3_given_w12)
                     for s in sentences[:1000])
print(f'Avg log-lik per sentence = {corpus_log_lik / 1000:.4f}')
# 음수, 절댓값 작을수록 좋은 LM (≈ -log V * T 가 uniform baseline)
```

### 실험 4 — Conditional LM 의 marginal 환원

```python
# Conditional p(w_3 | w_1, w_2) 만 알 때 unconditional p(w_3) 복원
# p(w_3) = Σ_{w_1, w_2} p(w_1) p(w_2|w_1) p(w_3|w_1, w_2)
p_w3_marginal = np.einsum('i,ij,ijk->k', p_w1, p_w2_given_w1, p_w3_given_w12)
p_w3_true     = joint.sum(axis=(0, 1))
print(f'Max |marginal - true| = {np.abs(p_w3_marginal - p_w3_true).max():.2e}')
# 0 — conditional LM 들이 marginal LM 을 정확히 복원
```

---

## 🔗 실전 활용

### 1. Pretrained LM 학습 objective (Ch7-04 → Pretrained LM 레포)

GPT 계열의 학습:
$$
\mathcal{L}_{\text{GPT}} = -\sum_t \log p_\theta(w_t \mid w_{<t})
$$

이는 정확히 정의 1.3 의 chain rule 분해 + 정의 1.5 의 NLL.

BERT 의 MLM:
$$
\mathcal{L}_{\text{BERT}} = -\sum_{t \in M} \log p_\theta(w_t \mid w_{\setminus M})
$$

masked position $M$ 의 conditional — full chain rule 은 아니지만 conditional LM 의 변형.

### 2. Beam Search 와 Sampling

generation 시 $\arg\max$ 직접 계산은 $\lvert V \rvert^T$ 비용 → **beam search** ($k$-best 유지) 또는 **sampling** (top-$k$, top-$p$, temperature). 모두 $p(w_t \mid w_{<t})$ 의 sequential evaluation 에 의존.

### 3. Evaluation: Held-out Perplexity

새로운 corpus $\mathcal{D}_{\text{test}}$ 에 대해 $\text{PPL} = \exp(-\frac{1}{T}\sum \log p(w_t \mid w_{<t}))$. Ch1-03 에서 정보이론적으로 자세히.

### 4. ASR 의 Noisy Channel

speech recognition: $p(y \mid x_{\text{audio}}) \propto p(x_{\text{audio}} \mid y) \cdot p(y)$. **acoustic model** × **LM prior** — 좋은 LM 이 ASR 정확도 직접 향상.

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Vocabulary $V$ 가 유한·고정 | OOV 발생 → `<UNK>` 또는 subword tokenization (Ch5) |
| 문장 단위 i.i.d. | 실제로는 document-level coherence 존재 → document LM, paragraph context |
| Conditioning context 가 무한 길이 가능 | 메모리·계산 한계 → Markov 가정 (Ch1-02) 또는 fixed window (Transformer) |
| $p_\theta$ 가 잘 calibrated | NN 은 over-confident 경향 → temperature scaling, label smoothing |
| 데이터의 chain rule 이 정확 | 실제 데이터는 noisy, biased — corpus 선택이 LM 의 성향 결정 |

---

## 📌 핵심 정리

$$\boxed{p(w_{1:T}) = \prod_{t=1}^{T} p(w_t \mid w_{<t})}$$

| 개념 | 정의 | 역할 |
|------|------|------|
| Vocabulary $V$ | 유한 token 집합 | input/output space |
| Joint $p(w_{1:T})$ | $V^*$ 위의 분포 | "이 문장이 얼마나 자연스러운가" |
| Conditional $p(w_t \mid w_{<t})$ | autoregressive factor | sequential generation 의 unit |
| Conditional LM $p(y \mid x)$ | 모든 NLP task | translation, summarization, QA, ... |
| Log-likelihood $\ell(\theta)$ | MLE objective | KL minimization 과 등가 |

---

## 🤔 생각해볼 문제

**문제 1** (기초): chain rule 의 분해가 **순서에 무관** 한 이유는? $p(w_1, w_2, w_3) = p(w_3) p(w_2 \mid w_3) p(w_1 \mid w_2, w_3)$ 도 valid 한가? 그렇다면 왜 NLP 에서는 left-to-right 분해가 표준인가?

<details>
<summary>해설</summary>

**Validity**: 임의의 permutation 에 대해 chain rule 성립 — joint $p(w_1, w_2, w_3)$ 가 결정되면 어떤 순서로 분해해도 결과 동일.

$$
p(w_3) p(w_2 \mid w_3) p(w_1 \mid w_2, w_3) = \frac{p(w_3)}{1} \cdot \frac{p(w_2, w_3)}{p(w_3)} \cdot \frac{p(w_1, w_2, w_3)}{p(w_2, w_3)} = p(w_1, w_2, w_3) \quad \square
$$

**그러나 left-to-right 가 표준인 이유**:
1. **자연스러운 생성 순서** — 인간이 텍스트를 읽고 쓰는 순서
2. **Causal masking 의 단순성** — Transformer 의 attention mask 가 lower-triangular 로 명확
3. **Streaming 가능** — 한 token 씩 출력하며 사용자에게 보여줄 수 있음

**예외**: BERT 는 bidirectional masking 으로 양방향 사용. **XLNet** 은 random permutation 으로 모든 순서 학습 — 이론적으로 더 풍부하지만 학습 불안정.

</details>

**문제 2** (심화): **bag-of-words model** 은 $p(w_{1:T}) \approx \prod_t p(w_t)$ — 즉 단어 간 독립 가정. 이는 chain rule 의 어떤 부분을 위반하며, 어떤 task 에서 작동하고 어떤 task 에서 실패하는가?

<details>
<summary>해설</summary>

**Chain rule 위반**: $p(w_t \mid w_{<t})$ 를 $p(w_t)$ 로 근사 → conditioning 정보 완전 폐기.

**작동하는 task**:
- Topic classification: 단어 빈도만으로 충분 ("game", "team", "score" → sports)
- Spam detection: keyword presence
- Information retrieval (TF-IDF): 단어 분포 비교

**실패하는 task**:
- Translation: word order 결정적 (영어 SVO vs 한국어 SOV)
- Sentiment with negation: *"not good"* 와 *"good"* 이 같은 BoW
- Question answering: 단어 관계가 핵심
- Generation: BoW 로는 일관된 문장 생성 불가

**근본 한계**: BoW 는 $H(p) = \sum H(p(w_t))$ 로 entropy 를 과대 추정 — chain rule 의 conditional dependency 를 무시하면 LM 의 accuracy 는 하한 (uniform 보다 약간 나음). 이것이 RNN/Transformer 가 등장한 이유.

</details>

**문제 3** (논문 비평): **GPT-3** (Brown et al. 2020) 의 *"Language Models are Few-Shot Learners"* 는 단순한 left-to-right LM 학습만으로 in-context learning, translation, QA 등을 수행함을 보였다. 이것이 **정리 1.2** ("LM 은 모든 NLP task 의 sufficient representation") 와 어떻게 연결되는가? 이론적 약속과 실전 간 gap 은 무엇인가?

<details>
<summary>해설</summary>

**정리 1.2 의 실현**: GPT-3 는 $p_\theta(w_{1:T})$ 를 학습. In-context learning 은 prompt $x$ 와 example demonstrations $D$ 를 input 으로 주고 $p_\theta(y \mid x, D)$ 를 evaluate — 정확히 conditional probability 의 직접 활용.

$$
p_\theta(y \mid x, D) = \frac{p_\theta(D, x, y)}{p_\theta(D, x)} \approx p_\theta(\text{next tokens} \mid D \,\Vert\, x)
$$

(여기서 $\Vert$ 는 concatenation.)

**이론적 약속**:
- 정확한 LM → 모든 NLP task 해결 가능 (정리 1.2)
- Bayes optimal: $\arg\max_y p(y \mid x)$

**실전 gap**:
1. **모델 capacity**: 175B params 도 모든 conditional 을 정확히 modeling 하기엔 부족
2. **학습 데이터의 bias**: 인터넷 corpus 의 distribution shift, hallucination
3. **In-context learning 의 신비**: gradient update 없이 task adaptation 이 왜 작동하는가 — Olsson 2022 의 *"Induction Heads"*, Xie 2022 의 Bayesian inference 해석 등 활발한 연구
4. **Calibration 결여**: top-1 prediction 의 confidence 와 실제 정확도 차이
5. **Chain rule 의 forward-only 제약**: 일부 task (예: anagram, palindrome) 는 양방향 정보 필요 → BERT 류가 우위

**결론**: 정리 1.2 는 *"좋은 LM 이 있으면 모든 것이 가능"* 의 이론적 정당화이지만, **"좋은 LM 을 얻는 것"** 이 NLP 의 본질적 어려움. GPT-3 는 첫 대규모 실증, 이후 Chinchilla scaling law (Hoffmann 2022), instruction tuning (Wei 2022), RLHF (Ouyang 2022) 가 그 gap 을 메워가는 흐름.

</details>

---

<div align="center">

[◀ 이전](../README.md) | [📚 README](../README.md) | [다음 ▶](./02-ngram-language-model.md)

</div>
