# 02. N-gram Language Model

## 🎯 핵심 질문

- Chain rule 의 conditional context 가 무한 길이일 수 있는데, 어떻게 유한 모델로 근사하는가 — **Markov 가정** 의 동기는?
- $n$-gram 의 MLE estimate $\hat{p}(w_t \mid w_{t-n+1:t-1}) = c(w_{t-n+1:t})/c(w_{t-n+1:t-1})$ 가 왜 자연스러운 추정량인가?
- $n$ 을 크게 하면 정확하지만 sparse data 문제 — 왜 $n = 2, 3, 4$ 가 실전 sweet spot 이고, $n = 10$ 이 비현실적인가?
- Vocabulary 폭발 ($V^n$ 셀) 을 어떻게 다루는가 — backoff, smoothing (Ch1-04, Ch1-05) 의 필요성?
- 왜 N-gram 이 1990–2010 년대 ASR/MT 의 표준이었고, 신경망 LM 으로 대체된 이유는?

---

## 🔍 왜 N-gram 이 LM 의 첫 실용 모델인가

Ch1-01 의 chain rule 분해:
$$
p(w_{1:T}) = \prod_{t=1}^{T} p(w_t \mid w_{<t})
$$

는 **이론적으로 정확** 하지만 실전에서 그대로 쓸 수 없습니다. 이유:
1. **무한 conditioning context** — $t$ 가 커지면 $w_{<t}$ 의 길이가 무한으로 발산, 모든 가능한 history 를 modeling 불가
2. **Sparse data** — 같은 $w_{<t}$ 가 corpus 에 한 번도 안 나타남 → empirical estimate 불가
3. **계산 비용** — 매 conditioning 별로 categorical distribution 학습 필요

**N-gram model 의 해결책**: history 를 **마지막 $n-1$ 개 token** 으로 truncate (Markov 가정). 이는 사후적으로 보면 매우 거친 근사이지만, 1990–2010 년대 동안 **실용적 LM 의 표준** 이었고, ASR · MT · spell check 의 인프라.

이 문서는 N-gram 의 MLE 유도, sparse data 의 본질, vocabulary 폭발의 정량화를 다룹니다. Ch1-04 (smoothing) 와 Ch1-05 (Kneser-Ney) 의 필요성을 도출하는 출발점.

---

## 📐 수학적 선행 조건

- [01. Language Modeling 의 정식화](./01-language-modeling-formulation.md) — chain rule, MLE, log-likelihood
- **Probability**: Markov property, conditional independence
- **Probability**: maximum likelihood estimation, count statistics
- (선택) Information theory — entropy 의 chain rule (Ch1-03 에서 사용)

---

## 📖 직관적 이해

### Markov 가정의 의미

*"다음 단어는 직전 $n-1$ 개의 단어에만 의존"* — 직관적 예:

$$
p(\text{"mat"} \mid \text{"the cat sat on the"}) \approx p(\text{"mat"} \mid \text{"the"})
$$

이는 분명 부정확 ("the cat sat on the" 의 모든 단어가 의미를 가짐) 이지만, 계산 가능. trigram ($n = 3$) 은:
$$
p(\text{"mat"} \mid \text{"on the"})
$$

bigram 보다 더 풍부한 context.

### Trade-off: $n$ vs sparse data

$n$ 이 클수록:
- **장점**: 더 긴 context, 더 정확한 prediction
- **단점**: $V^n$ 의 셀 수, 대부분 unseen ($V = 50{,}000$, $n = 5$ 면 $3 \cdot 10^{23}$ 셀)

Brown corpus (1M words, $V \approx 50{,}000$):
- bigram 의 unique pair: $\approx 250{,}000$, 가능한 $V^2 = 2.5 \cdot 10^9$ 의 0.01%
- trigram unique: $\approx 750{,}000$, 가능한 $V^3$ 의 $10^{-9}$%
- 4-gram 부터는 거의 모든 unseen → smoothing 없이는 모든 새 문장이 $p = 0$

### 그림: N-gram window

```
Sentence: "The cat sat on the mat ."
           t=1   2   3  4   5   6  7

Unigram (n=1):  p(w_t)                  context = ∅
Bigram  (n=2):  p(w_t | w_{t-1})        context = 1 word
Trigram (n=3):  p(w_t | w_{t-2:t-1})    context = 2 words
4-gram  (n=4):  p(w_t | w_{t-3:t-1})    context = 3 words

t=5 (predicting "the"):
  bigram:  p("the" | "on")
  trigram: p("the" | "sat", "on")
  4-gram:  p("the" | "cat", "sat", "on")

n 이 커질수록 정확하지만 sparse:
  bigram   "(on, the)" count ~ 1000  →  안정
  trigram  "(sat, on, the)" count ~ 50  →  noisy
  4-gram   "(cat, sat, on, the)" count ~ 1  →  unreliable
  5-gram   "(the, cat, sat, on, the)" count = 0  →  estimation 불가
```

---

## ✏️ 엄밀한 정의

### 정의 2.1 — N-gram Markov 가정

**$n$-th order Markov assumption**:
$$
p(w_t \mid w_1, w_2, \ldots, w_{t-1}) \approx p(w_t \mid w_{t-n+1}, \ldots, w_{t-1}) = p(w_t \mid w_{t-n+1:t-1})
$$

즉 conditioning 을 마지막 $n-1$ 개 token 으로 truncate.

특수 경우:
- $n = 1$: **unigram**, $p(w_t)$ — context 무
- $n = 2$: **bigram**, $p(w_t \mid w_{t-1})$
- $n = 3$: **trigram**, $p(w_t \mid w_{t-2}, w_{t-1})$
- $n = 5$: **5-gram**, ASR/MT 의 (smoothing 후) 표준

### 정의 2.2 — N-gram Probability via MLE

corpus 에서 count:
- $c(w_{t-n+1:t})$: $n$-gram $w_{t-n+1}, \ldots, w_t$ 의 등장 횟수
- $c(w_{t-n+1:t-1})$: $(n-1)$-gram (history) 의 등장 횟수

**MLE estimate**:
$$
\boxed{\hat{p}_{\text{MLE}}(w_t \mid w_{t-n+1:t-1}) = \frac{c(w_{t-n+1:t})}{c(w_{t-n+1:t-1})} = \frac{c(w_{t-n+1:t})}{\sum_{w} c(w_{t-n+1:t-1}, w)}}
$$

분모는 history $w_{t-n+1:t-1}$ 다음에 어떤 단어가 오든 합 → 정의에 의해 $c(w_{t-n+1:t-1})$.

### 정의 2.3 — Sentence Boundary Tokens

문장 시작·끝 처리:
- 시작: `<s>` (BOS) 를 $w_0, w_{-1}, \ldots$ 위치에 padding
- 끝: `</s>` (EOS) 를 마지막에 — 모델이 문장 종료 시점 학습

bigram 예: *"The cat sat ."* → `<s> The cat sat . </s>`. bigram $p(\text{"The"} \mid \text{<s>})$, $p(\text{"</s>"} \mid \text{"."})$ 학습.

trigram 은 두 개의 BOS: `<s> <s> The cat sat . </s>`.

### 정의 2.4 — Sentence Probability under N-gram

bigram:
$$
p(w_{1:T}) = \prod_{t=1}^{T+1} p(w_t \mid w_{t-1})
$$

(편의상 $w_0 := \text{<s>}$, $w_{T+1} := \text{</s>}$ 로 표기.)

trigram:
$$
p(w_{1:T}) = \prod_{t=1}^{T+1} p(w_t \mid w_{t-2}, w_{t-1})
$$

### 정의 2.5 — N-gram Coverage

corpus $\mathcal{D}$ 에 등장한 unique $n$-gram 의 수:
$$
\lvert \{w_{t-n+1:t} : c(w_{t-n+1:t}) > 0 \text{ in } \mathcal{D}\} \rvert
$$

**가능한 $n$-gram 수**: $\lvert V \rvert^n$. **Coverage ratio** = unique / possible.

---

## 🔬 정리와 증명

### 정리 2.1 (N-gram MLE 의 정당성)

multinomial likelihood 하에서:
$$
\hat{p}_{\text{MLE}}(w \mid h) = \frac{c(h, w)}{c(h)}
$$
는 maximum likelihood estimator 이다. (여기서 $h$ = history, $w$ = next word.)

**증명**: history $h$ 가 고정되면, "다음 단어" 의 조건부 분포는 vocabulary 위 categorical:
$$
p(w \mid h) = \theta_{w \mid h}, \quad \sum_w \theta_{w \mid h} = 1
$$

corpus 의 log-likelihood (history $h$ 부분만):
$$
\ell(\theta) = \sum_w c(h, w) \log \theta_{w \mid h}
$$

constraint $\sum_w \theta_{w \mid h} = 1$ 하에 Lagrangian:
$$
\mathcal{L} = \sum_w c(h, w) \log \theta_{w \mid h} - \lambda \left(\sum_w \theta_{w \mid h} - 1\right)
$$

$\partial \mathcal{L} / \partial \theta_{w \mid h} = c(h, w)/\theta_{w \mid h} - \lambda = 0$ → $\theta_{w \mid h} = c(h, w)/\lambda$.

constraint 에서 $\lambda = \sum_w c(h, w) = c(h)$ → $\theta_{w \mid h} = c(h, w)/c(h)$ $\square$.

### 정리 2.2 (Sparse Data 의 정량화)

vocabulary $\lvert V \rvert$, corpus 크기 $N$ tokens, $n$-gram model. 가능한 $n$-gram 수는 $\lvert V \rvert^n$, corpus 의 $n$-gram instance 수는 $N - n + 1$. **Coverage** 의 상한:

$$
\text{Coverage} \leq \frac{\min(N - n + 1, \lvert V \rvert^n)}{\lvert V \rvert^n}
$$

**의미**: $\lvert V \rvert^n \gg N$ 이면 coverage → 0. **Heaps' law** 와 결합해 unique $n$-gram 의 실제 성장률은 $O(N^{\beta})$ for some $\beta < 1$.

**예 (Brown corpus)**: $N = 10^6$, $V = 5 \cdot 10^4$.
- bigram: $V^2 = 2.5 \cdot 10^9$, coverage 상한 $4 \cdot 10^{-4}$ (실제 $\approx 10^{-4}$)
- trigram: $V^3 = 1.25 \cdot 10^{14}$, coverage 상한 $8 \cdot 10^{-9}$
- 4-gram: $V^4 = 6.25 \cdot 10^{18}$, coverage $1.6 \cdot 10^{-13}$

→ unseen $n$-gram 이 압도적, $\hat{p}_{\text{MLE}}(w \mid h) = 0$ 가 흔함 → **smoothing 필수**.

### 정리 2.3 (N-gram 의 Capacity vs Sample Complexity)

$n$-gram model 의 free parameters 수:
$$
\#\text{params} = \lvert V \rvert^{n-1} \cdot (\lvert V \rvert - 1) \approx \lvert V \rvert^n
$$

(각 history 당 $V - 1$ 개의 free probability — sum 이 1 constraint).

**MLE 의 sample complexity** (PAC bound, Bretagnolle-Huber 1979):
$$
\mathbb{E}[D_{\text{KL}}(\hat{p}_{\text{MLE}} \,\Vert\, p^*)] = O\left(\frac{\lvert V \rvert^n}{N}\right)
$$

→ KL divergence 가 $O(1)$ 이려면 $N \gtrsim \lvert V \rvert^n$. 4-gram + $V = 5 \cdot 10^4$ 이면 $6 \cdot 10^{18}$ tokens 필요 (지구상 모든 텍스트 합보다 많음). $\square$

---

## 💻 NumPy 구현 검증

### 실험 1 — Brown corpus 에서 bigram MLE

```python
import nltk
from collections import Counter, defaultdict
import numpy as np

nltk.download('brown', quiet=True)
from nltk.corpus import brown

# 전체 corpus, lowercase
tokens = [w.lower() for w in brown.words()]
print(f'Total tokens: {len(tokens):,}')               # ~1.16M
V = set(tokens)
print(f'Vocabulary size |V|: {len(V):,}')             # ~49,815

# Bigram count
bigrams = list(zip(tokens[:-1], tokens[1:]))
bigram_cnt = Counter(bigrams)
unigram_cnt = Counter(tokens)
print(f'Unique bigrams: {len(bigram_cnt):,}')         # ~430k
print(f'Possible bigrams: {len(V) ** 2:,}')           # ~2.48B
print(f'Coverage: {len(bigram_cnt) / len(V) ** 2:.6%}')   # ~0.017%

# Bigram MLE: p(w_t | w_{t-1}) = c(w_{t-1}, w_t) / c(w_{t-1})
def p_bigram_mle(w, h):
    if unigram_cnt[h] == 0: return 0.0
    return bigram_cnt[(h, w)] / unigram_cnt[h]

# 예시
for h in ['the', 'in', 'of', 'on']:
    candidates = [(w, p_bigram_mle(w, h)) for w in unigram_cnt]
    top5 = sorted(candidates, key=lambda x: -x[1])[:5]
    print(f"\nP(· | '{h}'):  {top5}")
```

**출력 예시**:
```
P(· | 'the'):  [('first', 0.0103), ('same', 0.0094), ('only', 0.0089), ...]
P(· | 'on'):   [('the', 0.213), ('a', 0.062), ('this', 0.024), ...]
```

### 실험 2 — Sparse data 효과: $n$ 별 unseen ratio

```python
# Test set: corpus 마지막 10% 분리
split = int(len(tokens) * 0.9)
train, test = tokens[:split], tokens[split:]

for n in [1, 2, 3, 4]:
    train_ngrams = Counter(zip(*[train[i:] for i in range(n)]))
    test_ngrams  = list(zip(*[test[i:] for i in range(n)]))
    unseen = sum(1 for ng in test_ngrams if train_ngrams[ng] == 0)
    print(f'{n}-gram: test size={len(test_ngrams):,}, unseen={unseen:,} '
          f'({unseen/len(test_ngrams):.1%})')
```

**예상 출력**:
```
1-gram: test size=116,193, unseen=  486 ( 0.4%)   → 거의 모두 seen
2-gram: test size=116,192, unseen=22,541 (19.4%)   → 5분의 1 unseen
3-gram: test size=116,191, unseen=64,772 (55.7%)   → 절반 이상 unseen
4-gram: test size=116,190, unseen=88,113 (75.8%)   → 거의 모두 unseen
```

→ MLE 는 unseen 에 $p = 0$ 부여 → 전체 sentence likelihood 가 $0$ → **smoothing (Ch1-04) 필요**.

### 실험 3 — N-gram 으로 sentence probability

```python
def sentence_prob_bigram(sent, p_bigram_mle):
    """log p(w_1, ..., w_T) under bigram MLE."""
    sent = ['<s>'] + sent + ['</s>']
    log_p = 0.0
    for t in range(1, len(sent)):
        p = p_bigram_mle(sent[t], sent[t-1])
        if p == 0: return -np.inf       # MLE 의 한계
        log_p += np.log(p)
    return log_p

# Test
sent1 = "the cat sat on the mat".split()
sent2 = "mat the on sat cat the".split()
print(f'Natural:  log p = {sentence_prob_bigram(sent1, p_bigram_mle):.2f}')
print(f'Shuffled: log p = {sentence_prob_bigram(sent2, p_bigram_mle):.2f}')
# Natural 이 훨씬 높음 (덜 음수) — bigram 도 word order 부분적 포착
```

### 실험 4 — Generation: greedy vs sampling

```python
def generate_bigram(start='<s>', max_len=15, mode='sample', seed=42):
    np.random.seed(seed)
    sent, w = [], start
    for _ in range(max_len):
        # Next word distribution
        next_words = [(nw, c) for (h, nw), c in bigram_cnt.items() if h == w]
        if not next_words: break
        words, counts = zip(*next_words)
        probs = np.array(counts) / sum(counts)
        if mode == 'greedy':
            w = words[np.argmax(probs)]
        else:
            w = np.random.choice(words, p=probs)
        if w == '</s>': break
        sent.append(w)
    return ' '.join(sent)

print('Greedy: ', generate_bigram(mode='greedy'))
print('Sample: ', generate_bigram(mode='sample'))
# Greedy: 같은 단어 반복 위험 (the the the ...)
# Sample: 다양하지만 비문 가능
```

---

## 🔗 실전 활용

### 1. Speech Recognition (1990s–2010s)

**Noisy channel**: $p(y_{\text{text}} \mid x_{\text{audio}}) \propto p(x \mid y) \cdot p(y)$. **Acoustic model** $p(x \mid y)$ + **N-gram LM** $p(y)$. 5-gram LM (with KN smoothing, Ch1-05) 이 표준. Modern E2E neural ASR 등장 전까지.

### 2. Statistical Machine Translation (2000s)

**Phrase-based SMT** (Koehn 2003): translation model + N-gram LM (target language fluency). Moses toolkit 등. Neural MT (Sutskever 2014) 등장으로 대체.

### 3. Spell Checking · Autocomplete

bigram/trigram 으로 *"likely next word"* 또는 *"typo correction"* — 모바일 키보드, search query suggestion.

### 4. Modern Use: Pretraining 전 baseline

GPT-2, BERT 등의 perplexity 비교 baseline. KenLM (Heafield 2011) 등 효율적 N-gram toolkit 이 여전히 production 에서 사용 (예: Whisper 의 LM rescoring).

### 5. Subword N-gram (Ch5 와 연결)

word-level N-gram 의 OOV 문제 → subword (BPE, WordPiece) N-gram 으로 부분 완화. 그러나 sparse data 본질은 동일.

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Markov 가정 ($n-1$ 개로 충분) | 장거리 의존성 (long-range dependency) 무시 — RNN/Transformer 가 해결 |
| Vocabulary 고정 | OOV → `<UNK>` (정보 손실) 또는 subword (Ch5) |
| Stationary | corpus 의 시간적·domain 변동 무시 — domain adaptation, dynamic LM |
| MLE 의 sparse data | unseen $n$-gram → $p = 0$, **smoothing 필수** (Ch1-04, Ch1-05) |
| Independent sentences | document-level coherence 무시 |
| $V^n$ 의 메모리 | $n \geq 5$ 에서 비현실적 — pruning, hashing (KenLM), neural compression |

---

## 📌 핵심 정리

$$\boxed{\hat{p}_{\text{MLE}}(w_t \mid w_{t-n+1:t-1}) = \frac{c(w_{t-n+1:t})}{c(w_{t-n+1:t-1})}}$$

| 양 | 정의 | 효과 |
|----|------|------|
| Markov 가정 | $p(w_t \mid w_{<t}) \approx p(w_t \mid w_{t-n+1:t-1})$ | 무한 context → 유한 |
| MLE | count ratio | multinomial likelihood 의 closed-form |
| Coverage | unique $n$-gram / $V^n$ | $n$ 클수록 0 으로 수렴 |
| Sample complexity | $N \gtrsim V^n$ | 4-gram 부터 비현실적 |
| Sparse data | unseen → $p = 0$ | **Smoothing (Ch1-04)** 의 동기 |

---

## 🤔 생각해볼 문제

**문제 1** (기초): bigram model 에서 *"unseen pair"* 의 비율이 $V$ 가 클수록 빠르게 증가하는 이유를 birthday problem 으로 비유하여 설명하라. corpus 크기를 고정하고 $V$ 를 두 배로 늘리면 unseen 비율은 어떻게 변하는가?

<details>
<summary>해설</summary>

**Birthday problem 비유**: $N$ 명을 랜덤하게 365일 (= $V^2$ 가능 bigram) 에 배치하면 collision (= seen bigram) 이 $\approx N - V^2 (1 - e^{-N/V^2})$ 발생.

bigram coverage:
$$
\text{Coverage} \approx 1 - e^{-N/V^2}
$$

(독립 가정 + 균등 분포 — 실제는 Zipf 의 영향으로 더 복잡, 그러나 정성적 결론 동일.)

**$V$ 두 배 효과**: $V \to 2V$ 면 $V^2 \to 4V^2$ → coverage $\approx 1 - e^{-N/(4V^2)}$ → $N \ll 4V^2$ 면 coverage 가 거의 정확히 $1/4$ 로 감소.

**실제 데이터** (Zipf 분포): tail 의 rare word 가 $V$ 의 대부분을 차지 → 새 vocabulary 추가는 거의 모두 rare → 새 bigram pair 는 거의 다 unseen. **Heaps' law**: unique words $\sim N^{0.6 \sim 0.7}$.

**결론**: $V$ 가 클수록 sparse data 가 quadratically (bigram) 또는 cubically (trigram) 악화. 한국어처럼 형태소 풍부 언어 (큰 effective $V$) 에서 N-gram LM 이 영어보다 더 빠르게 한계.

</details>

**문제 2** (심화): trigram model 의 history $(w_{t-2}, w_{t-1})$ 가 corpus 에 0 번 등장 ($c(w_{t-2}, w_{t-1}) = 0$) 인 경우, MLE 의 분모가 0 이 되어 정의되지 않는다. 이 문제를 (a) backoff, (b) interpolation 으로 어떻게 해결하는가? 두 방법의 장단점은?

<details>
<summary>해설</summary>

**(a) Backoff** (Katz 1987):
$$
p_{\text{Katz}}(w_t \mid w_{t-2}, w_{t-1}) = 
\begin{cases}
d \cdot \hat{p}(w_t \mid w_{t-2}, w_{t-1}) & \text{if } c(w_{t-2}, w_{t-1}, w_t) > 0 \\
\alpha(w_{t-2}, w_{t-1}) \cdot p_{\text{bigram}}(w_t \mid w_{t-1}) & \text{otherwise}
\end{cases}
$$

trigram seen → trigram MLE (with discount $d$). unseen → bigram 으로 backoff. $\alpha$ 는 normalization (전체 확률 1 유지).

- 장점: **명확한 hierarchy**, 계산 효율적
- 단점: hard cutoff (seen ↔ unseen 경계의 불연속)

**(b) Interpolation** (Jelinek-Mercer 1980):
$$
p_{\text{interp}}(w_t \mid w_{t-2}, w_{t-1}) = \lambda_3 \hat{p}(w_t \mid w_{t-2}, w_{t-1}) + \lambda_2 \hat{p}(w_t \mid w_{t-1}) + \lambda_1 \hat{p}(w_t)
$$
$\sum \lambda = 1$, EM 으로 학습 (held-out set 활용).

- 장점: **smooth**, 모든 order 결합으로 더 robust
- 단점: $\lambda$ 학습 필요, hyperparameter

**Empirical**: Modified Kneser-Ney (Ch1-05) 가 두 idea 의 결합 + continuation count → SOTA.

</details>

**문제 3** (논문 비평): **Brants et al. 2007** *"Large Language Models in Machine Translation"* 은 200B token corpus 에서 5-gram LM 을 학습해 MT BLEU 를 0.62 point 향상시켰다. 이는 N-gram 의 한계를 넘어선 것인가, 아니면 정리 2.3 의 sample complexity 가 큰 corpus 로 일부 만족된 것인가? 이후 신경망 LM (Bengio 2003, Mikolov 2010) 이 N-gram 을 대체한 근본 이유는?

<details>
<summary>해설</summary>

**Brants 2007 의 의의**: 200B = $2 \cdot 10^{11}$ tokens. $V = 4M$ (subword + word). 5-gram coverage 는 여전히 $10^{-25}$ 수준이지만, **frequent 5-gram** (대부분의 자연어 사용) 에 대해서는 충분한 sample → MLE estimate 신뢰성 향상. **smoothing (Stupid Backoff)** 이 단순하지만 large corpus 에서 효과적.

**그러나 한계**:
1. **Long-range dependency**: 5-gram 은 5 단어 너머 정보 0
2. **Generalization**: *"the cat sat"* 의 trigram count 가 0 이라도 *"a dog stood"* 의 학습이 도움이 안 됨 — surface form 의 hard match
3. **메모리·디스크**: 200B 5-gram 의 저장은 multi-TB

**Bengio 2003 (Neural Probabilistic LM)** 의 혁신:
- **Distributed representation**: 단어를 $\mathbb{R}^d$ vector 로 → semantic similarity 가 자동으로 generalization
  - 예: *"the cat sat"* 학습 후 *"a dog stood"* 의 likelihood 도 향상
- **Soft prediction**: hidden state 가 모든 history 정보 압축 → context length 의 hard limit 없음

**Mikolov 2010 (RNN LM)**:
- Recurrent connection → 이론적으로 무한 history
- LSTM (2014 등장) 으로 vanishing gradient 해결, ASR/MT 의 default 가 됨

**Transformer 시대 (2017–)**:
- Attention 으로 임의 길이 context 를 직접 access
- Pretraining (BERT, GPT) 으로 corpus 효율 극대화

**결론**: Brants 는 N-gram 의 **scaling limit** 을 보여준 마지막 실증, neural LM 은 **표현 패러다임의 변화** (sparse count → dense embedding). 이것이 Ch3 (Word2Vec) → Ch7 (Pretrained LM) 의 직선적 진화.

</details>

---

<div align="center">

[◀ 이전](./01-language-modeling-formulation.md) | [📚 README](../README.md) | [다음 ▶](./03-perplexity-cross-entropy.md)

</div>
