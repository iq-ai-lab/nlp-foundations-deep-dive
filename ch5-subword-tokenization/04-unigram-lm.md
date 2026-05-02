# 04. Unigram LM Tokenizer (Kudo 2018)

## 🎯 핵심 질문

- **Unigram LM tokenizer** (Kudo 2018) 의 **probabilistic top-down** 접근 — large initial vocab → low-prob token 제거 — 이 BPE/WordPiece 의 bottom-up 과 어떻게 다른가?
- $p(\text{segmentation}) = \prod_i p(t_i)$ 의 unigram model 의 의미 — multiple segmentation 의 probabilistic 표현?
- **EM algorithm** 의 적용 — E-step (Viterbi best segmentation) + M-step (count-based MLE) 의 단계는?
- **Subword regularization** — 학습 중 random sampling 으로 multiple segmentation → robust pretraining?
- **Viterbi inference** — log-probability maximizing segmentation 의 dynamic programming?

---

## 🔍 왜 Unigram LM 이 다른 Subword Algorithm 인가

**BPE / WordPiece** (Ch5-02, Ch5-03):
- Bottom-up: char 부터 시작 → merge
- Greedy: 매 step 의 locally best pair
- Deterministic: single tokenization per input

**Unigram LM** (Kudo 2018):
- Top-down: large initial vocab → 제거
- Probabilistic: 모든 가능한 segmentation 의 likelihood
- Multiple segmentations: subword regularization 가능

**Motivation**:
1. **Multiple plausible segmentations**: *"unhappiness"* → `[un, happiness]` 또는 `[un, happi, ness]` 등 여러 plausible
2. **Probabilistic 표현**: 각 segmentation 에 prob 부여
3. **Robust pretraining**: 학습 중 random sampling 으로 model 의 robustness 향상

**채택**:
- **SentencePiece** (Kudo & Richardson 2018, Ch5-05): Unigram backend
- **LLaMA, T5, ALBERT, XLNet**: Unigram LM tokenizer (SentencePiece 통해)

이 문서는 Unigram LM 의 EM derivation, Viterbi inference, subword regularization 을 다룹니다.

---

## 📐 수학적 선행 조건

- [02. BPE](./02-byte-pair-encoding.md), [03. WordPiece](./03-wordpiece.md) — bottom-up alternatives
- **Probability**: unigram LM, MLE, EM algorithm
- **Algorithm**: dynamic programming (Viterbi)
- **Information theory**: entropy, KL divergence (선택)

---

## 📖 직관적 이해

### Multiple Segmentation 의 idea

*"unhappiness"* 의 여러 가능한 분해:
- `[unhappiness]` — single token (vocab 에 있으면)
- `[un, happiness]` — 2 tokens
- `[un, happi, ness]` — 3 tokens
- `[u, n, h, a, p, p, i, n, e, s, s]` — char fallback

**Unigram model**: 각 segmentation $\boldsymbol{x} = (t_1, \ldots, t_n)$ 의 likelihood:
$$
P(\boldsymbol{x}) = \prod_i p(t_i)
$$

여기서 $p(t_i)$ 는 unigram probability of token $t_i$.

**Best segmentation**: $\arg\max_{\boldsymbol{x}} P(\boldsymbol{x})$.

### Top-down Algorithm

**Step 0 — Init**: large vocab (예: BPE 로 100k tokens 학습 후 사용 또는 char + frequent substrings).

**Step 1 — EM**:
- E-step: 각 word 의 best (또는 expected) segmentation 계산
- M-step: $p(t)$ update from corpus statistics

**Step 2 — Pruning**: 가장 contribution 작은 token 들 제거 (e.g., 10% drop).

**Step 3 — Loop**: target vocab size 까지 EM + pruning.

→ vocab 이 **점진적으로 줄어듦**.

### 그림: Top-down vs Bottom-up

```
BPE (bottom-up):
  char → small pairs → larger subwords → words
  
  vocab grows during training
  
Unigram LM (top-down):
  large vocab → EM → prune low-prob → smaller vocab
  
  vocab shrinks during training
```

### Subword Regularization

학습 중 random sampling 으로 다양한 segmentation:
- Always best: `[un, happiness]` (deterministic)
- 가끔 alternative: `[unhap, piness]`, `[un, happi, ness]`
- → model 이 다양한 tokenization 에 robust 학습

**Effect**: data augmentation, regularization, robustness to OOV.

---

## ✏️ 엄밀한 정의

### 정의 4.1 — Unigram Language Model

token vocabulary $\mathcal{V}$, probability $p(t)$ for each $t \in \mathcal{V}$.

segmentation $\boldsymbol{x} = (t_1, \ldots, t_n)$ of word $w$:
$$
P(\boldsymbol{x}) = \prod_{i=1}^n p(t_i)
$$

corpus $\mathcal{D}$ 의 likelihood:
$$
P(\mathcal{D}) = \prod_{w \in \mathcal{D}} \sum_{\boldsymbol{x} : \text{seg}(w)} P(\boldsymbol{x})
$$

(marginalize over all segmentations.)

### 정의 4.2 — EM Algorithm

**E-step**: 각 word $w$ 의 expected token counts:
$$
\mathbb{E}[c(t) \mid w] = \sum_{\boldsymbol{x} : \text{seg}(w)} P(\boldsymbol{x} \mid w) \cdot \#(t \in \boldsymbol{x})
$$

여기서 $P(\boldsymbol{x} \mid w) = P(\boldsymbol{x}) / \sum_{\boldsymbol{x}'} P(\boldsymbol{x}')$.

**M-step**: token probability update:
$$
p^{\text{new}}(t) = \frac{\sum_w c(w) \cdot \mathbb{E}[c(t) \mid w]}{\sum_w c(w) \cdot \sum_{t'} \mathbb{E}[c(t') \mid w]}
$$

(MLE under expected counts.)

**Iterate** until convergence.

### 정의 4.3 — Viterbi Best Segmentation

$$
\boldsymbol{x}^* = \arg\max_{\boldsymbol{x} : \text{seg}(w)} P(\boldsymbol{x}) = \arg\max_{\boldsymbol{x}} \sum_i \log p(t_i)
$$

dynamic programming 으로 $O(L^2)$ ($L$ = word length):

```
Let f(j) = max log P over segmentations of w[:j]
f(0) = 0
For j = 1, ..., L:
    f(j) = max over (i, j) split, where w[i:j] in vocab:
              f(i) + log p(w[i:j])
Best segmentation: backtrack from f(L)
```

### 정의 4.4 — Pruning Step

current vocab $\mathcal{V}_{\text{old}}$, target reduction: $\eta$ (예: 0.2 → 20% removal).

각 token $t$ 의 *"loss if removed"*:
$$
\Delta_t = \log P(\mathcal{D}) - \log P(\mathcal{D}; \mathcal{V} \setminus \{t\})
$$

(corpus likelihood drop.)

작은 $\Delta_t$ 의 token 들 (least important) 을 $\eta$ fraction 만큼 제거:
$$
\mathcal{V}_{\text{new}} = \mathcal{V}_{\text{old}} \setminus \{\text{bottom-}\eta \text{ tokens by } \Delta_t\}
$$

### 정의 4.5 — Subword Regularization (Kudo 2018)

학습 중 다양한 segmentation 으로 sampling:

method 1: $l$-best segmentations 중 random 선택, weight by $P(\boldsymbol{x})$.

method 2: Forward filtering + backward sampling — DP 로 sampling.

→ model 이 동일 input 의 다양한 tokenization 모두 학습 → robust.

### 정의 4.6 — Full Algorithm

**Input**: corpus $\mathcal{D}$, target vocab size $V$.

**Init**: large vocab (e.g., chars + frequent substrings, 보통 $10V \sim 50V$ tokens).

**Loop until $|V| = V$**:
1. **EM**: $p(t)$ 학습 (몇 iteration)
2. **Pruning**: bottom-$\eta$ tokens 제거 (predefined $\eta$ schedule)
3. Goto 1

**Output**: vocab + $p(t)$ for each token.

**Inference**: Viterbi best segmentation.

---

## 🔬 정리와 증명

### 정리 4.1 (EM 의 단조 증가)

EM iteration 후 corpus likelihood 단조 증가:
$$
P^{\text{new}}(\mathcal{D}) \geq P^{\text{old}}(\mathcal{D})
$$

**증명** (EM 의 일반 성질): Jensen's inequality + ELBO maximization. EM 은 likelihood 의 lower bound 를 maximize → 매 step 에서 likelihood 단조 증가 또는 stationary $\square$.

(자세한 EM 증명은 ML Fundamentals Deep Dive.)

### 정리 4.2 (Pruning 의 Greedy Optimality)

vocab 에서 single token 제거 시 corpus likelihood drop $\Delta_t$ 가 작은 것을 제거하는 것이 *"loss-minimizing"*.

**그러나** multiple token 동시 제거 시 individual $\Delta$ 의 sum 이 정확하지 않음 (interaction).

**Practical**: Kudo 의 implementation 은 sequential pruning (한 번에 small fraction) — approximation 이 충분.

### 정리 4.3 (Viterbi 의 정확성)

$f(j) = \max_{\boldsymbol{x} : \text{seg}(w[:j])} \log P(\boldsymbol{x})$ 의 DP recurrence:
$$
f(j) = \max_{i < j, w[i:j] \in \mathcal{V}} [f(i) + \log p(w[i:j])]
$$

**Globally optimal**: DP 의 standard correctness — overlapping subproblems + optimal substructure $\square$.

복잡도: $O(L^2)$ per word, max token length 가 bounded 면 $O(L \cdot L_{\max})$.

### 정리 4.4 (Subword Regularization 의 효과)

$\boldsymbol{x} \sim P(\boldsymbol{x} \mid w)$ 로 sampling 하여 학습:
$$
\mathbb{E}_{\boldsymbol{x}}[\mathcal{L}(\text{model}, w, \boldsymbol{x})] \neq \mathcal{L}(\text{model}, w, \boldsymbol{x}^*)
$$

→ deterministic best segmentation 만 사용 vs sampling 의 expected loss 가 다름.

**Effect**: model 이 다양한 segmentation 의 robustness — OOV, noise 에 강함.

**Empirical** (Kudo 2018): NMT 에서 BLEU +1.5 가량 향상.

---

## 💻 Python 구현 검증

### 실험 1 — Viterbi inference

```python
import numpy as np
import math

def viterbi_segment(word, vocab, log_probs):
    """vocab: set of subword strings, log_probs: dict[t, log_p]."""
    L = len(word)
    f = [-math.inf] * (L + 1)
    backptr = [-1] * (L + 1)
    f[0] = 0
    
    for j in range(1, L + 1):
        for i in range(j):
            sub = word[i:j]
            if sub in vocab:
                score = f[i] + log_probs[sub]
                if score > f[j]:
                    f[j] = score
                    backptr[j] = i
    
    # Backtrack
    if f[L] == -math.inf:
        return []  # No valid segmentation
    
    segmentation = []
    j = L
    while j > 0:
        i = backptr[j]
        segmentation.append(word[i:j])
        j = i
    return segmentation[::-1]

# Toy example
vocab = {'un', 'happi', 'ness', 'happy', 'unhappiness', 'h', 'a', 'p', 'i', 'n', 'e', 's', 'u'}
log_probs = {
    'unhappiness': -8.0,
    'un': -3.0,
    'happi': -5.0,
    'happy': -4.0,
    'ness': -4.0,
    'h': -7.0, 'a': -7.0, 'p': -7.0, 'i': -7.0,
    'n': -6.0, 'e': -7.0, 's': -7.0, 'u': -7.0,
}

print('"unhappiness" segmentation:')
print(viterbi_segment('unhappiness', vocab, log_probs))
# 결과: 가장 높은 log_p 의 segmentation
```

### 실험 2 — EM algorithm 의 toy

```python
from collections import Counter, defaultdict
import numpy as np

def em_unigram(corpus_words, init_vocab, init_log_probs, n_iter=10):
    """간단한 unigram EM."""
    log_probs = dict(init_log_probs)
    vocab = set(init_vocab)
    
    for it in range(n_iter):
        # E-step: 각 word 의 best segmentation (Viterbi 단순화)
        # 정확한 EM 은 모든 segmentation 의 expected count
        expected_counts = defaultdict(float)
        for word, freq in corpus_words.items():
            seg = viterbi_segment(word, vocab, log_probs)
            for t in seg:
                expected_counts[t] += freq
        
        # M-step
        total = sum(expected_counts.values())
        log_probs = {t: math.log(c / total) for t, c in expected_counts.items() if c > 0}
        
        if it % 2 == 0:
            corpus_ll = sum(freq * sum(log_probs.get(t, -math.inf)
                                       for t in viterbi_segment(w, vocab, log_probs))
                            for w, freq in corpus_words.items())
            print(f'Iter {it}: log L = {corpus_ll:.2f}')
    
    return vocab, log_probs

# Test
corpus_words = Counter({'low': 5, 'lower': 2, 'newer': 6, 'wider': 3, 'lowest': 1, 'newest': 1})
init_vocab = set('lowernwidst')  # individual chars
# init each char with same prob
init_log_probs = {c: math.log(1.0 / len(init_vocab)) for c in init_vocab}

vocab, lp = em_unigram(corpus_words, init_vocab, init_log_probs, n_iter=5)
```

### 실험 3 — Pruning 의 greedy implementation

```python
def prune_vocab(vocab, log_probs, corpus_words, eta=0.2):
    """Bottom-eta fraction of tokens 제거 (loss 가 가장 작은 것)."""
    losses = {}
    base_ll = corpus_log_likelihood(corpus_words, vocab, log_probs)
    
    for t in vocab:
        if len(t) == 1: continue  # 보존 (char fallback)
        new_vocab = vocab - {t}
        new_lp = {k: v for k, v in log_probs.items() if k != t}
        new_ll = corpus_log_likelihood(corpus_words, new_vocab, new_lp)
        losses[t] = base_ll - new_ll  # likelihood drop
    
    # Smallest losses → remove first
    n_remove = int(len(losses) * eta)
    to_remove = sorted(losses, key=losses.get)[:n_remove]
    
    return vocab - set(to_remove), {k: v for k, v in log_probs.items() if k not in to_remove}

def corpus_log_likelihood(corpus_words, vocab, log_probs):
    total = 0
    for word, freq in corpus_words.items():
        seg = viterbi_segment(word, vocab, log_probs)
        if seg:
            total += freq * sum(log_probs.get(t, -math.inf) for t in seg)
        else:
            total += freq * (-100)  # penalty for no segmentation
    return total

# (Full algorithm: EM → prune → repeat)
```

### 실험 4 — Subword Regularization 의 sampling

```python
def sample_segmentation(word, vocab, log_probs, alpha=0.5):
    """l-best 또는 forward-filtering backward-sampling."""
    # 단순화: top-3 best segmentations 중 sampling
    L = len(word)
    f = [(-math.inf, [])] * (L + 1)
    f[0] = (0, [])
    
    # 모든 partial segmentations 저장 (memory-heavy, 단순화)
    # 실전: lattice 의 sampling (Kudo 2018)
    # 여기선 best 와 second-best 만:
    pass

# Example: 학습 중 random sampling
def train_with_regularization(corpus_words, vocab, log_probs, model_train_fn):
    for word, freq in corpus_words.items():
        for _ in range(freq):
            # Sometimes deterministic, sometimes sample
            if np.random.random() < 0.5:
                seg = viterbi_segment(word, vocab, log_probs)
            else:
                seg = sample_segmentation(word, vocab, log_probs)
            # model_train_fn(seg)  # train model on this segmentation
```

---

## 🔗 실전 활용

### 1. SentencePiece (Ch5-05) 의 Unigram backend

LLaMA, T5, ALBERT, XLNet 의 default. SentencePiece 가 BPE 와 Unigram 둘 다 backend 지원, 사용자 선택.

### 2. Subword Regularization in NMT

Kudo 2018 의 original application — Japanese-English MT 에서 BLEU +1.5.

### 3. Robustness to OOV

다양한 segmentation 의 학습 → OOV 시 fallback 도 robust.

### 4. Multilingual

mT5, XLM-R 가 SentencePiece + Unigram — 다양한 언어의 token efficiency 균형.

### 5. Production usage

```python
import sentencepiece as spm
spm.SentencePieceTrainer.train(
    input='corpus.txt', model_prefix='unigram', vocab_size=32000,
    model_type='unigram'
)
sp = spm.SentencePieceProcessor()
sp.load('unigram.model')
print(sp.encode('hello world', out_type=str))
# Sample-based segmentation
print(sp.encode('hello world', out_type=str, enable_sampling=True, alpha=0.1))
```

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Unigram independence | bigram/trigram 정보 무시 — context-aware tokenization 어려움 |
| EM 의 local optimum | random restart, careful initialization |
| Pruning 의 greedy | optimal subset selection 어려움 |
| Initial vocab 의 영향 | hand-design 또는 BPE 로 init |
| Subword sampling 의 hyperparameter | $\alpha$ tuning 필요 |
| Inference 의 Viterbi cost | O(L²) per word — 대용량 corpus 에서 slow |

---

## 📌 핵심 정리

| 측면 | BPE | WordPiece | **Unigram LM** |
|------|-----|-----------|----------------|
| Direction | Bottom-up | Bottom-up | **Top-down** |
| Algorithm | Greedy merge | Greedy merge (PMI) | **EM + pruning** |
| Tokenization | Deterministic | Deterministic (greedy) | **Probabilistic (Viterbi or sample)** |
| Multiple seg | No | No | **Yes** (regularization) |
| Vocab size | Grows | Grows | **Shrinks** |
| Backend | tokenizers | tokenizers | **SentencePiece** |
| Use cases | GPT family | BERT family | **LLaMA, T5, multilingual** |

**핵심 식**:
$$
\boldsymbol{x}^* = \arg\max_{\boldsymbol{x} : \text{seg}(w)} \prod_i p(t_i)
$$

EM 으로 $p(t)$ 학습, Viterbi 로 inference.

---

## 🤔 생각해볼 문제

**문제 1** (기초): Unigram LM 에서 *"unhappiness"* 가 vocab 에 있고 prob $p(\text{unhappiness}) = 10^{-5}$, 또한 *un, happiness* 가 각각 prob $p(\text{un}) = 10^{-2}, p(\text{happiness}) = 10^{-3}$. Viterbi 의 best segmentation 은?

<details>
<summary>해설</summary>

**비교 segmentations**:

**Option 1**: `[unhappiness]` (single token)
$$
\log P_1 = \log(10^{-5}) = -5
$$

**Option 2**: `[un, happiness]` (2 tokens)
$$
\log P_2 = \log(10^{-2}) + \log(10^{-3}) = -2 + (-3) = -5
$$

**결과**: tied! Viterbi 가 둘 중 하나 선택 (tie-breaking 은 implementation dependent).

**왜 같은 prob?**:

Coincidence — log_probs 가 우연히 sum 같음.

**일반화**: 
- Single token: 더 specific (concentrated probability)
- Multiple tokens: 더 generic (composable)
- 두 trade-off

**실전 example**:

만약 corpus 에 *"unhappiness"* 가 100 회 등장:
- $p(\text{unhappiness}) = 100/N$
- $p(\text{un}) = 1000/N$ (다른 *"un-"* prefix 들로)
- $p(\text{happiness}) = 200/N$

Single: $\log(100/N) = \log 100 - \log N$
Composed: $\log(1000/N) + \log(200/N) = \log(200000) - 2 \log N$

If $N = 10^6$:
- Single: $\log 100 - \log 10^6 = 4.6 - 13.8 = -9.2$
- Composed: $\log(2 \cdot 10^5) - 2 \cdot 13.8 = 12.2 - 27.6 = -15.4$

→ Single token 이 우세.

**중요한 패턴**:

$\log P(\boldsymbol{x}) = \sum \log p(t_i) = -|\boldsymbol{x}| \log N + \sum \log c(t_i)$

→ **fewer tokens** + **frequent tokens** = higher $\log P$.

→ Viterbi 가 자연스럽게 *"frequent compound"* 우선 선택.

**Subword regularization 과의 차이**:

Sampling 모드에선 deterministic best 외 alternatives 도 학습 — model 이 두 segmentation 모두에 robust.

**lesson**:

- Unigram model 이 *"단어를 가장 적은 token 으로"* incentive 있음 (frequent token preference)
- 그러나 too aggressive 한 merge 는 OOV 위험 (rare compound 의 단일 token 가 학습 underperform)
- Pruning 이 이 balance 을 자동 조정

</details>

**문제 2** (심화): Unigram LM 의 EM 이 왜 local optimum 에 빠지기 쉬운가? Random initialization 의 영향과 대처법은?

<details>
<summary>해설</summary>

**Local optimum 의 원인**:

EM 은 각 step 에서 likelihood 단조 증가 (정리 4.1) — 그러나 global optimum 보장 X.

**예시**: 두 plausible vocabularies $\mathcal{V}_1, \mathcal{V}_2$ 가 비슷한 likelihood, 둘 다 local optimum.

**Initial vocab 의 영향**:

Init 이 어디에서 시작하느냐 → 어느 local optimum 으로 수렴.

**Practical initialization**:

**(1) BPE-based init**:
- BPE 로 large vocab 학습 → Unigram 의 init
- BPE 의 frequent subword 가 starting point

**(2) Char + frequent substrings**:
- 모든 char 포함
- Corpus 의 frequent n-grams (n=2,3,4) 도 포함
- → comprehensive initial vocab

**(3) Random init**:
- 모든 가능한 subword (length ≤ L) 의 일부 random sampling
- Multiple restarts 권장

**SentencePiece 의 Default**:
- ESA (Enhanced Suffix Array) 로 frequent substrings 추출 → init
- Iterative pruning + EM
- 일반적으로 robust (production-grade)

**Local optimum 의 검증**:

다른 random seed 로 multiple run → vocab 의 consistency 확인.

**Loss landscape 의 nature**:

- Unigram LM 의 objective 는 multimodal — 여러 local minima
- 그러나 *"good"* local optima 는 비슷한 quality
- → EM 이 충분히 좋은 local optimum 도달

**대처법**:

**(1) Careful initialization**:
- BPE init 또는 frequent n-grams
- → reasonable starting point

**(2) Multiple restarts**:
- 여러 random init → best local optimum 선택

**(3) Annealing / Schedule**:
- 초기 큰 pruning → 점진적으로 작아짐
- Slow vocab reduction 으로 stability

**(4) Regularization**:
- $p(t) > \epsilon$ floor — 너무 작은 prob 방지
- Vocabulary size constraint

**Empirical (Kudo 2018)**:

- SentencePiece Unigram 이 BPE 비슷한 quality
- Different random seeds → 유사한 final vocab
- Local optimum 의 영향 manageable

**Modern era 의 처리**:

- **Bayesian Unigram**: Dirichlet prior on $p(t)$, MCMC 또는 variational inference
- **Neural tokenization**: NN 으로 tokenization 직접 학습 (CharFormer, Tokenizer-free)
- → research 단계, production 은 EM 기반

**결론**:

- Unigram EM 의 local optimum 문제는 **manageable but real**
- Practical: BPE init + EM + multiple restart
- Future: more global optimization (e.g., Bayesian, neural)

</details>

**문제 3** (논문 비평): Kudo 2018 의 *"Subword Regularization"* 이 NMT 에서 BLEU +1.5 향상. Modern LLM 학습 (BERT, GPT) 에서도 같은 regularization 적용되는가? 왜 BPE 표준 LLM 들은 deterministic tokenization 사용?

<details>
<summary>해설</summary>

**Kudo 2018 의 결과**:
- Unigram LM tokenizer + sampling
- NMT (Japanese-English): BLEU +1.5
- 기타 task 에서도 modest 향상

**Modern LLM 의 tokenization**:

**GPT family (BPE, deterministic)**:
- Pretraining: deterministic tokenization
- 매 token 의 same input → same output

**BERT family (WordPiece, deterministic)**:
- Same — deterministic

**LLaMA, T5 (SentencePiece)**:
- Default: deterministic
- Subword regularization 옵션 있지만 보통 disabled

**왜 deterministic?**

**(1) Reproducibility**:
- Same input → same model output (tokenization 단계까지)
- Debugging 쉬움
- Caching 가능 (tokenized data)

**(2) Compute efficiency**:
- 매 epoch 다른 tokenization → no caching, full retokenization
- Large-scale pretraining 에선 cost 큼

**(3) BPE-Dropout (alternative)**:
- Provilkov 2020: BPE 에서 random merge skip
- 비슷한 regularization 효과
- 그러나 LLM pretraining 에선 거의 사용 X

**(4) Scaling overrides regularization**:
- Modern LLM 의 bottleneck 은 *"data quality + compute"*, not *"tokenization variance"*
- Regularization 의 marginal gain 이 무시됨

**Kudo 2018 의 NMT context**:
- Small dataset (수 M sentences)
- Regularization 의 high ROI
- → 데이터 적은 setting 에서 효과적

**Modern 적용**:

**Smaller models / specialized domains**:
- Subword regularization 이 여전히 유용
- Low-resource language NMT
- Fine-tuning 단계 (data 적음)

**Robustness research**:
- Adversarial tokenization (Wang 2023): tokenization 의 perturbation 으로 robustness 측정
- → subword regularization 의 partial inheritance

**미래 direction**:

**Tokenizer-free approaches**:
- Char-level (CharFormer, ByT5)
- Byte-level (LLaMA 3 의 일부 변형)
- → tokenization 의 variance 자체 회피

**Adaptive tokenization**:
- Learning tokenizer during pretraining
- Dynamic vocab adjustment
- → regularization 의 일반화

**결론**:

- Kudo 2018 의 regularization 은 **data-limited setting 의 강력한 tool**
- Modern LLM 의 large-scale + deterministic tokenization 이 우세 — pragmatic
- Tokenizer 의 *"randomness"* 는 future research direction
- **Lesson**: technique 의 ROI 가 setting 에 dependent — large-scale 이 모든 trick 의 marginal 화

**Open question**:

만약 LLM 학습 시 subword regularization 적용하면:
- Modest quality 향상 가능?
- 그러나 compute cost (~2x slower preprocessing)
- → trade-off, 보통 skip

**Practical recommendation**:

- Pretraining LLM: deterministic (BPE/SentencePiece default)
- Fine-tuning small dataset: consider regularization
- NMT, low-resource: subword regularization 유용

</details>

---

<div align="center">

[◀ 이전](./03-wordpiece.md) | [📚 README](../README.md) | [다음 ▶](./05-sentencepiece.md)

</div>
