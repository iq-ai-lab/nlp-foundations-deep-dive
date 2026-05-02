# 05. Collobert & Weston (2008) — Neural NLP 의 시초

## 🎯 핵심 질문

- 2008 년의 NLP 가 task-specific feature engineering (POS, NER, chunking, SRL 별도 시스템) 에서 **end-to-end neural multi-task** 으로 전환된 계기는?
- Collobert & Weston 의 **SENNA** 시스템이 어떻게 word embedding + multi-task NN 으로 5 가지 task 를 동시에 해결했는가?
- Pairwise ranking loss $\max(0, 1 - f(x) + f(x^-))$ 가 어떻게 word embedding 의 distributional 신호를 학습했는가 — Word2Vec 과의 차이는?
- *"NLP from scratch"* 라는 슬로건이 의미한 paradigm shift — feature engineering → representation learning 의 의미는?
- Collobert 2008 → Mikolov 2013 → Bengio 2003 → BERT 2018 의 직선적 계보는?

---

## 🔍 왜 Collobert & Weston 이 NLP 의 ImageNet 전환점인가

2008 년 NLP 의 표준 pipeline:
1. **POS tagging**: hand-crafted features (suffix, capitalization, gazetteer) + HMM/CRF
2. **NER**: 별도 features + 별도 model
3. **Parsing**: CKY + lexicalized grammar
4. **SRL**: 별도 features + 별도 model

각 task 별로 **수십~수백 개의 hand-crafted features**, 새 task 마다 처음부터.

**Collobert & Weston 2008** *"A Unified Architecture for Natural Language Processing"* (NeurIPS 2008) + **Collobert et al. 2011** *"Natural Language Processing (Almost) from Scratch"*:

> *"하나의 NN 으로 word embedding 학습 + 모든 task multi-task learning"*

**SENNA** 시스템:
- Single CNN architecture
- Shared word embedding (50-dim)
- 5 가지 task: POS, chunking, NER, SRL, language model (Wikipedia 로 pretrain)
- **Hand-crafted features 없음** (capitalization 정도만)

결과: 모든 task 에서 SOTA 또는 근접. **Vision 의 AlexNet (2012) 같은 NLP 의 turning point**.

이 문서는 SENNA 의 architecture, ranking-based language model, 그리고 Word2Vec/BERT 로의 진화를 다룹니다.

---

## 📐 수학적 선행 조건

- [01–04] Ch2 의 distributional hypothesis, PMI, embedding
- **ML Fundamentals**: NN basics (forward, backward), softmax, hinge loss
- **NN architecture**: convolutional layer, max pooling
- (선택) Multi-task learning, transfer learning 의 일반 원리

---

## 📖 직관적 이해

### Multi-task learning 의 motivation

Hand-crafted features 의 한계:
- 새 task → 새 feature engineering
- Feature 들이 task 별로 사일로화 → shared knowledge 활용 X
- 인간 expert 의 시간 비용

**Multi-task NN**:
- Shared lower layers (word embedding, hidden layer) — 일반적 언어 representation 학습
- Task-specific upper layers (POS classifier, NER classifier, ...) — 각 task 의 final mapping
- 한 task 의 학습이 다른 task 의 representation 도 개선 (regularization 효과)

### Ranking-based LM 의 idea

Word2Vec 이전, LM 학습의 표준은 softmax over vocabulary — $O(\lvert V \rvert)$ bottleneck (Ch3-03 참조). 

Collobert 의 우회: **pairwise ranking** —
- Real sentence (window of 11 words around target): score $f(x)$ 계산
- Corrupted sentence (target word 무작위 교체): score $f(x^-)$
- Loss: $\max(0, 1 - f(x) + f(x^-))$ — *"real 이 corrupted 보다 1 이상 점수 높아야"*

→ softmax 없이 학습, embedding 자동 학습.

### 그림: SENNA Architecture

```
Input: word sequence  "the cat sat on the mat"
                       │   │   │   │   │   │
                       ▼   ▼   ▼   ▼   ▼   ▼
Word lookup:        [v1] [v2] [v3] [v4] [v5] [v6]   (50-dim each)
                       │   │   │   │   │   │
                       └───┴───┴───┴───┴───┘
                              │
                       Convolutional layer (window of 5 words)
                              │
                       Max-over-time pooling
                              │
                       Hidden layer (300-dim)
                              │
        ┌─────────────┬───────┴───────┬─────────────┐
        ▼             ▼               ▼             ▼
   POS classifier  NER classifier  Chunk classifier  ...
   (45 classes)   (4 classes)      (22 classes)
   
   각 task 의 cross-entropy loss + LM ranking loss
   = 동시 학습
```

---

## ✏️ 엄밀한 정의

### 정의 5.1 — SENNA Architecture

input: word sequence $w_{1:T}$, position $t$ 의 prediction.

**Word lookup layer**:
$$
\boldsymbol{e}_t = E[w_t, :] \in \mathbb{R}^d, \quad d = 50
$$
$E \in \mathbb{R}^{V \times d}$ 가 **shared word embedding matrix**.

**Window concatenation** (size $k_w = 5$):
$$
\boldsymbol{x}_t = [\boldsymbol{e}_{t-2}; \boldsymbol{e}_{t-1}; \boldsymbol{e}_t; \boldsymbol{e}_{t+1}; \boldsymbol{e}_{t+2}] \in \mathbb{R}^{5d}
$$

**Convolutional / Hidden layer**:
$$
\boldsymbol{h}_t = \text{HardTanh}(W_1 \boldsymbol{x}_t + b_1) \in \mathbb{R}^{n_h}, \quad n_h = 300
$$

**Task-specific output**:
$$
\boldsymbol{o}_t^{\text{task}} = W_2^{\text{task}} \boldsymbol{h}_t + b_2^{\text{task}} \in \mathbb{R}^{C^{\text{task}}}
$$

$C^{\text{task}}$ 는 task 의 class 수 (POS: 45, NER: 4, chunk: 22, ...).

**Sentence-level scoring** (CRF-like): adjacent prediction 의 transition score 추가.

### 정의 5.2 — Language Model Pretraining via Ranking

Wikipedia 의 sentence window $x = (w_{t-2}, w_{t-1}, w_t, w_{t+1}, w_{t+2})$.

corrupted: $x^- = (w_{t-2}, w_{t-1}, w', w_{t+1}, w_{t+2})$ where $w' \sim \text{Uniform}(V)$.

scoring function:
$$
f(x) = \boldsymbol{u}^{\top} \text{HardTanh}(W_1 [\boldsymbol{e}_{t-2}; \ldots; \boldsymbol{e}_{t+2}] + b_1)
$$

(scalar output, not classification.)

**Pairwise ranking loss**:
$$
\boxed{\mathcal{L}_{\text{LM}}(\theta) = \sum_x \max(0, 1 - f(x) + f(x^-))}
$$

hinge loss — real 이 corrupted 보다 점수 1 이상 높으면 0, 아니면 차이만큼 penalty.

### 정의 5.3 — Multi-task Joint Loss

$$
\mathcal{L}_{\text{joint}}(\theta) = \lambda_{\text{LM}} \mathcal{L}_{\text{LM}} + \lambda_{\text{POS}} \mathcal{L}_{\text{POS}} + \lambda_{\text{NER}} \mathcal{L}_{\text{NER}} + \lambda_{\text{chunk}} \mathcal{L}_{\text{chunk}} + \lambda_{\text{SRL}} \mathcal{L}_{\text{SRL}}
$$

각 task 의 cross-entropy + LM 의 ranking. $\lambda$ 가 weight (보통 task 별 비슷, LM 이 약간 큼).

### 정의 5.4 — SENNA 의 학습 Strategy

1. **Initialize**: random $E$, $W_1$, $W_2^{\text{task}}$
2. **Pretraining (LM only)**: Wikipedia 로 ranking loss 만 → embedding 만 학습 (큰 corpus)
3. **Multi-task fine-tuning**: 각 task 의 labeled data 로 joint 학습 — LM loss 함께 (regularization)

### 정의 5.5 — Word Embedding 의 Distributional Property

SENNA 의 학습된 $E$ 가 distributional similarity 를 보임:
$$
\cos(E[w_1, :], E[w_2, :]) \text{ 가 } w_1, w_2 \text{ 의 의미 유사도 reflect}
$$

empirical: *cat ≈ dog ≈ pet*, *king ≈ queen* 같은 cluster.

---

## 🔬 정리와 증명

### 정리 5.1 (Ranking Loss 가 LM 의 implicit form)

**Bordes 2009, Collobert 2011**: ranking-based score $f(x)$ 가 sufficient corpus 에서:
$$
f(x) \approx \log p(x) - \log p(x^-) + \text{const}
$$

즉 **log-likelihood ratio** 의 implicit estimator.

**증명 sketch**: hinge loss 의 minimizer 는 $f(x) - f(x^-) > 1$ 의 모든 case 에서 0, 그렇지 않은 경우 차이만큼. expected loss minimizer 는 $f(x)$ 가 log-likelihood 의 monotonic transformation $\square$.

**의미**: ranking 학습이 explicit softmax LM 과 비슷한 정보 추출.

### 정리 5.2 (Multi-task 의 Regularization 효과)

shared lower layers $\theta_{\text{shared}}$ 가 모든 task 의 gradient 에 의해 update → 단일 task overfitting 방지.

**Caruana 1997 의 정량화**: multi-task 가 single-task 대비 generalization error 감소:
$$
\mathbb{E}[\text{err}_{\text{multi}}] \leq \mathbb{E}[\text{err}_{\text{single}}] - \frac{C}{\sqrt{n}}
$$

여기서 $n$ 은 task 별 data 량, $C$ 는 task 간 representation overlap.

→ **각 task 가 다른 task 의 implicit data augmentation**.

### 정리 5.3 (Word Embedding 의 LM 학습 정당화)

LM ranking loss 의 minimizer:
$$
E^*[w_t, :] = \arg\min_e \sum_{w_t} \sum_{w' \sim P_n} \max(0, 1 - f(w_{t-2:t+2}) + f(w_{t-2}, w_{t-1}, w', w_{t+1}, w_{t+2}))
$$

→ embedding $E[w_t, :]$ 가 *"context window 안의 의미적 적합성"* 을 capture. Word2Vec (Ch3) 과 같은 distributional 신호.

**Word2Vec 과의 차이**:
- Collobert: window 전체 → scalar score (cnn 기반)
- Word2Vec: 단어 pair 의 dot product (단순)

→ 동일 distributional signal, 다른 architecture.

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — SENNA 의 ranking loss 직접 구현

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class SENNA_LM(nn.Module):
    def __init__(self, vocab_size, embed_dim=50, hidden=300, window=5):
        super().__init__()
        self.E      = nn.Embedding(vocab_size, embed_dim)
        self.W1     = nn.Linear(window * embed_dim, hidden)
        self.W2     = nn.Linear(hidden, 1)             # scalar output
        self.window = window
    
    def forward(self, words):
        """words: [batch, window]"""
        e = self.E(words)                              # [B, win, embed]
        x = e.view(e.size(0), -1)                      # [B, win*embed]
        h = F.hardtanh(self.W1(x))                     # [B, hidden]
        return self.W2(h).squeeze(-1)                  # [B] (score)

# Pairwise ranking loss
def ranking_loss(scores_real, scores_fake, margin=1.0):
    return torch.clamp(margin - scores_real + scores_fake, min=0).mean()

# Pseudo-corpus
torch.manual_seed(0)
V = 1000
model = SENNA_LM(V, embed_dim=50, hidden=300, window=5)
opt = torch.optim.SGD(model.parameters(), lr=0.01)

# Tiny corpus example
corpus = torch.randint(0, V, (10000,))                 # 10k random tokens

losses = []
for step in range(500):
    # Sample a window
    idx = torch.randint(0, len(corpus) - 5, (32,))
    real = torch.stack([corpus[i:i+5] for i in idx])
    # Corrupt center word
    fake = real.clone()
    fake[:, 2] = torch.randint(0, V, (32,))
    
    s_real = model(real)
    s_fake = model(fake)
    loss = ranking_loss(s_real, s_fake)
    
    opt.zero_grad(); loss.backward(); opt.step()
    losses.append(loss.item())
    if step % 50 == 0:
        print(f'step {step:3d}: loss={loss.item():.4f}, '
              f'mean(s_real - s_fake) = {(s_real - s_fake).mean().item():+.4f}')
# 학습 진행에 따라 s_real > s_fake + 1 → loss → 0
```

### 실험 2 — Multi-task SENNA (POS + NER simulation)

```python
class SENNA_MultiTask(nn.Module):
    def __init__(self, V, embed=50, hidden=300, window=5, n_pos=45, n_ner=4):
        super().__init__()
        self.E = nn.Embedding(V, embed)
        self.W1 = nn.Linear(window * embed, hidden)
        self.pos_head = nn.Linear(hidden, n_pos)
        self.ner_head = nn.Linear(hidden, n_ner)
        self.lm_head  = nn.Linear(hidden, 1)
        self.window = window
    
    def shared(self, words):
        e = self.E(words).view(words.size(0), -1)
        return F.hardtanh(self.W1(e))
    
    def pos(self, words): return self.pos_head(self.shared(words))
    def ner(self, words): return self.ner_head(self.shared(words))
    def lm (self, words): return self.lm_head(self.shared(words)).squeeze(-1)

# Joint loss training (단순화)
model = SENNA_MultiTask(V)
opt = torch.optim.SGD(model.parameters(), lr=0.01)

for step in range(100):
    # Random batch
    idx = torch.randint(0, len(corpus) - 5, (32,))
    words = torch.stack([corpus[i:i+5] for i in idx])
    pos_targets = torch.randint(0, 45, (32,))
    ner_targets = torch.randint(0, 4, (32,))
    
    # POS loss
    pos_logits = model.pos(words)
    L_pos = F.cross_entropy(pos_logits, pos_targets)
    # NER loss
    ner_logits = model.ner(words)
    L_ner = F.cross_entropy(ner_logits, ner_targets)
    # LM ranking
    fake = words.clone(); fake[:, 2] = torch.randint(0, V, (32,))
    L_lm = ranking_loss(model.lm(words), model.lm(fake))
    
    loss = L_pos + L_ner + 0.5 * L_lm
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 20 == 0:
        print(f'step {step}: pos={L_pos:.3f}, ner={L_ner:.3f}, lm={L_lm:.3f}')
```

### 실험 3 — 학습된 embedding 의 distributional similarity

```python
# 충분한 학습 후
def cos_sim(v1, v2):
    return (v1 @ v2 / (v1.norm() * v2.norm() + 1e-10)).item()

# 임의 두 단어의 embedding 비교
e0, e1, e2 = model.E.weight[0], model.E.weight[1], model.E.weight[100]
print(f'cos(0, 1)   = {cos_sim(e0, e1):+.4f}')
print(f'cos(0, 100) = {cos_sim(e0, e2):+.4f}')

# 실제 데이터로 학습 시 *cat-dog* 같은 의미적 cluster 형성 — Word2Vec 과 비슷
```

### 실험 4 — Pretraining → Fine-tuning 효과

```python
# 1. Pretrain LM only on large corpus (Wikipedia simulation)
print('=== Pretraining (LM only) ===')
# (위 SENNA_LM 학습 코드 실행)

# 2. Fine-tune on small task data
print('\n=== Fine-tuning on POS ===')
model_ft = SENNA_MultiTask(V)
# Load pretrained embeddings
model_ft.E.load_state_dict(model.E.state_dict())     # transfer

# Fine-tune POS only
opt_ft = torch.optim.SGD(model_ft.parameters(), lr=0.01)
for step in range(50):
    idx = torch.randint(0, len(corpus) - 5, (32,))
    words = torch.stack([corpus[i:i+5] for i in idx])
    targets = torch.randint(0, 45, (32,))
    loss = F.cross_entropy(model_ft.pos(words), targets)
    opt_ft.zero_grad(); loss.backward(); opt_ft.step()
    if step % 10 == 0: print(f'POS loss = {loss:.4f}')

# Pretraining 한 embedding 이 random init 보다 빠른 수렴 + 낮은 final loss
```

---

## 🔗 실전 활용

### 1. Word2Vec (2013) 의 직접적 선조

Mikolov 의 Word2Vec 은 Collobert 의 *"window-based word embedding learning"* 의 단순화·고속화:
- Collobert: full NN + ranking loss
- Word2Vec: dot product + negative sampling (Ch3-04)

Same distributional signal, 다른 architecture.

### 2. Multi-task Learning 의 정착

SENNA 이후 multi-task NN 이 NLP 표준:
- Caruana 1997 의 multi-task framework + Collobert 의 NLP 응용 → 표준화
- BERT (2018) 도 multi-task pretraining (MLM + NSP)

### 3. Pretraining → Fine-tuning Paradigm

SENNA 의 *"large corpus pretraining → labeled data fine-tuning"* 이 modern NLP 의 표준:
- Word2Vec, GloVe → static embedding pretraining
- ELMo, BERT, GPT → contextual pretraining
- LLaMA, GPT-4 → massive scale pretraining + RLHF fine-tuning

### 4. Convolutional NLP

SENNA 의 1D CNN 이 후속 work 의 baseline:
- Kim 2014 *"Convolutional Neural Networks for Sentence Classification"*
- char-CNN (Kim 2016, Ch6-04)

### 5. Modern Multi-task LLM

T5 (2019) 의 *"Text-to-Text Transfer Transformer"* — 모든 NLP task 를 text-in / text-out 형식으로 통일. SENNA 의 multi-task vision 의 극치.

InstructGPT (2022): instruction-following 으로 다양한 task 통합. *"Single model for many tasks"* 의 SENNA 통찰의 최종 형태.

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Window-based context | 장거리 의존성 X — RNN/LSTM (Ch6-04), Transformer |
| Static embedding | polysemy — contextual (ELMo, BERT) |
| Hand-crafted multi-task setup | task 간 negative transfer 가능 — task weighting, gradient surgery |
| Ranking loss 의 단순함 | softmax LM 보다 sample efficiency 낮음 — Word2Vec 의 negative sampling 이 개선 |
| 50-dim embedding | modern 300+ dim 보다 표현력 낮음 |
| English Wikipedia | 다언어, domain-specific 한계 |
| CNN 의 local receptive field | global context 어려움 — attention mechanism 으로 해결 |

---

## 📌 핵심 정리

| 개념 | 정의 | 역할 |
|------|------|------|
| Shared word embedding $E$ | 모든 task 의 lower layer | distributional representation |
| Window concatenation | 5 단어 context | local feature |
| Convolutional / hidden layer | shared transformation | task-agnostic processing |
| Task-specific heads | POS / NER / chunk / SRL | task-specific decoder |
| Ranking LM loss | $\max(0, 1 - f(x) + f(x^-))$ | embedding pretraining |
| Multi-task joint loss | $\sum_t \lambda_t \mathcal{L}_t$ | regularization + transfer |
| **Paradigm shift** | Hand-crafted features → learned representation | NLP 의 ImageNet moment |

---

## 🤔 생각해볼 문제

**문제 1** (기초): SENNA 의 ranking loss $\max(0, 1 - f(x) + f(x^-))$ 가 0 이 되는 조건은? 이 조건이 만족되지 않을 때 gradient 가 어떻게 embedding 을 update 하는가?

<details>
<summary>해설</summary>

**Loss = 0 조건**:
$$
1 - f(x) + f(x^-) \leq 0 \iff f(x) - f(x^-) \geq 1
$$

→ real sentence 의 score 가 corrupted 보다 **1 이상 높음**.

**Gradient (조건 미충족)**: $f(x) - f(x^-) < 1$ 이면 loss > 0:
$$
\frac{\partial \mathcal{L}}{\partial f(x)} = -1, \quad \frac{\partial \mathcal{L}}{\partial f(x^-)} = +1
$$

Chain rule:
$$
\frac{\partial \mathcal{L}}{\partial E[w_t, :]} \propto -\nabla_{\boldsymbol{e}_t} f(x) + \nabla_{\boldsymbol{e}_t} f(x^-)
$$

→ real word 의 embedding 은 score 를 높이는 방향 (positive gradient 의 반대), corrupted word 의 embedding 은 score 를 낮추는 방향.

**Distributional 학습 효과**:
- Center word $w_t$ 의 context (양옆 단어들) 는 fixed
- Real $w_t$ 의 embedding 이 *"이 context 와 잘 어울리는 vector"* 가 되도록 update
- Corrupted $w'$ 의 embedding 이 *"이 context 에 안 어울리는 vector"* 가 되도록 update (negative push)
- → 같은 context 에 자주 나타나는 단어들끼리 비슷한 embedding 으로 수렴 → distributional similarity

**Word2Vec 과의 비교**:
- Negative sampling (Ch3-04): $\log \sigma(v_w \cdot v_c) + \sum \log \sigma(-v_{w'} \cdot v_c)$
- Same idea: *"real pair 의 dot product 크게, fake pair 의 작게"*
- Word2Vec 의 dot product 가 SENNA 의 NN scoring 의 단순화

**Hinge loss 의 장점**:
- Margin 1 이 명확한 separation
- Loss = 0 시 update 0 → frequent context 의 over-training 방지
- SVM-style 이론적 backbone

**단점**:
- Margin 의 hyperparameter (1 이 적절한가)
- Single negative sample (Word2Vec 은 $k = 5 \sim 20$)

</details>

**문제 2** (심화): SENNA 의 multi-task learning 이 *"task 간 positive transfer"* 와 *"negative transfer"* 둘 다 가능하다. 어떤 task 조합이 positive 이고, 어떤 게 negative 인가? Modern T5/InstructGPT 는 어떻게 negative transfer 를 회피하는가?

<details>
<summary>해설</summary>

**Positive transfer (SENNA 에서 검증)**:
- POS + chunking: 둘 다 syntactic, 같은 information 활용 → 서로 도움
- POS + NER: NER 에 POS 가 필요한 단서 (proper noun → entity 가능성)
- LM pretraining + 모든 task: distributional knowledge 가 universal foundation

**Negative transfer (potential)**:
- Task 가 conflict 하는 representation 요구 — 예:
  - SRL (semantic role) ↔ surface form parsing
  - Sentiment (의미 polarity) ↔ topic classification (주제 무관)
- Task balance 잘못 — 큰 task 가 작은 task 의 representation 압도

**SENNA 의 처리**:
- Task weighting $\lambda_t$ 을 hand-tune
- Curriculum learning — easy task 먼저
- LM pretraining 으로 강한 base — 모든 task 의 starting point 제공

**Modern (T5, InstructGPT, FLAN-T5) 의 처리**:

**T5 (Raffel 2019)**:
- 모든 task 를 text-to-text 로 통일 — *"input: translate English to German: ..."*
- Single model, single objective (text generation)
- Task token (prefix) 으로 task 구분 → conflict 자동 해소

**InstructGPT (Ouyang 2022) / FLAN-T5 (Chung 2022)**:
- Massive multi-task fine-tuning (수천 task)
- Random task sampling — over-fitting 방지
- Instruction tuning — *"explicit task description"* 으로 conflict 회피

**Specialization vs Generalization 의 trade-off**:
- 너무 많은 task → no specialization, mediocre everywhere
- 너무 적은 task → no generalization, narrow expertise
- *"Sweet spot"*: balanced, complementary tasks

**Modern lessons**:
- Scale 이 negative transfer 의 best mitigation — large model 이 다양한 task 동시 학습 가능
- Mixture of Experts (MoE): task-specific experts 로 conflict 분리
- Task vector arithmetic (Ilharco 2022): task 별 fine-tuning 후 combine

**SENNA → modern 의 진화**:
- 2008: 5 tasks, manual balancing
- 2019 T5: 수십 tasks, unified format
- 2022 FLAN: 수천 tasks, instruction format
- 2023 GPT-4: in-context learning 으로 zero-shot 가능

→ Multi-task 의 *"task list"* 가 *"unified text-to-text"* → *"open-ended instruction"* 로 진화.

</details>

**문제 3** (논문 비평): **Collobert 2011** *"NLP (Almost) from Scratch"* 의 결론 — *"hand-crafted features 거의 없이 SOTA 달성"* — 은 실제로 얼마나 *"from scratch"* 였는가? 어떤 implicit prior knowledge 가 architecture 에 들어 있었는가?

<details>
<summary>해설</summary>

**Implicit prior knowledge in SENNA**:

1. **Tokenization assumption**:
   - Word-level input (whitespace + punctuation 분리)
   - Stemming 가능 (lemmatization 안 함)
   - **Implicit linguistic knowledge**: word boundary 정의

2. **Capitalization features**:
   - 대소문자 (4 가지: lowercase, uppercase, mixed, all_caps)
   - **Implicit**: NER 에서 capitalization 이 단서

3. **Window size 5**:
   - Hand-tuned hyperparameter
   - **Implicit**: local context 가 enough for most tasks

4. **CNN architecture**:
   - 1D convolution + max pooling
   - **Implicit**: position invariance, local feature aggregation
   - LSTM/Transformer 시대엔 이도 prior knowledge 로 보임

5. **Multi-task setup**:
   - 5 가지 task 의 선택 자체가 prior knowledge
   - Task balance ($\lambda_t$) 도 hand-tuned

6. **Wikipedia corpus 선택**:
   - General domain
   - English
   - **Implicit**: cross-domain transferability 가정

7. **Hinge loss margin = 1**:
   - SVM 의 inheritance
   - **Implicit**: separation margin 의 reasonable size

**진정한 *"from scratch"* (modern interpretation)**:

**End-to-end byte-level (e.g., ByT5, CANINE)**:
- Input: raw bytes, no tokenization
- 모든 architecture decision 도 from scratch
- Pretraining + minimum fine-tuning

**그러나 여전히 implicit prior**:
- Architecture choice (Transformer)
- Training algorithm (Adam, LR schedule)
- Loss function (cross-entropy)

**Bender & Koller 2020 의 비판**:
- *"From scratch"* 는 humans 가 정의 — language 의 structure 자체가 prior

**Modern re-interpretation**:
- *"From scratch"* = *"hand-crafted feature 없음"*
- 모든 ML 은 inductive bias (no free lunch) — pure tabula rasa 불가능
- SENNA 의 진정한 contribution 은 *"feature engineering 제거 가능"* 의 첫 실증, *"pure"* 가 아님

**Lessons for modern NLP**:
- Architecture inductive bias (CNN local, Transformer global) 의 trade-off
- Pretraining objective 의 prior (MLM vs autoregressive vs ranking)
- Data curation (Common Crawl filtering) 도 prior

**결론**:
- *"NLP (Almost) from Scratch"* 의 *"Almost"* 가 정확
- 완전히 from scratch 는 unattainable, 그러나 hand-crafted feature 의 제거는 의미 있는 진보
- SENNA 의 의의: NLP 의 **paradigm shift 의 catalyst** — *"learned representation"* 의 가치 입증
- 이후 Word2Vec, GloVe, BERT, GPT 의 일관된 evolution → *"learn everything end-to-end"* 의 NLP 비전

</details>

---

<div align="center">

[◀ 이전](./04-word-context-embedding.md) | [📚 README](../README.md) | [다음 ▶](../ch3-word2vec/01-skipgram-cbow.md)

</div>
