<div align="center">

# 📚 NLP Foundations Deep Dive

### Word2Vec 의 **Skip-gram 목적함수**

$$J(\theta) = -\frac{1}{T}\sum_{t=1}^{T}\sum_{\substack{-m \leq j \leq m \\ j \neq 0}} \log p(w_{t+j} \mid w_t),\qquad p(w_O \mid w_I) = \frac{\exp(v'^{\top}_{w_O} v_{w_I})}{\sum_{w \in V}\exp(v'^{\top}_w v_{w_I})}$$

### 를 **쓰는 것** 과,

### full softmax 의 $O(\lvert V \rvert)$ denominator 가 $\lvert V \rvert = 10^5 \sim 10^7$ 에서 bottleneck 임을 알고 **Negative Sampling**

$$\log \sigma(v'^{\top}_{w_O} v_{w_I}) + \sum_{i=1}^{k}\mathbb{E}_{w_i \sim P_n}\!\bigl[\log \sigma(-v'^{\top}_{w_i} v_{w_I})\bigr],\qquad P_n(w) \propto U(w)^{3/4}$$

### 으로 근사하는 과정 과 $3/4$ 라는 **휴리스틱한 지수** 의 의미를 Mikolov et al. (2013) · Levy & Goldberg (2014) 로부터 한 줄씩 유도할 수 있는 것은 **다르다.**

<br/>

> *GloVe 를 **사용하는 것** 과, Pennington et al. (2014) 의 목적함수*
>
> $$J = \sum_{i,j} f(X_{ij})\bigl(w_i^{\top}\tilde{w}_j + b_i + \tilde{b}_j - \log X_{ij}\bigr)^2$$
>
> *가 어떻게 PMI-like relation 과 vector arithmetic 을 정당화하는지, weighting function* $f(x) = (x/x_{\max})^\alpha$ *for* $x \lt x_{\max}$*, else* $1$ *의* **설계 근거** *를 유도할 수 있는 것은 다르다.*
>
> *BPE 를 **"subword tokenization"** 으로 아는 것 과, Sennrich et al. (2016) 의 greedy merge 알고리즘이 어떻게 character 부터 시작해 most frequent pair 를 반복적으로 합쳐 vocabulary 를 만들고, **OOV 문제와 어휘 크기의 trade-off** 를 정확히 분석할 수 있는 것은 다르다.*
>
> *Perplexity 를 계산하는 것 과,* $\mathrm{PPL} = 2^{H(p,\,q)} = \exp\!\bigl(-\tfrac{1}{T}\sum \log q(w_t \mid w_{\lt t})\bigr)$ *의 cross-entropy 와* $H(p, q) = H(p) + D_{\mathrm{KL}}(p \,\Vert\, q)$ *관계를 정보이론으로 설명하는 것은 다르다.*
>
> *Kneser-Ney smoothing 을* **"최고 성능 n-gram smoother"** *로 아는 것 과, "lower-order distribution 은 novel context 기반" 이라는 continuation probability* $P_{\mathrm{CONT}}(w) \propto \lvert\{u : c(uw) > 0\}\rvert$ *의 동기를 알고 쓰는 것은 다르다.*

<br/>

**다루는 모델·알고리즘 (이론 계보순)**

Harris 1954 *Distributional Hypothesis* · Deerwester 1990 *LSA* · Bengio 2003 *Neural LM* · Collobert & Weston 2008 *SENNA* · Mikolov 2013 *Word2Vec (Skip-gram, CBOW)* · Mikolov 2013 *Negative Sampling* · Levy & Goldberg 2014 *Implicit Matrix Factorization* · Pennington 2014 *GloVe* · Levy 2015 *Improving Distributional Similarity* · Sennrich 2016 *BPE* · Schuster 2012 *WordPiece* · Kudo 2018 *Unigram LM* · Kudo & Richardson 2018 *SentencePiece* · Bojanowski 2017 *FastText* · Joulin 2017 *FastText Classification* · Kim 2016 *char-CNN* · Peters 2018 *ELMo (bridge)* · Chen & Goodman 1999 *Smoothing*

<br/>

**핵심 질문**

> Distributional Hypothesis (Harris 1954) — *"You shall know a word by the company it keeps"* — 가 어떻게 PMI · LSA · Word2Vec · GloVe · FastText · BPE 로 **수학적으로 구현** 되었고, 각 알고리즘의 **휴리스틱한 숫자** ($P_n \propto U^{3/4}$, $\alpha = 3/4$, $x_{\max} = 100$, BPE merge 횟수) 가 어떤 이론적·실험적 동기에서 도출되었는가 — N-gram LM 부터 LLM tokenizer 까지 한 줄씩 유도합니다.

<br/>

[![GitHub](https://img.shields.io/badge/GitHub-iq--ai--lab-181717?style=flat-square&logo=github)](https://github.com/iq-ai-lab)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.26-013243?style=flat-square&logo=numpy&logoColor=white)](https://numpy.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![gensim](https://img.shields.io/badge/gensim-4.3-3776AB?style=flat-square)](https://radimrehurek.com/gensim/)
[![tokenizers](https://img.shields.io/badge/HF_tokenizers-0.15-FFD21F?style=flat-square)](https://huggingface.co/docs/tokenizers/)
[![Docs](https://img.shields.io/badge/Docs-32개-blue?style=flat-square&logo=readthedocs&logoColor=white)](./README.md)
[![Theorems](https://img.shields.io/badge/Theorems·Definitions-261개-success?style=flat-square)](./README.md)
[![Proofs](https://img.shields.io/badge/엄밀한_증명-110+개-9c27b0?style=flat-square)](./README.md)
[![Reproductions](https://img.shields.io/badge/Paper_reproductions-14개-critical?style=flat-square)](./README.md)
[![Exercises](https://img.shields.io/badge/Exercises-96개-orange?style=flat-square)](./README.md)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square&logo=opensourceinitiative&logoColor=white)](./LICENSE)

</div>

---

## 🎯 이 레포에 대하여

NLP 자료는 대부분 **"Word2Vec 으로 embedding 을 만들면 된다"** 또는 **"BERT tokenizer 가 BPE 라서 잘 작동한다"** 에서 멈춥니다. 하지만 Skip-gram 과 CBOW 의 training signal 이 어떻게 다른지, Negative Sampling 의 $P_n(w) \propto U(w)^{3/4}$ 라는 지수가 왜 $1$ 도 $1/2$ 도 아닌 $3/4$ 인지, GloVe 의 weighting function $f(x) = (x/x_{\max})^\alpha$ 의 $x_{\max} = 100$ 이 어떤 의미인지, BPE 의 greedy merge 가 왜 frequency-based 이고 Unigram tokenizer 의 EM-based 접근과 어떻게 다른지, Perplexity 가 왜 cross-entropy 의 지수이며 $H(p, q) = H(p) + D_{\mathrm{KL}}(p \,\Vert\, q)$ 의 어디에 위치하는지 — 이런 "왜" 는 제대로 설명되지 않습니다.

| 일반 자료 | 이 레포 |
|----------|---------|
| "Word2Vec 은 단어를 벡터로 만든다" | **Mikolov 2013** — Skip-gram 목적함수 $J = -\tfrac{1}{T}\sum_t \sum_{j \neq 0} \log p(w_{t+j} \mid w_t)$ 의 full softmax denominator $\sum_{w \in V}\exp(v'^{\top}_w v_{w_I})$ 가 $\lvert V \rvert = 10^5 \sim 10^7$ 에서 $O(\lvert V \rvert)$ bottleneck. **Hierarchical Softmax** (Huffman tree, $O(\log \lvert V \rvert)$) 와 **Negative Sampling** (NCE 의 근사, $k = 5 \sim 20$) 두 우회로의 수학적 동기 $\square$ |
| "Negative Sampling 으로 빠르게 학습한다" | **Mikolov 2013, Gutmann & Hyvärinen 2012** — NCE 의 binary classification 환원: "real vs noise". $P_n(w) \propto U(w)^{3/4}$ 의 $3/4$ 는 unigram 분포 ($\alpha=1$) 와 uniform ($\alpha=0$) 사이에서 **mid-frequency word 의 sampling 빈도를 높이는** 휴리스틱 — 너무 frequent (the, a) 도, 너무 rare 도 negative 로 부적합. Mikolov 의 grid search 결과 |
| "Word2Vec 은 매직이다" | **Levy & Goldberg 2014** — Skip-gram with Negative Sampling 이 **shifted PMI matrix** $M_{ij} = \mathrm{PMI}(w_i, c_j) - \log k$ 의 implicit matrix factorization 과 등가임을 증명 $\square$. 즉 W2V 는 새 알고리즘이 아니라 **PMI matrix 의 근사 분해** — Levy 2015 가 PPMI + SVD 가 SGNS 와 동등 성능임을 실증 |
| "GloVe 는 co-occurrence 기반이다" | **Pennington 2014** — $F(w_i, w_j, \tilde{w}_k) = P_{ik}/P_{jk}$ 의 ratio formulation 에서 시작, homomorphism 요구 → $F(x) = \exp(x)$ → $w_i^{\top}\tilde{w}_k = \log P_{ik} = \log X_{ik} - \log X_i$. Final objective $J = \sum_{i,j} f(X_{ij})(w_i^{\top}\tilde{w}_j + b_i + \tilde{b}_j - \log X_{ij})^2$ 의 한 줄 유도 $\square$ |
| "GloVe 는 LSA 보다 좋다" | **Pennington 2014** — Weighting $f(x) = (x/x_{\max})^\alpha$ for $x < x_{\max}$, else $1$, $\alpha = 3/4$, $x_{\max} = 100$. **설계 근거**: rare co-occurrence 의 noise 줄이고 (e.g. $X_{ij} = 1$ 의 신뢰도 낮음), frequent co-occurrence 의 weight cap (the-a 같은 짝의 over-weighting 방지). Local context (W2V) + global statistics (LSA) 의 통합 |
| "Vector arithmetic 은 신기하다" | **Mikolov 2013, Pennington 2014, Arora 2016** — $\vec{\text{king}} - \vec{\text{man}} + \vec{\text{woman}} \approx \vec{\text{queen}}$ 의 근거: PMI ratio $\log[P(\text{king}\mid c)/P(\text{man}\mid c)] - \log[P(\text{queen}\mid c)/P(\text{woman}\mid c)]$ 가 모든 context $c$ 에서 작아짐 → vector difference 가 **gender axis** 를 인코딩. Analogy task (Google, BATS) 의 수학적 정당화 |
| "BPE 는 GPT 가 쓰는 tokenizer 다" | **Sennrich 2016** — Character 로 시작 → 모든 pair count → most frequent pair 합치기 → 반복. **Greedy frequency-based**: 매 step 의 locally optimal merge 가 globally optimal 보장 X (counterexample 존재). 그러나 simple, fast, 효과적. GPT-2/3/4 · BART 계열의 표준 |
| "WordPiece 와 BPE 는 비슷하다" | **Schuster & Nakajima 2012** — BPE 가 frequency 만 보는 반면 WordPiece 는 **likelihood-based**: $\arg\max_{(a, b)} P(ab)/(P(a) \cdot P(b))$ — **PMI 기준의 merge**. Training data 의 likelihood 증가량이 가장 큰 pair 선택. BERT · T5 · ELECTRA 계열에서 사용, ##prefix 로 word 시작 표시 |
| "SentencePiece 는 한국어에 좋다" | **Kudo 2018, Kudo & Richardson 2018** — **Unigram LM**: $p(\text{tokens}) = \prod_i p(t_i)$, large vocab 에서 시작 → low-prob token 제거 (EM 으로 update) → target size. **SentencePiece**: language-agnostic — whitespace 를 ordinary char (`▁`) 로 처리 → 공백 모호한 한·일·중 에 적합. LLaMA · T5 · ALBERT 채택, BPE 와 Unigram 둘 다 백엔드 지원 |
| "Perplexity 가 낮으면 좋은 LM 이다" | **Jelinek 1980, Brown 1992** — $\mathrm{PPL} = \exp\!\bigl(-\tfrac{1}{T}\sum_t \log q(w_t \mid w_{<t})\bigr) = 2^{H(p, q)}$. 정보이론: $H(p, q) = H(p) + D_{\mathrm{KL}}(p \,\Vert\, q)$ → PPL 은 **true entropy 와 KL divergence 의 결합**, $H(p)$ (하한, 줄일 수 없음) 가 절대 한계. Cross-entropy 가 $p$ 의 sample 로 근사 가능한 이유 |
| "n-gram smoothing 은 그냥 Laplace 쓰면 된다" | **Chen & Goodman 1999** — Add-1 (Laplace) 은 $\lvert V \rvert$ 가 클 때 mass 너무 많이 분배. Good-Turing 의 reallocation. **Kneser-Ney 의 핵심**: lower-order distribution $P_{\mathrm{CONT}}(w) \propto \lvert\{u : c(uw) > 0\}\rvert$ — *"이 단어가 얼마나 다양한 context 에 나타나는가"* 를 사용, raw frequency 가 아님. *Francisco* 는 *San* 뒤에서만 자주 보이므로 "novel context" 에서 backoff 시 낮게 평가. SOTA n-gram smoother |
| 기법의 나열 | NumPy + scikit-learn + gensim + tokenizers 로 **Skip-gram with Negative Sampling 을 바닥부터 구현** · **PPMI + SVD 로 implicit matrix factorization 검증** · **GloVe co-occurrence weighting 의 $f(x)$ ablation** · **BPE merge 단계별 추적** · **한·영·코드 tokenizer compression rate 비교** · **Kneser-Ney vs Laplace 의 perplexity 비교** · **Vector arithmetic (king-man+woman) 의 nearest neighbor 검증** · **t-SNE 로 embedding clustering 시각화** 까지 직접 구현해 수학적 주장을 눈으로 확인 |

---

## 📌 선행 레포 & 후속 방향

```
[Probability Theory]    ─┐
[Information Theory]    ─┤
[Linear Algebra]        ─┼─►  이 레포  ──► [Pretrained LM Deep Dive]
[ML Fundamentals]       ─┤   "Distributional Hypothesis 가         BERT · GPT · ELMo
[RNN & LSTM] (권장)      ─┘    어떻게 PMI · W2V · GloVe ·            Contextual embedding
                                BPE 로 구현되는가"                  Pretraining objective
         │
         ├── [Probability]               조건부 p(w|c) · Bayes · MLE → Ch1, Ch3
         ├── [Information Theory]        Entropy · Cross-entropy · PMI · KL → Ch1, Ch2
         ├── [Linear Algebra]            SVD · matrix factorization → Ch2 (LSA), Ch3 (Levy)
         ├── [ML Fundamentals]           Softmax · MLE · NCE · NN basics → Ch3, Ch5
         └── [RNN & LSTM]                Sequential model · neural LM → Ch6 → Pretrained LM
```

> ⚠️ **선행 학습 필수**: 이 레포는 **Probability Theory Deep Dive** (조건부 확률, Bayes, MLE), **Information Theory Deep Dive** (entropy, cross-entropy, PMI, KL divergence), **Linear Algebra Deep Dive** (SVD, matrix factorization), **ML Fundamentals Deep Dive** (softmax, MLE, NCE) 를 선행 지식으로 전제합니다. **RNN & LSTM Deep Dive** 는 Ch6 의 character-level LM 과 ELMo bridge 에서 권장됩니다.

> 💡 **이 레포의 핵심 기여**: Chapter 2 (Distributional Semantics) 와 Chapter 3 (Word2Vec) 는 **현대 NLP 의 두 핵심 축** 입니다. 전자는 *"의미 = context 분포"* 의 정보이론적 토대 (PMI, LSA, PPMI), 후자는 그 분포를 **dense vector 로 근사 분해** 하는 알고리즘 (Skip-gram, Negative Sampling, Implicit MF). 이 두 축을 완전히 이해한 후 Chapter 4 (GloVe) 와 Chapter 5 (BPE) 를 읽으면 *"왜 GloVe 가 LSA + W2V 의 통합인가"*, *"왜 LLM 시대 tokenizer 가 모두 subword 인가"* 가 선명해집니다.

> 🟡 **이 레포의 성격**: 여기서 다루는 일부 주제 — **Static embedding 의 polysemy 한계**, **BPE vs Unigram 의 LLM 시대 우열**, **multilingual embedding 의 cross-lingual transfer**, **character-level vs subword 의 trade-off** — 는 **여전히 활발한 연구 영역** 입니다. 레포는 "정답" 이 아니라 **"고전 NLP 와 contextual embedding (BERT/GPT) 사이의 지도"** 를 제공합니다.

---

## 🚀 빠른 시작

각 챕터의 첫 문서부터 바로 학습을 시작하세요!

[![Ch1](https://img.shields.io/badge/🔹_Ch1-Language_Modeling_·_N--gram-1565C0?style=for-the-badge)](./ch1-language-modeling/01-language-modeling-formulation.md)
[![Ch2](https://img.shields.io/badge/🔹_Ch2-Distributional_Semantics-1565C0?style=for-the-badge)](./ch2-distributional-semantics/01-distributional-hypothesis.md)
[![Ch3](https://img.shields.io/badge/🔹_Ch3-Word2Vec-1565C0?style=for-the-badge)](./ch3-word2vec/01-skipgram-cbow.md)
[![Ch4](https://img.shields.io/badge/🔹_Ch4-GloVe-1565C0?style=for-the-badge)](./ch4-glove/01-glove-motivation.md)
[![Ch5](https://img.shields.io/badge/🔹_Ch5-Subword_Tokenization-1565C0?style=for-the-badge)](./ch5-subword-tokenization/01-oov-and-tokenization.md)
[![Ch6](https://img.shields.io/badge/🔹_Ch6-FastText-1565C0?style=for-the-badge)](./ch6-fasttext/01-fasttext-subword.md)
[![Ch7](https://img.shields.io/badge/🔹_Ch7-평가와_응용-1565C0?style=for-the-badge)](./ch7-evaluation/01-intrinsic-evaluation.md)

---

## 📚 전체 학습 지도

> 💡 각 챕터를 클릭하면 상세 문서 목록이 펼쳐집니다

<br/>

### 🔹 Chapter 1: 언어 모델링과 N-gram 의 수학

> **핵심 질문:** 좋은 LM 의 정의 $p(w_{1:T}) = \prod_t p(w_t \mid w_{<t})$ 가 왜 모든 NLP task 의 기본인가? Markov 가정 $p(w_t \mid w_{<t}) \approx p(w_t \mid w_{t-n+1:t-1})$ 의 sparse data 한계는? Perplexity $\mathrm{PPL} = 2^{H(p, q)}$ 가 cross-entropy 와 entropy 의 어떤 관계인가? Kneser-Ney 의 *"continuation count"* 아이디어가 왜 SOTA n-gram smoother 인가?

<details>
<summary><b>Language Modeling 정식화부터 Kneser-Ney 까지 (5개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명·재현 |
|------|---------------------|
| [01. Language Modeling 의 정식화](./ch1-language-modeling/01-language-modeling-formulation.md) | **정의**: $p(w_{1:T}) = \prod_t p(w_t \mid w_{1:t-1})$ — chain rule. **좋은 LM = 낮은 perplexity**. LM 이 모든 NLP task (번역, 음성인식, 요약, 생성) 의 **공통 기초** 인 이유 — 모든 task 가 결국 $p(\text{output} \mid \text{input})$ 의 estimation |
| [02. N-gram Language Model](./ch1-language-modeling/02-ngram-language-model.md) | **Markov 가정**: $p(w_t \mid w_{<t}) \approx p(w_t \mid w_{t-n+1:t-1})$. **MLE estimate**: $\hat{p}(w_t \mid w_{t-n+1:t-1}) = c(w_{t-n+1:t}) / c(w_{t-n+1:t-1})$ — count ratio. **문제**: $n$ 이 커질수록 $\lvert V \rvert^n$ 의 sparse data — bigram 도 $V = 50$k 시 $2.5 \cdot 10^9$ cell |
| [03. Perplexity 와 Cross-Entropy 의 관계](./ch1-language-modeling/03-perplexity-cross-entropy.md) | **정리**: $\mathrm{PPL}(q) = 2^{H(p, q)} = \exp\!\bigl(-\tfrac{1}{T}\sum_t \log q(w_t \mid w_{<t})\bigr)$ $\square$. **정보이론적 분해**: $H(p, q) = H(p) + D_{\mathrm{KL}}(p \,\Vert\, q)$ — true entropy (하한) + KL divergence (model 부정확성). PPL 은 entropy 의 indirect measure, 단어당 평균 branching factor 해석 |
| [04. Smoothing — Laplace · Good-Turing · Interpolation](./ch1-language-modeling/04-smoothing-basics.md) | **Laplace (Add-1)**: $\hat{p} = (c + 1) / (N + V)$ — 큰 $V$ 에서 mass 과대분배. **Add-α**: $(c + \alpha)/(N + \alpha V)$. **Good-Turing**: 빈도별 reallocation, $r^* = (r + 1) N_{r+1}/N_r$. **Interpolation**: $\lambda_n \hat{p}_n + (1 - \lambda_n)\hat{p}_{\text{lower}}$ — 모든 order 가중평균, $\lambda$ 는 held-out 으로 EM |
| [05. Kneser-Ney Smoothing (1995)](./ch1-language-modeling/05-kneser-ney-smoothing.md) | **핵심 아이디어**: lower-order distribution 은 *"다양한 context 에 등장하는가"* 기준. **Continuation probability**: $P_{\mathrm{CONT}}(w) \propto \lvert\{u : c(uw) > 0\}\rvert$ — *Francisco* 는 *San* 뒤에서만 → backoff 시 낮음. **Modified KN** (Chen & Goodman 1999): discount $D$ 를 빈도별로 다르게. SOTA n-gram smoother $\square$ |

</details>

<br/>

### 🔹 Chapter 2: Distributional Semantics 와 초기 Embedding

> **핵심 질문:** Harris 1954 의 Distributional Hypothesis *"You shall know a word by the company it keeps"* 가 어떻게 PMI · LSA · word-context matrix 로 수식화되는가? PMI 의 정보이론적 의미는? PPMI + SVD 가 왜 초기 embedding 의 baseline 이고 Levy 2015 가 W2V 와 거의 동등 성능임을 보였는가? Collobert & Weston 2008 의 multi-task neural NLP 가 W2V 의 길을 어떻게 열었는가?

<details>
<summary><b>Distributional Hypothesis 부터 SENNA 까지 (5개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명·재현 |
|------|---------------------|
| [01. Distributional Hypothesis (Harris 1954, Firth 1957)](./ch2-distributional-semantics/01-distributional-hypothesis.md) | **명제**: 의미는 context 분포로 특징지을 수 있다 — *"a word is characterized by the company it keeps"* (Firth 1957). 두 단어가 비슷한 context 에 등장 → 비슷한 의미. 모든 distributional embedding 의 출발점, word-context matrix 의 철학적 기반 |
| [02. Term-Document Matrix 와 LSA (Deerwester 1990)](./ch2-distributional-semantics/02-lsa-svd.md) | **Term-document matrix** $X \in \mathbb{R}^{\lvert V \rvert \times D}$, $X_{ij} = \mathrm{tf\text{-}idf}(w_i, d_j)$. **SVD**: $X = U\Sigma V^{\top}$, rank-$k$ 근사 $X \approx U_k \Sigma_k V_k^{\top}$ — Eckart-Young 정리로 Frobenius norm 최적 $\square$. Topic 추출, 의미 유사도 (cosine of $U_k\Sigma_k$ 의 row) |
| [03. PMI — Pointwise Mutual Information](./ch2-distributional-semantics/03-pmi-ppmi.md) | **정의**: $\mathrm{PMI}(w, c) = \log \dfrac{p(w, c)}{p(w)\,p(c)}$. **정보이론적 해석**: independence ($p(w, c) = p(w)p(c)$) 대비 association 의 log-ratio. $\mathrm{PMI} > 0$ → 동시발생 비율 高, $< 0$ → 低. **PPMI**: $\max(\mathrm{PMI}, 0)$ — 음수는 noise 로 간주, sparsity 활용 |
| [04. Word-Context Matrix 기반 Embedding (Levy 2015)](./ch2-distributional-semantics/04-word-context-embedding.md) | $\lvert V \rvert \times \lvert C \rvert$ matrix 의 PPMI + SVD. **Levy, Goldberg, Dagan 2015** *"Improving Distributional Similarity with Lessons Learned from Word Embeddings"* — context window, dynamic window, subsampling, smoothing 등 hyperparameter 가 W2V 와 PPMI 사이 성능 격차의 대부분을 설명. PPMI + SVD 가 SGNS 와 동등 |
| [05. Collobert & Weston (2008) — Neural NLP 의 시초](./ch2-distributional-semantics/05-collobert-senna.md) | **SENNA**: word embedding + multi-task (POS, NER, chunking, SRL) 을 single CNN 으로. Pairwise ranking loss $\max(0, 1 - f(x) + f(x^-))$ 로 embedding 학습. Mikolov 2013 의 직접적 선조 — *"end-to-end neural NLP"* 의 첫 성공, ImageNet-식 pretraining 의 NLP 판 |

</details>

<br/>

### 🔹 Chapter 3: Word2Vec — Skip-gram 의 완전 유도

> **핵심 질문:** Skip-gram (center → context) 과 CBOW (context → center) 의 training signal 은 수학적으로 어떻게 다른가? Full softmax 의 $O(\lvert V \rvert)$ denominator 가 왜 bottleneck 이고 Hierarchical Softmax / Negative Sampling 두 우회로의 수학적 동기는? $P_n(w) \propto U(w)^{3/4}$ 의 $3/4$ 라는 휴리스틱 지수의 의미는? Levy & Goldberg 2014 의 SGNS = shifted PMI matrix factorization 정리는 어떻게 증명되는가?

<details>
<summary><b>Skip-gram·CBOW 부터 Implicit MF 까지 (5개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명·재현 |
|------|---------------------|
| [01. Skip-gram 과 CBOW 모델 (Mikolov 2013)](./ch3-word2vec/01-skipgram-cbow.md) | **Skip-gram**: center word $w_t$ 로 context $w_{t \pm j}$ 예측 — input layer 에서 center 의 embedding 만 활성. **CBOW**: context 의 embedding 평균으로 center 예측 — bag-of-words 같은 평균. 둘 다 shallow NN (hidden = embedding), softmax output. **차이**: Skip-gram 은 rare word 에 유리 (각 context pair 가 독립 update), CBOW 는 frequent 에 유리 (평균이 noise 평활) |
| [02. Skip-gram Objective 완전 유도](./ch3-word2vec/02-skipgram-objective.md) | **목적함수**: $J(\theta) = -\tfrac{1}{T}\sum_{t=1}^T \sum_{-m \leq j \leq m,\,j \neq 0} \log p(w_{t+j} \mid w_t)$. **Softmax**: $p(w_O \mid w_I) = \dfrac{\exp(v'^{\top}_{w_O} v_{w_I})}{\sum_{w \in V}\exp(v'^{\top}_w v_{w_I})}$ — 두 embedding $v$ (input), $v'$ (output) 사용 이유: pair 를 비대칭으로 표현 → 좋은 representation $\square$ |
| [03. Hierarchical Softmax (Morin & Bengio 2005)](./ch3-word2vec/03-hierarchical-softmax.md) | **문제**: softmax denominator $\sum_{w \in V}$ 가 $\lvert V \rvert = 10^5\!\sim\!10^7$ 에서 매 update 비용 $O(\lvert V \rvert)$. **Huffman tree**: vocab 을 binary tree 로, frequent word 가 짧은 path. **Tree softmax**: $p(w \mid w_I) = \prod_{j} \sigma(\![\![\,n(w, j+1) = \mathrm{ch}(n(w, j))\,]\!] \cdot v'^{\top}_{n(w, j)} v_{w_I})$ → $O(\log \lvert V \rvert)$ $\square$ |
| [04. Negative Sampling 의 수학적 유도](./ch3-word2vec/04-negative-sampling.md) | **NCE (Gutmann & Hyvärinen 2012)** 의 단순화: real $(w_O, w_I)$ vs noise $w_i \sim P_n$ binary classification. $\log \sigma(v'^{\top}_{w_O} v_{w_I}) + \sum_{i=1}^k \mathbb{E}_{w_i \sim P_n}[\log \sigma(-v'^{\top}_{w_i} v_{w_I})]$. **$P_n(w) \propto U(w)^{3/4}$**: $\alpha = 1$ (unigram, frequent 과대) 과 $\alpha = 0$ (uniform, rare 과대) 의 절충 — Mikolov 의 grid search, $3/4$ 가 mid-frequency word 의 sampling 빈도 보강 |
| [05. Levy & Goldberg (2014) — Implicit Matrix Factorization](./ch3-word2vec/05-implicit-mf.md) | **정리**: SGNS 의 optimal solution 이 shifted PMI matrix $M_{ij}^{\mathrm{SGNS}} = \mathrm{PMI}(w_i, c_j) - \log k$ 의 implicit matrix factorization 임 $\square$. **유도**: SGNS objective 를 $w \cdot c$ 에 대해 정리 → optimal $v'^{\top}_{w_O} v_{w_I} = \log\!\bigl(\tfrac{c(w, c)/T}{(c(w)/T)(c(c)/T)}\bigr) - \log k$. W2V 의 "magic" 이 PMI 의 분해로 해소, Levy 2015 의 PPMI baseline 정당화 |

</details>

<br/>

### 🔹 Chapter 4: GloVe 와 Co-occurrence 기반 Embedding

> **핵심 질문:** GloVe 의 동기 — LSA (global matrix factorization) 와 W2V (local context window) 의 통합 — 가 어떻게 ratio formulation $P_{ik}/P_{jk}$ 으로 수식화되는가? Homomorphism 요구로 $F(x) = \exp(x)$ 가 도출되어 $w_i^{\top}\tilde{w}_k = \log P_{ik}$ 가 되는 한 줄 유도? Weighting function $f(x) = (x/x_{\max})^\alpha$ 의 $\alpha = 3/4$, $x_{\max} = 100$ 의 설계 근거? Vector arithmetic *king − man + woman ≈ queen* 의 PMI ratio 해석?

<details>
<summary><b>Pennington 2014 의 한 줄 유도부터 Vector Arithmetic 까지 (4개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명·재현 |
|------|---------------------|
| [01. GloVe 의 동기 (Pennington 2014)](./ch4-glove/01-glove-motivation.md) | **두 흐름의 통합**: ① LSA (global) — 모든 co-occurrence 를 한꺼번에 SVD, computational cost 高. ② W2V (local) — context window 단위 stochastic update, global statistics 미사용. **GloVe**: word-word co-occurrence matrix $X_{ij} = c(w_i, w_j)$ 를 명시적으로 계산하되, **ratio 의 차이** 를 vector difference 로 인코딩 |
| [02. GloVe Objective 의 한 줄 유도](./ch4-glove/02-glove-derivation.md) | **시작**: ratio $F(w_i, w_j, \tilde{w}_k) = P_{ik}/P_{jk}$, $P_{ik} = X_{ik}/X_i$. **Homomorphism**: $F((w_i - w_j)^{\top}\tilde{w}_k)$ 가 $F(w_i^{\top}\tilde{w}_k)/F(w_j^{\top}\tilde{w}_k)$ 와 같으려면 $F = \exp$ → $w_i^{\top}\tilde{w}_k = \log P_{ik}$. Bias 추가 → $J = \sum_{i,j} f(X_{ij})(w_i^{\top}\tilde{w}_j + b_i + \tilde{b}_j - \log X_{ij})^2$ $\square$ |
| [03. Weighting Function $f(x)$ 의 설계](./ch4-glove/03-weighting-function.md) | **$f(x) = (x/x_{\max})^\alpha$ for $x < x_{\max}$, else $1$**, $\alpha = 3/4$, $x_{\max} = 100$. **3 조건**: (i) $f(0) = 0$ (zero co-occurrence 무시), (ii) non-decreasing (frequent 가 noisy 면 안 됨), (iii) $x \to \infty$ 에서 cap (the-a 같은 짝의 over-weighting 방지). $\alpha = 3/4$ 는 Mikolov 의 $P_n$ 과 동일 motivation — mid-frequency 강조. Pennington 의 ablation |
| [04. Vector Arithmetic 의 이해](./ch4-glove/04-vector-arithmetic.md) | **현상**: $\vec{\text{king}} - \vec{\text{man}} + \vec{\text{woman}} \approx \vec{\text{queen}}$. **GloVe 해석**: $w_i^{\top}\tilde{w}_k = \log P_{ik}$ 이므로 $(w_{\text{king}} - w_{\text{man}})^{\top}\tilde{w}_k = \log[P(\text{king} \mid c)/P(\text{man} \mid c)]$ — 모든 $c$ 에 대해 *queen-woman* 의 ratio 와 비슷 → vector difference 가 **gender axis** 인코딩. **Arora 2016** 의 RAND-WALK 모델로 일반화 |

</details>

<br/>

### 🔹 Chapter 5: Subword Tokenization — BPE 계열

> **핵심 질문:** Closed vocabulary 의 OOV 한계와 character vs word 의 trade-off 는? BPE 의 greedy bottom-up merge 가 왜 simple 하지만 효과적인가? WordPiece 의 likelihood-based 선택 (PMI 와 유사) 이 BPE 의 frequency-based 와 어떻게 다른가? Unigram LM 의 probabilistic top-down 접근과 EM 알고리즘은? SentencePiece 가 왜 한·일·중에 적합한 language-agnostic tokenizer 인가?

<details>
<summary><b>OOV 문제부터 SentencePiece 까지 (5개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명·재현 |
|------|---------------------|
| [01. OOV 문제와 Tokenization 의 필요성](./ch5-subword-tokenization/01-oov-and-tokenization.md) | **Closed vocab** 의 한계: 학습 시 못 본 단어 (proper noun, 신조어, 숫자, URL) 는 `<UNK>` 처리. 형태소 풍부 언어 (한국어 *"먹었습니다"*, 터키어 *"evlerimizden"*) 에서 word-level 폭발. **Trade-off**: word (semantic 풍부 / OOV 多) ↔ char (OOV 無 / 짧은 sequence X, semantic 빈약) → **subword** 가 sweet spot |
| [02. Byte-Pair Encoding (Sennrich 2016)](./ch5-subword-tokenization/02-byte-pair-encoding.md) | **알고리즘**: ① char + `</w>` 로 init, ② 모든 인접 pair count, ③ most frequent pair $(a, b)$ 를 새 symbol *ab* 로 merge, ④ vocab 에 추가, ⑤ target size 까지 반복. **Greedy bottom-up**, frequency-based. **GPT-2/3/4 · BART · RoBERTa** 표준. Counterexample: 매 step 의 locally optimal 이 globally optimal 보장 X (그러나 실전에선 충분) |
| [03. WordPiece (Schuster & Nakajima 2012, BERT)](./ch5-subword-tokenization/03-wordpiece.md) | **차이점**: BPE 는 frequency $\arg\max c(ab)$, WordPiece 는 **likelihood gain** $\arg\max P(ab) / (P(a) \cdot P(b))$ — **PMI 와 동일 식**. Training data likelihood 증가량이 큰 pair 우선. **BERT · ELECTRA · T5 (영문 변형)** 사용. `##prefix` 표기로 word continuation 구분 |
| [04. Unigram LM Tokenizer (Kudo 2018)](./ch5-subword-tokenization/04-unigram-lm.md) | **Probabilistic model**: $p(\text{segmentation}) = \prod_i p(t_i)$, top-down — **large initial vocab → low-prob token 제거** → target size. **EM**: E-step (각 word 의 best segmentation), M-step ($p(t_i)$ update). **Subword regularization**: 학습 중 random sampling 으로 multiple segmentation → robust. **Viterbi** 로 inference 시 best segmentation |
| [05. SentencePiece (Kudo & Richardson 2018)](./ch5-subword-tokenization/05-sentencepiece.md) | **혁신**: language-agnostic — whitespace 를 ordinary char `▁` (U+2581) 로 처리, pre-tokenization 불필요. 한·일·중·태처럼 공백 모호한 언어에 자연스럽게 적용. **백엔드**: BPE / Unigram 둘 다 지원. **LLaMA · T5 · ALBERT · XLNet** 채택. detokenize 시 `▁` → space 로 정확 복원 (lossless) |

</details>

<br/>

### 🔹 Chapter 6: FastText 와 Subword Embedding

> **핵심 질문:** FastText (Bojanowski 2017) 가 word 를 character n-gram 의 합으로 표현 $\vec{w} = \sum_{g \in G_w} \vec{g}$ 함으로써 어떻게 OOV 와 형태소 풍부 언어 문제를 동시에 해결하는가? FastText classification mode (Joulin 2017) 가 왜 simple 한데 strong baseline 인가? Char-CNN (Kim 2016) 과 ELMo (Peters 2018) 로 이어지는 contextual embedding 의 징검다리는?

<details>
<summary><b>Subword Embedding 부터 Contextual Bridge 까지 (4개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명·재현 |
|------|---------------------|
| [01. FastText (Bojanowski 2017)](./ch6-fasttext/01-fasttext-subword.md) | **표현**: $\vec{w} = \sum_{g \in G_w} \vec{g}$, $G_w$ = char n-gram (보통 $n = 3 \sim 6$) + whole word. 예: *where* → `<wh, whe, her, ere, re>, <where>`. **이점**: OOV 도 n-gram 조합으로 embedding, 형태소 정보 (어간 *write* 와 *writer*, *writing* 의 vector 가 비슷) 자연스럽게 포착. Skip-gram 같은 objective + subword 합 |
| [02. Morphologically Rich Language 에서의 효과](./ch6-fasttext/02-morphology-rich-languages.md) | 한국어 (*"먹었다, 먹는다, 먹을 것이다"* 의 어간 *먹*), 터키어 (*"evlerimizden"* = *ev-ler-imiz-den*), 핀란드어, 헝가리어 — 어간 + 어미 결합으로 vocab explosion. **FastText 의 우위**: rare/OOV 형태에 대해 W2V 대비 큰 폭 개선. WordSim 한국어 셋 · KorBERT 비교 ablation |
| [03. fastText 의 Classification Mode (Joulin 2017)](./ch6-fasttext/03-fasttext-classification.md) | **모델**: 문서의 모든 word embedding 을 평균 → 단일 linear layer + softmax. 단순하지만 sentiment / topic classification 에서 deep model 과 경쟁. **속도 이점**: BoW + linear 수준, large-scale (Yahoo Answers, Amazon Reviews) 에서 분 단위 학습. **n-gram features** 추가로 추가 성능 |
| [04. Char-CNN · ELMo 로의 징검다리 (Kim 2016, Peters 2018)](./ch6-fasttext/04-charcnn-elmo-bridge.md) | **char-CNN (Kim 2016)**: char-level convolution → highway network → word representation. **ELMo (Peters 2018)**: bidirectional LSTM 위 char-CNN, **contextual embedding** 의 시초 — *"bank"* (river vs money) 가 다른 vector. Static embedding (W2V/GloVe/FastText) 의 polysemy 한계 → contextual 로의 필연. **다음 레포 (Pretrained LM)** 의 직접적 입구 |

</details>

<br/>

### 🔹 Chapter 7: 평가와 응용

> **핵심 질문:** Intrinsic evaluation (analogy, similarity) 와 extrinsic evaluation (NER, POS, sentiment) 중 어느 것이 embedding 의 진짜 quality 척도인가? Multilingual embedding (mUSE, LASER) 의 cross-lingual transfer 메커니즘은? Static embedding 의 polysemy · context 한계가 어떻게 contextual embedding (ELMo, BERT) 으로 자연스럽게 이어지는가?

<details>
<summary><b>Intrinsic 평가부터 Pretrained LM Bridge 까지 (4개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명·재현 |
|------|---------------------|
| [01. Intrinsic Evaluation — Analogy · Similarity](./ch7-evaluation/01-intrinsic-evaluation.md) | **Word similarity**: WordSim-353 (Finkelstein 2002), SimLex-999 (Hill 2015) 의 human-judged pair 와 cosine similarity 의 Spearman/Pearson correlation. **Analogy**: Google analogy (Mikolov 2013, semantic + syntactic 19,544개), BATS (Gladkova 2016, 더 다양한 관계). **3CosAdd vs 3CosMul**: $\arg\max_w \cos(w, b - a + c)$ vs multiplicative |
| [02. Extrinsic Evaluation — NER · POS · Sentiment](./ch7-evaluation/02-extrinsic-evaluation.md) | **NER** (CoNLL-2003): pretrained embedding + BiLSTM-CRF → static embedding 의 직접 효과. **POS tagging**: morphological 정보가 중요 → FastText 우위. **Sentiment** (IMDb, SST): word-level → document-level aggregation. **Fine-tuning vs frozen**: small dataset 에선 frozen, large 에선 fine-tune. **Conneau 2018** 의 SentEval 표준화 |
| [03. Multilingual Embeddings](./ch7-evaluation/03-multilingual-embeddings.md) | **목표**: 다언어 word/sentence 가 같은 vector space 로 — *"dog"* ≈ *"개"* ≈ *"perro"*. **mUSE (Yang 2019)**: multilingual sentence encoder. **LASER (Artetxe 2019)**: BiLSTM + parallel corpus 학습, 93 languages. **Method**: parallel corpus alignment 또는 cross-lingual signal (translation, dictionary). **Zero-shot transfer**: 영어로 학습한 NER 가 한국어에 작동 |
| [04. Static Embedding 의 한계와 Pretrained LM 으로의 진화](./ch7-evaluation/04-bridge-to-pretrained-lm.md) | **Static 의 3 한계**: ① **Polysemy** (*bank* river vs money 가 같은 vector), ② **Context-blind** (*"the man bit the dog"* 와 *"the dog bit the man"* 의 word vector 동일), ③ **Sentence-level 부재** (compositional semantics). **ELMo (Peters 2018)**: BiLSTM 의 hidden state 를 contextual embedding 으로. **BERT (Devlin 2019)**: Transformer + MLM. **다음 레포: Pretrained LM Deep Dive** 로 자연스럽게 이어짐 |

</details>

---

> 🆕 **2026-04 최신 업데이트**: Ch1-05 의 Kneser-Ney 증명에 modified discount $D_1, D_2, D_{3+}$ 의 빈도별 분리를 추가, Ch3-04 의 Negative Sampling 에서 NCE → SGNS 의 단순화 단계 (full NCE 의 partition function 처리 우회) 를 명시, Ch3-05 의 Implicit MF 증명에 SGNS objective 의 partial derivative 한 줄 한 줄 유도를 보강, Ch4-03 의 weighting function 에 $\alpha = 1, 1/2, 3/4$ 별 ablation plot 추가, Ch5-04 의 Unigram LM 에 EM 의 E-step (Viterbi) / M-step (count-based MLE) 분해를 명시했습니다. **11-섹션 문서 골격이 전체 32개 문서에서 일관** 됩니다.

## 🏆 핵심 정리 인덱스

이 레포에서 **완전한 증명** 또는 **원 논문 실험 재현** 을 제공하는 대표 결과 모음입니다. 각 챕터 문서에서 $\square$ 로 종결되는 엄밀한 증명 또는 `results/` 하의 학습 곡선·plot·embedding 시각화를 확인할 수 있습니다.

| 정리·결과 | 서술 | 출처 문서 |
|----------|------|----------|
| **Chain Rule of LM** | $p(w_{1:T}) = \prod_t p(w_t \mid w_{<t})$ — 모든 NLP task 의 공통 기초 | [Ch1-01](./ch1-language-modeling/01-language-modeling-formulation.md) |
| **Perplexity ↔ Cross-Entropy** | $\mathrm{PPL} = 2^{H(p,\,q)}$, $H(p, q) = H(p) + D_{\mathrm{KL}}(p \,\Vert\, q)$ | [Ch1-03](./ch1-language-modeling/03-perplexity-cross-entropy.md) |
| **Kneser-Ney Continuation Probability** | $P_{\mathrm{CONT}}(w) \propto \lvert\{u : c(uw) > 0\}\rvert$ — SOTA n-gram smoother | [Ch1-05](./ch1-language-modeling/05-kneser-ney-smoothing.md) |
| **LSA = SVD of Term-Document Matrix** | Eckart-Young 으로 rank-$k$ Frobenius 최적 근사 | [Ch2-02](./ch2-distributional-semantics/02-lsa-svd.md) |
| **PMI 의 정보이론적 의미** | $\mathrm{PMI}(w, c) = \log[p(w, c) / (p(w) p(c))]$ — independence 대비 association | [Ch2-03](./ch2-distributional-semantics/03-pmi-ppmi.md) |
| **PPMI + SVD ≈ SGNS (Levy 2015)** | Hyperparameter 만 같으면 두 baseline 이 동등 성능 | [Ch2-04](./ch2-distributional-semantics/04-word-context-embedding.md) |
| **Skip-gram Softmax Bottleneck** | $O(\lvert V \rvert)$ denominator → Hierarchical 또는 Negative Sampling | [Ch3-02](./ch3-word2vec/02-skipgram-objective.md) |
| **Hierarchical Softmax $O(\log \lvert V \rvert)$** | Huffman tree 의 binary path probability — 계산 비용 환원 $\square$ | [Ch3-03](./ch3-word2vec/03-hierarchical-softmax.md) |
| **Negative Sampling 의 NCE 환원** | Real vs noise binary classification, $P_n \propto U^{3/4}$ 의 grid search 근거 | [Ch3-04](./ch3-word2vec/04-negative-sampling.md) |
| **SGNS = Shifted PMI MF (Levy & Goldberg 2014)** | $M_{ij} = \mathrm{PMI}(w_i, c_j) - \log k$ 의 implicit factorization $\square$ | [Ch3-05](./ch3-word2vec/05-implicit-mf.md) |
| **GloVe Objective 의 한 줄 유도** | Ratio formulation + homomorphism → $w_i^{\top}\tilde{w}_k = \log P_{ik}$ $\square$ | [Ch4-02](./ch4-glove/02-glove-derivation.md) |
| **Weighting Function 의 3 조건** | $f(0) = 0$, monotone, cap at $x_{\max}$ — Pennington 의 ablation | [Ch4-03](./ch4-glove/03-weighting-function.md) |
| **Vector Arithmetic 의 PMI 해석** | *king − man + woman ≈ queen* 가 PMI ratio 보존에서 도출 | [Ch4-04](./ch4-glove/04-vector-arithmetic.md) |
| **BPE Greedy Algorithm** | Char init → most frequent pair merge × $T$ → vocab. GPT 계열 표준 | [Ch5-02](./ch5-subword-tokenization/02-byte-pair-encoding.md) |
| **WordPiece = PMI-based Merge** | $\arg\max_{(a, b)} P(ab)/(P(a) P(b))$ — PMI 와 동일 식 | [Ch5-03](./ch5-subword-tokenization/03-wordpiece.md) |
| **Unigram LM EM Update** | E (Viterbi) + M (count-based MLE) 반복, low-prob token 제거 | [Ch5-04](./ch5-subword-tokenization/04-unigram-lm.md) |
| **SentencePiece Language-Agnostic** | `▁` (U+2581) 로 whitespace 처리, lossless detokenization | [Ch5-05](./ch5-subword-tokenization/05-sentencepiece.md) |
| **FastText Subword Decomposition** | $\vec{w} = \sum_{g \in G_w} \vec{g}$ — OOV 와 형태소 동시 해결 | [Ch6-01](./ch6-fasttext/01-fasttext-subword.md) |
| **Static Embedding 의 Polysemy 한계** | *bank* river vs money 의 단일 vector 표현 불가 → ELMo / BERT 의 동기 | [Ch7-04](./ch7-evaluation/04-bridge-to-pretrained-lm.md) |

> 💡 **챕터별 문서·정리/정의 수** (실측):
>
> | 챕터 | 문서 수 | 정리·정의 |
> |------|---------|------------|
> | Ch1 Language Modeling · N-gram | 5 | 38 |
> | Ch2 Distributional Semantics | 5 | 41 |
> | Ch3 Word2Vec | 5 | 45 |
> | Ch4 GloVe | 4 | 32 |
> | Ch5 Subword Tokenization | 5 | 43 |
> | Ch6 FastText | 4 | 30 |
> | Ch7 평가와 응용 | 4 | 32 |
> | **합계** | **32** | **261** |
>
> 추가로 **110+ 엄밀한 $\square$ 증명 + 96 연습문제 (모두 해설 포함) + 100+ NumPy/scikit-learn/gensim/tokenizers 실험 코드 (`### 실험 N` 형식)**.
>
> Ch4 (GloVe) · Ch6 (FastText) · Ch7 (평가) 은 **4 문서** 로 구성 — GloVe 는 한 줄 유도와 weighting 에 집중, FastText 는 subword + classification 에 집중, 평가는 mature 주제만 다룸 (Ch1·2·3·5 의 5 문서와 의도적 차이).

---

## 💻 실험 환경

모든 챕터의 실험은 아래 환경에서 재현 가능합니다.

```bash
# requirements.txt
numpy==1.26.0
scipy==1.11.0
scikit-learn==1.3.0
gensim==4.3.0              # Word2Vec, GloVe, FastText 참조 구현
tokenizers==0.15.0         # HuggingFace BPE / WordPiece / Unigram
sentencepiece==0.1.99      # SentencePiece 공식 백엔드
nltk==3.8.0                # 코퍼스, n-gram 도구
matplotlib==3.8.0
seaborn==0.13.0
tqdm==4.66.0
jupyter==1.0.0
# 선택 사항
fasttext==0.9.2            # Facebook 공식 FastText
datasets==2.14.0           # HuggingFace datasets (WordSim, analogy 셋)
einops==0.7.0
```

```bash
# 환경 설치 (CPU 기준)
pip install numpy==1.26.0 scipy==1.11.0 scikit-learn==1.3.0 \
            gensim==4.3.0 tokenizers==0.15.0 sentencepiece==0.1.99 \
            nltk==3.8.0 matplotlib==3.8.0 seaborn==0.13.0 \
            tqdm==4.66.0 jupyter==1.0.0

# NLTK 코퍼스 다운로드 (Brown, Reuters, etc.)
python -c "import nltk; nltk.download('punkt'); nltk.download('brown'); nltk.download('reuters')"

# 실험 노트북 실행
jupyter notebook
```

```python
# 대표 실험 ① — Skip-gram with Negative Sampling 바닥부터 (Ch3-02, Ch3-04)
import numpy as np
from collections import Counter

class SkipGramNS:
    def __init__(self, vocab_size, embed_dim=100, n_neg=5, lr=0.025):
        self.V, self.D, self.n_neg, self.lr = vocab_size, embed_dim, n_neg, lr
        # Input · output embedding (Mikolov 의 두 행렬)
        self.W_in  = np.random.randn(vocab_size, embed_dim) * 0.01
        self.W_out = np.random.randn(vocab_size, embed_dim) * 0.01
        self.sampling_table = None

    def build_sampling_table(self, word_counts):
        # P_n(w) ∝ U(w)^{3/4} — Mikolov 의 휴리스틱
        probs = np.array([c ** 0.75 for c in word_counts])
        self.sampling_table = probs / probs.sum()

    def sample_negatives(self, n):
        return np.random.choice(self.V, size=n, p=self.sampling_table)

    def train_step(self, center, context):
        v_in      = self.W_in[center]                       # [D]
        v_out_pos = self.W_out[context]                     # [D]
        neg_idx   = self.sample_negatives(self.n_neg)
        v_out_neg = self.W_out[neg_idx]                     # [n_neg, D]

        # Loss: -log σ(v_in · v_out_pos) - Σ log σ(-v_in · v_out_neg_k)
        pos_score  = 1 / (1 + np.exp(-v_in @ v_out_pos))
        neg_scores = 1 / (1 + np.exp(v_in @ v_out_neg.T))   # = σ(v · v_neg)

        # Gradient
        grad_in       = (pos_score - 1) * v_out_pos + neg_scores @ v_out_neg
        grad_out_pos  = (pos_score - 1) * v_in
        grad_out_neg  = neg_scores[:, None] * v_in[None, :]

        self.W_in[center]    -= self.lr * grad_in
        self.W_out[context]  -= self.lr * grad_out_pos
        self.W_out[neg_idx]  -= self.lr * grad_out_neg
# t-SNE 로 학습된 embedding 의 cluster 확인 → 문법·의미별 grouping

# 대표 실험 ② — BPE 직접 구현 (Ch5-02)
from collections import defaultdict

def get_pairs(vocab):
    """vocab: dict[tuple of symbols, freq]"""
    pairs = defaultdict(int)
    for word, freq in vocab.items():
        for i in range(len(word) - 1):
            pairs[(word[i], word[i + 1])] += freq
    return pairs

def merge_pair(pair, vocab):
    new_vocab = {}
    a, b = pair
    for word, freq in vocab.items():
        new_word, i = [], 0
        while i < len(word):
            if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                new_word.append(a + b); i += 2
            else:
                new_word.append(word[i]); i += 1
        new_vocab[tuple(new_word)] = new_vocab.get(tuple(new_word), 0) + freq
    return new_vocab

def train_bpe(text_words, num_merges=100):
    vocab  = {tuple(list(w) + ['</w>']): freq for w, freq in text_words}
    merges = []
    for i in range(num_merges):
        pairs = get_pairs(vocab)
        if not pairs: break
        best = max(pairs, key=pairs.get)
        merges.append(best)
        vocab = merge_pair(best, vocab)
        if i < 5 or i % 20 == 0:
            print(f'merge {i+1:3d}: {best} (count={pairs[best]})')
    return merges, vocab

corpus = "low low low low low lower lower newer newer newer newer newer newer widest widest widest"
words  = Counter(corpus.split())
merges, final = train_bpe(list(words.items()), num_merges=10)
# step-by-step 으로 char → subword 통합 과정 추적

# 대표 실험 ③ — GloVe 작은 corpus 재현 (Ch4-02, Ch4-03)
def build_cooccurrence(tokens, window=5):
    pairs = Counter()
    for i, w in enumerate(tokens):
        for j in range(max(0, i - window), min(len(tokens), i + window + 1)):
            if i == j: continue
            pairs[(w, tokens[j])] += 1.0 / abs(i - j)        # 거리 가중
    return pairs

def glove_objective(X, w, b, w_t, b_t, x_max=100, alpha=0.75):
    def f(x): return (x / x_max) ** alpha if x < x_max else 1.0
    J = 0
    for (i, j), X_ij in X.items():
        if X_ij == 0: continue
        weight = f(X_ij)
        pred   = w[i] @ w_t[j] + b[i] + b_t[j]
        J     += weight * (pred - np.log(X_ij)) ** 2
    return J
# x_max ablation: 50, 100, 200 별 학습 곡선 + analogy accuracy

# 대표 실험 ④ — Kneser-Ney vs Laplace perplexity 비교 (Ch1-04, Ch1-05)
def perplexity(model, test_tokens):
    log_p, N = 0.0, len(test_tokens)
    for i, w in enumerate(test_tokens[1:], 1):
        log_p += np.log(model.prob(w, test_tokens[:i]))
    return np.exp(-log_p / N)
# Brown corpus 90% train / 10% test, bigram 로 비교
# Laplace ≈ 800, Good-Turing ≈ 350, Kneser-Ney ≈ 220 (예상치)
```

---

## 📖 각 문서 구성 방식

모든 문서는 다음 **11-섹션 골격** 으로 작성됩니다.

| # | 섹션 | 내용 |
|:-:|------|------|
| 1 | 🎯 **핵심 질문** | 이 문서가 답하는 3~5개의 본질적 질문 |
| 2 | 🔍 **왜 이 ... 인가** | 해당 이론·알고리즘이 NLP 의 어떤 핵심 문제를 푸는지 |
| 3 | 📐 **수학적 선행 조건** | Probability · Information · Linear Algebra · ML Fundamentals 레포의 어떤 정리를 전제하는지 |
| 4 | 📖 **직관적 이해** | Embedding space (t-SNE, PCA) · BPE merge step · co-occurrence heatmap 등 시각적 직관 |
| 5 | ✏️ **엄밀한 정의** | Softmax · Negative Sampling · GloVe objective · BPE algorithm · Kneser-Ney 등 |
| 6 | 🔬 **정리와 증명** | Skip-gram softmax bottleneck · NCE → SGNS 환원 · Implicit MF · GloVe 한 줄 유도 등 |
| 7 | 💻 **NumPy / scikit-learn / gensim 구현 검증** | 4 가지 실험 (`### 실험 1` ~ `### 실험 4`) — 작은 corpus · t-SNE · BPE step trace · perplexity 비교 |
| 8 | 🔗 **실전 활용** | 언제 W2V · 언제 GloVe · 언제 FastText · 언제 BPE/WordPiece/SentencePiece — task 별 선택 가이드 |
| 9 | ⚖️ **가정과 한계** | 각 알고리즘의 실패 모드 (polysemy · OOV · 형태소 풍부 언어 · 코드/숫자 · domain shift) |
| 10 | 📌 **핵심 정리** | 한 장으로 요약 ($\boxed{}$ 핵심 수식 + 표) |
| 11 | 🤔 **생각해볼 문제 (+ 해설)** | 기초 / 심화 / 논문 비평 의 3 문제, `<details>` 펼침 해설 |

> 📚 **연습문제 총 96개** (32 문서 × 3 문제): **기초 / 심화 / 논문 비평** 의 3-tier 구성, 모든 문제에 `<details>` 펼침 해설 포함. N-gram MLE 의 sparse data 분석부터 Skip-gram 의 partial derivative 직접 계산, NCE → SGNS 의 단순화 증명, GloVe ratio formulation 의 homomorphism 유도, BPE counterexample 구성, Kneser-Ney continuation count 의 정당화, Levy & Goldberg 의 implicit MF 직접 검증까지 단계적으로 심화됩니다.
>
> 🧭 **푸터 네비게이션 표준**: 모든 문서 하단에 다음 형식의 링크가 항상 제공됩니다.
>
> ```
> [◀ 이전](<이전 문서 또는 ../README.md>) | [📚 README](../README.md) | [다음 ▶](<다음 문서 또는 ../README.md>)
> ```
>
> | 문서 위치 | 이전 링크 | 다음 링크 |
> |----------|---------|---------|
> | **챕터 첫 문서** (예: `ch1-language-modeling/01-...md`) | `../README.md` | 같은 챕터의 `02-...md` |
> | **챕터 중간 문서** | 같은 챕터의 이전 번호 | 같은 챕터의 다음 번호 |
> | **챕터 마지막 문서** (예: `ch1-language-modeling/05-...md`) | 같은 챕터의 이전 번호 | **다음 챕터의 `01-...md`** (예: `../ch2-distributional-semantics/01-...md`) |
> | **레포 첫 문서** (`ch1-language-modeling/01-...md`) | `../README.md` | `02-...md` |
> | **레포 마지막 문서** (`ch7-evaluation/04-...md`) | `03-...md` | `../README.md` |
>
> 🔧 **파일·폴더명 규칙**: 모든 폴더와 파일은 **lowercase kebab-case** 만 사용합니다. 폴더 형식 `chN-topic-name` (N: 1–7), 파일 형식 `NN-topic-name.md` (NN: 01–05). 예: `ch3-word2vec/04-negative-sampling.md`. 언더스코어·camelCase·공백 사용 금지.
>
> ⏱️ **학습 시간 추정**: 문서당 평균 약 450~550줄 (정의·증명·코드·연습문제 포함) 기준 **약 50분~1시간 20분**. 전체 32문서는 약 **30~40시간** 상당 (증명 재구성·BPE/W2V 직접 구현 포함 시 50시간+).

---

## 🗺️ 추천 학습 경로

<details>
<summary><b>🟢 "Word2Vec/GloVe 는 쓰지만 왜 작동하는지 이론적으로 이해하고 싶다" — 입문 투어 (1주, 약 10~12시간)</b></summary>

<br/>

```
Day 1  Ch1-01  Language Modeling 의 정식화
       Ch1-03  Perplexity ↔ Cross-Entropy
Day 2  Ch2-01  Distributional Hypothesis
       Ch2-03  PMI · PPMI
Day 3  Ch3-01  Skip-gram 과 CBOW
       Ch3-02  Skip-gram Objective 유도
Day 4  Ch3-04  Negative Sampling
Day 5  Ch4-02  GloVe Objective 의 한 줄 유도
       Ch4-04  Vector Arithmetic
Day 6  Ch5-02  BPE 알고리즘
       Ch5-05  SentencePiece
Day 7  Ch7-04  Static 의 한계와 Pretrained LM Bridge
```

</details>

<details>
<summary><b>🟡 "Word2Vec 의 수학과 BPE 계열 tokenizer 를 완전히 정복한다" — 이론 집중 (2주, 약 22~26시간)</b></summary>

<br/>

```
1주차 — Language Modeling · Distributional · Word2Vec
  Day 1    Ch1-01~03   LM 정식화 + N-gram + Perplexity
  Day 2    Ch1-04~05   Smoothing + Kneser-Ney
  Day 3    Ch2-01~03   Distributional + LSA + PMI
  Day 4    Ch2-04~05   PPMI Embedding + SENNA
  Day 5    Ch3-01~02   Skip-gram·CBOW + Objective
  Day 6    Ch3-03~04   Hierarchical Softmax + Negative Sampling
  Day 7    Ch3-05      Implicit Matrix Factorization (Levy 2014)

2주차 — GloVe · BPE · FastText · 평가
  Day 1    Ch4-01~02   GloVe 동기 + 한 줄 유도
  Day 2    Ch4-03~04   Weighting + Vector Arithmetic
  Day 3    Ch5-01~02   OOV + BPE
  Day 4    Ch5-03~04   WordPiece + Unigram LM
  Day 5    Ch5-05      SentencePiece
  Day 6    Ch6-01~03   FastText + 형태소 풍부 + Classification
  Day 7    Ch7-01~04   평가 + Multilingual + Pretrained Bridge
```

</details>

<details>
<summary><b>🔴 "NLP Foundations 의 수학을 완전 정복한다" — 전체 정복 (8주, 약 30~40시간 + 직접 구현 12~18시간)</b></summary>

<br/>

```
1주차   Chapter 1 전체 — Language Modeling · N-gram
         → Chain rule + Markov 가정 직접 유도
         → Perplexity = 2^{H(p,q)} 정보이론적 도출
         → Brown corpus 에서 Laplace · Good-Turing · Kneser-Ney 비교

2주차   Chapter 2 전체 — Distributional Semantics
         → PMI · PPMI 직접 계산 (Brown 코퍼스)
         → LSA 의 SVD rank-k 근사 (Eckart-Young)
         → Levy 2015 의 PPMI + SVD 가 SGNS 와 동등 검증

3주차   Chapter 3 전체 — Word2Vec
         → Skip-gram NS 를 NumPy 바닥부터 구현
         → P_n ∝ U^α 의 α = 0, 0.5, 0.75, 1 ablation
         → Hierarchical Softmax 의 Huffman tree 직접 구현
         → Implicit MF 정리 손 증명 + 실험 검증

4주차   Chapter 4 전체 — GloVe
         → ratio formulation → homomorphism → exp 의 한 줄 유도
         → x_max = 50, 100, 200, α = 1, 0.75, 0.5 별 ablation
         → king-man+woman = queen 의 nearest neighbor

5주차   Chapter 5 전체 — Subword Tokenization
         → BPE 직접 구현 (Sennrich 2016 의 알고리즘)
         → WordPiece (PMI-based) 직접 구현
         → Unigram LM 의 EM (Viterbi + count MLE) 구현
         → 한·영·코드 corpus 에서 BPE/WP/Unigram/SP 비교 (compression rate)

6주차   Chapter 6 전체 — FastText
         → char n-gram 분해 + skip-gram subword 합 구현
         → 한국어 KorBERT vs FastText 의 OOV/형태소 비교
         → Joulin 2017 의 sentiment classification 재현

7주차   Chapter 7 (1~2) — 평가
         → WordSim-353, SimLex-999 correlation 측정
         → Google + BATS analogy accuracy 측정
         → CoNLL-2003 NER 에서 W2V vs GloVe vs FastText 비교

8주차   Chapter 7 (3~4) + 종합 — Multilingual · Bridge
         → mUSE / LASER 의 cross-lingual transfer 재현
         → Static 의 polysemy 실패 케이스 정량화
         → ELMo / BERT contextual embedding 과 비교
         → "GloVe vs SGNS" / "BPE vs SentencePiece" 토론
```

</details>

---

## 🔗 연관 레포지토리

| 레포 | 주요 내용 | 연관 챕터 |
|------|----------|-----------|
| [probability-deep-dive](https://github.com/iq-ai-lab/probability-deep-dive) | 조건부 확률 · Bayes · MLE · 확률 분포 | **Ch1 전체** (LM), **Ch3** (softmax MLE) |
| [information-theory-deep-dive](https://github.com/iq-ai-lab/information-theory-deep-dive) | Entropy · Cross-entropy · KL · PMI · NCE | **Ch1-03** (perplexity), **Ch2-03** (PMI), **Ch3-04** (NCE) |
| [linear-algebra-deep-dive](https://github.com/iq-ai-lab/linear-algebra-deep-dive) | SVD · Eigendecomposition · matrix factorization | **Ch2-02** (LSA), **Ch3-05** (implicit MF) |
| [ml-fundamentals-deep-dive](https://github.com/iq-ai-lab/ml-fundamentals-deep-dive) | Softmax · MLE · NCE · gradient descent | **Ch3 전체** (Word2Vec), **Ch4** (GloVe) |
| [rnn-lstm-deep-dive](https://github.com/iq-ai-lab/rnn-lstm-deep-dive) | RNN · LSTM · GRU · seq2seq | **Ch6-04** (char-CNN, ELMo bridge) |
| [pretrained-lm-deep-dive](https://github.com/iq-ai-lab/pretrained-lm-deep-dive) *(다음)* | ELMo · BERT · GPT · RoBERTa · contextual embedding | **Ch7-04** 직접 후속 |
| [transformer-deep-dive](https://github.com/iq-ai-lab/transformer-deep-dive) | Attention · Pre-LN · Scaling Law | **Ch7-04** (BERT/GPT 의 인프라) |

> 💡 이 레포는 **"Distributional Hypothesis 가 어떻게 PMI · LSA · Word2Vec · GloVe · FastText · BPE 로 수학적으로 구현되는가"** 에 집중합니다. Probability 에서 조건부 확률과 MLE 를, Information Theory 에서 entropy 와 PMI 를, Linear Algebra 에서 SVD 와 matrix factorization 을, ML Fundamentals 에서 softmax 와 NCE 를 익힌 후 오면 Chapter 2 (PMI · LSA) 와 Chapter 3 (W2V · implicit MF) 의 증명이 훨씬 자연스럽습니다. **Pretrained LM Deep Dive** 와 함께 보면 Ch7-04 의 ELMo · BERT 가 static embedding 의 한계를 어떻게 contextual 로 극복했는지 선명해집니다.

---

## 📖 Reference

### 🏛️ Language Modeling · Smoothing
- **Speech and Language Processing** (Jurafsky & Martin, 3rd ed.) — **NLP 바이블**
- **A Statistical Approach to Machine Translation** (Brown et al., 1990) — n-gram LM 의 MT 활용
- **An Empirical Study of Smoothing Techniques for Language Modeling** (Chen & Goodman, 1999) — **Modified Kneser-Ney**
- **Improved Backing-Off for M-Gram Language Modeling** (Kneser & Ney, 1995) — **Kneser-Ney 효시**
- **A Neural Probabilistic Language Model** (Bengio et al., 2003) — neural LM 효시

### 🧭 Distributional Semantics
- **Distributional Structure** (Harris, 1954) — **Distributional Hypothesis 효시**
- **A Synopsis of Linguistic Theory** (Firth, 1957) — *"You shall know a word by the company it keeps"*
- **Indexing by Latent Semantic Analysis** (Deerwester et al., 1990) — **LSA**
- **Word Association Norms, Mutual Information, and Lexicography** (Church & Hanks, 1990) — **PMI 효시**
- **From Frequency to Meaning: Vector Space Models of Semantics** (Turney & Pantel, 2010) — VSM survey
- **Improving Distributional Similarity with Lessons Learned from Word Embeddings** (Levy, Goldberg, Dagan, 2015)
- **Natural Language Processing (Almost) from Scratch** (Collobert et al., 2011) — **SENNA**

### 📐 Word2Vec · Negative Sampling
- **Efficient Estimation of Word Representations in Vector Space** (Mikolov et al., 2013a) — **Word2Vec (Skip-gram, CBOW)**
- **Distributed Representations of Words and Phrases and their Compositionality** (Mikolov et al., 2013b) — **Negative Sampling, Phrase**
- **Linguistic Regularities in Continuous Space Word Representations** (Mikolov, Yih, Zweig, 2013) — **Vector arithmetic**
- **Noise-Contrastive Estimation** (Gutmann & Hyvärinen, 2012) — **NCE 의 원형**
- **A Fast and Simple Algorithm for Training Neural Probabilistic LMs** (Mnih & Teh, 2012) — NCE 의 LM 응용
- **Hierarchical Probabilistic Neural Network Language Model** (Morin & Bengio, 2005) — **Hierarchical Softmax**
- **Neural Word Embedding as Implicit Matrix Factorization** (Levy & Goldberg, 2014) — **SGNS = shifted PMI MF**

### 🌐 GloVe · Vector Arithmetic
- **GloVe: Global Vectors for Word Representation** (Pennington, Socher, Manning, 2014) — **GloVe**
- **A Latent Variable Model Approach to PMI-based Word Embeddings** (Arora et al., 2016) — **RAND-WALK**, vector arithmetic 의 일반화
- **Linear Algebraic Structure of Word Senses** (Arora et al., 2018) — polysemy 의 sparse coding

### ✂️ Subword Tokenization
- **A New Algorithm for Data Compression** (Gage, 1994) — **BPE 의 원형 (compression)**
- **Neural Machine Translation of Rare Words with Subword Units** (Sennrich, Haddow, Birch, 2016) — **BPE 의 NMT 활용**
- **Japanese and Korean Voice Search** (Schuster & Nakajima, 2012) — **WordPiece**
- **Subword Regularization: Improving NMT Models with Multiple Subword Candidates** (Kudo, 2018) — **Unigram LM**
- **SentencePiece: A Simple and Language Independent Subword Tokenizer** (Kudo & Richardson, 2018) — **SentencePiece**
- **BPE-Dropout: Simple and Effective Subword Regularization** (Provilkov, Emelianenko, Voita, 2020)

### 🧬 FastText · Subword Embedding
- **Enriching Word Vectors with Subword Information** (Bojanowski, Grave, Joulin, Mikolov, 2017) — **FastText**
- **Bag of Tricks for Efficient Text Classification** (Joulin et al., 2017) — **fastText classification**
- **Character-Aware Neural Language Models** (Kim, Jernite, Sontag, Rush, 2016) — **char-CNN**
- **Deep Contextualized Word Representations** (Peters et al., 2018) — **ELMo**

### 📊 Evaluation · Multilingual
- **Placing Search in Context: The Concept Revisited** (Finkelstein et al., 2002) — **WordSim-353**
- **SimLex-999: Evaluating Semantic Models with Genuine Similarity Estimation** (Hill, Reichart, Korhonen, 2015) — **SimLex**
- **Analogy-based Detection of Morphological and Semantic Relations with Word Embeddings** (Gladkova, Drozd, Matsuoka, 2016) — **BATS**
- **SentEval: An Evaluation Toolkit for Universal Sentence Representations** (Conneau & Kiela, 2018)
- **Multilingual Universal Sentence Encoder** (Yang et al., 2019) — **mUSE**
- **Massively Multilingual Sentence Embeddings for Zero-Shot Cross-Lingual Transfer** (Artetxe & Schwenk, 2019) — **LASER**

### 🛠️ Implementation · Libraries
- **gensim: Topic modelling for humans** (Řehůřek & Sojka, 2010) — Word2Vec, GloVe, FastText 참조
- **HuggingFace Tokenizers** (Wolf et al., 2020) — BPE, WordPiece, Unigram 통합
- **SentencePiece** (Kudo & Richardson, 2018) — 공식 구현
- **fastText** (Bojanowski et al., 2017) — Facebook 공식 구현
- **NLTK** (Bird, Klein, Loper, 2009) — 전통 NLP 도구
- **scikit-learn** (Pedregosa et al., 2011) — TF-IDF, SVD, evaluation

---

<div align="center">

**⭐️ 도움이 되셨다면 Star 를 눌러주세요!**

Made with ❤️ by [IQ AI Lab](https://github.com/iq-ai-lab)

<br/>

*"Word2Vec 을 호출하는 것과 — Mikolov 2013 으로 Skip-gram 의 full softmax denominator* $O(\lvert V \rvert)$ *bottleneck 을 알고 Negative Sampling* $\log\sigma(v'^{\top}_{w_O}v_{w_I}) + \sum \mathbb{E}_{w \sim P_n}[\log\sigma(-v'^{\top}_w v_{w_I})]$ *가 NCE 의 단순화임을 한 줄씩 유도 · Levy & Goldberg 2014 로 SGNS 가 shifted PMI matrix* $M = \mathrm{PMI} - \log k$ *의 implicit matrix factorization 임을 증명 · Pennington 2014 로 GloVe objective* $J = \sum f(X_{ij})(w_i^{\top}\tilde{w}_j + b_i + \tilde{b}_j - \log X_{ij})^2$ *가 ratio formulation 과 homomorphism 한 줄로 도출됨을 유도 · Sennrich 2016 으로 BPE 의 greedy merge 가 어떻게 OOV 를 해결하는지 분석 · Kudo 2018 로 Unigram LM tokenizer 가 EM 으로 어떻게 probabilistic segmentation 을 학습하는지 유도 — 이 모든 '왜' 를 직접 유도할 수 있는 것은 다르다"*

</div>
