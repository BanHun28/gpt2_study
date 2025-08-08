# 📚 GPT-2 학습 가이드 - 완전 이해를 위한 교육 자료

이 가이드는 GPT-2(Generative Pre-trained Transformer 2)의 구조와 구현을 완전히 이해하기 위한 교육 자료입니다. 
코드를 읽기 전에 반드시 이 문서를 먼저 읽어보시기 바랍니다.

## 📋 목차

1. [GPT-2 개요](#gpt-2-개요)
2. [Transformer 아키텍처 이해](#transformer-아키텍처-이해)
3. [핵심 구성요소 심화 분석](#핵심-구성요소-심화-분석)
4. [Apple Silicon 최적화 이해](#apple-silicon-최적화-이해)
5. [코드 구조 분석](#코드-구조-분석)
6. [실습 예제](#실습-예제)
7. [자주 묻는 질문](#자주-묻는-질문)

---

## 🤖 GPT-2 개요

### GPT-2란 무엇인가?

GPT-2(Generative Pre-trained Transformer 2)는 OpenAI에서 2019년에 발표한 자연어 생성 모델입니다.

**핵심 특징:**
- 🧠 **Unsupervised Learning**: 라벨 없는 대량의 텍스트로 학습
- 🔮 **Autoregressive**: 이전 단어들을 보고 다음 단어를 예측
- 🎯 **Transformer 기반**: Self-Attention 메커니즘 활용
- 📈 **Scalable**: 모델 크기에 따라 성능 향상

### GPT-2의 작동 원리

```
입력: "The cat sat on the"
모델: 이전 토큰들을 분석 → "mat" 예측 (확률: 0.3)
                        → "chair" 예측 (확률: 0.2)  
                        → "floor" 예측 (확률: 0.15)
출력: 확률 분포에서 샘플링하여 다음 토큰 선택
```

---

## 🏗️ Transformer 아키텍처 이해

### 전체 구조 개요

```
입력 텍스트
    ↓
토큰 임베딩 + 위치 임베딩
    ↓
Transformer Block 1 ──┐
    ↓                 │
Transformer Block 2   │ N번 반복
    ⋮                 │ (N = n_layer)
Transformer Block N ──┘
    ↓
Layer Norm
    ↓
Linear Layer (Vocabulary Size)
    ↓
다음 토큰 확률 분포
```

### 각 구성요소의 역할

#### 1. 토큰 임베딩 (Token Embedding)
```python
# 코드에서의 구현
self.wte = nn.Embedding(vocab_size, n_embd)

# 설명:
# - 각 단어(토큰)를 고차원 벡터로 변환
# - vocab_size: 사전 크기 (50,257개 토큰)
# - n_embd: 임베딩 차원 (512차원)
```

**동작 과정:**
1. "Hello" → 토큰 ID 15496
2. 토큰 ID 15496 → 512차원 벡터 [0.1, -0.3, 0.7, ...]
3. 이 벡터가 단어의 의미를 수학적으로 표현

#### 2. 위치 임베딩 (Position Embedding)
```python
# 코드에서의 구현  
self.wpe = nn.Embedding(block_size, n_embd)
pos = torch.arange(0, t, dtype=torch.long, device=device)
pos_emb = self.wpe(pos)

# 설명:
# - 각 위치(0, 1, 2, ...)를 벡터로 변환
# - block_size: 최대 시퀀스 길이 (256)
# - 단어의 순서 정보를 모델에게 알려줌
```

**왜 필요한가?**
- Transformer는 순서 정보가 없음
- "I love you" vs "You love I" 구분 필요
- 위치 임베딩으로 순서 정보 제공

#### 3. Transformer 블록 (Core Components)

각 Transformer 블록은 두 개의 주요 구성요소를 포함합니다:

```python
class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, eps=1e-5)      # 첫 번째 정규화
        self.attn = CausalSelfAttention(config)                # Self-Attention
        self.ln_2 = nn.LayerNorm(config.n_embd, eps=1e-5)      # 두 번째 정규화  
        self.mlp = MLP(config)                                 # Feed-Forward Network

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))    # 잔차 연결 + Self-Attention
        x = x + self.mlp(self.ln_2(x))     # 잔차 연결 + MLP
        return x
```

---

## 🔍 핵심 구성요소 심화 분석

### 1. Self-Attention 메커니즘

Self-Attention은 GPT-2의 핵심입니다. 각 단어가 문장의 다른 모든 단어들과 얼마나 연관되어 있는지 계산합니다.

#### 수학적 이해

```
Attention(Q, K, V) = softmax(QK^T / √d_k)V

여기서:
- Q (Query): "무엇을 찾고 있는가?"
- K (Key): "무엇을 제공할 수 있는가?" 
- V (Value): "실제 정보"
- d_k: Key의 차원 (√64 = 8)
```

#### 단계별 과정

1. **입력 변환**:
   ```python
   # 하나의 선형 변환으로 Q, K, V 동시 생성
   qkv = self.c_attn(x)  # [B, T, 3*n_embd]
   q, k, v = qkv.split(self.n_embd, dim=2)  # 각각 [B, T, n_embd]
   ```

2. **Multi-Head 분할**:
   ```python
   # 8개의 attention head로 분할
   q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
   # [B, T, 512] → [B, 8, T, 64]
   ```

3. **Attention 점수 계산**:
   ```python
   # 각 단어 쌍의 유사도 계산
   att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
   # [B, 8, T, T] - 각 위치에서 모든 위치로의 attention 점수
   ```

4. **Causal Mask 적용**:
   ```python
   # 미래 토큰을 보지 못하도록 마스킹
   att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
   
   # 예시: 3단어 문장의 attention mask
   # [[1, 0, 0],    # 첫 번째 단어는 자기만 참고
   #  [1, 1, 0],    # 두 번째 단어는 첫 번째, 자기 참고  
   #  [1, 1, 1]]    # 세 번째 단어는 모든 이전 단어 참고
   ```

5. **확률 분포 생성**:
   ```python
   att = F.softmax(att, dim=-1)  # 각 행의 합이 1이 되도록
   ```

6. **값 가중 합**:
   ```python
   y = att @ v  # attention 가중치로 값들을 결합
   ```

#### 실제 예시: "The cat sat"

```
입력: ["The", "cat", "sat"]

1. "The"를 처리할 때:
   - Query_The와 모든 Key들의 유사도 계산
   - "The" only (미래 보기 금지)
   - Attention: [1.0] (자기 자신만)

2. "cat"을 처리할 때:  
   - Query_cat와 ["The", "cat"]의 Key들 유사도 계산
   - Attention: [0.3, 0.7] ("The"에 30%, "cat"에 70% 집중)

3. "sat"을 처리할 때:
   - Query_sat와 ["The", "cat", "sat"]의 Key들 유사도 계산  
   - Attention: [0.1, 0.6, 0.3] (주로 "cat"에 집중)
```

### 2. Multi-Layer Perceptron (MLP)

Self-Attention 후에는 각 위치의 정보를 개별적으로 처리합니다:

```python
class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)    # 확장
        self.gelu = nn.GELU(approximate='tanh')                                       # 활성화  
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)  # 축소
        self.dropout = nn.Dropout(config.dropout)                                    # 정규화

    def forward(self, x):
        x = self.c_fc(x)      # 512 → 2048 차원으로 확장
        x = self.gelu(x)      # 비선형 활성화 함수  
        x = self.c_proj(x)    # 2048 → 512 차원으로 축소
        x = self.dropout(x)   # 드롭아웃 적용
        return x
```

**역할:**
- **확장-축소 구조**: 더 복잡한 패턴 학습 가능
- **GELU 활성화**: 부드러운 비선형성 제공
- **위치별 처리**: 각 토큰을 독립적으로 변환

### 3. Layer Normalization

```python
self.ln_1 = nn.LayerNorm(config.n_embd, eps=1e-5)

# 동작:
# 1. 각 토큰의 512차원 벡터에서 평균과 분산 계산
# 2. (x - 평균) / √분산 으로 정규화  
# 3. 학습 가능한 scale, shift 파라미터 적용
```

**왜 필요한가?**
- 학습 안정성 향상
- 그래디언트 소실/폭발 방지
- 더 빠른 수렴

### 4. 잔차 연결 (Residual Connection)

```python
x = x + self.attn(self.ln_1(x))    # 입력 x를 출력에 더함
x = x + self.mlp(self.ln_2(x))     # 다시 입력을 더함
```

**효과:**
- 깊은 네트워크에서도 그래디언트 전파 원활
- 정보 손실 방지
- 학습 속도 향상

---

## 🍎 Apple Silicon 최적화 이해

### MPS (Metal Performance Shaders)

Apple Silicon에서는 CUDA 대신 MPS를 사용합니다:

```python
def get_optimal_device():
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')      # Apple GPU 사용
    elif torch.cuda.is_available():
        return torch.device('cuda')     # NVIDIA GPU 사용  
    else:
        return torch.device('cpu')      # CPU 사용
```

### Unified Memory Architecture

Apple Silicon의 특별한 점:
- CPU와 GPU가 메모리 공유
- 데이터 복사 오버헤드 없음
- 메모리 효율성 극대화

```python
# 환경 변수 최적화
os.environ['PYTORCH_MPS_HIGH_WATERMARK_RATIO'] = '0.4'  # 메모리 40%까지만 사용
os.environ['PYTORCH_MPS_LOW_WATERMARK_RATIO'] = '0.2'   # 20% 아래로 내려가면 정리
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'        # 미지원 연산은 CPU로
```

### 최적화된 하이퍼파라미터

```python
# Apple Silicon 최적화 설정
@dataclass
class GPTConfig:
    block_size: int = 256    # 시퀀스 길이
    vocab_size: int = 50257  # 사전 크기
    n_layer: int = 8         # 레이어 수 (기본 6 → 8)
    n_head: int = 8          # Attention head 수 (기본 6 → 8) 
    n_embd: int = 512        # 임베딩 차원 (기본 384 → 512)
    dropout: float = 0.15    # 드롭아웃 비율 (기본 0.2 → 0.15)
    bias: bool = False       # Linear layer bias 없음
```

**변경 이유:**
- `n_layer`: M1/M2의 처리 능력 활용
- `n_head`: Metal GPU의 병렬 처리 최적화
- `n_embd`: Neural Engine 활용 최적화  
- `dropout`: MPS 안정성 향상

---

## 💻 코드 구조 분석

### 메인 학습 루프

```python
for iter_num in range(max_iters):
    # 1. 배치 데이터 생성
    xb, yb = get_batch('train')
    
    # 2. Forward pass
    logits, loss = model(xb, yb)
    
    # 3. Backward pass  
    loss.backward()
    
    # 4. 옵티마이저 스텝
    optimizer.step()
    optimizer.zero_grad()
    
    # 5. 주기적 평가 및 저장
    if iter_num % eval_interval == 0:
        evaluate_model()
        save_checkpoint()
```

### 배치 데이터 생성

```python
def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    
    # 입력: "Hello world how are"
    x = torch.stack([data[i:i+block_size] for i in ix])
    
    # 타겟: "world how are you" (1 토큰씩 밀린)
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    
    x, y = x.to(device), y.to(device)
    return x, y
```

### 텍스트 생성 과정

```python
@torch.no_grad()
def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
    for _ in range(max_new_tokens):
        # 1. 컨텍스트 윈도우 크기로 자르기
        idx_cond = idx[:, -block_size:] if idx.size(1) > block_size else idx
        
        # 2. 모델 추론
        logits, _ = self(idx_cond)
        logits = logits[:, -1, :] / temperature  # 마지막 토큰의 로짓만 사용
        
        # 3. Top-k 샘플링
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('Inf')
        
        # 4. 확률 분포로 변환 후 샘플링
        probs = F.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)
        
        # 5. 시퀀스에 추가
        idx = torch.cat((idx, idx_next), dim=1)
    
    return idx
```

---

## 🧪 실습 예제

### 예제 1: Attention 가중치 시각화

이 코드는 모델이 어떤 단어에 주목하는지 보여줍니다:

```python
# test_model.py 실행 후 다음 코드 추가 가능
def visualize_attention(model, tokenizer, text):
    tokens = tokenizer.encode(text)
    x = torch.tensor(tokens).unsqueeze(0)
    
    # 모델 내부의 attention weights 추출 필요
    # (실제 구현은 모델 수정 필요)
    print(f"입력: {text}")
    print(f"토큰: {[tokenizer.decode([t]) for t in tokens]}")
```

### 예제 2: Temperature 효과 실험

```bash
# 보수적 생성 (temperature=0.3)
python test_model.py --prompt "Once upon a time" --temperature 0.3

# 창의적 생성 (temperature=1.2)  
python test_model.py --prompt "Once upon a time" --temperature 1.2

# 결과 비교:
# - 낮은 temperature: 예측 가능하고 일관된 텍스트
# - 높은 temperature: 창의적이지만 때로는 혼란스러운 텍스트
```

### 예제 3: Top-k 샘플링 실험

```bash
# 매우 집중적 (top-k=10)
python test_model.py --prompt "The meaning of life is" --top-k 10

# 균형적 (top-k=200)
python test_model.py --prompt "The meaning of life is" --top-k 200

# 무제한 (top-k=None)
python test_model.py --prompt "The meaning of life is"
```

### 예제 4: 배치 성능 비교

```bash
# Apple Silicon vs Standard 성능 비교
python batch_test.py --benchmark --num-samples 20

# 결과 분석:
# - MPS 가속 효과 확인
# - tokens/sec 비교  
# - 메모리 사용량 분석
```

---

## 🔧 실습 연습 문제

### 초급 연습

1. **모델 구조 이해**
   - `main_apple_silicon.py`에서 `GPTConfig`의 각 파라미터가 무엇을 의미하는지 설명하세요.
   - `n_head=8`을 `n_head=4`로 바꾸면 어떤 변화가 있을까요?

2. **텍스트 생성 실험**
   - 같은 프롬프트로 temperature를 0.1, 0.8, 1.5로 바꿔서 생성해보세요.
   - 각각의 결과가 어떻게 다른지 관찰하세요.

### 중급 연습

3. **성능 최적화**
   - `batch_size`를 16, 24, 32로 바꿔서 학습 속도와 메모리 사용량을 비교하세요.
   - Apple Silicon에서 최적의 배치 크기를 찾아보세요.

4. **하이퍼파라미터 조정**
   - `n_layer`를 6으로 줄이면 성능이 어떻게 변할까요?
   - 학습 시간과 최종 성능의 trade-off를 분석하세요.

### 고급 연습  

5. **커스텀 데이터셋**
   - `input.txt`를 다른 텍스트로 바꿔서 학습해보세요.
   - (예: 시, 소설, 코드 등)

6. **모델 분석**
   - 학습 과정에서 loss가 어떻게 변하는지 그래프로 그려보세요.
   - validation loss와 train loss의 차이를 분석하세요.

---

## ❓ 자주 묻는 질문

### Q1: GPT-2는 어떻게 문장을 이해하나요?

**A:** GPT-2는 "이해"하지 않습니다. 대신 패턴을 학습합니다:
- 수많은 텍스트에서 "A 다음에는 B가 올 확률이 높다"를 학습
- Self-attention으로 단어 간 관계 파악
- 통계적 패턴으로 그럴듯한 다음 단어 예측

### Q2: Self-Attention은 왜 중요한가요?

**A:** 전통적인 RNN과 달리 Self-Attention은:
- 모든 단어 간의 관계를 동시에 계산 (병렬 처리 가능)
- 거리가 먼 단어들 간의 관계도 직접 모델링
- "The cat, which was sleeping on the mat, was hungry"에서 "cat"과 "hungry" 직접 연결

### Q3: Apple Silicon 최적화는 어떻게 작동하나요?

**A:** 
- **MPS**: Apple GPU를 PyTorch에서 직접 활용
- **Unified Memory**: CPU-GPU 간 메모리 복사 불필요
- **Neural Engine**: 특정 연산(GELU 등) 가속
- **최적화된 설정**: Apple 하드웨어에 맞는 하이퍼파라미터

### Q4: 왜 Causal Mask가 필요한가요?

**A:** GPT-2는 다음 단어를 예측하는 모델입니다:
- 학습 시: "Hello world"에서 "Hello"로 "world" 예측
- 만약 "world"를 이미 본다면 예측이 아닌 복사가 됨
- Causal Mask로 미래 정보 차단하여 공정한 학습

### Q5: Temperature와 Top-k의 차이는?

**A:**
- **Temperature**: 확률 분포의 날카로움 조절
  - 낮으면 → 확실한 선택 (보수적)
  - 높으면 → 다양한 선택 (창의적)
- **Top-k**: 고려할 후보 개수 제한
  - 낮으면 → 안전한 단어만 선택
  - 높으면/None → 모든 가능한 단어 고려

---

## 🎯 다음 단계

이 가이드를 읽었다면:

1. ✅ **[TECHNICAL_DETAILS.md](TECHNICAL_DETAILS.md)** 읽기
   - Apple Silicon 최적화 기술 상세
   - 성능 튜닝 방법

2. ✅ **[QUICKSTART.md](QUICKSTART.md)** 실습
   - 5분 내 모델 실행
   - 즉시 결과 확인

3. ✅ **실제 코드 분석**
   - `main_apple_silicon.py` 라인별 이해
   - `test_model.py`로 실험

4. ✅ **고급 기능 탐험**
   - `interactive_test.py`로 실시간 대화
   - `batch_test.py`로 성능 분석

---

## 🏆 학습 목표 달성 체크리스트

- [ ] GPT-2의 기본 원리 이해
- [ ] Transformer 아키텍처 구조 파악  
- [ ] Self-Attention 메커니즘 이해
- [ ] Apple Silicon 최적화 원리 학습
- [ ] 실제 코드와 이론 연결
- [ ] 텍스트 생성 파라미터 효과 실험
- [ ] 성능 최적화 기법 적용

모든 항목을 체크했다면 GPT-2 전문가가 되신 것을 축하합니다! 🎉

---

> 💡 **팁**: 이해가 안 되는 부분이 있다면 해당 코드를 직접 실행해보세요. 
> 코드를 보며 이 문서를 다시 읽으면 더 깊이 이해할 수 있습니다.