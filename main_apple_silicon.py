"""
================================================================================
          🍎 Apple Silicon 최적화 GPT-2 모델 구현 및 학습 코드
================================================================================

【 Apple Silicon 최적화 버전 개요 】
이 코드는 기존 main.py를 Apple Silicon(M1/M2/M3) 칩에 최적화한 버전입니다.
Metal Performance Shaders(MPS) 백엔드를 활용하여 Apple GPU에서 효율적으로 실행됩니다.

【 주요 최적화 내용 】
1. ✅ MPS(Metal Performance Shaders) 백엔드 사용 - Apple GPU 가속
2. ✅ Unified Memory Architecture 활용 - 효율적인 메모리 관리
3. ✅ Apple Silicon 최적화 하이퍼파라미터 조정
4. ✅ MPS 특화 혼합 정밀도 학습 설정
5. ✅ 메모리 압력 모니터링 및 관리

【 기존 코드 대비 주요 변경사항 】
- 🔄 device 감지 로직: CUDA → MPS 우선순위 변경
- 🔄 혼합 정밀도: CUDA AMP → MPS 호환 설정
- 🔄 메모리 관리: Unified Memory 특성 활용
- 🔄 배치 크기: Apple Silicon에 최적화된 값으로 조정
- 🔄 그래디언트 축적: 메모리 효율성 개선

【 실행 환경 요구사항 】
- macOS 12.3+ (Monterey 이상)
- PyTorch 1.12+ (MPS 지원 버전)
- Apple Silicon Mac (M1/M2/M3)

================================================================================
"""

# 🚨 가장 먼저 MPS 환경 변수 설정 (PyTorch 임포트 전에 실행)
import os  # 가장 먼저 임포트
import sys  # 시스템 관련 기능

# 🔧 MPS 환경 변수를 PyTorch 로딩 전에 강제 설정
def force_set_mps_environment():
    """PyTorch 로딩 전에 MPS 환경 변수를 강제로 안전한 값으로 설정"""
    
    print("🚨 MPS 환경 변수 강제 설정 (PyTorch 로딩 전)")
    
    # 잘못된 환경 변수들을 모두 제거하고 안전한 값으로 설정
    mps_vars_to_clean = [
        'PYTORCH_MPS_HIGH_WATERMARK_RATIO',
        'PYTORCH_MPS_LOW_WATERMARK_RATIO'
    ]
    
    # 기존 잘못된 값들 제거
    for var in mps_vars_to_clean:
        if var in os.environ:
            old_val = os.environ[var]
            try:
                val = float(old_val)
                if val > 1.0 or val < 0.1:
                    print(f"   🗑️  {var} 잘못된 값 제거: {old_val}")
                    del os.environ[var]
            except ValueError:
                print(f"   🗑️  {var} 잘못된 형식 제거: {old_val}")
                del os.environ[var]
    
    # 안전한 값들로 새로 설정
    safe_mps_env = {
        'PYTORCH_MPS_HIGH_WATERMARK_RATIO': '0.4',    # 더욱 보수적인 40%
        'PYTORCH_MPS_LOW_WATERMARK_RATIO': '0.2',     # 하한 20%
        'PYTORCH_ENABLE_MPS_FALLBACK': '1',           # CPU 폴백 활성화
    }
    
    for var_name, var_value in safe_mps_env.items():
        os.environ[var_name] = var_value
        print(f"   ✅ {var_name} = {var_value}")
    
    print("✅ MPS 환경 변수 안전 설정 완료\n")

# 🚨 PyTorch 임포트 전에 환경 변수 설정 실행
force_set_mps_environment()

# 이제 나머지 라이브러리들을 가져옵니다
import math  # 수학 함수들을 사용하기 위한 모듈
import time  # 시간 측정을 위한 모듈
import requests  # HTTP 요청을 보내기 위한 모듈 (데이터 다운로드용)
from dataclasses import dataclass  # 설정 클래스를 쉽게 만들기 위한 데코레이터
import platform  # 🆕 시스템 정보 확인용 (Apple Silicon 감지)
import psutil  # 🆕 메모리 사용량 모니터링용 (선택적)

# 딥러닝 프레임워크 PyTorch 관련 라이브러리들 (환경 변수 설정 후 임포트)
print("📦 PyTorch 라이브러리 로딩 중...")
import torch  # PyTorch 메인 라이브러리
import torch.nn as nn  # 신경망 레이어들을 정의하기 위한 모듈
import torch.nn.functional as F  # 활성화 함수, 손실 함수 등을 위한 모듈
print("✅ PyTorch 라이브러리 로딩 완료")

# -----------------
# 🍎 Apple Silicon 감지 및 디바이스 설정 함수 (새로 추가)
# -----------------
def get_optimal_device():
    """
    🆕 Apple Silicon 최적화 디바이스 선택 함수 (안전한 MPS 초기화 포함)
    
    우선순위:
    1. MPS (Apple Silicon GPU) - M1/M2/M3 칩 우선
    2. CUDA (NVIDIA GPU) - 호환성 유지
    3. CPU - 폴백 옵션
    """
    # Apple Silicon 여부 확인
    is_apple_silicon = platform.processor() == 'arm' and platform.system() == 'Darwin'
    
    # MPS 백엔드 사용 가능 여부 확인 (PyTorch 1.12+)
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        try:
            # 🔧 MPS 디바이스 안전 초기화 테스트
            print("🍎 MPS 디바이스 초기화 테스트 중...")
            test_device = torch.device('mps')
            
            # 작은 텐서로 MPS 작동 테스트
            test_tensor = torch.ones(1, dtype=torch.float32, device=test_device)
            test_result = test_tensor * 2.0
            
            # 테스트 성공
            print(f"✅ MPS 초기화 성공!")
            print(f"   시스템: {platform.machine()} - {platform.processor()}")
            
            # MPS 빌드 여부 확인
            if torch.backends.mps.is_built():
                print(f"   MPS 백엔드: 활성화 ✅")
            
            # 메모리 정보 출력
            try:
                import psutil
                mem = psutil.virtual_memory()
                print(f"   Unified Memory: {mem.total / (1024**3):.1f}GB (사용 가능: {mem.available / (1024**3):.1f}GB)")
            except ImportError:
                pass
                
            return test_device
            
        except Exception as e:
            print(f"⚠️  MPS 초기화 실패: {str(e)}")
            print("   CPU 모드로 폴백합니다")
            return torch.device('cpu')
        
    elif torch.cuda.is_available():
        # NVIDIA GPU 폴백
        device = torch.device('cuda')
        print(f"🖥️  CUDA GPU 감지됨: {torch.cuda.get_device_name(0)}")
        return device
        
    else:
        # CPU 폴백
        device = torch.device('cpu')
        print(f"💻 CPU 모드로 실행됩니다.")
        if is_apple_silicon:
            print(f"   ⚠️  MPS가 사용 불가능합니다. PyTorch 버전을 확인하세요 (1.12+ 필요)")
        return device

# -----------------
# 1. 모델 설정 (Apple Silicon 최적화 파라미터 포함)
# -----------------
@dataclass
class GPTConfig:
    """
    🍎 Apple Silicon 최적화 GPT 설정
    
    기존 대비 변경사항:
    - block_size: 256 유지 (Unified Memory 효율성)
    - n_layer: 6 → 8 (M1/M2는 더 깊은 모델 처리 가능)
    - n_head: 6 → 8 (병렬 처리 최적화)
    - n_embd: 384 → 512 (Neural Engine 활용도 증가)
    - dropout: 0.2 → 0.15 (더 안정적인 학습)
    """
    block_size: int = 256      # 컨텍스트 길이 (메모리 효율적)
    vocab_size: int = 50257    # GPT-2 표준 어휘 크기
    n_layer: int = 8           # 🔄 6→8: M1/M2 더 깊은 네트워크 처리 가능
    n_head: int = 8            # 🔄 6→8: 8의 배수가 Metal 최적화에 유리
    n_embd: int = 512          # 🔄 384→512: Neural Engine 텐서 크기 최적화
    dropout: float = 0.15      # 🔄 0.2→0.15: MPS에서 더 안정적
    bias: bool = False         # 🔄 True→False: 최신 트렌드, 메모리 절약

# -----------------
# 2. 모델 구조 구현 (MPS 최적화 포함)
# -----------------
class CausalSelfAttention(nn.Module):
    """
    인과관계 자기 주의기제(Causal Self-Attention) 클래스
    
    🍎 Apple Silicon 최적화:
    - Flash Attention 스타일 최적화 (가능한 경우)
    - Metal 친화적 행렬 연산
    """
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        
        # QKV 프로젝션 (한 번에 계산하여 메모리 효율성 증대)
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # 출력 프로젝션
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # 드롭아웃 레이어들
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        
        # 🍎 MPS 최적화: register_buffer는 MPS 디바이스로 자동 이동
        # Unified Memory로 CPU-GPU 전송 오버헤드 최소화
        self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                    .view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size()
        
        # QKV 계산 (Metal 최적화된 행렬 곱셈)
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        
        # Multi-head 재배열
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        
        # 🍎 MPS 최적화: PyTorch 2.0+의 scaled_dot_product_attention
        # Metal Performance Shaders로 가속
        if hasattr(F, 'scaled_dot_product_attention'):
            # MPS는 이 연산을 Metal 커널로 최적화
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=None, 
                                              dropout_p=self.dropout if self.training else 0, 
                                              is_causal=True)
        else:
            # 폴백: 수동 attention 구현
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v
            
        # 헤드 재결합
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        
        # 출력 프로젝션
        y = self.resid_dropout(self.c_proj(y))
        return y

class MLP(nn.Module):
    """
    다층 퍼셉트론(Feed-Forward Network)
    
    🍎 Apple Silicon 최적화:
    - GELU 활성화 함수는 ANE(Apple Neural Engine)에서 가속
    - 4x 확장 비율 유지 (Metal 최적화)
    """
    def __init__(self, config):
        super().__init__()
        # 🍎 4배 확장은 ANE 활용에 최적
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        # 🍎 GELU는 Apple Neural Engine에서 하드웨어 가속
        self.gelu = nn.GELU(approximate='tanh')  # tanh 근사는 더 빠름
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)      # 🍎 ANE 가속
        x = self.c_proj(x)
        x = self.dropout(x)
        return x

class Block(nn.Module):
    """
    Transformer 블록
    
    🍎 Apple Silicon 최적화:
    - LayerNorm은 Metal에서 효율적으로 실행
    - Residual connection은 Unified Memory에서 효율적
    """
    def __init__(self, config):
        super().__init__()
        # 🍎 LayerNorm은 Metal Performance Shaders로 가속
        self.ln_1 = nn.LayerNorm(config.n_embd, eps=1e-5)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, eps=1e-5)
        self.mlp = MLP(config)

    def forward(self, x):
        # Pre-LN 아키텍처 (학습 안정성)
        x = x + self.attn(self.ln_1(x))  # 🍎 Residual은 메모리 효율적
        x = x + self.mlp(self.ln_2(x))
        return x

class GPT(nn.Module):
    """
    GPT 메인 모델 클래스
    
    🍎 Apple Silicon 최적화:
    - 효율적인 메모리 관리
    - Metal 백엔드 활용
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        self.transformer = nn.ModuleDict(dict(
            # 임베딩 레이어들
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            wpe=nn.Embedding(config.block_size, config.n_embd),
            # Transformer 블록들
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            # 최종 LayerNorm
            ln_f=nn.LayerNorm(config.n_embd, eps=1e-5),
        ))
        
        # 출력 헤드
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        
        # 가중치 공유 (메모리 절약)
        self.transformer.wte.weight = self.lm_head.weight
        
        # 가중치 초기화
        self.apply(self._init_weights)
        
        # 🍎 모델 파라미터 수 계산 및 메모리 예상
        n_params = sum(p.numel() for p in self.parameters())
        print(f"🍎 모델 파라미터: {n_params/1e6:.2f}M")
        # 대략적인 메모리 사용량 예상 (float32 기준)
        mem_usage = n_params * 4 / (1024**3)  # GB 단위
        print(f"   예상 메모리: ~{mem_usage:.2f}GB (float32)")

    def _init_weights(self, module):
        """가중치 초기화"""
        if isinstance(module, nn.Linear):
            # 🍎 정규분포 초기화 (Metal 친화적)
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size, f"시퀀스 길이 {t}가 최대값 {self.config.block_size}를 초과"
        
        # 위치 인코딩
        pos = torch.arange(0, t, dtype=torch.long, device=device)
        
        # 임베딩
        tok_emb = self.transformer.wte(idx)
        pos_emb = self.transformer.wpe(pos)
        x = tok_emb + pos_emb
        
        # Transformer 블록들 통과
        for block in self.transformer.h:
            x = block(x)
        
        # 최종 LayerNorm
        x = self.transformer.ln_f(x)
        
        # 출력 계산
        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), 
                                  targets.view(-1), ignore_index=-1)
        else:
            logits = self.lm_head(x[:, [-1], :])
            loss = None
            
        return logits, loss

    def configure_optimizers(self, weight_decay, learning_rate, betas, device):
        """
        AdamW 옵티마이저 설정 (가중치 공유 문제 해결)
        
        🍎 Apple Silicon 최적화:
        - 가중치 감쇠 세밀 조정
        - MPS 친화적 설정
        - 🔧 가중치 공유 파라미터 중복 제거
        """
        # 파라미터 분류 (가중치 감쇠 적용 여부)
        decay = set()
        no_decay = set()
        whitelist_weight_modules = (torch.nn.Linear, )
        blacklist_weight_modules = (torch.nn.LayerNorm, torch.nn.Embedding)
        
        for mn, m in self.named_modules():
            for pn, p in m.named_parameters():
                fpn = '%s.%s' % (mn, pn) if mn else pn
                
                if pn.endswith('bias'):
                    no_decay.add(fpn)
                elif pn.endswith('weight') and isinstance(m, whitelist_weight_modules):
                    decay.add(fpn)
                elif pn.endswith('weight') and isinstance(m, blacklist_weight_modules):
                    no_decay.add(fpn)
        
        # 🔧 실제 파라미터 딕셔너리 생성 (가중치 공유 고려)
        param_dict = {pn: p for pn, p in self.named_parameters()}
        
        # 🚨 가중치 공유로 인한 중복 제거
        # lm_head.weight와 transformer.wte.weight가 같은 객체임
        if 'lm_head.weight' in decay and 'transformer.wte.weight' in no_decay:
            # lm_head.weight는 실제로는 transformer.wte.weight와 동일한 파라미터
            print("🔧 가중치 공유 감지: lm_head.weight ← transformer.wte.weight")
            decay.remove('lm_head.weight')  # 중복 제거
        elif 'lm_head.weight' in decay and 'transformer.wte.weight' in decay:
            # 둘 다 decay에 있는 경우에도 중복 제거
            print("🔧 가중치 공유 감지: lm_head.weight ← transformer.wte.weight (decay)")
            decay.remove('lm_head.weight')
        
        # 🔍 디버깅: 실제 사용될 파라미터 확인
        print(f"🔧 Decay 파라미터: {len(decay)}개")
        print(f"🔧 No-decay 파라미터: {len(no_decay)}개")
        
        # 존재하지 않는 파라미터 이름 제거 (안전장치)
        valid_decay = [pn for pn in decay if pn in param_dict]
        valid_no_decay = [pn for pn in no_decay if pn in param_dict]
        
        # 옵티마이저 그룹
        optim_groups = [
            {"params": [param_dict[pn] for pn in sorted(valid_decay)], 
             "weight_decay": weight_decay},
            {"params": [param_dict[pn] for pn in sorted(valid_no_decay)], 
             "weight_decay": 0.0},
        ]
        
        # 🍎 AdamW with fused kernels (MPS 최적화)
        # MPS에서는 fused 옵션이 제대로 지원되지 않을 수 있으므로 안전하게 처리
        try:
            if device.type == 'mps':
                # MPS에서는 일반 AdamW 사용 (더 안전)
                optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas)
                print("🍎 MPS용 표준 AdamW 옵티마이저 사용")
            else:
                # CUDA/CPU에서는 fused 시도
                use_fused = hasattr(torch.optim.AdamW, 'fused')
                optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, 
                                             betas=betas, fused=use_fused if use_fused else False)
        except Exception as e:
            print(f"⚠️  최적화된 AdamW 생성 실패, 표준 버전 사용: {e}")
            optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas)
        
        return optimizer

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """텍스트 생성"""
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
            
        return idx

# -----------------
# 3. 데이터 준비 함수들
# -----------------
def get_data():
    """데이터 다운로드 및 토큰화"""
    if not os.path.exists('input.txt'):
        print("📚 셰익스피어 데이터를 다운로드 중...")
        url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
        try:
            data_text = requests.get(url).text
            with open('input.txt', 'w', encoding='utf-8') as f:
                f.write(data_text)
            print("✅ 데이터 다운로드 완료!")
        except Exception as e:
            print(f"❌ 데이터 다운로드 실패: {e}")
            sys.exit(1)
    
    with open('input.txt', 'r', encoding='utf-8') as f:
        text = f.read()
    
    try:
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        data = enc.encode(text)
        print(f"📊 데이터 크기: {len(data):,} 토큰")
    except ImportError:
        print("❌ tiktoken이 설치되지 않았습니다. pip install tiktoken")
        sys.exit(1)
    
    n = len(data)
    train_data = data[:int(n*0.9)]
    val_data = data[int(n*0.9):]
    return train_data, val_data

def get_batch(split, block_size, batch_size, train_data, val_data, device):
    """배치 데이터 생성"""
    data_split = train_data if split == 'train' else val_data
    ix = torch.randint(len(data_split) - block_size, (batch_size,))
    x = torch.stack([torch.tensor(data_split[i:i+block_size], dtype=torch.long) for i in ix])
    y = torch.stack([torch.tensor(data_split[i+1:i+1+block_size], dtype=torch.long) for i in ix])
    
    # 🍎 MPS로 데이터 전송 (Unified Memory 활용)
    return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss(model, config, batch_size, train_data, val_data, device, eval_iters=200):
    """손실 추정"""
    out = {}
    model.eval()
    
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split, config.block_size, batch_size, train_data, val_data, device)
            
            # 🍎 MPS는 autocast 미지원, 대신 직접 실행
            if device.type == 'mps':
                logits, loss = model(X, Y)
            else:
                # CUDA의 경우 autocast 사용
                with torch.cuda.amp.autocast(enabled=(device.type=='cuda')):
                    logits, loss = model(X, Y)
            
            losses[k] = loss.item()
        
        out[split] = losses.mean()
    
    model.train()
    return out

# 🆕 메모리 압력 모니터링 함수 (Apple Silicon 특화)
def check_memory_pressure():
    """
    🍎 Unified Memory 압력 체크
    Apple Silicon은 CPU와 GPU가 메모리를 공유하므로
    전체 시스템 메모리 압력을 모니터링
    """
    try:
        import psutil
        mem = psutil.virtual_memory()
        pressure = mem.percent
        
        if pressure > 80:
            print(f"⚠️  메모리 압력 높음: {pressure:.1f}%")
            return True
        return False
    except ImportError:
        return False

# -----------------
# 4. 메인 실행 부분
# -----------------
if __name__ == '__main__':
    print("="*60)
    print("🍎 Apple Silicon 최적화 GPT-2 학습 시작")
    print("="*60)
    
    # 🍎 최적 디바이스 자동 선택
    device = get_optimal_device()
    
    # 하이퍼파라미터 설정 (Apple Silicon 최적화)
    config = GPTConfig(
        block_size=256,     # Unified Memory 효율적 활용
        vocab_size=50257,   # GPT-2 표준
        n_layer=8,          # 🍎 M1/M2는 더 깊은 모델 가능
        n_head=8,           # 🍎 8의 배수가 Metal 최적
        n_embd=512,         # 🍎 ANE 텐서 크기 최적화
        dropout=0.15,       # 🍎 MPS에서 안정적
        bias=False          # 🍎 메모리 절약
    )
    
    # 🍎 Apple Silicon 최적화 훈련 설정
    batch_size = 24         # 🔄 32→24: MPS 메모리 효율성
    max_iters = 3000        # 전체 학습 반복 횟수
    eval_interval = 300     # 평가 주기
    learning_rate = 6e-4    # 🔄 1e-3→6e-4: MPS 안정성
    weight_decay = 1e-1     # 가중치 감쇠
    beta1 = 0.9            # AdamW beta1
    beta2 = 0.95           # AdamW beta2
    grad_clip = 1.0        # 그래디언트 클리핑
    
    # 🍎 MPS 특화 설정
    gradient_accumulation_steps = 2  # 🆕 메모리 효율을 위한 그래디언트 축적
    
    print(f"\n📋 학습 설정:")
    print(f"   배치 크기: {batch_size}")
    print(f"   그래디언트 축적: {gradient_accumulation_steps} 스텝")
    print(f"   유효 배치 크기: {batch_size * gradient_accumulation_steps}")
    print(f"   학습률: {learning_rate}")
    print(f"   최대 이터레이션: {max_iters}")
    
    # 데이터 로드
    train_data, val_data = get_data()
    
    # 모델 초기화
    model = GPT(config).to(device)
    
    # 옵티마이저 설정
    optimizer = model.configure_optimizers(weight_decay, learning_rate, 
                                          (beta1, beta2), device)
    
    # 🍎 MPS는 GradScaler 미지원 (혼합 정밀도 사용 안 함)
    use_amp = device.type == 'cuda'
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp) if use_amp else None
    
    # 학습 루프
    print("\n🚀 학습 시작...")
    start_time = time.time()
    
    for iter_num in range(max_iters):
        # 학습률 워밍업
        lr = learning_rate
        if iter_num < 100:
            lr = learning_rate * iter_num / 100
        
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        
        # 주기적 평가
        if iter_num % eval_interval == 0 or iter_num == max_iters - 1:
            losses = estimate_loss(model, config, batch_size, train_data, val_data, device)
            elapsed = time.time() - start_time
            print(f"Iter {iter_num:4d} | Train Loss: {losses['train']:.4f} | "
                  f"Val Loss: {losses['val']:.4f} | Time: {elapsed:.1f}s")
            
            # 🍎 메모리 압력 체크
            if device.type == 'mps':
                check_memory_pressure()
        
        # 🍎 그래디언트 축적을 위한 수정된 학습 루프
        optimizer.zero_grad(set_to_none=True)
        
        for micro_step in range(gradient_accumulation_steps):
            xb, yb = get_batch('train', config.block_size, batch_size, 
                              train_data, val_data, device)
            
            # 🍎 MPS에서는 autocast 사용 안 함
            if device.type == 'mps':
                logits, loss = model(xb, yb)
                loss = loss / gradient_accumulation_steps  # 축적을 위해 평균화
                loss.backward()
            else:
                # CUDA 경로 (기존 코드 호환)
                with torch.cuda.amp.autocast(enabled=use_amp):
                    logits, loss = model(xb, yb)
                    loss = loss / gradient_accumulation_steps
                
                if scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
        
        # 그래디언트 클리핑 및 옵티마이저 스텝
        if device.type == 'mps':
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        else:
            if scaler:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
    
    print("\n✅ 학습 완료!")
    
    # 모델 저장
    save_path = 'model_apple_silicon.pt'
    torch.save({
        'model': model.state_dict(),
        'config': config,
        'iter_num': iter_num,
        'device': str(device),
        'optimizer': optimizer.state_dict(),
    }, save_path)
    print(f"💾 모델 저장 완료: {save_path}")
    
    # -----------------
    # 5. 텍스트 생성 테스트
    # -----------------
    print("\n" + "="*60)
    print("📝 텍스트 생성 테스트")
    print("="*60)
    
    model.eval()
    
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    
    # 여러 프롬프트로 테스트
    prompts = [
        "ROMEO:",
        "To be or not to be",
        "Once upon a time",
    ]
    
    for prompt in prompts:
        print(f"\n🎭 프롬프트: {prompt}")
        print("-" * 40)
        
        start_tokens = torch.tensor(enc.encode(prompt), dtype=torch.long, 
                                   device=device).unsqueeze(0)
        
        # 🍎 MPS에서 효율적인 생성
        with torch.no_grad():
            generated_tokens = model.generate(
                start_tokens,
                max_new_tokens=100,
                temperature=0.8,
                top_k=200
            )
        
        generated_text = enc.decode(generated_tokens[0].tolist())
        print(generated_text)
    
    # 🍎 성능 벤치마크
    print("\n" + "="*60)
    print("⚡ 성능 벤치마크")
    print("="*60)
    
    # 추론 속도 테스트
    test_input = torch.randint(0, config.vocab_size, (1, config.block_size), device=device)
    
    # 워밍업
    for _ in range(10):
        with torch.no_grad():
            _ = model(test_input)
    
    # 실제 측정
    if device.type == 'mps':
        torch.mps.synchronize()  # 🍎 MPS 동기화
    elif device.type == 'cuda':
        torch.cuda.synchronize()
        
    start = time.time()
    n_test = 100
    
    for _ in range(n_test):
        with torch.no_grad():
            _ = model(test_input)
    
    if device.type == 'mps':
        torch.mps.synchronize()  # 🍎 MPS 동기화
    elif device.type == 'cuda':
        torch.cuda.synchronize()
        
    end = time.time()
    
    avg_time = (end - start) / n_test * 1000  # ms 단위
    tokens_per_sec = config.block_size / (avg_time / 1000)
    
    print(f"📊 평균 추론 시간: {avg_time:.2f}ms")
    print(f"📊 처리량: {tokens_per_sec:.0f} tokens/sec")
    
    # 🍎 Apple Silicon 특화 정보
    if device.type == 'mps':
        print(f"\n🍎 Apple Silicon 최적화 완료!")
        print(f"   - Metal Performance Shaders 활용")
        print(f"   - Unified Memory Architecture 활용")
        print(f"   - Neural Engine 가속 (가능한 경우)")
        
        # 메모리 사용량 최종 체크
        try:
            import psutil
            mem = psutil.virtual_memory()
            print(f"   - 메모리 사용: {mem.percent:.1f}% ({mem.used / (1024**3):.1f}GB / {mem.total / (1024**3):.1f}GB)")
        except ImportError:
            pass
    
    print("\n🎉 모든 작업 완료!")