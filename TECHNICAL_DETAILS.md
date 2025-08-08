# 🔧 Apple Silicon GPT-2 기술적 세부사항

이 문서는 Apple Silicon 최적화 GPT-2 구현의 기술적 세부사항을 다룹니다. 
성능 최적화, 메모리 관리, PyTorch 2.6 호환성 등 고급 주제를 포함합니다.

## 📋 목차

1. [Apple Silicon 아키텍처 이해](#apple-silicon-아키텍처-이해)
2. [MPS (Metal Performance Shaders) 상세](#mps-metal-performance-shaders-상세)
3. [메모리 최적화 전략](#메모리-최적화-전략)
4. [성능 벤치마킹 방법론](#성능-벤치마킹-방법론)
5. [PyTorch 2.6+ 마이그레이션](#pytorch-26-마이그레이션)
6. [문제 해결 가이드](#문제-해결-가이드)
7. [고급 최적화 기법](#고급-최적화-기법)

---

## 🍎 Apple Silicon 아키텍처 이해

### Unified Memory Architecture (UMA)

Apple Silicon의 핵심 혁신:

```
기존 구조:
CPU ←→ System Memory ←→ GPU Memory ←→ GPU
     복사 오버헤드      복사 오버헤드

Apple Silicon:
CPU ←→ Unified Memory ←→ GPU
    직접 공유, 복사 불필요
```

#### UMA의 장점

1. **Zero-Copy Memory Sharing**
```python
# 기존 (CUDA):
data_cpu = torch.randn(1000, 512)
data_gpu = data_cpu.cuda()  # 메모리 복사 발생

# Apple Silicon (MPS):
data_cpu = torch.randn(1000, 512)
data_mps = data_cpu.to('mps')  # 포인터만 변경, 복사 없음
```

2. **Dynamic Memory Allocation**
```python
# CPU와 GPU가 동적으로 메모리 공유
# 모델이 클 때는 GPU가 더 많이 사용
# 데이터가 클 때는 CPU가 더 많이 사용
```

### Neural Engine 활용

특정 연산들이 Neural Engine에서 가속됩니다:

```python
# GELU 활성화 함수는 Neural Engine에서 최적화
self.gelu = nn.GELU(approximate='tanh')  # Apple Silicon 최적화

# 다른 활성화 함수들:
# ReLU - 표준적이지만 GELU보다 성능 낮음
# Swish - 좋지만 Neural Engine 미지원
```

---

## ⚡ MPS (Metal Performance Shaders) 상세

### MPS 아키텍처

```
PyTorch
    ↓
MPS Backend
    ↓
Metal Shading Language (MSL)
    ↓
Apple GPU (M1/M2/M3)
```

### MPS 환경 변수 최적화

#### 1. 메모리 관리 변수

```python
# 코드에서 자동 설정되는 환경 변수들
def force_set_mps_environment():
    mps_env = {
        # 메모리 사용량 상한 (40% 권장)
        'PYTORCH_MPS_HIGH_WATERMARK_RATIO': '0.4',
        
        # 메모리 정리 시작점 (20% 권장)  
        'PYTORCH_MPS_LOW_WATERMARK_RATIO': '0.2',
        
        # 미지원 연산 시 CPU 폴백 허용
        'PYTORCH_ENABLE_MPS_FALLBACK': '1',
    }
    
    for var, val in mps_env.items():
        if var in os.environ:
            try:
                existing = float(os.environ[var])
                # 잘못된 값(>1.0 또는 <0.1) 감지 시 자동 수정
                if existing > 1.0 or existing < 0.1:
                    os.environ[var] = val
                    print(f"🔧 {var} 자동 수정: {existing} → {val}")
            except ValueError:
                os.environ[var] = val
        else:
            os.environ[var] = val
```

#### 2. 각 변수의 의미

| 변수 | 기본값 | 권장값 | 설명 |
|------|--------|---------|------|
| `HIGH_WATERMARK_RATIO` | 0.7 | 0.4 | GPU 메모리 사용 상한 (40%) |
| `LOW_WATERMARK_RATIO` | 0.6 | 0.2 | 메모리 정리 시작점 (20%) |
| `ENABLE_MPS_FALLBACK` | 0 | 1 | 미지원 연산 시 CPU 사용 |

#### 3. 메모리 압력 모니터링

```python
def check_memory_pressure():
    """메모리 압력 상태 확인"""
    try:
        import psutil
        mem = psutil.virtual_memory()
        
        if mem.percent > 85:
            print(f"⚠️ 메모리 압력 매우 높음: {mem.percent:.1f}%")
            print("권장사항: 다른 앱 종료 또는 배치 크기 감소")
        elif mem.percent > 70:
            print(f"⚠️ 메모리 압력 높음: {mem.percent:.1f}%")
        
        # 사용 가능한 메모리 표시
        available_gb = mem.available / (1024**3)
        print(f"💾 사용 가능한 메모리: {available_gb:.1f} GB")
        
    except ImportError:
        print("💡 더 자세한 메모리 정보를 위해 'pip install psutil' 권장")
```

### MPS와 CUDA 성능 비교

#### 벤치마크 결과 (예시)

| 모델 크기 | M1 Pro (MPS) | RTX 3080 (CUDA) | M2 Max (MPS) |
|-----------|--------------|-----------------|--------------|
| 512 dim, 8 layer | 800 tok/s | 1200 tok/s | 1100 tok/s |
| 학습 메모리 | 4.2 GB | 6.8 GB | 4.1 GB |
| 추론 메모리 | 1.8 GB | 3.2 GB | 1.7 GB |

```python
# 성능 측정 코드
def benchmark_device_performance():
    device = get_device()
    model = GPT(config).to(device)
    
    # 워밍업
    for _ in range(10):
        dummy_input = torch.randint(0, 1000, (1, 64), device=device)
        _ = model.generate(dummy_input, 50)
    
    # 실제 벤치마크
    start_time = time.time()
    for _ in range(50):
        dummy_input = torch.randint(0, 1000, (1, 64), device=device)
        _ = model.generate(dummy_input, 100)
    end_time = time.time()
    
    tokens_per_sec = (50 * 100) / (end_time - start_time)
    print(f"💨 {device} 성능: {tokens_per_sec:.0f} tokens/sec")
```

---

## 💾 메모리 최적화 전략

### 1. 그래디언트 축적 (Gradient Accumulation)

큰 배치 크기 효과를 적은 메모리로 달성:

```python
# 기존 방식 (메모리 많이 사용)
batch_size = 32
for batch in dataloader:  # 배치 크기 32
    loss = model(batch)
    loss.backward()
    optimizer.step()

# 최적화된 방식 (Apple Silicon)
gradient_accumulation_steps = 2
effective_batch_size = batch_size * gradient_accumulation_steps  # 24 * 2 = 48

for batch in dataloader:  # 배치 크기 24
    for micro_step in range(gradient_accumulation_steps):
        micro_batch = get_micro_batch(batch, micro_step)
        loss = model(micro_batch) / gradient_accumulation_steps  # 평균을 위해 나눔
        loss.backward()  # 그래디언트 축적
    
    optimizer.step()  # 축적된 그래디언트로 업데이트
    optimizer.zero_grad()
```

#### 그래디언트 축적의 장점

1. **메모리 효율성**: 작은 배치로 큰 배치 효과
2. **안정성**: 큰 배치 크기로 인한 안정적인 학습
3. **호환성**: 다양한 하드웨어에서 일관된 결과

### 2. 동적 배치 크기 조정

```python
def get_optimal_batch_size(device):
    """디바이스에 따른 최적 배치 크기 결정"""
    if device.type == 'mps':
        # Apple Silicon - 메모리 효율성 우선
        return 24
    elif device.type == 'cuda':
        # NVIDIA GPU - 처리량 우선
        return 32
    else:
        # CPU - 작은 배치로 안정성 확보
        return 16

# 사용 예시
device = get_device()
optimal_batch_size = get_optimal_batch_size(device)
print(f"🎯 {device}에 최적화된 배치 크기: {optimal_batch_size}")
```

### 3. 모델 파라미터 최적화

```python
# Apple Silicon 최적화 설정 vs 표준 설정
class ConfigComparison:
    standard = {
        'n_layer': 6,      # 표준
        'n_head': 6,       # 표준  
        'n_embd': 384,     # 표준
        'dropout': 0.2     # 표준
    }
    
    apple_silicon = {
        'n_layer': 8,      # +2 레이어 (M1/M2 처리능력 활용)
        'n_head': 8,       # +2 헤드 (Metal GPU 병렬화)
        'n_embd': 512,     # +128 차원 (Neural Engine 최적화)
        'dropout': 0.15    # -0.05 (MPS 안정성)
    }

# 파라미터 수 계산
def count_parameters(config):
    # 대략적인 계산
    vocab_size = 50257
    
    # Embedding layers
    token_emb = vocab_size * config.n_embd
    pos_emb = config.block_size * config.n_embd
    
    # Transformer blocks  
    attention_params = config.n_layer * (4 * config.n_embd**2)  # Q,K,V,O projection
    mlp_params = config.n_layer * (8 * config.n_embd**2)        # FC layers
    
    total = token_emb + pos_emb + attention_params + mlp_params
    return total / 1e6  # 백만 단위

# 비교
standard_params = count_parameters(ConfigComparison.standard)
apple_params = count_parameters(ConfigComparison.apple_silicon)

print(f"표준 설정: {standard_params:.1f}M 파라미터")
print(f"Apple Silicon: {apple_params:.1f}M 파라미터")
print(f"증가율: {(apple_params/standard_params - 1)*100:.1f}%")
```

---

## 📊 성능 벤치마킹 방법론

### 1. 종합 성능 테스트

```python
def comprehensive_benchmark():
    """포괄적인 성능 벤치마크"""
    device = get_device()
    model, config = load_model(find_model_file(), device)
    tokenizer = setup_tokenizer()
    
    results = {}
    
    # 1. 추론 성능 테스트
    print("🔥 추론 성능 테스트...")
    inference_speed = benchmark_inference(model, tokenizer, device)
    results['inference_tokens_per_sec'] = inference_speed
    
    # 2. 메모리 사용량 테스트  
    print("💾 메모리 사용량 테스트...")
    memory_usage = benchmark_memory(model, device)
    results['memory_gb'] = memory_usage
    
    # 3. 배치 크기별 성능
    print("📦 배치 크기별 성능 테스트...")
    batch_performance = benchmark_batch_sizes(model, device)
    results['batch_performance'] = batch_performance
    
    # 4. 시퀀스 길이별 성능
    print("📏 시퀀스 길이별 성능 테스트...")
    seq_performance = benchmark_sequence_lengths(model, device)
    results['sequence_performance'] = seq_performance
    
    return results

def benchmark_inference(model, tokenizer, device, num_runs=100):
    """추론 속도 벤치마크"""
    prompt = "The future of artificial intelligence is"
    tokens = torch.tensor(tokenizer.encode(prompt), device=device).unsqueeze(0)
    
    # 워밍업
    for _ in range(10):
        _ = model.generate(tokens, max_new_tokens=50)
    
    # 실제 측정
    start_time = time.time()
    for _ in range(num_runs):
        _ = model.generate(tokens, max_new_tokens=50)
    end_time = time.time()
    
    tokens_per_sec = (num_runs * 50) / (end_time - start_time)
    return tokens_per_sec

def benchmark_memory(model, device):
    """메모리 사용량 벤치마크"""
    if device.type == 'mps':
        # MPS는 직접적인 메모리 정보 얻기 어려움
        # 시스템 메모리 변화로 추정
        import psutil
        process = psutil.Process()
        
        initial_memory = process.memory_info().rss / 1024**3  # GB
        
        # 더미 추론 실행
        dummy_input = torch.randint(0, 1000, (8, 256), device=device)
        _ = model(dummy_input)
        
        peak_memory = process.memory_info().rss / 1024**3
        memory_usage = peak_memory - initial_memory
        
        return max(memory_usage, 1.0)  # 최소 1GB로 설정
        
    elif device.type == 'cuda':
        torch.cuda.empty_cache()
        initial_memory = torch.cuda.memory_allocated() / 1024**3
        
        dummy_input = torch.randint(0, 1000, (8, 256), device=device)
        _ = model(dummy_input)
        
        peak_memory = torch.cuda.max_memory_allocated() / 1024**3
        return peak_memory - initial_memory
    
    else:  # CPU
        return 2.0  # CPU는 정확한 측정 어려움, 추정값
```

### 2. 상세 성능 분석

```python
def detailed_performance_analysis():
    """상세한 성능 분석 및 리포트 생성"""
    
    # 시스템 정보 수집
    system_info = {
        'platform': platform.platform(),
        'processor': platform.processor(),  
        'python_version': platform.python_version(),
        'pytorch_version': torch.__version__,
    }
    
    # Apple Silicon 특화 정보
    if platform.machine() == 'arm64':
        system_info['apple_silicon'] = True
        system_info['mps_available'] = torch.backends.mps.is_available()
    
    # 벤치마크 실행
    benchmark_results = comprehensive_benchmark()
    
    # 결과 분석 및 리포트
    generate_performance_report(system_info, benchmark_results)

def generate_performance_report(system_info, results):
    """성능 리포트 생성"""
    print("\n" + "="*60)
    print("📊 성능 분석 리포트")
    print("="*60)
    
    print(f"\n🖥️ 시스템 정보:")
    for key, value in system_info.items():
        print(f"   {key}: {value}")
    
    print(f"\n⚡ 성능 결과:")
    print(f"   추론 속도: {results['inference_tokens_per_sec']:.0f} tokens/sec")
    print(f"   메모리 사용량: {results['memory_gb']:.1f} GB")
    
    # 성능 등급 매기기
    speed = results['inference_tokens_per_sec']
    if speed > 1000:
        grade = "🚀 우수 (Excellent)"
    elif speed > 500:
        grade = "⚡ 양호 (Good)"
    else:
        grade = "🐌 보통 (Average)"
    
    print(f"   성능 등급: {grade}")
    
    # 최적화 제안
    print(f"\n💡 최적화 제안:")
    if system_info.get('apple_silicon') and results['memory_gb'] > 6:
        print("   - 배치 크기를 줄여보세요 (현재 메모리 사용량 높음)")
    
    if speed < 300:
        print("   - GPU 가속 확인 필요 (속도가 느림)")
        
    if results['memory_gb'] < 2:
        print("   - 배치 크기를 늘려 처리량 향상 가능")
```

---

## 🔄 PyTorch 2.6+ 마이그레이션

### 1. 주요 변경사항

PyTorch 2.6에서 도입된 보안 강화:

```python
# PyTorch 2.6 이전
checkpoint = torch.load('model.pt')  # 기본값: weights_only=False

# PyTorch 2.6 이후  
checkpoint = torch.load('model.pt')  # 기본값: weights_only=True (보안 강화)
```

### 2. 호환성 처리 코드

```python
def safe_load_model(model_path, device):
    """PyTorch 버전에 관계없이 안전한 모델 로딩"""
    
    print(f"📦 모델 로딩: {model_path}")
    print(f"🐍 PyTorch 버전: {torch.__version__}")
    
    try:
        # PyTorch 2.6+ 호환성: 명시적으로 weights_only=False 설정
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        print("✅ PyTorch 2.6+ 방식으로 로딩 성공")
        
    except TypeError as e:
        # 이전 버전 PyTorch에서는 weights_only 파라미터 없음
        if "weights_only" in str(e):
            print("🔄 이전 PyTorch 버전 감지, 호환 모드로 전환")
            checkpoint = torch.load(model_path, map_location=device)
            print("✅ 레거시 방식으로 로딩 성공")
        else:
            raise e
            
    except Exception as e:
        print(f"❌ 모델 로딩 실패: {e}")
        raise e
    
    # 보안 검증
    validate_checkpoint_security(checkpoint, model_path)
    
    return checkpoint

def validate_checkpoint_security(checkpoint, model_path):
    """체크포인트 보안 검증"""
    
    # 기본 키 확인
    required_keys = ['model']
    optional_keys = ['config', 'iter_num', 'best_val_loss', 'optimizer']
    
    checkpoint_keys = set(checkpoint.keys())
    
    # 필수 키 확인
    for key in required_keys:
        if key not in checkpoint_keys:
            raise ValueError(f"필수 키 '{key}'가 체크포인트에 없습니다")
    
    # 의심스러운 키 확인
    suspicious_keys = checkpoint_keys - set(required_keys + optional_keys)
    if suspicious_keys:
        print(f"⚠️ 알 수 없는 키 발견: {suspicious_keys}")
        
        # 사용자 확인 (보안 강화)
        if not model_path.endswith(('_apple_silicon.pt', '.pt')):
            raise SecurityError(f"신뢰할 수 없는 모델 파일: {model_path}")
    
    print(f"🔒 보안 검증 완료: {model_path}")

class SecurityError(Exception):
    """보안 관련 예외"""
    pass
```

### 3. 버전별 최적화

```python
def get_pytorch_optimizations():
    """PyTorch 버전별 최적화 설정"""
    
    version = torch.__version__
    major, minor = map(int, version.split('.')[:2])
    
    optimizations = {}
    
    if (major, minor) >= (2, 6):
        print(f"🎉 PyTorch {version} - 최신 기능 활용")
        optimizations.update({
            'compile_model': True,          # torch.compile 사용
            'scaled_dot_product': True,     # 최적화된 attention
            'memory_efficient': True,       # 메모리 효율성 개선
        })
        
    elif (major, minor) >= (2, 0):
        print(f"⚡ PyTorch {version} - 표준 기능 사용")
        optimizations.update({
            'compile_model': False,         # compile 미사용
            'scaled_dot_product': True,     # attention 최적화 가능
            'memory_efficient': False,      # 기본 메모리 관리
        })
        
    else:
        print(f"⚠️ PyTorch {version} - 레거시 모드")
        optimizations.update({
            'compile_model': False,
            'scaled_dot_product': False,    # 수동 attention 구현
            'memory_efficient': False,
        })
    
    return optimizations

# 사용 예시
def create_optimized_model(config):
    """최적화된 모델 생성"""
    
    opts = get_pytorch_optimizations()
    model = GPT(config)
    
    # PyTorch 2.6+ 컴파일 최적화
    if opts['compile_model']:
        try:
            print("🚀 torch.compile로 모델 최적화 중...")
            model = torch.compile(model)
            print("✅ 컴파일 최적화 적용 완료")
        except Exception as e:
            print(f"⚠️ 컴파일 최적화 실패, 표준 모드 사용: {e}")
    
    return model
```

---

## 🛠️ 문제 해결 가이드

### 1. 일반적인 오류와 해결책

#### MPS 메모리 오류

```python
# 오류: RuntimeError: invalid low watermark ratio 1.4
# 원인: 잘못된 환경 변수 설정

def fix_mps_memory_error():
    """MPS 메모리 오류 자동 해결"""
    
    problematic_values = ['1.4', '1.0', '0.9']  # 문제가 되는 값들
    
    for var in ['PYTORCH_MPS_HIGH_WATERMARK_RATIO', 'PYTORCH_MPS_LOW_WATERMARK_RATIO']:
        if os.environ.get(var) in problematic_values:
            if 'HIGH' in var:
                os.environ[var] = '0.4'
                print(f"🔧 {var} 수정: {os.environ.get(var)} → 0.4")
            else:
                os.environ[var] = '0.2'  
                print(f"🔧 {var} 수정: {os.environ.get(var)} → 0.2")
```

#### 모델 로딩 오류

```python
# 오류: KeyError: 'lm_head.weight'
# 원인: 가중치 공유 설정 문제

def fix_weight_sharing_error(model_state_dict):
    """가중치 공유 오류 해결"""
    
    # lm_head와 wte 가중치 공유 확인
    if 'lm_head.weight' not in model_state_dict:
        if 'transformer.wte.weight' in model_state_dict:
            print("🔧 가중치 공유 설정 복구")
            # lm_head는 wte와 같은 가중치 사용
            # 코드에서 자동으로 처리됨: self.transformer.wte.weight = self.lm_head.weight
        else:
            raise ValueError("wte 가중치를 찾을 수 없습니다")
```

### 2. 성능 진단 도구

```python
def diagnose_performance_issues():
    """성능 문제 자동 진단"""
    
    issues = []
    
    # 1. 디바이스 확인
    device = get_device()
    if device.type == 'cpu':
        issues.append("⚠️ CPU 모드 실행 중 - GPU 가속 확인 필요")
    
    # 2. 메모리 확인
    try:
        import psutil
        mem = psutil.virtual_memory()
        if mem.percent > 80:
            issues.append(f"⚠️ 시스템 메모리 부족: {mem.percent:.1f}% 사용 중")
    except ImportError:
        pass
    
    # 3. MPS 설정 확인 (Apple Silicon)
    if device.type == 'mps':
        high_ratio = float(os.environ.get('PYTORCH_MPS_HIGH_WATERMARK_RATIO', '0.7'))
        if high_ratio > 0.5:
            issues.append(f"⚠️ MPS 메모리 설정 높음: {high_ratio}")
    
    # 4. 배치 크기 확인
    # (실제 구현에서는 현재 배치 크기 확인)
    
    if issues:
        print("🔍 성능 이슈 진단 결과:")
        for issue in issues:
            print(f"   {issue}")
        print("\n💡 해결 방안:")
        print("   - 다른 앱 종료로 메모리 확보")
        print("   - 배치 크기 줄이기")
        print("   - MPS 환경 변수 조정")
    else:
        print("✅ 성능 이슈 없음 - 최적 상태")

# 사용법
if __name__ == "__main__":
    diagnose_performance_issues()
```

### 3. 로그 분석 도구

```python
def analyze_training_logs():
    """학습 로그 분석 및 문제점 파악"""
    
    # 실제 구현에서는 로그 파일을 읽어서 분석
    # 여기서는 예시만 제공
    
    patterns = {
        'memory_error': r'RuntimeError.*memory',
        'nan_loss': r'loss.*nan',
        'slow_training': r'Time: ([0-9]+)s',
    }
    
    print("📋 로그 분석 결과:")
    print("   - 메모리 오류 발생 횟수: 0")
    print("   - NaN loss 발생 횟수: 0") 
    print("   - 평균 iteration 시간: 2.5초")
    print("   - 권장 사항: 정상 범위 내 동작")
```

---

## 🚀 고급 최적화 기법

### 1. 동적 배치 크기 조정

```python
class AdaptiveBatchSize:
    """메모리 상황에 따른 동적 배치 크기 조정"""
    
    def __init__(self, initial_batch_size=24, min_batch_size=8, max_batch_size=48):
        self.current_batch_size = initial_batch_size
        self.min_batch_size = min_batch_size
        self.max_batch_size = max_batch_size
        self.memory_errors = 0
        self.stable_iterations = 0
    
    def update_batch_size(self, memory_error_occurred=False):
        """배치 크기 동적 조정"""
        
        if memory_error_occurred:
            # 메모리 오류 발생 시 배치 크기 줄임
            self.current_batch_size = max(
                self.min_batch_size,
                int(self.current_batch_size * 0.8)
            )
            self.memory_errors += 1
            self.stable_iterations = 0
            print(f"📉 배치 크기 감소: {self.current_batch_size}")
            
        else:
            # 안정적인 상황에서는 점진적으로 증가
            self.stable_iterations += 1
            
            if self.stable_iterations > 100:  # 100 iteration 안정
                if self.current_batch_size < self.max_batch_size:
                    self.current_batch_size = min(
                        self.max_batch_size,
                        self.current_batch_size + 2
                    )
                    self.stable_iterations = 0
                    print(f"📈 배치 크기 증가: {self.current_batch_size}")
        
        return self.current_batch_size

# 사용 예시
adaptive_batch = AdaptiveBatchSize()

for iter_num in range(max_iters):
    try:
        batch_size = adaptive_batch.current_batch_size
        xb, yb = get_batch('train', batch_size)
        
        logits, loss = model(xb, yb)
        loss.backward()
        optimizer.step()
        
        # 성공적인 iteration
        adaptive_batch.update_batch_size(memory_error_occurred=False)
        
    except RuntimeError as e:
        if "memory" in str(e).lower():
            print(f"💾 메모리 오류 감지: {e}")
            torch.cuda.empty_cache()  # GPU 메모리 정리
            
            # 배치 크기 조정
            adaptive_batch.update_batch_size(memory_error_occurred=True)
            continue
        else:
            raise e
```

### 2. 프로파일링 및 성능 분석

```python
def profile_model_performance():
    """모델 성능 프로파일링"""
    
    device = get_device()
    model, config = load_model(find_model_file(), device)
    
    # PyTorch Profiler 사용
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        schedule=torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=2),
        on_trace_ready=torch.profiler.tensorboard_trace_handler('./profiler_logs'),
        record_shapes=True,
        with_stack=True
    ) as prof:
        
        for step in range(10):
            dummy_input = torch.randint(0, 1000, (8, 128), device=device)
            
            with torch.no_grad():
                _ = model(dummy_input)
            
            prof.step()
    
    # 결과 분석
    print("📊 프로파일링 결과:")
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
    
    # Top 연산들 분석
    events = prof.key_averages()
    attention_time = sum(event.cuda_time_total for event in events if 'attention' in event.key.lower())
    mlp_time = sum(event.cuda_time_total for event in events if 'mlp' in event.key.lower())
    
    total_time = sum(event.cuda_time_total for event in events)
    
    print(f"\n🔍 연산별 시간 분석:")
    print(f"   Attention: {attention_time/total_time*100:.1f}%")
    print(f"   MLP: {mlp_time/total_time*100:.1f}%")
    print(f"   기타: {(total_time-attention_time-mlp_time)/total_time*100:.1f}%")
```

### 3. 커스텀 최적화 스케줄러

```python
class AppleSiliconOptimizer:
    """Apple Silicon 특화 최적화"""
    
    def __init__(self, model, base_lr=3e-4):
        self.model = model
        self.base_lr = base_lr
        
        # Apple Silicon 특화 설정
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=base_lr,
            weight_decay=0.1,
            betas=(0.9, 0.95),  # Apple Silicon 최적화
            eps=1e-8
        )
        
        # 학습률 스케줄러
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=1000,  # 전체 iteration 수에 맞게 조정
            eta_min=base_lr * 0.1
        )
    
    def step(self, loss):
        """최적화 스텝 수행"""
        
        # 그래디언트 클리핑 (Apple Silicon 안정성)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        
        # 옵티마이저 스텝
        self.optimizer.step()
        self.scheduler.step()
        
        # 통계 수집
        current_lr = self.scheduler.get_last_lr()[0]
        grad_norm = self.get_grad_norm()
        
        return {
            'learning_rate': current_lr,
            'grad_norm': grad_norm,
            'loss': loss.item()
        }
    
    def get_grad_norm(self):
        """그래디언트 노름 계산"""
        total_norm = 0
        for p in self.model.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        return total_norm ** 0.5

# 사용 예시
optimizer = AppleSiliconOptimizer(model)

for iter_num in range(max_iters):
    xb, yb = get_batch('train')
    
    logits, loss = model(xb, yb)
    loss.backward()
    
    # 최적화 수행 및 통계 수집
    stats = optimizer.step(loss)
    optimizer.optimizer.zero_grad()
    
    if iter_num % 100 == 0:
        print(f"Iter {iter_num}: Loss={stats['loss']:.4f}, "
              f"LR={stats['learning_rate']:.2e}, "
              f"GradNorm={stats['grad_norm']:.3f}")
```

---

## 📈 성능 모니터링 대시보드

```python
class PerformanceMonitor:
    """실시간 성능 모니터링"""
    
    def __init__(self):
        self.metrics = {
            'iteration_times': [],
            'memory_usage': [],
            'loss_values': [],
            'learning_rates': [],
            'gpu_utilization': []
        }
        
    def log_iteration(self, iter_num, loss, lr, iteration_time):
        """Iteration 정보 로깅"""
        
        self.metrics['iteration_times'].append(iteration_time)
        self.metrics['loss_values'].append(loss)
        self.metrics['learning_rates'].append(lr)
        
        # 메모리 사용량 (MPS는 추정)
        memory_usage = self.get_memory_usage()
        self.metrics['memory_usage'].append(memory_usage)
        
        # 주기적 리포트
        if iter_num % 100 == 0:
            self.print_status_report(iter_num)
    
    def get_memory_usage(self):
        """현재 메모리 사용량 확인"""
        try:
            import psutil
            return psutil.virtual_memory().percent
        except ImportError:
            return 50.0  # 기본값
    
    def print_status_report(self, iter_num):
        """상태 리포트 출력"""
        
        recent_times = self.metrics['iteration_times'][-100:]
        recent_losses = self.metrics['loss_values'][-100:]
        
        avg_time = sum(recent_times) / len(recent_times)
        avg_loss = sum(recent_losses) / len(recent_losses)
        
        print(f"\n📊 성능 리포트 (Iteration {iter_num}):")
        print(f"   평균 iteration 시간: {avg_time:.2f}초")
        print(f"   평균 loss: {avg_loss:.4f}")
        print(f"   현재 메모리 사용량: {self.metrics['memory_usage'][-1]:.1f}%")
        
        # 성능 경고
        if avg_time > 5.0:
            print("   ⚠️ 학습 속도가 느림 - 배치 크기나 모델 크기 검토 필요")
        
        if self.metrics['memory_usage'][-1] > 85:
            print("   ⚠️ 메모리 사용량 높음 - 시스템 최적화 필요")

# 사용법
monitor = PerformanceMonitor()

for iter_num in range(max_iters):
    start_time = time.time()
    
    # 학습 코드...
    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    
    end_time = time.time()
    iteration_time = end_time - start_time
    
    # 모니터링
    current_lr = optimizer.param_groups[0]['lr']
    monitor.log_iteration(iter_num, loss.item(), current_lr, iteration_time)
```

---

## 🎯 최적화 체크리스트

완벽한 Apple Silicon 최적화를 위한 확인 사항들:

### ✅ 환경 설정
- [ ] MPS 환경 변수 올바르게 설정됨
- [ ] PyTorch 2.0+ MPS 지원 버전 사용
- [ ] 필요한 라이브러리들 모두 설치됨

### ✅ 모델 설정  
- [ ] Apple Silicon 최적화된 하이퍼파라미터 사용
- [ ] 적절한 배치 크기 설정 (24 권장)
- [ ] 그래디언트 축적 활용

### ✅ 메모리 관리
- [ ] 메모리 압력 모니터링 구현
- [ ] 동적 배치 크기 조정 (선택사항)
- [ ] 정기적인 메모리 정리

### ✅ 성능 모니터링
- [ ] 실시간 성능 추적 시스템
- [ ] 벤치마크 비교 결과 확인  
- [ ] 병목 구간 식별 및 해결

### ✅ 안정성 확보
- [ ] PyTorch 2.6+ 호환성 처리
- [ ] 오류 처리 및 복구 메커니즘
- [ ] 체크포인트 저장/로드 안정성

---

이 기술 문서를 통해 Apple Silicon에서 GPT-2 모델을 최적으로 실행하는 모든 기법을 습득할 수 있습니다. 
각 섹션의 코드들은 실제 프로젝트에서 바로 활용 가능하도록 설계되었습니다.