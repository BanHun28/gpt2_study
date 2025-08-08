# 🍎 Apple Silicon 최적화 GPT-2 구현

PyTorch를 사용한 GPT-2 모델 구현으로, Apple Silicon(M1/M2/M3) 칩에 특별히 최적화되어 있습니다. 
교육용으로 설계되어 코드 이해가 쉽고, 포괄적인 테스트 도구를 제공합니다.

## ✨ 주요 특징

- 🍎 **Apple Silicon 완전 최적화** - MPS(Metal Performance Shaders) 활용
- 🧪 **포괄적인 테스트 도구** - 단일/배치/대화형 테스트 지원
- 📚 **교육용 설계** - 자세한 주석과 학습 가이드 제공
- ⚡ **PyTorch 2.6+ 호환** - 최신 PyTorch 버전 완벽 지원
- 🔧 **원클릭 설치** - 자동화된 환경 설정

## 📋 목차
- [시스템 요구사항](#시스템-요구사항)
- [빠른 시작](#빠른-시작)
- [파일 구조](#파일-구조)
- [사용법](#사용법)
- [테스트 도구](#테스트-도구)
- [성능 최적화](#성능-최적화)
- [문제 해결](#문제-해결)
- [기술적 세부사항](#기술적-세부사항)
- [교육 자료](#교육-자료)

## 🖥️ 시스템 요구사항

### 최소 요구사항
- **운영체제**: macOS 12.3+ (Apple Silicon), Linux (Intel/AMD)
- **Python**: 3.8 이상
- **PyTorch**: 2.0+ (MPS 지원)
- **메모리**: 8GB 이상 (16GB 권장)
- **저장공간**: 2GB 이상

### 권장 사양 (Apple Silicon)
- **하드웨어**: M1/M2/M3 칩
- **메모리**: 16GB 이상 (Unified Memory)
- **macOS**: 13.0+ (Ventura)
- **PyTorch**: 2.6+ (최신 기능 완전 지원)
- **Xcode**: Command Line Tools 설치됨

## 🚀 빠른 시작

### 1. 저장소 클론
```bash
git clone <repository-url>
cd gpt2
```

### 2. 환경 설정 (한 번만 실행)
```bash
# 실행 권한 부여 (필요한 경우)
chmod +x setup.sh run.sh test.sh

# 환경 자동 설정
./setup.sh
```

### 3. 모델 학습
```bash
# 자동으로 최적 버전 선택하여 실행
./run.sh

# 또는 직접 가상환경 활성화 후 실행
source gpt2_env/bin/activate
python main_apple_silicon.py  # Apple Silicon
# 또는
python main.py                 # 표준 버전
```

### 4. 모델 테스트
```bash
# 통합 테스트 인터페이스
./test.sh

# 또는 개별 테스트 실행
source gpt2_env/bin/activate
python test_model.py          # 기본 테스트
python interactive_test.py    # 대화형 테스트
python batch_test.py          # 배치 테스트
```

## 📁 파일 구조

```
gpt2/
├── 📄 핵심 파일
│   ├── main.py                    # 원본 GPT-2 구현
│   ├── main_apple_silicon.py      # 🍎 Apple Silicon 최적화 버전
│   └── requirements.txt           # Python 라이브러리 목록
│
├── 🧪 테스트 도구
│   ├── test.sh                    # 통합 테스트 인터페이스
│   ├── test_model.py              # 기본 모델 테스트
│   ├── interactive_test.py        # 대화형 테스트
│   └── batch_test.py              # 배치 테스트 및 분석
│
├── 🔧 환경 설정
│   ├── setup.sh                   # 환경 설정 스크립트
│   └── run.sh                     # 학습 실행 스크립트
│
├── 📚 문서
│   ├── README.md                  # 프로젝트 개요
│   ├── GPT2_LEARNING_GUIDE.md     # 교육용 가이드
│   ├── TECHNICAL_DETAILS.md       # 기술적 세부사항
│   └── QUICKSTART.md              # 빠른 시작 가이드
│
└── 📁 생성 파일 (.gitignore로 제외)
    ├── gpt2_env/                  # 가상환경
    ├── input.txt                  # 학습 데이터 (자동 다운로드)
    ├── model.pt                   # 저장된 모델 (표준)
    ├── model_apple_silicon.pt     # 저장된 모델 (Apple Silicon)
    └── *.csv, *.json             # 테스트 결과 파일들
```

## 🎯 사용법

### 기본 실행
```bash
# 시스템에 맞는 최적 버전 자동 실행
./run.sh

# 환경 상태만 확인
./run.sh --check
```

### 강제 버전 선택
```bash
# Apple Silicon 버전 강제 실행
./run.sh --apple-silicon

# 표준 버전 강제 실행  
./run.sh --standard
```

### 수동 실행
```bash
# 가상환경 활성화
source gpt2_env/bin/activate

# Apple Silicon 최적화 버전 (M1/M2/M3)
python main_apple_silicon.py

# 표준 버전 (모든 시스템)
python main.py
```

## 🧪 테스트 도구

### 통합 테스트 인터페이스
```bash
# 메뉴 기반 테스트 도구 실행
./test.sh
```

### 개별 테스트 도구

#### 1. 기본 모델 테스트 (`test_model.py`)
```bash
# 미리 정의된 프롬프트들로 테스트
python test_model.py

# 사용자 정의 프롬프트
python test_model.py --prompt "Hello, my name is"

# 성능 벤치마크
python test_model.py --benchmark

# 매개변수 비교 테스트
python test_model.py --compare-params

# 대화형 모드
python test_model.py --interactive
```

#### 2. 대화형 테스트 (`interactive_test.py`)
```bash
# 실시간 대화 모드 시작
python interactive_test.py

# 사용 가능한 명령어들:
# /help          - 도움말
# /settings      - 현재 설정 확인
# /temp <값>     - Temperature 조정 (0.1-2.0)
# /topk <값>     - Top-k 조정 (1-1000, 'none')
# /tokens <값>   - 최대 토큰 수 조정
# /presets       - 미리 정의된 설정들
# /templates     - 프롬프트 템플릿들
# /stats         - 세션 통계
# /save          - 대화 기록 저장
# /quit          - 종료
```

#### 3. 배치 테스트 (`batch_test.py`)
```bash
# 기본 배치 테스트 (10개 샘플)
python batch_test.py

# 대량 배치 테스트
python batch_test.py --num-samples 50

# 매개변수 비교 테스트
python batch_test.py --compare-settings

# 성능 벤치마크
python batch_test.py --benchmark

# 사용자 정의 설정
python batch_test.py --num-samples 20 --temperature 1.0 --top-k 100

# 결과를 파일로 저장
python batch_test.py --num-samples 30 --output results.csv --format csv
python batch_test.py --num-samples 30 --output results.json --format json

# 사용자 정의 프롬프트 파일 사용
python batch_test.py --prompts-file my_prompts.txt

# 멀티스레드 실행 (CPU 환경에서)
python batch_test.py --threading
```

### 테스트 결과 분석

배치 테스트는 다음과 같은 분석 결과를 제공합니다:
- **성능 메트릭**: 생성 시간, tokens/sec
- **텍스트 품질**: 반복 점수, 다양성 점수
- **통계 분석**: 평균, 최소/최대값, 표준편차
- **파일 출력**: CSV/JSON 형식으로 결과 저장

## ⚡ 성능 최적화

### Apple Silicon 최적화 요소

#### 🍎 하드웨어 가속
- **MPS (Metal Performance Shaders)**: Apple GPU 활용
- **Neural Engine**: GELU 활성화 함수 가속
- **Unified Memory**: CPU-GPU 메모리 공유

#### 🔧 소프트웨어 최적화
- **최적화된 하이퍼파라미터**:
  - `n_layer`: 6→8 (더 깊은 네트워크)
  - `n_head`: 6→8 (Metal 최적화)
  - `n_embd`: 384→512 (Neural Engine 최적화)
  - `batch_size`: 32→24 (메모리 효율성)

- **메모리 관리**:
  - 그래디언트 축적 (Gradient Accumulation)
  - 메모리 압력 모니터링
  - 효율적인 메모리 할당

#### 🎛️ 환경 변수 최적화
자동으로 설정되는 환경 변수들:
```bash
PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.7  # 메모리 사용 상한 70%
PYTORCH_ENABLE_MPS_FALLBACK=1         # MPS 미지원 연산은 CPU 폴백
```

### 예상 성능

| 시스템 | 추론 속도 | 학습 속도 | 메모리 사용량 |
|--------|-----------|-----------|---------------|
| M1 Pro 16GB | ~800 tokens/sec | ~2x faster | ~4-6GB |
| M2 Max 32GB | ~1200 tokens/sec | ~3x faster | ~6-8GB |
| Intel i7 | ~400 tokens/sec | Baseline | ~8-12GB |

## 🔧 문제 해결

### 일반적인 문제들

#### 1. MPS 사용 불가 오류
```
MPS backend out of memory
```
**해결방법**:
```bash
# 배치 크기 줄이기
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5
python main_apple_silicon.py
```

#### 2. tiktoken 설치 오류
```
pip install tiktoken failed
```
**해결방법**:
```bash
# Rust 컴파일러 설치
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source ~/.cargo/env
pip install tiktoken
```

#### 3. PyTorch MPS 지원 없음
```
MPS is not available
```
**해결방법**:
```bash
# PyTorch 재설치
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio
```

#### 4. 메모리 부족 오류
```
RuntimeError: MPS backend out of memory
```
**해결방법**:
- 다른 애플리케이션 종료
- 배치 크기 줄이기
- 모델 크기 줄이기 (n_layer, n_embd 감소)

#### 5. PyTorch 2.6+ 모델 로딩 오류
```
FutureWarning: You are using `torch.load` with `weights_only=False`
```
**해결방법**: 이미 코드에서 자동 처리됨. 신뢰할 수 있는 모델 파일만 사용하세요.

#### 6. 권한 오류
```bash
chmod +x setup.sh run.sh test.sh
```

### 로그 확인
```bash
# Python 실행 시 상세 로그
python -u main_apple_silicon.py

# MPS 디버깅 모드
export PYTORCH_MPS_LOG_LEVEL=2
python main_apple_silicon.py
```

## 🔬 기술적 세부사항

### Apple Silicon 최적화 비교

| 구성요소 | 원본 (main.py) | 최적화 (main_apple_silicon.py) |
|----------|----------------|--------------------------------|
| **디바이스** | CUDA → CPU | MPS → CUDA → CPU |
| **배치 크기** | 32 | 24 (메모리 효율성) |
| **레이어 수** | 6 | 8 (M1/M2 처리 능력) |
| **헤드 수** | 6 | 8 (Metal 최적화) |
| **임베딩 차원** | 384 | 512 (ANE 최적화) |
| **드롭아웃** | 0.2 | 0.15 (MPS 안정성) |
| **혼합 정밀도** | CUDA AMP | MPS 미지원 |
| **그래디언트 축적** | 없음 | 2 스텝 (메모리 절약) |

### 코드 차이점 하이라이트

#### 1. 디바이스 선택
```python
# 원본
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 최적화
def get_optimal_device():
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')  # Apple Silicon 우선
    elif torch.cuda.is_available():
        return torch.device('cuda')
    else:
        return torch.device('cpu')
```

#### 2. 메모리 관리
```python
# 최적화 버전에만 있는 기능
def check_memory_pressure():
    mem = psutil.virtual_memory()
    if mem.percent > 80:
        print("⚠️ 메모리 압력 높음")
```

#### 3. 그래디언트 축적
```python
# 최적화 버전: 메모리 효율을 위한 그래디언트 축적
gradient_accumulation_steps = 2
for micro_step in range(gradient_accumulation_steps):
    loss = loss / gradient_accumulation_steps
    loss.backward()
```

### 성능 벤치마크 코드
코드에 내장된 벤치마크로 실제 성능을 측정할 수 있습니다:
```python
# 스크립트 마지막에 자동으로 실행됨
avg_time = (end - start) / n_test * 1000  # ms
tokens_per_sec = config.block_size / (avg_time / 1000)
print(f"평균 추론 시간: {avg_time:.2f}ms")
print(f"처리량: {tokens_per_sec:.0f} tokens/sec")
```

## 📚 교육 자료

이 프로젝트는 교육 목적으로 설계되어 다음과 같은 학습 자료를 제공합니다:

### 📖 학습 가이드
- **[GPT2_LEARNING_GUIDE.md](GPT2_LEARNING_GUIDE.md)**: GPT-2 아키텍처 완전 이해 가이드
  - Transformer 구조 상세 설명
  - Self-Attention 메커니즘 분석
  - 위치 인코딩 및 임베딩 레이어 해설
  - 실습 예제와 연습 문제

### 🔧 기술 문서  
- **[TECHNICAL_DETAILS.md](TECHNICAL_DETAILS.md)**: Apple Silicon 최적화 기술 상세
  - MPS(Metal Performance Shaders) 활용법
  - Unified Memory Architecture 최적화
  - 성능 벤치마킹 방법론
  - PyTorch 2.6+ 마이그레이션 가이드

### ⚡ 빠른 시작
- **[QUICKSTART.md](QUICKSTART.md)**: 5분 내 실행 가이드
  - 일반적인 오류와 즉시 해결책
  - 성능 비교 및 확인 방법
  - 추천 학습 순서

### 🎯 실습 과정

1. **기초 과정**: 코드 읽기 → 기본 실행 → 결과 확인
2. **중급 과정**: 하이퍼파라미터 조정 → 성능 비교 → 최적화 이해
3. **고급 과정**: Apple Silicon 특화 기능 → 커스텀 구현 → 성능 튜닝

## 📚 추가 자료

### 관련 문서
- [PyTorch MPS 공식 문서](https://pytorch.org/docs/stable/notes/mps.html)
- [Apple Metal Performance Shaders](https://developer.apple.com/metal/pytorch/)
- [GPT-2 논문](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [PyTorch 2.6 Release Notes](https://github.com/pytorch/pytorch/releases/tag/v2.6.0)

### 개발 참고사항
- **주석 규칙**: 🍎 (Apple Silicon 특화), 🔄 (변경사항), 🆕 (새 기능)
- **환경 변수**: `PYTORCH_MPS_*` 관련 설정들
- **메모리 최적화**: Unified Memory Architecture 활용

## 🤝 기여하기

개선사항이나 버그 리포트는 이슈로 등록해 주세요.

## 📄 라이선스

이 프로젝트는 교육 목적으로 제작되었습니다.