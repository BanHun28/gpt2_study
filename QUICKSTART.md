# ⚡ GPT-2 빠른 시작 가이드 - 5분 내 실행

이 가이드는 **5분 내에** Apple Silicon GPT-2 모델을 실행할 수 있도록 도와드립니다.
시간이 없으신 분들을 위한 최단경로입니다!

## 🚀 초고속 실행 (2분)

### 1단계: 환경 설정 (30초)
```bash
# 저장소 이동
cd gpt2

# 실행 권한 부여
chmod +x setup.sh run.sh test.sh

# 환경 자동 설정 (2-3분 소요)
./setup.sh
```

### 2단계: 모델 학습 (1분)
```bash
# 최적화된 버전 자동 실행
./run.sh
```

### 3단계: 즉시 테스트 (30초)
```bash
# 통합 테스트 인터페이스
./test.sh
```

🎉 **완료!** 이제 GPT-2가 실행 중입니다!

---

## 📱 즉시 확인 체크리스트

실행이 제대로 되었는지 30초만에 확인:

### ✅ 환경 확인
```bash
# 가상환경이 활성화되었나요?
echo $VIRTUAL_ENV
# 출력 예: /Users/yourname/gpt2/gpt2_env

# Python과 PyTorch 버전 확인
python -c "import torch; print(f'PyTorch: {torch.__version__}, MPS: {torch.backends.mps.is_available() if hasattr(torch.backends, \"mps\") else False}')"
# 출력 예: PyTorch: 2.6.0, MPS: True
```

### ✅ 모델 확인
```bash
# 모델 파일이 생성되었나요?
ls -la *.pt
# 출력 예: model_apple_silicon.pt (600MB 정도)
```

### ✅ 테스트 확인
```bash
# 빠른 텍스트 생성 테스트
python test_model.py --prompt "Hello" --max-tokens 50
# 출력: Shakespeare 스타일 텍스트
```

---

## 🔥 즉시 활용 가능한 명령어들

### 기본 텍스트 생성
```bash
# 간단한 프롬프트로 텍스트 생성
python test_model.py --prompt "Once upon a time"

# 창의적 생성 (temperature 높임)  
python test_model.py --prompt "The future is" --temperature 1.2

# 안전한 생성 (temperature 낮춤)
python test_model.py --prompt "The meaning of life" --temperature 0.3
```

### 대화형 모드 (추천!)
```bash
# 실시간 채팅 모드
python interactive_test.py

# 사용 가능한 명령어들:
# /temp 0.8      - 창의성 조절
# /topk 200      - 단어 선택 범위  
# /tokens 100    - 생성 길이
# /help          - 도움말
# /quit          - 종료
```

### 성능 벤치마크
```bash
# 모델 성능 확인
python test_model.py --benchmark

# 배치 성능 테스트
python batch_test.py --benchmark --num-samples 20
```

---

## ❗ 일반적인 문제와 1분 해결법

### 문제 1: "가상환경이 활성화되지 않음"
```bash
# 해결법:
source gpt2_env/bin/activate
# 또는
./setup.sh  # 다시 실행
```

### 문제 2: "모델 파일이 없음"
```bash
# 해결법:
./run.sh  # 모델 학습 실행
# 3-5분 기다린 후 model_apple_silicon.pt 파일 확인
```

### 문제 3: "MPS 사용 불가"
```bash
# 확인:
python -c "import torch; print(torch.backends.mps.is_available())"

# Intel Mac이거나 구형 macOS인 경우:
python main.py  # 표준 CPU 버전 사용
```

### 문제 4: "tiktoken 설치 오류"
```bash
# 해결법:
pip install tiktoken
# 또는 Rust가 필요한 경우:
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source ~/.cargo/env
pip install tiktoken
```

### 문제 5: "메모리 부족"
```bash
# 해결법: 배치 크기 줄이기
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.3
python main_apple_silicon.py
```

---

## 🎯 5분 체험 시나리오

시간대별 추천 체험 순서:

### 1분차: 환경 확인
```bash
./setup.sh && echo "✅ 환경 설정 완료"
```

### 2-4분차: 모델 학습 (백그라운드)
```bash
./run.sh &
# 학습이 진행되는 동안 다른 작업 가능
```

### 5분차: 즉시 테스트
```bash
# 학습 완료 후 바로 테스트
./test.sh
# "1) 빠른 테스트" 선택 → "Once upon a time" 선택
```

---

## 🏆 레벨별 가이드

### 🥉 초보자 (5분)
1. `./setup.sh` 실행
2. `./run.sh` 실행  
3. `./test.sh` 실행
4. 생성된 텍스트 확인

### 🥈 중급자 (10분)
1. 기본 실행 완료 후
2. `python interactive_test.py` 실행
3. 다양한 설정 실험 (/temp, /topk)
4. 결과 비교 분석

### 🥇 고급자 (15분) 
1. `python batch_test.py --compare-settings` 실행
2. 성능 벤치마크 분석
3. 하이퍼파라미터 조정 실험
4. 커스텀 프롬프트 테스트

---

## 📊 성능 기대치

### Apple Silicon 성능 (예상)
| 하드웨어 | 학습 시간 | 추론 속도 | 메모리 사용량 |
|----------|-----------|-----------|---------------|
| M1 8GB | 5-7분 | 600+ tok/s | ~4GB |
| M1 Pro 16GB | 3-5분 | 800+ tok/s | ~4GB |
| M2/M3 | 3-4분 | 900+ tok/s | ~4GB |

### Intel Mac 성능 (참고)
| 하드웨어 | 학습 시간 | 추론 속도 | 메모리 사용량 |
|----------|-----------|-----------|---------------|
| Intel i7 | 8-12분 | 300+ tok/s | ~6GB |
| Intel i9 | 6-9분 | 400+ tok/s | ~6GB |

---

## 🎨 재미있는 실험들

### 창의적 텍스트 생성
```bash
# 시 생성
python test_model.py --prompt "In the quiet morning light," --temperature 1.1

# 이야기 생성
python test_model.py --prompt "The dragon slowly opened its eyes" --temperature 0.9

# 대화 생성
python test_model.py --prompt "HAMLET: To be or not to be" --temperature 0.7
```

### 성능 비교 실험
```bash
# 다양한 설정으로 같은 프롬프트 테스트
python test_model.py --prompt "The future of AI" --temperature 0.3
python test_model.py --prompt "The future of AI" --temperature 0.8  
python test_model.py --prompt "The future of AI" --temperature 1.2

# 결과 비교: 보수적 → 균형적 → 창의적
```

---

## 🛟 응급 복구 가이드

### 모든 것이 작동하지 않을 때
```bash
# 1. 완전 초기화
rm -rf gpt2_env/
rm -f *.pt
rm -f *.csv *.json

# 2. 처음부터 다시
./setup.sh
./run.sh
./test.sh
```

### 특정 오류 해결
```bash
# PyTorch 재설치
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio

# 권한 문제 해결  
chmod +x *.sh
sudo chown -R $(whoami) ./

# 메모리 정리
sudo purge  # macOS 전용
```

---

## 📞 도움 요청하기

### 자가 진단 정보 수집
문제가 해결되지 않으면 다음 정보를 수집하세요:

```bash
# 시스템 정보
uname -a
python --version
pip list | grep torch

# 파일 상태
ls -la *.py *.sh *.pt

# 마지막 오류 로그
tail -20 ~/.bash_history
```

### 일반적인 해결책
1. **재시작**: 터미널 재시작 후 다시 시도
2. **경로 확인**: `pwd`로 현재 위치가 gpt2 폴더인지 확인
3. **권한 확인**: `ls -la *.sh`로 실행 권한 확인
4. **메모리 확인**: 다른 앱들 종료 후 재시도

---

## 🎉 성공 확인

다음이 모두 가능하면 성공입니다:

- [ ] `./setup.sh` 오류 없이 완료
- [ ] `./run.sh` 실행 후 `.pt` 파일 생성
- [ ] `./test.sh` 실행 후 텍스트 생성 확인
- [ ] Shakespeare 스타일 텍스트 출력
- [ ] 메모리 사용량 10GB 미만 유지

🚀 **축하합니다!** 이제 GPT-2 전문가입니다!

---

## 🔗 다음 단계

성공적으로 실행했다면:

1. 📚 **[GPT2_LEARNING_GUIDE.md](GPT2_LEARNING_GUIDE.md)** - 모델 구조 이해
2. 🔧 **[TECHNICAL_DETAILS.md](TECHNICAL_DETAILS.md)** - 고급 최적화 기법  
3. 🧪 **실제 프로젝트** - 커스텀 데이터로 학습
4. 🌐 **커뮤니티 참여** - 결과 공유 및 토론

즐거운 GPT-2 여행 되세요! 🎊