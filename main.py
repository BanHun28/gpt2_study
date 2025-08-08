"""
================================================================================
                        GPT-2 모델 구현 및 학습 코드
================================================================================

【 전체 개요 】
이 코드는 OpenAI의 GPT-2 (Generative Pre-trained Transformer 2) 모델을 
PyTorch로 직접 구현하고, 셰익스피어 텍스트로 학습시켜 새로운 텍스트를 생성하는 
프로그램입니다. GPT-2는 자연어 처리 분야의 혁신적인 언어 모델로, 
이전 단어들을 보고 다음 단어를 예측하는 방식으로 동작합니다.

【 주요 기능 】
1. Transformer 아키텍처 기반 GPT-2 모델 구현
2. 텍스트 데이터 자동 다운로드 및 전처리
3. 모델 학습 (훈련) 수행
4. 학습된 모델로 새로운 텍스트 생성

【 코드 구성 순서 및 흐름 】

┌─────────────────────────────────────────────────────────────────┐
│  1. 라이브러리 임포트 (줄 44-54)                                 │
│     └─> 필요한 Python 라이브러리들을 가져옴                      │
│         (os, sys, math, time, requests, torch 등)               │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  2. 모델 설정 클래스 (줄 56-63)                                  │
│     └─> GPTConfig: 모델의 크기와 구조를 결정하는 설정값들         │
│         (블록 크기, 어휘 크기, 레이어 수, 헤드 수 등)            │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  3. 모델 구조 구현 (줄 65-245)                                   │
│     ├─> CausalSelfAttention: 인과관계 자기 주의 메커니즘         │
│     │   └─> 이전 단어들만 참고하여 다음 단어 예측               │
│     ├─> MLP: Feed-Forward 네트워크                              │
│     │   └─> 비선형 변환을 통한 특징 추출                        │
│     ├─> Block: Transformer 블록                                 │
│     │   └─> Attention + MLP + Residual Connection              │
│     └─> GPT: 전체 모델 클래스                                   │
│         └─> 모든 구성요소를 통합한 메인 모델                    │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  4. 데이터 준비 함수들 (줄 247-368)                              │
│     ├─> get_data(): 데이터 다운로드 및 토큰화                   │
│     │   └─> 셰익스피어 텍스트를 숫자로 변환                     │
│     ├─> get_batch(): 학습용 배치 생성                           │
│     │   └─> 랜덤 위치에서 텍스트 조각 추출                     │
│     └─> estimate_loss(): 모델 성능 평가                         │
│         └─> 훈련/검증 손실 계산                                 │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  5. 메인 실행 부분 (줄 370-412)                                  │
│     ├─> 하이퍼파라미터 설정                                      │
│     ├─> 데이터 로드                                              │
│     ├─> 모델 생성                                                │
│     └─> 옵티마이저 설정                                          │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  6. 학습 루프 (줄 414-461)                                       │
│     └─> 지정된 횟수만큼 반복하며 모델 학습                       │
│         ├─> 데이터 배치 가져오기                                │
│         ├─> 순전파 (예측)                                       │
│         ├─> 손실 계산                                           │
│         ├─> 역전파 (그래디언트 계산)                            │
│         └─> 가중치 업데이트                                     │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  7. 모델 저장 및 텍스트 생성 (줄 463-412)                        │
│     ├─> 학습된 모델 저장                                         │
│     └─> 텍스트 생성 테스트                                       │
│         └─> "ROMEO:"로 시작하는 셰익스피어 스타일 텍스트 생성    │
└─────────────────────────────────────────────────────────────────┘

【 각 부분의 인과관계 】

1. 설정(Config) → 모델 구조 결정
   - GPTConfig의 파라미터들이 모델의 크기와 구조를 완전히 정의

2. 모델 구조 → 데이터 처리 방식 결정
   - block_size가 한 번에 처리할 수 있는 텍스트 길이 제한
   - vocab_size가 처리 가능한 단어 수 결정

3. 데이터 준비 → 학습 가능
   - 텍스트를 토큰(숫자)로 변환해야 모델이 처리 가능
   - 배치 단위로 데이터를 준비해야 효율적 학습 가능

4. 학습 루프 → 모델 개선
   - 반복적인 예측-오차계산-수정 과정으로 모델 성능 향상
   - 손실(loss)이 감소하면서 예측 정확도 증가

5. 학습된 모델 → 텍스트 생성
   - 학습을 통해 패턴을 익힌 모델이 새로운 텍스트 생성 가능

【 핵심 개념 설명 】

• Transformer: 자연어 처리의 혁신적인 아키텍처, 병렬 처리 가능
• Attention: 문맥에서 중요한 부분에 집중하는 메커니즘
• GPT: Generative Pre-trained Transformer의 약자
• Token: 텍스트를 모델이 이해할 수 있는 숫자로 변환한 단위
• Embedding: 단어를 고차원 벡터 공간에 표현하는 방법

================================================================================
"""

# 필요한 라이브러리들을 가져옵니다
import os  # 파일 및 디렉토리 작업을 위한 모듈
import sys  # 시스템 관련 기능을 위한 모듈 (프로그램 종료 등)
import math  # 수학 함수들을 사용하기 위한 모듈
import time  # 시간 측정을 위한 모듈
import requests  # HTTP 요청을 보내기 위한 모듈 (데이터 다운로드용)
from dataclasses import dataclass  # 설정 클래스를 쉽게 만들기 위한 데코레이터

# 딥러닝 프레임워크 PyTorch 관련 라이브러리들
import torch  # PyTorch 메인 라이브러리
import torch.nn as nn  # 신경망 레이어들을 정의하기 위한 모듈
import torch.nn.functional as F  # 활성화 함수, 손실 함수 등을 위한 모듈

# -----------------
# 1. 모델 설정 (GPT 모델의 하이퍼파라미터들을 정의)
# -----------------
@dataclass  # 이 데코레이터는 클래스를 설정 저장용으로 만들어줍니다
class GPTConfig:
    """
    GPT 모델의 설정값들을 저장하는 클래스
    이 값들을 바꾸면 모델의 크기와 성능이 달라집니다
    
    【 설정값 조정 가능 여부 】
    모든 값들은 용도에 따라 자유롭게 조정 가능하지만, 각각 의미와 제약이 있습니다:
    
    ※ OpenAI GPT-2 공식 모델 크기별 설정값:
    - GPT-2 Small:  n_layer=12,  n_head=12,  n_embd=768   (117M 파라미터)
    - GPT-2 Medium: n_layer=24,  n_head=16,  n_embd=1024  (345M 파라미터)  
    - GPT-2 Large:  n_layer=36,  n_head=20,  n_embd=1280  (774M 파라미터)
    - GPT-2 XL:     n_layer=48,  n_head=25,  n_embd=1600  (1.5B 파라미터)
    
    ※ 중요 제약사항:
    - n_embd는 n_head로 나누어떨어져야 함 (768 ÷ 12 = 64)
    - vocab_size=50257은 GPT-2 토크나이저와 호환을 위해 고정 권장
    - 값을 크게 할수록: 성능↑, 메모리 사용량↑, 학습 시간↑
    - 값을 작게 할수록: 성능↓, 메모리 사용량↓, 학습 시간↓
    """
    # [조정 가능] 한 번에 처리할 수 있는 최대 토큰 개수 (메모리 허용 범위 내에서 자유롭게 설정)
    # 작게 설정: 짧은 문장만 처리, 메모리 절약 / 크게 설정: 긴 문장 처리, 메모리 많이 사용
    block_size: int = 1024  
    
    # [고정 권장] GPT-2 토크나이저 호환을 위해 50257 유지 권장
    # 다른 값 사용 시: 자체 토크나이저 필요, tiktoken 사용 불가
    vocab_size: int = 50257  
    
    # [조정 가능] Transformer 블록 개수 - 모델의 깊이 결정
    # 많을수록: 복잡한 패턴 학습 가능, 학습 느림 / 적을수록: 단순한 패턴만 학습, 학습 빠름
    n_layer: int = 12  
    
    # [조정 가능] Multi-Head Attention의 헤드 개수 - 병렬 처리 정도
    # 많을수록: 다양한 관점에서 문맥 파악 / 적을수록: 단순한 관점
    # ※ 반드시 n_embd를 n_head로 나눈 값이 정수여야 함!
    n_head: int = 12  
    
    # [조정 가능] 임베딩 차원 - 단어를 표현하는 벡터의 크기
    # 클수록: 풍부한 의미 표현, 메모리 많이 사용 / 작을수록: 단순한 의미 표현, 메모리 절약
    # ※ 반드시 n_head의 배수여야 함! (예: 768 = 12 × 64)
    n_embd: int = 768  
    
    # [조정 가능] 드롭아웃 비율 - 과적합 방지 강도
    # 0.0: 드롭아웃 없음 (과적합 위험) / 0.5: 50% 드롭아웃 (매우 강한 정규화)
    # 일반적으로 0.1~0.3 사용
    dropout: float = 0.1  
    
    # [조정 가능] 선형 레이어의 편향 사용 여부
    # True: 편향 사용 (표현력↑, 파라미터↑) / False: 편향 미사용 (최신 트렌드, 파라미터↓)
    bias: bool = True

# -----------------
# 2. 모델 구조 구현 (GPT를 구성하는 주요 구성요소들)
# -----------------
class CausalSelfAttention(nn.Module):
    """
    인과관계 자기 주의기제(Causal Self-Attention) 클래스
    이전 단어들만 참고할 수 있고, 미래 단어는 볼 수 없도록 마스킹된 Attention
    """
    def __init__(self, config):
        """
        CausalSelfAttention 초기화 함수 - 각 구성요소의 존재 이유
        
        【 왜 이런 구성요소들이 필요한가? 】
        
        Attention 메커니즘은 "단어들 간의 관계"를 학습합니다.
        예: "나는 학교에 간다"에서 "간다"를 예측할 때 "나는", "학교에"와의 관계를 파악
        
        이를 위해 3단계 과정이 필요:
        1. Query(질문): "현재 단어가 무엇을 찾고 있나?"
        2. Key(색인): "각 단어가 어떤 정보를 가지고 있나?"
        3. Value(값): "실제로 전달할 정보는 무엇인가?"
        """
        super().__init__()  # 부모 클래스 초기화
        
        # 【 assert 검증이 필요한 이유 】
        # Multi-Head Attention은 여러 개의 작은 Attention을 병렬로 수행합니다.
        # 768차원을 12개 헤드로 나누면 각 헤드는 64차원(768÷12=64)을 담당
        # 나누어떨어지지 않으면 헤드별로 차원이 달라져 연산 불가능!
        assert config.n_embd % config.n_head == 0
        
        # 【 c_attn 레이어가 필요한 이유 】
        # 입력을 Query, Key, Value 3개로 변환해야 하므로 출력 크기가 3배
        # 예: 768차원 입력 → 2304차원 출력(768×3) → 나중에 Q,K,V 각각 768차원으로 분할
        # 왜 한 번에?: 3개의 별도 레이어보다 1개 레이어가 더 효율적 (행렬 연산 최적화)
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        
        # 【 c_proj 레이어가 필요한 이유 】
        # Multi-Head Attention 결과를 다시 원래 차원으로 통합
        # 각 헤드의 출력을 합친 후, 다음 레이어가 처리할 수 있는 형태로 변환
        # 왜 필요?: Attention 결과를 표준화하고 Residual Connection과 호환되게 만듦
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        
        # 【 두 종류의 드롭아웃이 필요한 이유 】
        # attn_dropout: Attention 가중치에 적용 - "어떤 단어를 볼지" 결정할 때 무작위성 추가
        # resid_dropout: 최종 출력에 적용 - Residual Connection 전 과적합 방지
        # 왜 둘 다?: Attention 내부와 외부 모두에서 정규화 효과를 얻기 위해
        self.attn_dropout = nn.Dropout(config.dropout)  
        self.resid_dropout = nn.Dropout(config.dropout)  
        
        # 【 설정값을 인스턴스 변수로 저장하는 이유 】
        # forward() 함수에서 이 값들을 사용해야 하므로 저장
        # config 전체를 저장하지 않고 필요한 것만 저장하여 메모리 효율성 향상
        self.n_head = config.n_head  # Multi-Head 분할 시 필요
        self.n_embd = config.n_embd  # 차원 계산 시 필요
        self.dropout = config.dropout  # 학습/추론 모드 구분 시 필요
        
        # 【 인과관계 마스크(bias)가 필요한 이유 】
        # GPT는 "미래를 볼 수 없는" 모델 - 현재 단어 예측 시 이후 단어 참고 불가
        # 예: "나는 학교에 간다"에서 "학교에"를 예측할 때 "간다"를 보면 안 됨!
        # 
        # 하삼각 행렬 모양:
        # [[1, 0, 0, 0],   첫 단어는 자기 자신만 봄
        #  [1, 1, 0, 0],   둘째 단어는 첫째와 자기 자신만 봄
        #  [1, 1, 1, 0],   셋째 단어는 첫째, 둘째, 자기 자신만 봄
        #  [1, 1, 1, 1]]   넷째 단어는 모든 이전 단어를 봄
        #
        # register_buffer를 쓰는 이유:
        # - 학습 대상이 아님 (고정된 마스크)
        # - 모델 저장 시 함께 저장되어야 함
        # - GPU로 자동 이동되어야 함
        self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                    .view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        """
        전방 전파 함수 - 입력 x를 받아 Attention 결과를 반환
        x: (B, T, C) 형태의 입력 (B=배치크기, T=시퀀스길이, C=임베딩차원)
        """
        B, T, C = x.size()  # 배치 크기(B), 시퀀스 길이(T), 채널 수(C) 추출
        
        # 입력을 Query, Key, Value로 변환
        qkv = self.c_attn(x)  # (B, T, C) -> (B, T, 3*C)
        q, k, v = qkv.split(self.n_embd, dim=2)  # 3*C를 C 크기의 3개 부분으로 분할
        
        # Multi-Head를 위해 차원 재배열
        # (B, T, C) -> (B, T, n_head, C//n_head) -> (B, n_head, T, C//n_head)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # Key 변환
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # Query 변환
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # Value 변환
        
        # PyTorch 2.0+에서 제공하는 최적화된 scaled_dot_product_attention 사용
        if hasattr(F, 'scaled_dot_product_attention'):
            # 최신 버전의 고성능 Attention 구현 사용
            # is_causal=True: 인과관계 마스킹 자동 적용 (미래 단어 차단)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=None, 
                                              dropout_p=self.dropout if self.training else 0, 
                                              is_causal=True)
        else:
            # 이전 PyTorch 버전을 위한 수동 구현
            # Attention Score 계산: Q × K^T / sqrt(d_k)
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))  # Scaled Dot-Product
            # 인과관계 마스크 적용 (미래 위치를 -∞로 설정)
            att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)  # 확률로 변환
            att = self.attn_dropout(att)  # 드롭아웃 적용
            y = att @ v  # Attention 가중치와 Value 곱
            
        # Multi-Head 결과를 다시 합치기
        # (B, n_head, T, C//n_head) -> (B, T, n_head, C//n_head) -> (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        
        # 출력 프로젝션 및 드롭아웃 적용
        y = self.resid_dropout(self.c_proj(y))
        return y

# Attention이 찾은 관계를 바탕으로 실제 의미를 변환
class MLP(nn.Module):
    """
    다층 퍼셉트론(Multi-Layer Perceptron) 클래스
    Transformer의 Feed-Forward 네트워크 부분
    입력 차원을 4배로 늘렸다가 다시 원래 차원으로 줄임
    """
    def __init__(self, config):
        """
        MLP 초기화 함수 - 각 구성요소의 존재 이유
        
        【 MLP가 Transformer에 필요한 이유 】
        
        Attention은 "단어 간 관계"를 학습하지만, 
        MLP는 각 위치에서 "의미 변환과 특징 추출"을 담당합니다.
        
        비유: Attention = 문장 구조 파악 (주어, 목적어 관계)
              MLP = 단어 의미 심화 (맥락에 맞는 의미 부여)
        """
        super().__init__()  # 부모 클래스 초기화
        
        # 【 c_fc 레이어가 필요한 이유 (차원을 4배로 확장) 】
        # 왜 4배로 확장?: 
        # - 정보 처리 공간 확대 → 더 복잡한 패턴 학습 가능
        # - 768차원 → 3072차원으로 확장하여 풍부한 특징 추출
        # - 실험적으로 4배가 최적임이 증명됨 (GPT 논문)
        #
        # 실제 예시:
        # "bank"라는 단어가 들어오면:
        # - 768차원: 기본 의미만 표현
        # - 3072차원: "은행", "강둑", "저장소" 등 다양한 의미 동시 표현 가능
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        
        # 【 GELU 활성화 함수가 필요한 이유 】
        # 왜 GELU?:
        # - ReLU보다 부드러운 곡선 → 그래디언트가 더 잘 흐름
        # - 음수 입력도 약간 통과 → 정보 손실 감소
        # - Transformer에서 실험적으로 가장 좋은 성능
        #
        # approximate='tanh'를 쓰는 이유:
        # - 정확한 GELU는 계산이 복잡 (오차함수 사용)
        # - tanh 근사는 속도 빠르면서 성능 차이 거의 없음
        #
        # 활성화 함수가 없다면?:
        # - 선형 변환만 반복 → 아무리 깊어도 단순 선형 변환
        # - 비선형성 추가 → 복잡한 패턴 학습 가능
        self.gelu = nn.GELU(approximate='tanh')
        
        # 【 c_proj 레이어가 필요한 이유 (차원을 다시 축소) 】
        # 왜 다시 축소?:
        # - Residual Connection과 차원 맞추기 위해 (x + MLP(x) 연산)
        # - 3072차원 → 768차원으로 압축하며 핵심 정보만 추출
        # - 병목 구조(bottleneck)로 정보 정제 효과
        #
        # 확장했다가 축소하는 이유:
        # - 모래시계 구조 → 중간에서 풍부한 표현 학습
        # - 입력: 768 → 중간: 3072(풍부) → 출력: 768(정제)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        
        # 【 드롭아웃이 필요한 이유 】
        # MLP는 파라미터가 많아 과적합 위험이 높음:
        # - c_fc: 768 × 3072 = 2,359,296개 파라미터
        # - c_proj: 3072 × 768 = 2,359,296개 파라미터
        # - 총 약 470만개 파라미터 → 과적합 방지 필수!
        #
        # 드롭아웃 효과:
        # - 학습 시 무작위로 뉴런 비활성화 → 특정 뉴런에 의존 방지
        # - 앙상블 효과 → 여러 모델을 평균낸 것과 유사
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        """
        전방 전파 함수
        x: 입력 텐서 (B, T, C)
        """
        x = self.c_fc(x)      # 선형 변환 1: 차원 확장 (C -> 4*C)
        x = self.gelu(x)      # GELU 활성화 함수 적용 (비선형성 추가)
        x = self.c_proj(x)    # 선형 변환 2: 차원 축소 (4*C -> C)
        x = self.dropout(x)   # 드롭아웃 적용
        return x

class Block(nn.Module):
    """
    Transformer 블록 - GPT의 기본 구성 단위
    하나의 블록은 Self-Attention과 MLP로 구성되며,
    각각 Layer Normalization과 Residual Connection을 가짐
    """
    def __init__(self, config):
        """
        Transformer Block 초기화 - 각 구성요소의 존재 이유
        
        【 Transformer Block의 핵심 철학 】
        
        하나의 Block = "문장 이해의 한 단계"
        - Attention: 단어들 간의 관계 파악
        - MLP: 각 단어의 의미 심화
        - LayerNorm: 안정적인 학습
        - Residual: 정보 보존
        
        여러 Block을 쌓으면 점진적으로 깊은 이해가 가능
        """
        super().__init__()  # 부모 클래스 초기화
        
        # 【 ln_1 (첫 번째 LayerNorm)이 필요한 이유 】
        # 왜 Attention 전에 정규화?:
        # - 입력값의 스케일을 일정하게 유지 → 학습 안정성
        # - 각 레이어 입력이 평균 0, 분산 1로 정규화
        # - 그래디언트 소실/폭발 문제 해결
        #
        # Pre-LN vs Post-LN:
        # - Pre-LN (현재 방식): LayerNorm → Attention → Residual
        # - Post-LN (구식): Attention → Residual → LayerNorm
        # - Pre-LN이 더 안정적이고 학습이 잘됨
        #
        # eps=1e-5를 쓰는 이유:
        # - 분산이 0일 때 나누기 오류 방지
        # - 너무 작으면 수치 불안정, 너무 크면 정규화 효과 감소
        self.ln_1 = nn.LayerNorm(config.n_embd, eps=1e-5)
        
        # 【 attn (CausalSelfAttention)이 필요한 이유 】
        # Transformer의 핵심 - "관계" 학습:
        # - "나는 학교에 간다"에서 "간다"가 "나는"과 어떤 관계인지 파악
        # - 주어-동사, 수식어-피수식어 등 문법적 관계 학습
        # - 문맥 정보를 종합하여 다음 단어 예측
        #
        # 왜 Self-Attention?:
        # - Self = 같은 문장 내 단어들끼리 관계 파악
        # - 병렬 처리 가능 (RNN과 달리 순차적이지 않음)
        self.attn = CausalSelfAttention(config)
        
        # 【 ln_2 (두 번째 LayerNorm)이 필요한 이유 】
        # MLP 전에도 정규화가 필요:
        # - Attention 출력이 크기가 제각각일 수 있음
        # - MLP는 파라미터가 많아 입력 스케일에 민감
        # - 두 번째 정규화로 MLP 입력 안정화
        #
        # 왜 두 개의 LayerNorm?:
        # - 각 서브레이어(Attention, MLP) 전에 하나씩
        # - 깊은 네트워크에서 각 단계마다 정규화 필요
        self.ln_2 = nn.LayerNorm(config.n_embd, eps=1e-5)
        
        # 【 mlp (Feed-Forward Network)이 필요한 이유 】
        # Attention과 상호보완적 역할:
        # - Attention: 단어 간 "관계" 학습 (전역적)
        # - MLP: 각 위치에서 "변환" 수행 (지역적)
        #
        # 실제 예시:
        # Attention: "왕"과 "여왕"의 관계 파악
        # MLP: "왕"을 "남성 통치자"라는 의미로 변환
        #
        # 왜 Attention만으로 부족?:
        # - Attention은 선형 변환 위주
        # - MLP가 비선형 변환 추가 → 표현력 증가
        self.mlp = MLP(config)

    def forward(self, x):
        """
        전방 전파 함수 - Residual Connection의 존재 이유
        
        【 Residual Connection (잔차 연결)이 필요한 이유 】
        
        깊은 네트워크의 두 가지 문제를 해결:
        1. 그래디언트 소실: 역전파 시 그래디언트가 0에 가까워짐
        2. 정보 손실: 깊어질수록 원본 정보가 사라짐
        
        Residual Connection = "지름길(shortcut)"
        - 입력을 출력에 직접 더함 → 원본 정보 보존
        - 그래디언트가 직접 흐를 수 있는 경로 제공
        """
        # 【 첫 번째 Residual Connection: x + Attention(x) 】
        # 왜 더하기(+)?:
        # - 원본 x: 변환 전 정보 (기존 단어 의미)
        # - attn(ln_1(x)): 관계 정보 (다른 단어와의 연결)
        # - 둘을 더하면: 원본 의미 + 관계 정보 = 풍부한 표현
        #
        # 수식으로 표현:
        # y = x + F(x)  여기서 F는 Attention
        # 역전파 시: dy/dx = 1 + dF/dx
        # → 최소한 1의 그래디언트는 항상 흐름 (소실 방지)
        x = x + self.attn(self.ln_1(x))
        
        # 【 두 번째 Residual Connection: x + MLP(x) 】
        # 왜 또 더하기?:
        # - 현재 x: 원본 + 관계 정보
        # - mlp(ln_2(x)): 의미 변환 정보
        # - 둘을 더하면: 기존 정보 + 새로운 변환 = 더 깊은 이해
        #
        # 누적 효과:
        # 1단계: 원본
        # 2단계: 원본 + Attention
        # 3단계: 원본 + Attention + MLP
        # → 점진적으로 정보가 추가되며 깊어짐
        x = x + self.mlp(self.ln_2(x))
        
        return x

class GPT(nn.Module):
    """
    GPT(Generative Pre-trained Transformer) 메인 모델 클래스
    전체 모델을 통합하여 텍스트 생성 기능을 제공
    """
    def __init__(self, config):
        """
        GPT 모델 초기화 - 각 구성요소의 존재 이유
        
        【 GPT의 핵심 아이디어 】
        "텍스트는 단어의 순서" → 각 단어의 의미 + 위치 정보가 필요
        """
        super().__init__()  # 부모 클래스 초기화
        self.config = config  # 설정 저장 (generate 등에서 필요)
        
        # 【 ModuleDict를 사용하는 이유 】
        # - 구성요소들을 체계적으로 관리
        # - state_dict 저장/로드 시 자동 처리
        # - 네임스페이스 구분으로 디버깅 용이
        self.transformer = nn.ModuleDict(dict(
            
            # 【 wte (Word Token Embedding)이 필요한 이유 】
            # 컴퓨터는 단어를 직접 이해 못함 → 숫자(벡터)로 변환 필요
            # - vocab_size=50257: 총 50257개 단어를 알고 있음
            # - n_embd=768: 각 단어를 768차원 벡터로 표현
            #
            # 예시:
            # "cat" (ID: 3268) → [0.2, -0.5, 1.3, ...] (768개 숫자)
            # 비슷한 단어는 비슷한 벡터를 가짐 (cat ≈ dog)
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            
            # 【 wpe (Word Position Embedding)이 필요한 이유 】
            # Transformer는 순서 정보가 없음 → 위치 정보 추가 필요
            # - block_size=1024: 최대 1024개 위치 처리 가능
            # - 각 위치마다 고유한 768차원 벡터 할당
            #
            # 왜 위치가 중요?:
            # "나는 학교에 간다" vs "학교에 나는 간다"
            # → 같은 단어도 위치에 따라 의미가 달라짐
            #
            # 절대 위치 인코딩 사용:
            # 위치 0: [0.1, 0.2, ...] (첫 번째 단어용)
            # 위치 1: [0.3, -0.1, ...] (두 번째 단어용)
            wpe=nn.Embedding(config.block_size, config.n_embd),
            
            # 【 h (Transformer Blocks)가 필요한 이유 】
            # 하나의 Block = 한 단계의 이해
            # 여러 Block = 점진적으로 깊은 이해
            #
            # 12개 Block의 진행 과정:
            # Block 1: 단순한 단어 관계 파악
            # Block 2-4: 구문 구조 이해 (주어, 동사 등)
            # Block 5-8: 의미 관계 파악 (누가 무엇을 하는지)
            # Block 9-12: 추상적 개념 이해 (감정, 의도 등)
            #
            # 왜 리스트?:
            # - 순차적으로 통과해야 함
            # - 각 Block은 이전 Block의 출력을 입력으로 받음
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            
            # 【 ln_f (Final LayerNorm)이 필요한 이유 】
            # 마지막 Block 출력을 정규화 → 예측 안정성
            # - 12개 Block을 거치면서 값이 커질 수 있음
            # - 출력층 전에 스케일 조정 필요
            # - softmax 전 값이 너무 크면 수치 불안정
            ln_f=nn.LayerNorm(config.n_embd, eps=1e-5),
        ))
        
        # 【 lm_head (Language Model Head)가 필요한 이유 】
        # 768차원 벡터 → 50257개 단어 확률로 변환
        # - 입력: 문맥 정보가 담긴 768차원 벡터
        # - 출력: 다음 단어가 될 확률 (50257개)
        #
        # bias=False인 이유:
        # - GPT-2 논문에서 실험적으로 bias 없이도 성능 좋음
        # - 파라미터 수 절약 (50257개 절약)
        # - 입력 임베딩과 가중치 공유 시 대칭성 유지
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        
        # 【 가중치 공유(Weight Sharing)가 필요한 이유 】
        # 입력 임베딩(wte)과 출력층(lm_head)이 같은 가중치 사용
        #
        # 장점:
        # 1. 파라미터 절약: 768 × 50257 = 38M 파라미터 절약
        # 2. 의미적 일관성: "cat" 입력 임베딩 ≈ "cat" 출력 임베딩
        # 3. 학습 효율: 입출력 모두에서 학습 신호를 받음
        #
        # 수학적 의미:
        # - 입력: 단어 ID → 임베딩 벡터 (lookup)
        # - 출력: 임베딩 벡터 → 단어 확률 (내적)
        # - 같은 행렬을 전치해서 사용
        self.transformer.wte.weight = self.lm_head.weight
        
        # 【 가중치 초기화가 필요한 이유 】
        # 랜덤 초기화는 학습 시작점을 결정
        # - 너무 크면: 그래디언트 폭발
        # - 너무 작으면: 그래디언트 소실
        # - N(0, 0.02): GPT에 최적화된 초기화
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """
        모델 가중치 초기화 함수
        GPT-2 논문에서 제안된 초기화 방식 사용
        """
        if isinstance(module, nn.Linear):  # 선형 레이어인 경우
            # 가중치를 정규분포 N(0, 0.02^2)로 초기화
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:  # 편향이 있으면
                nn.init.zeros_(module.bias)  # 0으로 초기화
        elif isinstance(module, nn.Embedding):  # 임베딩 레이어인 경우
            # 임베딩 가중치도 정규분포 N(0, 0.02^2)로 초기화
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        """
        전방 전파 함수
        idx: 입력 토큰 ID들 (B, T) 형태
        targets: 레이블 토큰 ID들 (B, T) 형태, 훈련시에만 사용
        
        반환:
        logits: 어휘에 대한 예측 확률
        loss: 손실값 (훈련시에만 계산)
        """
        device = idx.device  # 입력 데이터가 위치한 디바이스 (CPU 또는 GPU)
        b, t = idx.size()  # 배치 크기와 시퀀스 길이 추출
        
        # 시퀀스 길이가 모델이 처리할 수 있는 최대 길이를 초과하는지 확인
        assert t <= self.config.block_size, f"시퀀스 길이 {t}를 처리할 수 없습니다. 블록 크기는 {self.config.block_size}입니다."
        
        # 위치 인덱스 생성 (0, 1, 2, ..., t-1)
        pos = torch.arange(0, t, dtype=torch.long, device=device)
        
        # 단어와 위치 임베딩 계산
        tok_emb = self.transformer.wte(idx)  # 단어 임베딩: (b, t, n_embd)
        pos_emb = self.transformer.wpe(pos)  # 위치 임베딩: (t, n_embd)
        x = tok_emb + pos_emb  # 두 임베딩을 더하여 최종 입력 생성
        
        # 모든 Transformer 블록들을 순차적으로 통과
        for block in self.transformer.h:
            x = block(x)  # 각 블록은 Attention과 MLP를 포함
        
        # 최종 Layer Normalization 적용
        x = self.transformer.ln_f(x)
        
        # 출력 계산 및 손실 계산
        if targets is not None:
            # 훈련 모드: 모든 위치에서 예측 계산
            logits = self.lm_head(x)  # (b, t, vocab_size)
            # Cross-Entropy 손실 계산 (2D로 변형하여 계산)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            # 추론 모드: 마지막 위치만 예측 (메모리 효율성)
            logits = self.lm_head(x[:, [-1], :])  # (b, 1, vocab_size)
            loss = None  # 손실 계산 안 함
            
        return logits, loss

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        """
        AdamW 옵티마이저 설정 함수
        가중치 감쇠(weight decay)를 적절히 적용하여 과적합 방지
        """
        # 가중치 감쇠를 적용할 파라미터와 적용하지 않을 파라미터를 분리
        decay = set()  # 감쇠를 적용할 파라미터들
        no_decay = set()  # 감쇠를 적용하지 않을 파라미터들
        
        # 감쇠를 적용할 모듈 타입 (주로 선형 레이어)
        whitelist_weight_modules = (torch.nn.Linear, )
        # 감쇠를 적용하지 않을 모듈 타입 (LayerNorm, Embedding)
        blacklist_weight_modules = (torch.nn.LayerNorm, torch.nn.Embedding)
        
        # 모델의 모든 모듈과 파라미터를 순회
        for mn, m in self.named_modules():  # 모듈 이름과 모듈 객체
            for pn, p in m.named_parameters():  # 파라미터 이름과 파라미터 객체
                # 전체 파라미터 이름 생성 ("module.param" 형식)
                fpn = '%s.%s' % (mn, pn) if mn else pn
                
                # 편향(bias) 파라미터는 감쇠 적용 안 함
                if pn.endswith('bias'):
                    no_decay.add(fpn)
                # 선형 레이어의 가중치는 감쇠 적용
                elif pn.endswith('weight') and isinstance(m, whitelist_weight_modules):
                    decay.add(fpn)
                # LayerNorm이나 Embedding의 가중치는 감쇠 적용 안 함
                elif pn.endswith('weight') and isinstance(m, blacklist_weight_modules):
                    no_decay.add(fpn)
        
        # 모든 파라미터를 딕셔너리로 저장
        param_dict = {pn: p for pn, p in self.named_parameters()}
        
        # 검증: 동일한 파라미터가 두 집합에 모두 속하면 안 됨
        inter_params = decay & no_decay  # 교집합
        union_params = decay | no_decay  # 합집합
        assert len(inter_params) == 0, f"파라미터 {str(inter_params)}가 감쇠/비감쇠 두 집합에 모두 포함되어 있습니다!"
        assert len(param_dict.keys() - union_params) == 0, f"파라미터 {str(param_dict.keys() - union_params)}가 어느 집합에도 분류되지 않았습니다!"
        
        # 옵티마이저 그룹 생성
        optim_groups = [
            # 가중치 감쇠를 적용할 파라미터들
            {"params": [param_dict[pn] for pn in sorted(list(decay))], "weight_decay": weight_decay},
            # 가중치 감쇠를 적용하지 않을 파라미터들
            {"params": [param_dict[pn] for pn in sorted(list(no_decay))], "weight_decay": 0.0},
        ]
        
        # AdamW 옵티마이저 생성
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas)
        return optimizer

    @torch.no_grad()  # 그래디언트 계산을 비활성화 (추론시 메모리 절약)
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        텍스트 생성 메서드
        주어진 시작 토큰들에서 시작하여 새로운 토큰들을 생성
        
        매개변수:
        idx: 시작 토큰 시퀀스 (B, T)
        max_new_tokens: 생성할 새 토큰의 최대 개수
        temperature: 생성 다양성 조절 (1.0=원래 확률, 낮을수록 보수적)
        top_k: 상위 k개 토큰만 고려 (None이면 모든 토큰 고려)
        """
        for _ in range(max_new_tokens):  # 지정된 개수만큼 토큰 생성
            # 컨텍스트가 모델의 최대 처리 길이를 초과하면 뒤쪽만 사용
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            
            # 다음 토큰 예측
            logits, _ = self(idx_cond)  # 모델 예측 수행
            logits = logits[:, -1, :] / temperature  # 마지막 위치만 사용하고 온도 적용
            
            # top-k 필터링: 상위 k개 토큰만 고려하여 다양성 조절
            if top_k is not None:
                # 상위 k개 값 추출
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                # k번째 값보다 낮은 값들을 -∞로 설정 (선택 확률 0으로 만듦)
                logits[logits < v[:, [-1]]] = -float('Inf')
            
            # 로짓을 확률로 변환하고 샘플링
            probs = F.softmax(logits, dim=-1)  # 확률 분포로 변환
            idx_next = torch.multinomial(probs, num_samples=1)  # 확률에 따라 다음 토큰 샘플링
            
            # 생성된 토큰을 기존 시퀀스에 추가
            idx = torch.cat((idx, idx_next), dim=1)
            
        return idx

# -----------------
# 3. 데이터 준비 (훈련용 데이터 준비 및 전처리)
# -----------------
def get_data():
    """
    데이터 다운로드 및 토크나이징 함수
    Shakespeare 작품 데이터를 다운로드하고 GPT-2 토크나이저로 인코딩
    
    반환:
    train_data: 훈련용 토큰 리스트 (90%)
    val_data: 검증용 토큰 리스트 (10%)
    """
    # 데이터 파일이 없으면 인터넷에서 다운로드
    if not os.path.exists('input.txt'):
        print("셰익스피어 데이터를 다운로드 중...")
        # 예제 데이터 URL (Tiny Shakespeare 데이터셋)
        url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
        try:
            # HTTP GET 요청으로 데이터 다운로드
            data_text = requests.get(url).text
            # 다운로드한 데이터를 로컬 파일로 저장
            with open('input.txt', 'w', encoding='utf-8') as f:
                f.write(data_text)
            print("데이터 다운로드 완료!")
        except Exception as e:
            print(f"데이터 다운로드 실패: {e}")
            sys.exit(1)  # 오류 발생 시 프로그램 종료
    
    # 저장된 데이터 파일 읽기
    with open('input.txt', 'r', encoding='utf-8') as f:
        text = f.read()
    
    # tiktoken 라이브러리를 사용하여 텍스트를 토큰으로 변환
    try:
        import tiktoken  # OpenAI의 GPT 모델에서 사용하는 토크나이저
        enc = tiktoken.get_encoding("gpt2")  # GPT-2에서 사용하는 인코더 받아오기
        data = enc.encode(text)  # 텍스트를 토큰 ID 리스트로 변환
        print(f"데이터 크기: {len(data):,} 토큰")  # 전체 토큰 수 출력
    except ImportError:
        # tiktoken이 설치되지 않은 경우 오류 메시지
        print("tiktoken이 설치되지 않았습니다. pip install tiktoken으로 설치하세요.")
        sys.exit(1)
    
    # 데이터를 훈련용과 검증용으로 분할
    n = len(data)  # 전체 데이터 크기
    train_data = data[:int(n*0.9)]    # 전체의 90%를 훈련용으로 사용
    val_data = data[int(n*0.9):]      # 나머지 10%를 검증용으로 사용
    return train_data, val_data

def get_batch(split, block_size, batch_size, train_data, val_data, device):
    """
    훈련/검증용 배치 데이터 생성 함수
    랜덤하게 선택된 위치에서 연속된 토큰 시퀀스를 추출
    
    매개변수:
    split: 'train' 또는 'val' - 어떤 데이터셋을 사용할지
    block_size: 각 시퀀스의 길이
    batch_size: 배치에 포함할 시퀀스 수
    train_data, val_data: 훈련 및 검증 데이터
    device: 데이터를 로드할 디바이스 (CPU 또는 GPU)
    
    반환:
    x: 입력 시퀀스 (batch_size, block_size)
    y: 타겟 시퀀스 (x에서 한 칸 앞으로 밀린 것)
    """
    # 훈련 또는 검증 데이터 선택
    data_split = train_data if split == 'train' else val_data
    
    # 랜덤한 시작 인덱스들 생성 (block_size 범위 내에서)
    # len(data_split) - block_size: 마지막에서 block_size만큼 여유를 둬야 함
    ix = torch.randint(len(data_split) - block_size, (batch_size,))
    
    # 입력 시퀀스 x: 각 인덱스에서 block_size만큼 추출
    x = torch.stack([torch.tensor(data_split[i:i+block_size], dtype=torch.long) for i in ix])
    
    # 타겟 시퀀스 y: x에서 한 칸 앞으로 밀린 것 (다음 단어 예측용)
    y = torch.stack([torch.tensor(data_split[i+1:i+1+block_size], dtype=torch.long) for i in ix])
    
    # 지정된 디바이스(CPU/GPU)로 데이터 이동 후 반환
    return x.to(device), y.to(device)

@torch.no_grad()  # 그래디언트 계산 비활성화 (평가 시 메모리 절약)
def estimate_loss(model, config, batch_size, train_data, val_data, device, eval_iters=200):
    """
    모델의 훈련/검증 손실 추정 함수
    여러 번의 배치에서 손실을 계산하여 평균을 구함
    
    매개변수:
    model: 평가할 모델
    config: 모델 설정
    batch_size: 배치 크기
    train_data, val_data: 데이터
    device: 디바이스
    eval_iters: 평가할 배치 수 (기본값: 200)
    
    반환:
    dict: {'train': 훈련_손실, 'val': 검증_손실}
    """
    out = {}  # 결과 저장용 딕셔너리
    model.eval()  # 모델을 평가 모드로 설정 (드롭아웃 비활성화 등)
    
    # 훈련과 검증 데이터 각각에 대해 손실 계산
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)  # 손실값들을 저장할 텐서
        
        # 지정된 횟수만큼 반복하여 손실 계산
        for k in range(eval_iters):
            # 배치 데이터 가져오기
            X, Y = get_batch(split, config.block_size, batch_size, train_data, val_data, device)
            
            # 혼합 정밀도 모드 (GPU에서만 활성화)
            with torch.cuda.amp.autocast(enabled=(device=='cuda')):
                logits, loss = model(X, Y)  # 모델 예측 및 손실 계산
            
            # 텐서에서 스칼라 값 추출하여 저장
            losses[k] = loss.item()
        
        # 모든 배치의 손실 평균 계산
        out[split] = losses.mean()
    
    model.train()  # 모델을 다시 훈련 모드로 설정
    return out

# -----------------
# 4. 학습 루프 (모델 훈련을 위한 메인 루프)
# -----------------
if __name__ == '__main__':
    """
    메인 실행 부분: 스크립트가 직접 실행될 때만 동작
    전체 학습 파이프라인을 실행합니다
    """
    # 하이퍼파라미터 설정 - 모델의 크기와 구조를 결정
    config = GPTConfig(
        block_size=256,   # 메모리 효율성을 위해 1024에서 축소 (한 번에 처리할 최대 토큰 수)
        vocab_size=50257, # GPT-2 표준 어휘 크기
        n_layer=6,        # Transformer 블록 수 (빠른 실험을 위해 12에서 축소)
        n_head=6,         # Multi-Head Attention의 헤드 수
        n_embd=384,       # 임베딩 차원 (빠른 실험을 위해 768에서 축소)
        dropout=0.2,      # 드롭아웃 비율 (과적합 방지)
        bias=True         # 선형 레이어에 편향 항 사용 여부
    )
    
    # 훈련 설정 - 학습 과정을 제어하는 하이퍼파라미터들
    batch_size = 32       # 배치 크기 (메모리 효율성을 위해 축소)
    max_iters = 3000      # 최대 훈련 이터레이션 수
    eval_interval = 300   # 평가 주기 (몇 이터마다 검증 수행)
    learning_rate = 1e-3  # 학습률 (0.001) - 가중치 업데이트 속도
    weight_decay = 1e-1   # 가중치 감쇠 (0.1) - 정규화 기법
    beta1 = 0.9           # AdamW 옵티마이저의 지수 이동 평균 매개변수
    beta2 = 0.95          # AdamW 옵티마이저의 지수 이동 분산 매개변수
    grad_clip = 1.0       # 그래디언트 클리핑 임계값 (그래디언트 폭발 방지)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'  # GPU 사용 가능하면 GPU, 아니면 CPU
    
    print(f"사용 디바이스: {device}")
    
    # 데이터 로드 및 전처리
    train_data, val_data = get_data()  # 셰익스피어 데이터를 다운로드하고 토큰화
    
    # 모델 초기화 및 디바이스로 이동
    model = GPT(config).to(device)  # GPT 모델 생성 후 지정된 디바이스로 이동
    
    # 모델 파라미터 수 계산 및 출력 (모델 크기 확인용)
    total_params = sum(p.numel() for p in model.parameters())  # 모든 파라미터의 요소 수 합계
    print(f"모델 파라미터 수: {total_params/1e6:.2f}M")  # 백만 단위로 출력
    
    # 옵티마이저 설정 (가중치 감쇠를 고려한 AdamW)
    optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), device)
    
    # 혼합 정밀도 학습을 위한 스케일러 (GPU에서만 활성화)
    # 연산 속도를 향상시키고 메모리 사용량을 줄임
    scaler = torch.cuda.amp.GradScaler(enabled=(device=='cuda'))
    
    # 메인 학습 루프 - 모델을 훈련시키는 핵심 부분
    print("학습 시작...")  # 훈련 시작 메시지
    start_time = time.time()  # 훈련 시작 시간 기록
    
    # 지정된 이터레이션 수만큼 훈련 반복
    for iter_num in range(max_iters):
        # 학습률 스케줄링 - 초기에는 낮은 학습률로 시작 (워밍업)
        lr = learning_rate  # 기본 학습률
        if iter_num < 100:  # 처음 100 이터에서는 워밍업 적용
            lr = learning_rate * iter_num / 100  # 점진적으로 학습률 증가
        
        # 모든 옵티마이저 그룹에 새 학습률 적용
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        
        # 주기적으로 모델 성능 평가 (검증 손실 확인)
        if iter_num % eval_interval == 0 or iter_num == max_iters - 1:
            # 훈련과 검증 데이터에서 손실 추정
            losses = estimate_loss(model, config, batch_size, train_data, val_data, device)
            elapsed = time.time() - start_time  # 경과 시간 계산
            # 훈련 진행 상황 출력 (이터레이션, 손실, 시간)
            print(f"Iter {iter_num:4d} | Train Loss: {losses['train']:.4f} | Val Loss: {losses['val']:.4f} | Time: {elapsed:.1f}s")
        
        # 한 이터레이션의 순전파 및 역전파 과정
        # 1. 훈련 배치 데이터 가져오기
        xb, yb = get_batch('train', config.block_size, batch_size, train_data, val_data, device)
        
        # 2. 혼합 정밀도 모드에서 순전파 수행 (더 빠른 연산)
        with torch.cuda.amp.autocast(enabled=(device=='cuda')):
            logits, loss = model(xb, yb)  # 모델 예측 및 손실 계산
        
        # 3. 역전파 준비 및 실행
        optimizer.zero_grad(set_to_none=True)  # 이전 그래디언트 지우기 (메모리 효율적)
        scaler.scale(loss).backward()  # 스케일링된 손실로 역전파 수행
        
        # 4. 그래디언트 클리핑 (그래디언트 폭발 방지)
        scaler.unscale_(optimizer)  # 스케일링 해제 후 클리핑
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)  # 그래디언트 노름 제한
        
        # 5. 옵티마이저 스텝 실행 (가중치 업데이트)
        scaler.step(optimizer)   # 스케일링된 그래디언트로 가중치 업데이트
        scaler.update()          # 다음 이터레이션을 위해 스케일러 업데이트
    
    print("학습 완료!")  # 훈련 완료 메시지
    
    # 훈련된 모델 저장 (나중에 로드하여 사용할 수 있도록)
    torch.save({
        'model': model.state_dict(),  # 모델의 학습된 가중치들
        'config': config,             # 모델 설정 정보
        'iter_num': iter_num,         # 마지막 이터레이션 번호
    }, 'model.pt')  # 파일명은 'model.pt'
    print("모델 저장 완료: model.pt")
    
    # -----------------
    # 5. 텍스트 생성 (훈련된 모델로 새로운 텍스트 생성 테스트)
    # -----------------
    print("\n=== 모델이 생성한 텍스트 ===")  # 텍스트 생성 섹션 시작
    model.eval()  # 모델을 평가 모드로 전환 (드롭아웃 비활성화)
    
    # 토크나이저 설정 - 텍스트를 토큰으로, 토큰을 텍스트로 변환
    import tiktoken  # OpenAI의 토크나이저 라이브러리
    enc = tiktoken.get_encoding("gpt2")  # GPT-2와 동일한 인코딩 방식 사용
    
    # 텍스트 생성을 위한 시작 프롬프트 설정
    start_text = "ROMEO:"  # 셰익스피어 스타일에 맞는 시작 단어
    # 텍스트를 토큰 ID로 변환하고 모델 입력 형식으로 준비
    start_tokens = torch.tensor(enc.encode(start_text), dtype=torch.long, device=device).unsqueeze(0)
    
    # 생성 시작 메시지
    print(f"시작 프롬프트: {start_text}")
    print("-" * 50)  # 구분선
    
    # 텍스트 생성 실행 (그래디언트 계산 비활성화)
    with torch.no_grad():
        # 모델의 generate 메서드로 새로운 토큰들 생성
        generated_tokens = model.generate(
            start_tokens,      # 시작 토큰 시퀀스
            max_new_tokens=200, # 생성할 새 토큰 수
            temperature=0.8,   # 생성 다양성 (낮을수록 보수적)
            top_k=200         # 상위 200개 토큰만 고려
        )
    
    # 생성된 토큰 ID들을 사람이 읽을 수 있는 텍스트로 변환
    generated_text = enc.decode(generated_tokens[0].tolist())
    print(generated_text)  # 생성된 텍스트 출력
    print("-" * 50)  # 마무리 구분선