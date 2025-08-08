#!/usr/bin/env python3
"""
================================================================================
🧪 GPT-2 모델 테스트 스크립트
================================================================================

저장된 GPT-2 모델을 로드하여 다양한 방식으로 테스트하는 스크립트입니다.
- 단일 프롬프트 테스트
- 여러 프롬프트 배치 테스트  
- 다양한 생성 설정 비교
- 성능 벤치마크

사용법:
  python test_model.py [옵션]
  
옵션:
  --model-path    모델 파일 경로 (기본: auto-detect)
  --prompt        사용할 프롬프트 (기본: 미리 정의된 프롬프트들)
  --max-tokens    생성할 최대 토큰 수 (기본: 100)
  --temperature   생성 다양성 (기본: 0.8)
  --top-k         상위 k개 토큰만 고려 (기본: 200)
  --benchmark     성능 벤치마크 실행
  --interactive   대화형 모드

================================================================================
"""

import os
import sys
import time
import argparse
from typing import List, Dict, Optional
import json

# 🚨 MPS 환경 변수 설정 (PyTorch 임포트 전)
def setup_mps_environment():
    """MPS 환경 변수 설정"""
    mps_env = {
        'PYTORCH_MPS_HIGH_WATERMARK_RATIO': '0.4',
        'PYTORCH_MPS_LOW_WATERMARK_RATIO': '0.2', 
        'PYTORCH_ENABLE_MPS_FALLBACK': '1',
    }
    
    for var, val in mps_env.items():
        if var in os.environ:
            try:
                existing_val = float(os.environ[var])
                if existing_val > 1.0 or existing_val < 0.1:
                    os.environ[var] = val
            except ValueError:
                os.environ[var] = val
        else:
            os.environ[var] = val

setup_mps_environment()

# 필요한 라이브러리 임포트
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
import platform

# 원본 코드에서 모델 정의 부분을 임포트하거나 복사
# (여기서는 간단히 하기 위해 필요한 클래스들만 재정의)

@dataclass
class GPTConfig:
    """GPT 모델 설정 클래스"""
    block_size: int = 256
    vocab_size: int = 50257
    n_layer: int = 8
    n_head: int = 8
    n_embd: int = 512
    dropout: float = 0.15
    bias: bool = False

# 모델 클래스들 (main_apple_silicon.py에서 복사)
class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        
        self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                    .view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size()
        
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        
        if hasattr(F, 'scaled_dot_product_attention'):
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=None, 
                                              dropout_p=self.dropout if self.training else 0, 
                                              is_causal=True)
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / (k.size(-1) ** 0.5))
            att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v
            
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y

class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU(approximate='tanh')
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, eps=1e-5)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, eps=1e-5)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            wpe=nn.Embedding(config.block_size, config.n_embd),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embd, eps=1e-5),
        ))
        
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight
        
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size
        
        pos = torch.arange(0, t, dtype=torch.long, device=device)
        
        tok_emb = self.transformer.wte(idx)
        pos_emb = self.transformer.wpe(pos)
        x = tok_emb + pos_emb
        
        for block in self.transformer.h:
            x = block(x)
        
        x = self.transformer.ln_f(x)
        
        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), 
                                  targets.view(-1), ignore_index=-1)
        else:
            logits = self.lm_head(x[:, [-1], :])
            loss = None
            
        return logits, loss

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

# 테스트 관련 함수들
def get_device():
    """최적 디바이스 선택"""
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    elif torch.cuda.is_available():
        return torch.device('cuda')
    else:
        return torch.device('cpu')

def find_model_file() -> Optional[str]:
    """모델 파일 자동 탐지"""
    possible_files = [
        'model_apple_silicon.pt',
        'model.pt'
    ]
    
    for file_path in possible_files:
        if os.path.exists(file_path):
            return file_path
    
    return None

def load_model(model_path: str, device: torch.device) -> tuple:
    """모델 로드 (PyTorch 2.6+ 호환성 포함)"""
    print(f"📦 모델 로딩 중: {model_path}")
    
    try:
        # PyTorch 2.6+ 호환성: weights_only=False로 사용자 정의 클래스 허용
        # 신뢰할 수 있는 모델 파일만 로드하세요
        try:
            checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        except TypeError:
            # 이전 PyTorch 버전 호환성
            checkpoint = torch.load(model_path, map_location=device)
        
        # 설정 정보 추출
        config = checkpoint.get('config', GPTConfig())
        print(f"   모델 설정: {config.n_layer}층, {config.n_head}헤드, {config.n_embd}차원")
        
        # 모델 생성
        model = GPT(config)
        model.load_state_dict(checkpoint['model'])
        model = model.to(device)
        model.eval()
        
        # 모델 정보
        n_params = sum(p.numel() for p in model.parameters())
        print(f"   파라미터 수: {n_params/1e6:.2f}M")
        
        # 추가 정보
        iter_num = checkpoint.get('iter_num', 'Unknown')
        print(f"   학습 이터레이션: {iter_num}")
        
        return model, config
        
    except Exception as e:
        print(f"❌ 모델 로딩 실패: {e}")
        sys.exit(1)

def setup_tokenizer():
    """토크나이저 설정"""
    try:
        import tiktoken
        return tiktoken.get_encoding("gpt2")
    except ImportError:
        print("❌ tiktoken이 설치되지 않았습니다: pip install tiktoken")
        sys.exit(1)

def generate_text(model: GPT, tokenizer, prompt: str, max_tokens: int = 100, 
                 temperature: float = 0.8, top_k: int = 200, device: torch.device = None) -> str:
    """텍스트 생성"""
    
    # 프롬프트 토큰화
    prompt_tokens = torch.tensor(tokenizer.encode(prompt), dtype=torch.long, device=device).unsqueeze(0)
    
    # 생성
    with torch.no_grad():
        generated_tokens = model.generate(
            prompt_tokens,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k
        )
    
    # 디코딩
    generated_text = tokenizer.decode(generated_tokens[0].tolist())
    return generated_text

def run_predefined_tests(model: GPT, tokenizer, device: torch.device, 
                        max_tokens: int = 100, temperature: float = 0.8, top_k: int = 200):
    """미리 정의된 테스트 실행"""
    
    test_prompts = [
        # 셰익스피어 스타일
        "ROMEO:",
        "To be or not to be",
        "JULIET:",
        
        # 일반 영어 텍스트
        "Once upon a time",
        "In a world where",
        "The quick brown fox",
        
        # 대화형
        "Hello, how are you",
        "What is the meaning of",
        "Tell me a story about",
    ]
    
    print("🧪 미리 정의된 프롬프트 테스트")
    print("=" * 60)
    
    for i, prompt in enumerate(test_prompts, 1):
        print(f"\n📝 테스트 {i}: '{prompt}'")
        print("-" * 40)
        
        start_time = time.time()
        generated = generate_text(model, tokenizer, prompt, max_tokens, temperature, top_k, device)
        end_time = time.time()
        
        print(generated)
        print(f"\n⏱️  생성 시간: {end_time - start_time:.2f}초")
        print(f"📊 생성 속도: {max_tokens / (end_time - start_time):.1f} tokens/sec")

def run_parameter_comparison(model: GPT, tokenizer, device: torch.device):
    """다양한 생성 매개변수 비교"""
    
    prompt = "Once upon a time"
    
    test_configs = [
        {"temperature": 0.3, "top_k": 50, "name": "보수적 (창의성 낮음)"},
        {"temperature": 0.8, "top_k": 200, "name": "균형적 (기본)"},
        {"temperature": 1.2, "top_k": None, "name": "창의적 (다양성 높음)"},
    ]
    
    print("\n🎛️  생성 매개변수 비교")
    print("=" * 60)
    
    for config in test_configs:
        print(f"\n📋 설정: {config['name']}")
        print(f"   Temperature: {config['temperature']}, Top-k: {config['top_k']}")
        print("-" * 40)
        
        generated = generate_text(
            model, tokenizer, prompt, 
            max_tokens=80,
            temperature=config['temperature'],
            top_k=config['top_k'],
            device=device
        )
        print(generated)

def run_benchmark(model: GPT, tokenizer, device: torch.device):
    """성능 벤치마크"""
    
    print("\n⚡ 성능 벤치마크")
    print("=" * 60)
    
    # 워밍업
    print("🔥 워밍업 중...")
    for _ in range(5):
        generate_text(model, tokenizer, "Test", max_tokens=10, device=device)
    
    # 벤치마크 설정들
    benchmark_configs = [
        {"tokens": 50, "runs": 10, "name": "짧은 텍스트"},
        {"tokens": 100, "runs": 5, "name": "보통 텍스트"},
        {"tokens": 200, "runs": 3, "name": "긴 텍스트"},
    ]
    
    results = []
    
    for config in benchmark_configs:
        print(f"\n📊 {config['name']} 벤치마크 ({config['tokens']} 토큰, {config['runs']}회)")
        
        times = []
        for i in range(config['runs']):
            start_time = time.time()
            generate_text(model, tokenizer, f"Benchmark test {i+1}", 
                         max_tokens=config['tokens'], temperature=0.8, device=device)
            end_time = time.time()
            times.append(end_time - start_time)
            print(f"   Run {i+1}: {times[-1]:.2f}초")
        
        avg_time = sum(times) / len(times)
        tokens_per_sec = config['tokens'] / avg_time
        
        print(f"   평균 시간: {avg_time:.2f}초")
        print(f"   처리 속도: {tokens_per_sec:.1f} tokens/sec")
        
        results.append({
            'name': config['name'],
            'tokens': config['tokens'],
            'avg_time': avg_time,
            'tokens_per_sec': tokens_per_sec
        })
    
    # 결과 요약
    print(f"\n📈 벤치마크 요약")
    print("-" * 40)
    for result in results:
        print(f"{result['name']:12}: {result['tokens_per_sec']:6.1f} tokens/sec")

def interactive_mode(model: GPT, tokenizer, device: torch.device):
    """대화형 모드"""
    
    print("\n💬 대화형 모드 시작")
    print("=" * 60)
    print("프롬프트를 입력하세요 ('quit' 또는 'exit'로 종료)")
    print("설정: /temp <값>, /topk <값>, /tokens <값>")
    print("-" * 60)
    
    # 기본 설정
    temperature = 0.8
    top_k = 200
    max_tokens = 100
    
    while True:
        try:
            user_input = input("\n🎭 프롬프트: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("👋 대화형 모드를 종료합니다.")
                break
                
            # 설정 명령어 처리
            if user_input.startswith('/'):
                parts = user_input.split()
                if len(parts) == 2:
                    cmd, value = parts
                    try:
                        if cmd == '/temp':
                            temperature = float(value)
                            print(f"   Temperature 설정: {temperature}")
                        elif cmd == '/topk':
                            top_k = int(value) if value != 'None' else None
                            print(f"   Top-k 설정: {top_k}")
                        elif cmd == '/tokens':
                            max_tokens = int(value)
                            print(f"   Max tokens 설정: {max_tokens}")
                        else:
                            print("   알 수 없는 명령어. 사용 가능: /temp, /topk, /tokens")
                    except ValueError:
                        print("   잘못된 값입니다.")
                else:
                    print("   사용법: /명령어 값")
                continue
            
            if not user_input:
                continue
            
            # 텍스트 생성
            print("\n🤖 생성 중...")
            start_time = time.time()
            
            generated = generate_text(
                model, tokenizer, user_input,
                max_tokens=max_tokens,
                temperature=temperature, 
                top_k=top_k,
                device=device
            )
            
            end_time = time.time()
            
            print("\n" + "="*60)
            print(generated)
            print("="*60)
            print(f"⏱️  생성 시간: {end_time - start_time:.2f}초")
            
        except KeyboardInterrupt:
            print("\n\n👋 대화형 모드를 종료합니다.")
            break
        except Exception as e:
            print(f"❌ 오류 발생: {e}")

def main():
    """메인 함수"""
    parser = argparse.ArgumentParser(description='GPT-2 모델 테스트')
    parser.add_argument('--model-path', type=str, help='모델 파일 경로')
    parser.add_argument('--prompt', type=str, help='사용할 프롬프트')
    parser.add_argument('--max-tokens', type=int, default=100, help='생성할 최대 토큰 수')
    parser.add_argument('--temperature', type=float, default=0.8, help='생성 다양성')
    parser.add_argument('--top-k', type=int, default=200, help='상위 k개 토큰만 고려')
    parser.add_argument('--benchmark', action='store_true', help='성능 벤치마크 실행')
    parser.add_argument('--interactive', action='store_true', help='대화형 모드')
    parser.add_argument('--compare-params', action='store_true', help='매개변수 비교')
    
    args = parser.parse_args()
    
    # 헤더
    print("🧪 GPT-2 모델 테스트 스크립트")
    print("=" * 60)
    
    # 디바이스 설정
    device = get_device()
    print(f"🖥️  사용 디바이스: {device}")
    
    # 모델 파일 찾기
    model_path = args.model_path or find_model_file()
    if not model_path:
        print("❌ 모델 파일을 찾을 수 없습니다.")
        print("   다음 파일들 중 하나가 필요합니다:")
        print("   - model_apple_silicon.pt")
        print("   - model.pt")
        sys.exit(1)
    
    # 모델 로드
    model, config = load_model(model_path, device)
    tokenizer = setup_tokenizer()
    
    print(f"✅ 모델 로딩 완료\n")
    
    # 테스트 실행
    if args.interactive:
        interactive_mode(model, tokenizer, device)
    elif args.benchmark:
        run_benchmark(model, tokenizer, device)
    elif args.compare_params:
        run_parameter_comparison(model, tokenizer, device)
    elif args.prompt:
        # 단일 프롬프트 테스트
        print(f"📝 사용자 프롬프트: '{args.prompt}'")
        print("-" * 40)
        generated = generate_text(
            model, tokenizer, args.prompt,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            device=device
        )
        print(generated)
    else:
        # 기본 테스트 실행
        run_predefined_tests(model, tokenizer, device, 
                           args.max_tokens, args.temperature, args.top_k)
        
        if input("\n🎛️  매개변수 비교 테스트를 실행할까요? (y/N): ").lower().startswith('y'):
            run_parameter_comparison(model, tokenizer, device)
            
        if input("\n⚡ 성능 벤치마크를 실행할까요? (y/N): ").lower().startswith('y'):
            run_benchmark(model, tokenizer, device)

if __name__ == "__main__":
    main()