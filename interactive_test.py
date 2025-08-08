#!/usr/bin/env python3
"""
================================================================================
💬 GPT-2 대화형 테스트 스크립트
================================================================================

저장된 GPT-2 모델과 실시간으로 대화할 수 있는 스크립트입니다.
사용자 친화적인 인터페이스와 다양한 설정 옵션을 제공합니다.

주요 기능:
✅ 실시간 텍스트 생성
✅ 생성 매개변수 실시간 조정
✅ 다양한 프롬프트 템플릿
✅ 생성 결과 저장 기능
✅ 성능 모니터링
✅ 색상 출력 지원

사용법:
  python interactive_test.py [--model-path 모델경로]

================================================================================
"""

import os
import sys
import time
import json
import argparse
from datetime import datetime
from typing import Optional

# 🚨 MPS 환경 변수 설정
def setup_mps():
    mps_env = {
        'PYTORCH_MPS_HIGH_WATERMARK_RATIO': '0.4',
        'PYTORCH_MPS_LOW_WATERMARK_RATIO': '0.2',
        'PYTORCH_ENABLE_MPS_FALLBACK': '1',
    }
    for var, val in mps_env.items():
        if var in os.environ:
            try:
                existing = float(os.environ[var])
                if existing > 1.0 or existing < 0.1:
                    os.environ[var] = val
            except ValueError:
                os.environ[var] = val
        else:
            os.environ[var] = val

setup_mps()

# 필요한 라이브러리
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass

# 색상 출력용 (터미널 지원시)
class Colors:
    RED = '\033[31m'
    GREEN = '\033[32m'
    YELLOW = '\033[33m'
    BLUE = '\033[34m'
    MAGENTA = '\033[35m'
    CYAN = '\033[36m'
    WHITE = '\033[37m'
    BOLD = '\033[1m'
    RESET = '\033[0m'

# 모델 정의 (test_model.py와 동일한 구조)
@dataclass
class GPTConfig:
    block_size: int = 256
    vocab_size: int = 50257
    n_layer: int = 8
    n_head: int = 8
    n_embd: int = 512
    dropout: float = 0.15
    bias: bool = False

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

# 유틸리티 함수들
def get_device():
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    elif torch.cuda.is_available():
        return torch.device('cuda')
    else:
        return torch.device('cpu')

def find_model_file():
    for path in ['model_apple_silicon.pt', 'model.pt']:
        if os.path.exists(path):
            return path
    return None

def load_model(model_path, device):
    # PyTorch 2.6+ 호환성: weights_only=False로 사용자 정의 클래스 허용
    try:
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    except TypeError:
        # 이전 PyTorch 버전 호환성
        checkpoint = torch.load(model_path, map_location=device)
    
    config = checkpoint.get('config', GPTConfig())
    
    model = GPT(config)
    model.load_state_dict(checkpoint['model'])
    model = model.to(device)
    model.eval()
    
    return model, config

def setup_tokenizer():
    try:
        import tiktoken
        return tiktoken.get_encoding("gpt2")
    except ImportError:
        print(f"{Colors.RED}❌ tiktoken이 설치되지 않았습니다: pip install tiktoken{Colors.RESET}")
        sys.exit(1)

class InteractiveGPT:
    """대화형 GPT 인터페이스"""
    
    def __init__(self, model, tokenizer, device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        
        # 기본 설정
        self.temperature = 0.8
        self.top_k = 200
        self.max_tokens = 150
        
        # 통계
        self.session_start = time.time()
        self.total_generations = 0
        self.total_tokens = 0
        self.generation_times = []
        
        # 결과 저장용
        self.session_log = []
    
    def print_header(self):
        """헤더 출력"""
        print(f"{Colors.CYAN}{'='*70}")
        print(f"💬 GPT-2 대화형 테스트 - Apple Silicon 최적화")
        print(f"{'='*70}{Colors.RESET}")
        print(f"{Colors.GREEN}🤖 모델 준비 완료! 대화를 시작하세요.{Colors.RESET}")
        print()
        self.print_help()
    
    def print_help(self):
        """도움말 출력"""
        print(f"{Colors.YELLOW}📋 사용 가능한 명령어:")
        print(f"   /help          - 이 도움말 표시")
        print(f"   /settings      - 현재 설정 확인")
        print(f"   /temp <값>     - Temperature 설정 (0.1-2.0)")
        print(f"   /topk <값>     - Top-k 설정 (1-1000, 'none')")
        print(f"   /tokens <값>   - 최대 토큰 수 (1-500)")
        print(f"   /presets       - 미리 정의된 설정 보기")
        print(f"   /templates     - 프롬프트 템플릿 보기")
        print(f"   /stats         - 세션 통계 확인")
        print(f"   /save          - 대화 기록 저장")
        print(f"   /clear         - 화면 지우기")
        print(f"   /quit, /exit   - 종료")
        print(f"{Colors.RESET}")
    
    def print_settings(self):
        """현재 설정 출력"""
        print(f"{Colors.BLUE}⚙️  현재 설정:")
        print(f"   Temperature: {self.temperature}")
        print(f"   Top-k:       {self.top_k}")
        print(f"   Max tokens:  {self.max_tokens}")
        print(f"{Colors.RESET}")
    
    def print_presets(self):
        """미리 정의된 설정들"""
        presets = {
            "creative": {"temp": 1.2, "topk": None, "desc": "매우 창의적, 예측 불가능"},
            "balanced": {"temp": 0.8, "topk": 200, "desc": "균형잡힌 창의성"},
            "focused": {"temp": 0.5, "topk": 50, "desc": "집중적이고 일관된"},
            "conservative": {"temp": 0.3, "topk": 20, "desc": "보수적이고 안전한"},
        }
        
        print(f"{Colors.MAGENTA}🎛️  미리 정의된 설정:")
        for name, config in presets.items():
            print(f"   {name:12}: temp={config['temp']:3.1f}, topk={str(config['topk']):>4} - {config['desc']}")
        print(f"   사용법: /preset <이름>{Colors.RESET}")
    
    def print_templates(self):
        """프롬프트 템플릿들"""
        templates = {
            "story": "Once upon a time in a distant land,",
            "dialog": "Person A: Hello! How are you today?\nPerson B:",
            "explain": "Let me explain how",
            "code": "Here's a simple Python function that",
            "poem": "In the quiet of the morning,",
            "news": "Breaking news:",
            "review": "This product is",
            "email": "Dear [Name],\n\nI hope this email finds you well.",
        }
        
        print(f"{Colors.MAGENTA}📝 프롬프트 템플릿:")
        for name, template in templates.items():
            print(f"   {name:8}: {template[:50]}...")
        print(f"   사용법: /template <이름>{Colors.RESET}")
    
    def print_stats(self):
        """세션 통계"""
        duration = time.time() - self.session_start
        avg_time = sum(self.generation_times) / len(self.generation_times) if self.generation_times else 0
        avg_speed = (sum(self.generation_times) / len(self.generation_times) * self.max_tokens) if self.generation_times else 0
        
        print(f"{Colors.CYAN}📊 세션 통계:")
        print(f"   세션 시간:     {duration/60:.1f}분")
        print(f"   총 생성 횟수:   {self.total_generations}회")
        print(f"   총 토큰 수:     {self.total_tokens}")
        print(f"   평균 생성시간:  {avg_time:.2f}초")
        print(f"   평균 속도:     {self.total_tokens/sum(self.generation_times) if self.generation_times else 0:.1f} tokens/sec")
        print(f"{Colors.RESET}")
    
    def apply_preset(self, preset_name):
        """미리 정의된 설정 적용"""
        presets = {
            "creative": {"temp": 1.2, "topk": None},
            "balanced": {"temp": 0.8, "topk": 200},  
            "focused": {"temp": 0.5, "topk": 50},
            "conservative": {"temp": 0.3, "topk": 20},
        }
        
        if preset_name in presets:
            config = presets[preset_name]
            self.temperature = config["temp"]
            self.top_k = config["topk"]
            print(f"{Colors.GREEN}✅ '{preset_name}' 설정이 적용되었습니다.{Colors.RESET}")
            self.print_settings()
        else:
            print(f"{Colors.RED}❌ 알 수 없는 프리셋: {preset_name}{Colors.RESET}")
            self.print_presets()
    
    def use_template(self, template_name):
        """템플릿 사용"""
        templates = {
            "story": "Once upon a time in a distant land,",
            "dialog": "Person A: Hello! How are you today?\nPerson B:",
            "explain": "Let me explain how",
            "code": "Here's a simple Python function that",
            "poem": "In the quiet of the morning,",
            "news": "Breaking news:",
            "review": "This product is",
            "email": "Dear [Name],\n\nI hope this email finds you well.",
        }
        
        if template_name in templates:
            return templates[template_name]
        else:
            print(f"{Colors.RED}❌ 알 수 없는 템플릿: {template_name}{Colors.RESET}")
            self.print_templates()
            return None
    
    def generate_text(self, prompt):
        """텍스트 생성"""
        try:
            prompt_tokens = torch.tensor(
                self.tokenizer.encode(prompt), 
                dtype=torch.long, 
                device=self.device
            ).unsqueeze(0)
            
            start_time = time.time()
            
            with torch.no_grad():
                generated_tokens = self.model.generate(
                    prompt_tokens,
                    max_new_tokens=self.max_tokens,
                    temperature=self.temperature,
                    top_k=self.top_k
                )
            
            end_time = time.time()
            generation_time = end_time - start_time
            
            generated_text = self.tokenizer.decode(generated_tokens[0].tolist())
            
            # 통계 업데이트
            self.total_generations += 1
            self.total_tokens += self.max_tokens
            self.generation_times.append(generation_time)
            
            # 로그 저장
            self.session_log.append({
                'timestamp': datetime.now().isoformat(),
                'prompt': prompt,
                'generated': generated_text,
                'settings': {
                    'temperature': self.temperature,
                    'top_k': self.top_k,
                    'max_tokens': self.max_tokens
                },
                'generation_time': generation_time
            })
            
            return generated_text, generation_time
            
        except Exception as e:
            print(f"{Colors.RED}❌ 생성 중 오류: {e}{Colors.RESET}")
            return None, 0
    
    def save_session(self):
        """세션 저장"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"gpt2_session_{timestamp}.json"
        
        session_data = {
            'session_info': {
                'start_time': datetime.fromtimestamp(self.session_start).isoformat(),
                'end_time': datetime.now().isoformat(),
                'total_generations': self.total_generations,
                'total_tokens': self.total_tokens,
                'device': str(self.device)
            },
            'conversations': self.session_log
        }
        
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(session_data, f, indent=2, ensure_ascii=False)
            print(f"{Colors.GREEN}✅ 세션이 저장되었습니다: {filename}{Colors.RESET}")
        except Exception as e:
            print(f"{Colors.RED}❌ 저장 실패: {e}{Colors.RESET}")
    
    def run(self):
        """메인 대화 루프"""
        self.print_header()
        
        while True:
            try:
                # 프롬프트 입력
                user_input = input(f"{Colors.BOLD}🎭 프롬프트: {Colors.RESET}").strip()
                
                if not user_input:
                    continue
                
                # 명령어 처리
                if user_input.startswith('/'):
                    parts = user_input.split()
                    cmd = parts[0]
                    
                    if cmd in ['/quit', '/exit']:
                        if input(f"{Colors.YELLOW}정말 종료하시겠습니까? (y/N): {Colors.RESET}").lower().startswith('y'):
                            break
                        continue
                    
                    elif cmd == '/help':
                        self.print_help()
                    
                    elif cmd == '/settings':
                        self.print_settings()
                    
                    elif cmd == '/presets':
                        self.print_presets()
                    
                    elif cmd == '/templates':
                        self.print_templates()
                    
                    elif cmd == '/stats':
                        self.print_stats()
                    
                    elif cmd == '/save':
                        self.save_session()
                    
                    elif cmd == '/clear':
                        os.system('clear' if os.name == 'posix' else 'cls')
                        self.print_header()
                    
                    elif cmd == '/temp' and len(parts) == 2:
                        try:
                            temp = float(parts[1])
                            if 0.1 <= temp <= 2.0:
                                self.temperature = temp
                                print(f"{Colors.GREEN}✅ Temperature: {temp}{Colors.RESET}")
                            else:
                                print(f"{Colors.RED}❌ Temperature는 0.1-2.0 사이여야 합니다{Colors.RESET}")
                        except ValueError:
                            print(f"{Colors.RED}❌ 숫자를 입력하세요{Colors.RESET}")
                    
                    elif cmd == '/topk' and len(parts) == 2:
                        try:
                            if parts[1].lower() == 'none':
                                self.top_k = None
                                print(f"{Colors.GREEN}✅ Top-k: None (모든 토큰 고려){Colors.RESET}")
                            else:
                                topk = int(parts[1])
                                if 1 <= topk <= 1000:
                                    self.top_k = topk
                                    print(f"{Colors.GREEN}✅ Top-k: {topk}{Colors.RESET}")
                                else:
                                    print(f"{Colors.RED}❌ Top-k는 1-1000 사이여야 합니다{Colors.RESET}")
                        except ValueError:
                            print(f"{Colors.RED}❌ 숫자 또는 'none'을 입력하세요{Colors.RESET}")
                    
                    elif cmd == '/tokens' and len(parts) == 2:
                        try:
                            tokens = int(parts[1])
                            if 1 <= tokens <= 500:
                                self.max_tokens = tokens
                                print(f"{Colors.GREEN}✅ Max tokens: {tokens}{Colors.RESET}")
                            else:
                                print(f"{Colors.RED}❌ 토큰 수는 1-500 사이여야 합니다{Colors.RESET}")
                        except ValueError:
                            print(f"{Colors.RED}❌ 숫자를 입력하세요{Colors.RESET}")
                    
                    elif cmd == '/preset' and len(parts) == 2:
                        self.apply_preset(parts[1])
                    
                    elif cmd == '/template' and len(parts) == 2:
                        template = self.use_template(parts[1])
                        if template:
                            user_input = template
                        else:
                            continue
                    
                    else:
                        print(f"{Colors.RED}❌ 알 수 없는 명령어. /help로 도움말을 확인하세요{Colors.RESET}")
                    
                    # 템플릿이 아닌 명령어는 여기서 계속
                    if not cmd == '/template':
                        continue
                
                # 텍스트 생성
                print(f"{Colors.CYAN}🤖 생성 중...{Colors.RESET}")
                generated_text, gen_time = self.generate_text(user_input)
                
                if generated_text:
                    # 결과 출력
                    print(f"\n{Colors.WHITE}{'='*70}")
                    print(generated_text)
                    print(f"{'='*70}{Colors.RESET}")
                    
                    # 성능 정보
                    tokens_per_sec = self.max_tokens / gen_time if gen_time > 0 else 0
                    print(f"{Colors.BLUE}⏱️  생성 시간: {gen_time:.2f}초 | 속도: {tokens_per_sec:.1f} tokens/sec{Colors.RESET}")
                    print()
                
            except KeyboardInterrupt:
                print(f"\n{Colors.YELLOW}💡 Ctrl+C를 누르셨네요. /quit으로 종료하거나 계속 진행하세요.{Colors.RESET}")
                continue
            except EOFError:
                break
            except Exception as e:
                print(f"{Colors.RED}❌ 오류 발생: {e}{Colors.RESET}")
        
        # 종료 처리
        print(f"\n{Colors.GREEN}👋 대화를 종료합니다.{Colors.RESET}")
        
        if self.session_log and input(f"{Colors.YELLOW}세션을 저장하시겠습니까? (y/N): {Colors.RESET}").lower().startswith('y'):
            self.save_session()
        
        self.print_stats()

def main():
    parser = argparse.ArgumentParser(description='GPT-2 대화형 테스트')
    parser.add_argument('--model-path', type=str, help='모델 파일 경로')
    args = parser.parse_args()
    
    # 디바이스 설정
    device = get_device()
    
    # 모델 파일 찾기
    model_path = args.model_path or find_model_file()
    if not model_path:
        print(f"{Colors.RED}❌ 모델 파일을 찾을 수 없습니다.{Colors.RESET}")
        print("다음 중 하나가 필요합니다:")
        print("- model_apple_silicon.pt")
        print("- model.pt")
        sys.exit(1)
    
    try:
        # 모델 로드
        print(f"{Colors.BLUE}📦 모델 로딩 중: {model_path}{Colors.RESET}")
        model, config = load_model(model_path, device)
        tokenizer = setup_tokenizer()
        
        # 대화형 인터페이스 시작
        interactive_gpt = InteractiveGPT(model, tokenizer, device)
        interactive_gpt.run()
        
    except Exception as e:
        print(f"{Colors.RED}❌ 초기화 실패: {e}{Colors.RESET}")
        sys.exit(1)

if __name__ == "__main__":
    main()