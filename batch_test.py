#!/usr/bin/env python3
"""
================================================================================
📊 GPT-2 배치 테스트 스크립트
================================================================================

저장된 GPT-2 모델로 대량의 텍스트를 생성하고 분석하는 스크립트입니다.
연구, 평가, 벤치마킹 목적으로 사용할 수 있습니다.

주요 기능:
✅ 대량 텍스트 생성 (CSV/JSON 출력)
✅ 다양한 매개변수 조합 테스트
✅ 성능 벤치마크 및 통계
✅ 텍스트 품질 분석
✅ 결과 시각화 (선택적)
✅ 진행률 표시

사용법:
  python batch_test.py [옵션]

예시:
  python batch_test.py --num-samples 100 --output results.csv
  python batch_test.py --benchmark --compare-settings
  python batch_test.py --prompts-file my_prompts.txt

================================================================================
"""

import os
import sys
import time
import json
import csv
import argparse
from datetime import datetime
from typing import List, Dict, Optional, Tuple
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

# 🚨 MPS 환경 설정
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

# 필수 라이브러리
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass

# 진행률 표시용
try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    print("⚠️  tqdm이 없어 진행률 표시가 제한됩니다. pip install tqdm으로 설치하세요.")

# 모델 정의 (이전 스크립트들과 동일)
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
        print("❌ tiktoken이 설치되지 않았습니다: pip install tiktoken")
        sys.exit(1)

class BatchTester:
    """배치 테스트 실행 클래스"""
    
    def __init__(self, model, tokenizer, device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.results = []
        self.lock = threading.Lock()
    
    def generate_single(self, prompt: str, max_tokens: int, temperature: float, 
                       top_k: Optional[int], sample_id: int) -> Dict:
        """단일 텍스트 생성"""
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
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    top_k=top_k
                )
            
            end_time = time.time()
            generated_text = self.tokenizer.decode(generated_tokens[0].tolist())
            
            # 텍스트 분석
            analysis = self.analyze_text(generated_text, prompt)
            
            return {
                'sample_id': sample_id,
                'prompt': prompt,
                'generated_text': generated_text,
                'settings': {
                    'max_tokens': max_tokens,
                    'temperature': temperature,
                    'top_k': top_k
                },
                'metrics': {
                    'generation_time': end_time - start_time,
                    'tokens_per_sec': max_tokens / (end_time - start_time),
                    'total_length': len(generated_text),
                    'prompt_length': len(prompt),
                    'generated_length': len(generated_text) - len(prompt),
                },
                'analysis': analysis,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            return {
                'sample_id': sample_id,
                'prompt': prompt,
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
    
    def analyze_text(self, text: str, prompt: str) -> Dict:
        """텍스트 기본 분석"""
        generated_part = text[len(prompt):]
        
        return {
            'word_count': len(generated_part.split()),
            'sentence_count': generated_part.count('.') + generated_part.count('!') + generated_part.count('?'),
            'avg_word_length': statistics.mean([len(word) for word in generated_part.split()]) if generated_part.split() else 0,
            'repetition_score': self.calculate_repetition_score(generated_part),
            'diversity_score': self.calculate_diversity_score(generated_part),
        }
    
    def calculate_repetition_score(self, text: str) -> float:
        """반복 점수 계산 (0-1, 낮을수록 좋음)"""
        words = text.lower().split()
        if len(words) < 2:
            return 0.0
        
        unique_words = len(set(words))
        total_words = len(words)
        
        return 1.0 - (unique_words / total_words)
    
    def calculate_diversity_score(self, text: str) -> float:
        """다양성 점수 계산 (0-1, 높을수록 좋음)"""
        words = text.lower().split()
        if len(words) < 2:
            return 0.0
        
        # 2-gram 다양성
        bigrams = [(words[i], words[i+1]) for i in range(len(words)-1)]
        unique_bigrams = len(set(bigrams))
        total_bigrams = len(bigrams)
        
        return unique_bigrams / total_bigrams if total_bigrams > 0 else 0.0
    
    def run_batch_test(self, prompts: List[str], num_samples_per_prompt: int,
                      max_tokens: int, temperature: float, top_k: Optional[int],
                      use_threading: bool = False) -> List[Dict]:
        """배치 테스트 실행"""
        
        tasks = []
        sample_id = 0
        
        # 작업 목록 생성
        for prompt in prompts:
            for _ in range(num_samples_per_prompt):
                tasks.append({
                    'sample_id': sample_id,
                    'prompt': prompt,
                    'max_tokens': max_tokens,
                    'temperature': temperature,
                    'top_k': top_k
                })
                sample_id += 1
        
        print(f"📊 총 {len(tasks)}개 샘플 생성 시작...")
        
        if use_threading and len(tasks) > 1:
            return self._run_threaded(tasks)
        else:
            return self._run_sequential(tasks)
    
    def _run_sequential(self, tasks: List[Dict]) -> List[Dict]:
        """순차 실행"""
        results = []
        
        if HAS_TQDM:
            pbar = tqdm(tasks, desc="생성 중")
        else:
            pbar = tasks
            
        for i, task in enumerate(pbar):
            if not HAS_TQDM and i % 10 == 0:
                print(f"진행률: {i}/{len(tasks)} ({i/len(tasks)*100:.1f}%)")
            
            result = self.generate_single(**task)
            results.append(result)
            
            if HAS_TQDM:
                # 실시간 통계 업데이트
                if 'metrics' in result:
                    pbar.set_postfix({
                        'Speed': f"{result['metrics']['tokens_per_sec']:.1f} tok/s",
                        'Time': f"{result['metrics']['generation_time']:.2f}s"
                    })
        
        return results
    
    def _run_threaded(self, tasks: List[Dict]) -> List[Dict]:
        """멀티스레드 실행 (CPU 전용)"""
        print("⚡ 멀티스레드 실행 모드")
        results = []
        
        max_workers = min(4, len(tasks))  # 최대 4개 스레드
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_task = {
                executor.submit(self.generate_single, **task): task 
                for task in tasks
            }
            
            if HAS_TQDM:
                futures = tqdm(as_completed(future_to_task), total=len(tasks), desc="생성 중")
            else:
                futures = as_completed(future_to_task)
                completed = 0
            
            for future in futures:
                result = future.result()
                with self.lock:
                    results.append(result)
                
                if not HAS_TQDM:
                    completed += 1
                    if completed % 10 == 0:
                        print(f"완료: {completed}/{len(tasks)} ({completed/len(tasks)*100:.1f}%)")
        
        # sample_id 순으로 정렬
        results.sort(key=lambda x: x.get('sample_id', 0))
        return results
    
    def run_parameter_comparison(self, prompts: List[str]) -> List[Dict]:
        """다양한 매개변수 조합 비교"""
        
        parameter_combinations = [
            {'temperature': 0.3, 'top_k': 20, 'name': 'Conservative'},
            {'temperature': 0.5, 'top_k': 50, 'name': 'Focused'},
            {'temperature': 0.8, 'top_k': 200, 'name': 'Balanced'},
            {'temperature': 1.0, 'top_k': None, 'name': 'Creative'},
            {'temperature': 1.2, 'top_k': None, 'name': 'Very Creative'},
        ]
        
        all_results = []
        
        for combo in parameter_combinations:
            print(f"\n🎛️  테스트 중: {combo['name']} (temp={combo['temperature']}, top_k={combo['top_k']})")
            
            results = self.run_batch_test(
                prompts=prompts,
                num_samples_per_prompt=2,  # 각 설정당 2개 샘플
                max_tokens=100,
                temperature=combo['temperature'],
                top_k=combo['top_k']
            )
            
            # 설정 이름 추가
            for result in results:
                result['parameter_set'] = combo['name']
            
            all_results.extend(results)
        
        return all_results
    
    def benchmark_performance(self, num_samples: int = 50) -> Dict:
        """성능 벤치마크"""
        
        print(f"⚡ 성능 벤치마크 ({num_samples}개 샘플)")
        
        # 벤치마크용 고정 프롬프트
        benchmark_prompt = "The future of artificial intelligence"
        
        # 워밍업
        print("🔥 워밍업...")
        for _ in range(5):
            self.generate_single(benchmark_prompt, 50, 0.8, 200, -1)
        
        # 실제 벤치마크
        print("📊 벤치마크 실행...")
        results = self.run_batch_test(
            prompts=[benchmark_prompt],
            num_samples_per_prompt=num_samples,
            max_tokens=100,
            temperature=0.8,
            top_k=200
        )
        
        # 통계 계산
        successful_results = [r for r in results if 'metrics' in r]
        
        if not successful_results:
            return {'error': 'No successful generations'}
        
        times = [r['metrics']['generation_time'] for r in successful_results]
        speeds = [r['metrics']['tokens_per_sec'] for r in successful_results]
        
        return {
            'num_samples': len(successful_results),
            'total_time': sum(times),
            'avg_time': statistics.mean(times),
            'min_time': min(times),
            'max_time': max(times),
            'std_time': statistics.stdev(times) if len(times) > 1 else 0,
            'avg_speed': statistics.mean(speeds),
            'min_speed': min(speeds),
            'max_speed': max(speeds),
            'std_speed': statistics.stdev(speeds) if len(speeds) > 1 else 0,
        }

def load_prompts_from_file(filepath: str) -> List[str]:
    """파일에서 프롬프트 로드"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            prompts = [line.strip() for line in f if line.strip()]
        return prompts
    except Exception as e:
        print(f"❌ 프롬프트 파일 로딩 실패: {e}")
        return []

def save_results_csv(results: List[Dict], filepath: str):
    """결과를 CSV로 저장"""
    if not results:
        print("❌ 저장할 결과가 없습니다")
        return
    
    # 성공한 결과만 필터링
    successful_results = [r for r in results if 'generated_text' in r]
    
    if not successful_results:
        print("❌ 성공한 생성 결과가 없습니다")
        return
    
    fieldnames = [
        'sample_id', 'prompt', 'generated_text', 'generation_time', 
        'tokens_per_sec', 'temperature', 'top_k', 'max_tokens',
        'word_count', 'sentence_count', 'repetition_score', 'diversity_score',
        'timestamp'
    ]
    
    try:
        with open(filepath, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            
            for result in successful_results:
                row = {
                    'sample_id': result['sample_id'],
                    'prompt': result['prompt'],
                    'generated_text': result['generated_text'],
                    'generation_time': result['metrics']['generation_time'],
                    'tokens_per_sec': result['metrics']['tokens_per_sec'],
                    'temperature': result['settings']['temperature'],
                    'top_k': result['settings']['top_k'],
                    'max_tokens': result['settings']['max_tokens'],
                    'word_count': result['analysis']['word_count'],
                    'sentence_count': result['analysis']['sentence_count'],
                    'repetition_score': result['analysis']['repetition_score'],
                    'diversity_score': result['analysis']['diversity_score'],
                    'timestamp': result['timestamp']
                }
                writer.writerow(row)
        
        print(f"✅ CSV 저장 완료: {filepath}")
    
    except Exception as e:
        print(f"❌ CSV 저장 실패: {e}")

def save_results_json(results: List[Dict], filepath: str):
    """결과를 JSON으로 저장"""
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"✅ JSON 저장 완료: {filepath}")
    except Exception as e:
        print(f"❌ JSON 저장 실패: {e}")

def print_summary_stats(results: List[Dict]):
    """결과 요약 통계 출력"""
    successful_results = [r for r in results if 'metrics' in r]
    
    if not successful_results:
        print("❌ 분석할 데이터가 없습니다")
        return
    
    print("\n" + "="*60)
    print("📈 결과 요약 통계")
    print("="*60)
    
    # 기본 통계
    print(f"총 샘플 수: {len(results)}")
    print(f"성공 샘플: {len(successful_results)}")
    print(f"실패 샘플: {len(results) - len(successful_results)}")
    
    if successful_results:
        # 성능 통계
        times = [r['metrics']['generation_time'] for r in successful_results]
        speeds = [r['metrics']['tokens_per_sec'] for r in successful_results]
        
        print(f"\n⏱️  성능 통계:")
        print(f"평균 생성 시간: {statistics.mean(times):.2f}초")
        print(f"평균 처리 속도: {statistics.mean(speeds):.1f} tokens/sec")
        print(f"최고 처리 속도: {max(speeds):.1f} tokens/sec")
        
        # 텍스트 품질 통계
        repetition_scores = [r['analysis']['repetition_score'] for r in successful_results]
        diversity_scores = [r['analysis']['diversity_score'] for r in successful_results]
        
        print(f"\n📝 텍스트 품질:")
        print(f"평균 반복 점수: {statistics.mean(repetition_scores):.3f} (낮을수록 좋음)")
        print(f"평균 다양성 점수: {statistics.mean(diversity_scores):.3f} (높을수록 좋음)")

def get_default_prompts() -> List[str]:
    """기본 테스트 프롬프트"""
    return [
        "Once upon a time",
        "The future of technology",
        "In a world where",
        "The greatest challenge facing humanity",
        "ROMEO:",
        "To be or not to be",
        "Hello, my name is",
        "The quick brown fox",
        "Artificial intelligence will",
        "Climate change is"
    ]

def main():
    parser = argparse.ArgumentParser(description='GPT-2 배치 테스트')
    parser.add_argument('--model-path', type=str, help='모델 파일 경로')
    parser.add_argument('--prompts-file', type=str, help='프롬프트 파일 경로')
    parser.add_argument('--num-samples', type=int, default=10, help='프롬프트당 샘플 수')
    parser.add_argument('--max-tokens', type=int, default=100, help='최대 토큰 수')
    parser.add_argument('--temperature', type=float, default=0.8, help='Temperature')
    parser.add_argument('--top-k', type=int, default=200, help='Top-k')
    parser.add_argument('--output', type=str, help='출력 파일 경로')
    parser.add_argument('--format', choices=['csv', 'json'], default='csv', help='출력 형식')
    parser.add_argument('--benchmark', action='store_true', help='성능 벤치마크 실행')
    parser.add_argument('--compare-settings', action='store_true', help='매개변수 비교 테스트')
    parser.add_argument('--threading', action='store_true', help='멀티스레드 사용')
    
    args = parser.parse_args()
    
    # 헤더
    print("📊 GPT-2 배치 테스트 스크립트")
    print("="*60)
    
    # 디바이스 설정
    device = get_device()
    print(f"🖥️  사용 디바이스: {device}")
    
    # 모델 로드
    model_path = args.model_path or find_model_file()
    if not model_path:
        print("❌ 모델 파일을 찾을 수 없습니다")
        sys.exit(1)
    
    print(f"📦 모델 로딩: {model_path}")
    model, config = load_model(model_path, device)
    tokenizer = setup_tokenizer()
    
    # 배치 테스터 초기화
    tester = BatchTester(model, tokenizer, device)
    
    # 프롬프트 로드
    if args.prompts_file:
        prompts = load_prompts_from_file(args.prompts_file)
        if not prompts:
            print("기본 프롬프트를 사용합니다")
            prompts = get_default_prompts()[:5]  # 5개로 제한
    else:
        prompts = get_default_prompts()
    
    print(f"📝 프롬프트 수: {len(prompts)}")
    
    results = []
    
    # 테스트 실행
    if args.benchmark:
        print("\n⚡ 성능 벤치마크 실행")
        benchmark_results = tester.benchmark_performance(args.num_samples)
        print("\n📊 벤치마크 결과:")
        for key, value in benchmark_results.items():
            if isinstance(value, float):
                print(f"   {key}: {value:.3f}")
            else:
                print(f"   {key}: {value}")
        return
    
    elif args.compare_settings:
        print("\n🎛️  매개변수 비교 테스트")
        results = tester.run_parameter_comparison(prompts[:3])  # 3개 프롬프트로 제한
    
    else:
        print(f"\n📊 배치 테스트 실행")
        print(f"   프롬프트당 샘플: {args.num_samples}")
        print(f"   총 샘플 수: {len(prompts) * args.num_samples}")
        
        results = tester.run_batch_test(
            prompts=prompts,
            num_samples_per_prompt=args.num_samples,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            use_threading=args.threading
        )
    
    # 결과 요약
    print_summary_stats(results)
    
    # 결과 저장
    if args.output and results:
        if args.format == 'csv':
            save_results_csv(results, args.output)
        else:
            save_results_json(results, args.output)
    elif results:
        # 기본 파일명으로 저장
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_filename = f"batch_test_results_{timestamp}.{args.format}"
        
        if args.format == 'csv':
            save_results_csv(results, default_filename)
        else:
            save_results_json(results, default_filename)

if __name__ == "__main__":
    main()