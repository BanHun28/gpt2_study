#!/bin/bash

# =============================================================================
# GPT-2 실행 스크립트 (macOS/Linux)
# 시스템에 맞는 최적화된 버전 자동 선택
# =============================================================================

set -e  # 에러 발생 시 즉시 종료

# 색상 정의
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
PURPLE='\033[0;35m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# 변수 초기화
VENV_NAME="gpt2_env"
SCRIPT_TO_RUN=""
FORCE_SCRIPT=""

# 함수: 도움말 표시
show_help() {
    echo -e "${BLUE}GPT-2 실행 스크립트${NC}"
    echo -e "${BLUE}==================${NC}"
    echo
    echo -e "${GREEN}사용법:${NC}"
    echo -e "  $0 [옵션]"
    echo
    echo -e "${GREEN}옵션:${NC}"
    echo -e "  ${YELLOW}-h, --help${NC}        이 도움말 표시"
    echo -e "  ${YELLOW}--apple-silicon${NC}   Apple Silicon 버전 강제 실행"
    echo -e "  ${YELLOW}--standard${NC}        표준 버전 강제 실행"
    echo -e "  ${YELLOW}--check${NC}           환경 상태만 확인"
    echo
    echo -e "${GREEN}예시:${NC}"
    echo -e "  $0                    # 자동 감지하여 최적 버전 실행"
    echo -e "  $0 --apple-silicon    # Apple Silicon 버전 강제 실행"
    echo -e "  $0 --standard         # 표준 버전 강제 실행"
    echo -e "  $0 --check            # 환경만 확인"
}

# 함수: 메시지 출력
print_header() {
    echo -e "${CYAN}============================================${NC}"
    echo -e "${CYAN}🚀 GPT-2 모델 실행${NC}"
    echo -e "${CYAN}============================================${NC}"
}

print_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

print_step() {
    echo -e "${PURPLE}[STEP]${NC} $1"
}

# 인자 파싱
parse_arguments() {
    while [[ $# -gt 0 ]]; do
        case $1 in
            -h|--help)
                show_help
                exit 0
                ;;
            --apple-silicon)
                FORCE_SCRIPT="main_apple_silicon.py"
                shift
                ;;
            --standard)
                FORCE_SCRIPT="main.py"
                shift
                ;;
            --check)
                CHECK_ONLY=true
                shift
                ;;
            *)
                print_error "알 수 없는 옵션: $1"
                show_help
                exit 1
                ;;
        esac
    done
}

# 가상환경 확인
check_venv() {
    print_step "가상환경 확인 중..."
    
    if [[ ! -d "$VENV_NAME" ]]; then
        print_error "가상환경($VENV_NAME)이 존재하지 않습니다"
        print_info "먼저 setup.sh를 실행하세요: ./setup.sh"
        exit 1
    fi
    
    # 가상환경 활성화
    if [[ "$VIRTUAL_ENV" != *"$VENV_NAME"* ]]; then
        print_info "가상환경 활성화 중: $VENV_NAME"
        source "$VENV_NAME/bin/activate"
    else
        print_info "가상환경이 이미 활성화되어 있습니다"
    fi
}

# 시스템 정보 감지
detect_system() {
    print_step "시스템 정보 확인 중..."
    
    OS=$(uname -s)
    ARCH=$(uname -m)
    
    print_info "운영체제: $OS"
    print_info "아키텍처: $ARCH"
    
    # Apple Silicon 감지
    if [[ "$OS" == "Darwin" && "$ARCH" == "arm64" ]]; then
        IS_APPLE_SILICON=true
        print_info "Apple Silicon Mac 감지됨! 🍎"
    else
        IS_APPLE_SILICON=false
        print_info "Intel/AMD 시스템 감지됨"
    fi
}

# 필요한 파일 확인
check_files() {
    print_step "필요한 파일 확인 중..."
    
    local missing_files=()
    
    if [[ ! -f "main.py" ]]; then
        missing_files+=("main.py")
    fi
    
    if [[ "$IS_APPLE_SILICON" == true && ! -f "main_apple_silicon.py" ]]; then
        missing_files+=("main_apple_silicon.py")
    fi
    
    if [[ ${#missing_files[@]} -ne 0 ]]; then
        print_error "다음 파일들이 없습니다:"
        for file in "${missing_files[@]}"; do
            echo "  - $file"
        done
        exit 1
    fi
    
    print_info "모든 필요한 파일이 존재합니다 ✅"
}

# Python 환경 및 라이브러리 확인
check_python_env() {
    print_step "Python 환경 확인 중..."
    
    # Python 버전 확인
    local python_version=$(python --version 2>&1 | cut -d' ' -f2)
    print_info "Python 버전: $python_version"
    
    # 필수 라이브러리 확인
    python -c "
import sys
import importlib.util

required_packages = {
    'torch': 'PyTorch',
    'tiktoken': 'tiktoken',
    'requests': 'requests',
    'psutil': 'psutil'
}

missing = []
for package, name in required_packages.items():
    if importlib.util.find_spec(package) is None:
        missing.append(name)

if missing:
    print('❌ 다음 라이브러리가 설치되지 않았습니다:')
    for pkg in missing:
        print(f'  - {pkg}')
    sys.exit(1)
else:
    print('✅ 모든 필수 라이브러리가 설치되어 있습니다')
"
    
    if [[ $? -ne 0 ]]; then
        print_error "라이브러리 확인 실패"
        print_info "setup.sh를 다시 실행하세요"
        exit 1
    fi
}

# 하드웨어 가속 확인
check_hardware_acceleration() {
    print_step "하드웨어 가속 확인 중..."
    
    python -c "
import torch

print(f'PyTorch 버전: {torch.__version__}')

# MPS 확인 (Apple Silicon)
if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    print('🍎 Apple Silicon GPU (MPS): 사용 가능')
    device = 'MPS'
# CUDA 확인 (NVIDIA GPU)
elif torch.cuda.is_available():
    print(f'🖥️  NVIDIA GPU (CUDA): 사용 가능')
    print(f'   GPU: {torch.cuda.get_device_name(0)}')
    print(f'   CUDA 버전: {torch.version.cuda}')
    device = 'CUDA'
else:
    print('💻 CPU 모드로 실행됩니다')
    device = 'CPU'

print(f'선택된 디바이스: {device}')
"
}

# 메모리 확인
check_memory() {
    print_step "시스템 메모리 확인 중..."
    
    python -c "
import psutil
import os

mem = psutil.virtual_memory()
print(f'💾 전체 메모리: {mem.total / (1024**3):.1f}GB')
print(f'💾 사용 가능: {mem.available / (1024**3):.1f}GB ({(mem.available/mem.total)*100:.1f}%)')

# 메모리 부족 경고
if mem.available < 4 * (1024**3):  # 4GB 미만
    print('⚠️  사용 가능한 메모리가 부족합니다 (4GB 미만)')
    print('   작은 배치 크기를 사용하거나 다른 프로그램을 종료하세요')
elif mem.available < 8 * (1024**3):  # 8GB 미만
    print('⚠️  메모리가 제한적입니다. 큰 모델 학습 시 주의하세요')
"
}

# 실행할 스크립트 결정
select_script() {
    print_step "실행할 스크립트 선택 중..."
    
    if [[ -n "$FORCE_SCRIPT" ]]; then
        SCRIPT_TO_RUN="$FORCE_SCRIPT"
        print_info "강제 지정된 스크립트: $SCRIPT_TO_RUN"
    else
        if [[ "$IS_APPLE_SILICON" == true ]]; then
            SCRIPT_TO_RUN="main_apple_silicon.py"
            print_info "Apple Silicon 최적화 버전 선택: $SCRIPT_TO_RUN 🍎"
        else
            SCRIPT_TO_RUN="main.py"
            print_info "표준 버전 선택: $SCRIPT_TO_RUN"
        fi
    fi
    
    # 스크립트 파일 존재 확인
    if [[ ! -f "$SCRIPT_TO_RUN" ]]; then
        print_error "선택된 스크립트를 찾을 수 없습니다: $SCRIPT_TO_RUN"
        exit 1
    fi
}

# 사전 실행 확인
pre_execution_check() {
    print_step "실행 전 최종 확인..."
    
    echo -e "${BLUE}실행 정보:${NC}"
    echo -e "  스크립트: ${GREEN}$SCRIPT_TO_RUN${NC}"
    echo -e "  시스템: $(uname -s) $(uname -m)"
    
    if [[ "$IS_APPLE_SILICON" == true ]]; then
        echo -e "  최적화: ${GREEN}Apple Silicon 🍎${NC}"
    else
        echo -e "  최적화: 표준"
    fi
    
    echo
    read -p "계속하시겠습니까? (Y/n): " -n 1 -r
    echo
    
    if [[ $REPLY =~ ^[Nn]$ ]]; then
        print_info "실행이 취소되었습니다"
        exit 0
    fi
}

# 스크립트 실행
execute_script() {
    print_step "GPT-2 모델 실행 중..."
    
    echo -e "${CYAN}============================================${NC}"
    echo -e "${CYAN}📚 모델 학습 시작${NC}"
    echo -e "${CYAN}============================================${NC}"
    echo
    
    # 실행 시간 측정
    start_time=$(date +%s)
    
    # Python 스크립트 실행
    if python "$SCRIPT_TO_RUN"; then
        end_time=$(date +%s)
        execution_time=$((end_time - start_time))
        
        echo
        echo -e "${GREEN}============================================${NC}"
        echo -e "${GREEN}🎉 실행 완료!${NC}"
        echo -e "${GREEN}============================================${NC}"
        echo -e "${GREEN}실행 시간: ${execution_time}초${NC}"
        
        # 생성된 파일 확인
        if [[ -f "model.pt" ]] || [[ -f "model_apple_silicon.pt" ]]; then
            echo -e "${GREEN}✅ 모델 파일이 저장되었습니다${NC}"
        fi
        
        if [[ -f "input.txt" ]]; then
            echo -e "${GREEN}✅ 데이터 파일이 다운로드되었습니다${NC}"
        fi
        
    else
        print_error "스크립트 실행 중 오류가 발생했습니다"
        exit 1
    fi
}

# 환경 상태만 확인 (--check 옵션)
check_only_mode() {
    print_header
    detect_system
    check_venv
    check_files
    check_python_env
    check_hardware_acceleration
    check_memory
    
    echo -e "${GREEN}============================================${NC}"
    echo -e "${GREEN}✅ 환경 확인 완료${NC}"
    echo -e "${GREEN}============================================${NC}"
    
    if [[ "$IS_APPLE_SILICON" == true ]]; then
        echo -e "${BLUE}권장 실행 명령어: ${YELLOW}./run.sh --apple-silicon${NC}"
    else
        echo -e "${BLUE}권장 실행 명령어: ${YELLOW}./run.sh --standard${NC}"
    fi
}

# 메인 함수
main() {
    # 인자 파싱
    parse_arguments "$@"
    
    # 체크 모드인 경우
    if [[ "$CHECK_ONLY" == true ]]; then
        check_only_mode
        exit 0
    fi
    
    # 일반 실행 모드
    print_header
    detect_system
    check_venv
    check_files
    check_python_env
    check_hardware_acceleration
    check_memory
    select_script
    pre_execution_check
    execute_script
}

# 에러 핸들링
trap 'print_error "스크립트 실행 중 오류가 발생했습니다"; exit 1' ERR

# Ctrl+C 핸들링
trap 'print_warning "사용자에 의해 중단되었습니다"; exit 130' INT

# 스크립트 실행
main "$@"