#!/bin/bash

# =============================================================================
# GPT-2 환경 설정 스크립트 (macOS/Linux)
# Apple Silicon 최적화 포함
# =============================================================================

set -e  # 에러 발생 시 즉시 종료

# 색상 정의
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
PURPLE='\033[0;35m'
NC='\033[0m' # No Color

# 함수: 메시지 출력
print_header() {
    echo -e "${BLUE}============================================${NC}"
    echo -e "${BLUE}🍎 GPT-2 환경 설정 스크립트${NC}"
    echo -e "${BLUE}============================================${NC}"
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

# 시스템 정보 감지
detect_system() {
    print_step "시스템 정보 확인 중..."
    
    OS=$(uname -s)
    ARCH=$(uname -m)
    
    echo "  운영체제: $OS"
    echo "  아키텍처: $ARCH"
    
    # Apple Silicon 감지
    if [[ "$OS" == "Darwin" && "$ARCH" == "arm64" ]]; then
        IS_APPLE_SILICON=true
        print_info "Apple Silicon Mac 감지됨! 🍎"
    else
        IS_APPLE_SILICON=false
        print_info "Intel/AMD 시스템 감지됨"
    fi
    
    # macOS 버전 확인 (Apple Silicon의 경우)
    if [[ "$OS" == "Darwin" && "$IS_APPLE_SILICON" == true ]]; then
        MACOS_VERSION=$(sw_vers -productVersion)
        print_info "macOS 버전: $MACOS_VERSION"
        
        # macOS 12.3+ 확인 (MPS 지원 최소 버전)
        if [[ $(echo "$MACOS_VERSION 12.3" | tr " " "\n" | sort -V | head -n1) != "12.3" ]]; then
            print_warning "MPS 지원을 위해 macOS 12.3 이상을 권장합니다"
        fi
    fi
}

# Python 버전 확인
check_python() {
    print_step "Python 설치 확인 중..."
    
    if ! command -v python3 &> /dev/null; then
        print_error "Python3이 설치되어 있지 않습니다"
        print_info "다음 명령어로 설치하세요:"
        if [[ "$OS" == "Darwin" ]]; then
            echo "  brew install python3"
        else
            echo "  sudo apt-get install python3 python3-pip python3-venv (Ubuntu/Debian)"
            echo "  sudo yum install python3 python3-pip (CentOS/RHEL)"
        fi
        exit 1
    fi
    
    PYTHON_VERSION=$(python3 --version | cut -d' ' -f2)
    print_info "Python 버전: $PYTHON_VERSION"
    
    # Python 3.8+ 확인
    if [[ $(echo "$PYTHON_VERSION 3.8" | tr " " "\n" | sort -V | head -n1) != "3.8" ]]; then
        print_error "Python 3.8 이상이 필요합니다. 현재 버전: $PYTHON_VERSION"
        exit 1
    fi
}

# 메모리 확인
check_memory() {
    print_step "시스템 메모리 확인 중..."
    
    if [[ "$OS" == "Darwin" ]]; then
        # macOS
        TOTAL_MEM_KB=$(sysctl -n hw.memsize)
        TOTAL_MEM_GB=$((TOTAL_MEM_KB / 1024 / 1024 / 1024))
    else
        # Linux
        TOTAL_MEM_KB=$(grep MemTotal /proc/meminfo | awk '{print $2}')
        TOTAL_MEM_GB=$((TOTAL_MEM_KB / 1024 / 1024))
    fi
    
    print_info "시스템 메모리: ${TOTAL_MEM_GB}GB"
    
    if [[ $TOTAL_MEM_GB -lt 8 ]]; then
        print_warning "8GB 이상의 메모리를 권장합니다"
        print_warning "현재 메모리로는 작은 모델만 학습 가능할 수 있습니다"
    fi
}

# 가상환경 생성
create_venv() {
    print_step "가상환경 설정 중..."
    
    VENV_NAME="gpt2_env"
    
    if [[ -d "$VENV_NAME" ]]; then
        print_warning "기존 가상환경($VENV_NAME)이 존재합니다"
        read -p "삭제하고 새로 만들까요? (y/N): " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            print_info "기존 가상환경 삭제 중..."
            rm -rf "$VENV_NAME"
        else
            print_info "기존 가상환경을 사용합니다"
            return 0
        fi
    fi
    
    print_info "가상환경 생성 중: $VENV_NAME"
    python3 -m venv "$VENV_NAME"
    
    print_info "가상환경 활성화 중..."
    source "$VENV_NAME/bin/activate"
    
    # pip 업그레이드
    print_info "pip 업그레이드 중..."
    pip install --upgrade pip
}

# PyTorch 설치
install_pytorch() {
    print_step "PyTorch 설치 중..."
    
    if [[ "$IS_APPLE_SILICON" == true ]]; then
        print_info "Apple Silicon용 PyTorch 설치 중... 🍎"
        print_info "MPS (Metal Performance Shaders) 지원 포함"
        
        # Apple Silicon용 PyTorch (MPS 지원)
        pip install torch torchvision torchaudio
        
        # MPS 지원 확인
        python3 -c "
import torch
print('PyTorch 버전:', torch.__version__)
if hasattr(torch.backends, 'mps'):
    print('MPS 지원:', torch.backends.mps.is_available())
    if torch.backends.mps.is_available():
        print('✅ Apple Silicon GPU 가속을 사용할 수 있습니다!')
    else:
        print('⚠️  MPS를 사용할 수 없습니다. CPU 모드로 실행됩니다.')
else:
    print('⚠️  이 PyTorch 버전은 MPS를 지원하지 않습니다.')
"
    else
        print_info "Intel/AMD용 PyTorch 설치 중..."
        
        # CUDA 사용 가능 여부 확인
        if command -v nvidia-smi &> /dev/null; then
            print_info "NVIDIA GPU 감지됨. CUDA 버전 확인 중..."
            nvidia-smi --query-gpu=driver_version --format=csv,noheader,nounits | head -1
            
            # CUDA 버전에 맞는 PyTorch 설치
            print_info "CUDA 지원 PyTorch 설치 중..."
            pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
        else
            print_info "CPU 전용 PyTorch 설치 중..."
            pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
        fi
    fi
}

# 나머지 라이브러리 설치
install_requirements() {
    print_step "필요한 라이브러리 설치 중..."
    
    if [[ -f "requirements.txt" ]]; then
        print_info "requirements.txt에서 라이브러리 설치 중..."
        # PyTorch는 이미 설치했으므로 제외하고 설치
        pip install tiktoken requests psutil tqdm matplotlib jupyter
    else
        print_error "requirements.txt 파일을 찾을 수 없습니다"
        exit 1
    fi
}

# 설치 검증
verify_installation() {
    print_step "설치 검증 중..."
    
    python3 -c "
import sys
import torch
import tiktoken
import requests
import psutil

print('✅ 모든 필수 라이브러리가 설치되었습니다!')
print(f'Python: {sys.version}')
print(f'PyTorch: {torch.__version__}')
print(f'tiktoken: {tiktoken.__version__}')

# 디바이스 확인
if torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False:
    print('🍎 Apple Silicon GPU (MPS) 사용 가능')
elif torch.cuda.is_available():
    print('🖥️  NVIDIA GPU (CUDA) 사용 가능')
    print(f'   GPU: {torch.cuda.get_device_name(0)}')
else:
    print('💻 CPU 모드로 실행됩니다')

# 메모리 체크
mem = psutil.virtual_memory()
print(f'💾 사용 가능 메모리: {mem.available / (1024**3):.1f}GB / {mem.total / (1024**3):.1f}GB')
"
}

# 스크립트 실행 권한 설정
set_permissions() {
    print_step "실행 권한 설정 중..."
    chmod +x run.sh
    print_info "run.sh 실행 권한 설정 완료"
}

# 완료 메시지
print_completion() {
    echo -e "${GREEN}============================================${NC}"
    echo -e "${GREEN}🎉 환경 설정 완료!${NC}"
    echo -e "${GREEN}============================================${NC}"
    echo
    echo -e "${BLUE}다음 단계:${NC}"
    echo -e "1. 가상환경 활성화: ${YELLOW}source gpt2_env/bin/activate${NC}"
    echo -e "2. 학습 실행: ${YELLOW}./run.sh${NC}"
    echo
    echo -e "${BLUE}사용 가능한 스크립트:${NC}"
    if [[ "$IS_APPLE_SILICON" == true ]]; then
        echo -e "• ${GREEN}main_apple_silicon.py${NC} - Apple Silicon 최적화 버전 🍎"
    fi
    echo -e "• ${GREEN}main.py${NC} - 표준 버전"
    echo
    echo -e "${PURPLE}문제가 발생하면 README.md를 참고하세요${NC}"
}

# 메인 실행 함수
main() {
    print_header
    
    detect_system
    check_python
    check_memory
    create_venv
    install_pytorch
    install_requirements
    verify_installation
    set_permissions
    
    print_completion
}

# 에러 핸들링
trap 'print_error "스크립트 실행 중 오류가 발생했습니다"; exit 1' ERR

# 스크립트 실행
main "$@"