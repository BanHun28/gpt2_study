#!/bin/bash

# =============================================================================
# 🧪 GPT-2 테스트 스크립트 프론트엔드
# =============================================================================
# 
# 생성된 GPT-2 모델을 다양한 방법으로 테스트할 수 있는 통합 인터페이스
# 가상환경 자동 활성화 및 사용자 친화적 메뉴 제공
#
# 사용법: ./test.sh
#
# =============================================================================

set -e  # 에러 발생 시 즉시 종료

# 색상 정의
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
PURPLE='\033[0;35m'
CYAN='\033[0;36m'
WHITE='\033[1;37m'
BOLD='\033[1m'
NC='\033[0m' # No Color

# 전역 변수
VENV_NAME="gpt2_env"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_PATH=""
SETTINGS_TEMP="0.8"
SETTINGS_TOPK="200"
SETTINGS_TOKENS="100"

# 함수: 메시지 출력
print_header() {
    clear
    echo -e "${CYAN}${BOLD}"
    echo "============================================================"
    echo "🧪 GPT-2 모델 테스트 센터"
    echo "============================================================"
    echo -e "${NC}"
    echo -e "${WHITE}Apple Silicon 최적화 GPT-2 모델 테스트 도구${NC}"
    echo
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

print_success() {
    echo -e "${GREEN}✅ $1${NC}"
}

print_fail() {
    echo -e "${RED}❌ $1${NC}"
}

# 함수: 가상환경 확인 및 활성화
check_and_activate_venv() {
    print_step "가상환경 확인 중..."
    
    if [[ ! -d "$VENV_NAME" ]]; then
        print_error "가상환경($VENV_NAME)이 존재하지 않습니다"
        echo "먼저 다음 명령어를 실행하세요:"
        echo "  ${YELLOW}./setup.sh${NC}"
        exit 1
    fi
    
    # 가상환경이 활성화되어 있는지 확인
    if [[ "$VIRTUAL_ENV" != *"$VENV_NAME"* ]]; then
        print_info "가상환경 활성화 중..."
        source "$VENV_NAME/bin/activate"
        
        if [[ $? -ne 0 ]]; then
            print_error "가상환경 활성화 실패"
            exit 1
        fi
    fi
    
    print_success "가상환경이 활성화되었습니다"
}

# 함수: 모델 파일 찾기
find_model_file() {
    print_step "모델 파일 검색 중..."
    
    local possible_files=("model_apple_silicon.pt" "model.pt")
    
    for file in "${possible_files[@]}"; do
        if [[ -f "$file" ]]; then
            MODEL_PATH="$file"
            print_success "모델 파일 발견: $file"
            return 0
        fi
    done
    
    print_error "모델 파일을 찾을 수 없습니다"
    echo "다음 파일 중 하나가 필요합니다:"
    echo "  - model_apple_silicon.pt (Apple Silicon 최적화 버전)"
    echo "  - model.pt (표준 버전)"
    echo
    echo "먼저 모델을 학습시키세요:"
    echo "  ${YELLOW}./run.sh${NC}"
    
    read -p "계속하시겠습니까? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
    
    return 1
}

# 함수: 테스트 스크립트 파일 확인
check_test_scripts() {
    print_step "테스트 스크립트 확인 중..."
    
    local scripts=("test_model.py" "interactive_test.py" "batch_test.py")
    local missing_scripts=()
    
    for script in "${scripts[@]}"; do
        if [[ ! -f "$script" ]]; then
            missing_scripts+=("$script")
        fi
    done
    
    if [[ ${#missing_scripts[@]} -gt 0 ]]; then
        print_error "다음 테스트 스크립트가 없습니다:"
        for script in "${missing_scripts[@]}"; do
            echo "  - $script"
        done
        exit 1
    fi
    
    print_success "모든 테스트 스크립트가 준비되었습니다"
}

# 함수: 시스템 정보 표시
show_system_info() {
    echo -e "${BLUE}${BOLD}📊 시스템 정보${NC}"
    echo -e "${BLUE}────────────────────────────────────────${NC}"
    
    # 운영체제 및 아키텍처
    local os_info="$(uname -s) $(uname -m)"
    echo -e "🖥️  시스템: ${WHITE}$os_info${NC}"
    
    # Python 버전
    if command -v python &> /dev/null; then
        local python_version=$(python --version 2>&1 | cut -d' ' -f2)
        echo -e "🐍 Python: ${WHITE}$python_version${NC}"
    fi
    
    # 가상환경 상태
    if [[ -n "$VIRTUAL_ENV" ]]; then
        echo -e "📦 가상환경: ${GREEN}활성화됨${NC} ($(basename "$VIRTUAL_ENV"))"
    else
        echo -e "📦 가상환경: ${YELLOW}비활성화${NC}"
    fi
    
    # 모델 파일 상태
    if [[ -n "$MODEL_PATH" ]]; then
        local model_size=$(ls -lh "$MODEL_PATH" 2>/dev/null | awk '{print $5}')
        echo -e "🤖 모델: ${GREEN}$MODEL_PATH${NC} ($model_size)"
    else
        echo -e "🤖 모델: ${RED}없음${NC}"
    fi
    
    # 디스크 공간
    local disk_usage=$(df -h . | tail -1 | awk '{print $4}')
    echo -e "💾 여유 공간: ${WHITE}$disk_usage${NC}"
    
    # Apple Silicon 감지
    if [[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]]; then
        echo -e "🍎 Apple Silicon: ${GREEN}감지됨${NC}"
        
        # MPS 상태 확인
        if python -c "import torch; print('MPS 사용 가능:', torch.backends.mps.is_available())" 2>/dev/null | grep -q "True"; then
            echo -e "⚡ MPS 가속: ${GREEN}사용 가능${NC}"
        else
            echo -e "⚡ MPS 가속: ${YELLOW}사용 불가${NC}"
        fi
    fi
    
    echo
}

# 함수: 현재 설정 표시
show_current_settings() {
    echo -e "${PURPLE}${BOLD}⚙️  현재 생성 설정${NC}"
    echo -e "${PURPLE}────────────────────────────────────────${NC}"
    echo -e "🌡️  Temperature: ${WHITE}$SETTINGS_TEMP${NC}"
    echo -e "🔝 Top-k: ${WHITE}$SETTINGS_TOPK${NC}"
    echo -e "🔢 Max Tokens: ${WHITE}$SETTINGS_TOKENS${NC}"
    echo
}

# 함수: 설정 변경 메뉴
change_settings() {
    while true; do
        clear
        print_header
        show_current_settings
        
        echo -e "${YELLOW}${BOLD}⚙️  설정 변경${NC}"
        echo "1) Temperature 변경 (현재: $SETTINGS_TEMP)"
        echo "2) Top-k 변경 (현재: $SETTINGS_TOPK)"
        echo "3) Max Tokens 변경 (현재: $SETTINGS_TOKENS)"
        echo "4) 프리셋 적용"
        echo "5) 설정 초기화"
        echo "0) 메인 메뉴로 돌아가기"
        echo
        
        read -p "선택하세요 (0-5): " -n 1 -r
        echo
        
        case $REPLY in
            1)
                echo
                echo "Temperature (0.1-2.0):"
                echo "  0.1-0.5: 매우 보수적, 예측 가능"
                echo "  0.6-0.8: 균형적"
                echo "  0.9-1.5: 창의적"
                echo "  1.6-2.0: 매우 창의적, 예측 불가능"
                echo
                read -p "새 Temperature 값 (현재: $SETTINGS_TEMP): " new_temp
                if [[ -n "$new_temp" ]]; then
                    if [[ "$new_temp" =~ ^[0-9]*\.?[0-9]+$ ]] && (( $(echo "$new_temp >= 0.1 && $new_temp <= 2.0" | bc -l) )); then
                        SETTINGS_TEMP="$new_temp"
                        print_success "Temperature가 $new_temp로 설정되었습니다"
                    else
                        print_error "올바른 범위(0.1-2.0)의 숫자를 입력하세요"
                    fi
                fi
                read -p "계속하려면 Enter를 누르세요..."
                ;;
            2)
                echo
                echo "Top-k (1-1000, 또는 'none'):"
                echo "  1-20: 매우 집중적"
                echo "  50-100: 집중적"
                echo "  200-500: 균형적"
                echo "  none: 모든 토큰 고려"
                echo
                read -p "새 Top-k 값 (현재: $SETTINGS_TOPK): " new_topk
                if [[ -n "$new_topk" ]]; then
                    if [[ "$new_topk" == "none" ]] || [[ "$new_topk" =~ ^[0-9]+$ ]] && (( new_topk >= 1 && new_topk <= 1000 )); then
                        SETTINGS_TOPK="$new_topk"
                        print_success "Top-k가 $new_topk로 설정되었습니다"
                    else
                        print_error "1-1000 범위의 숫자 또는 'none'을 입력하세요"
                    fi
                fi
                read -p "계속하려면 Enter를 누르세요..."
                ;;
            3)
                echo
                echo "Max Tokens (1-500):"
                echo "  50-100: 짧은 텍스트"
                echo "  100-200: 보통 길이"
                echo "  200-500: 긴 텍스트"
                echo
                read -p "새 Max Tokens 값 (현재: $SETTINGS_TOKENS): " new_tokens
                if [[ -n "$new_tokens" ]]; then
                    if [[ "$new_tokens" =~ ^[0-9]+$ ]] && (( new_tokens >= 1 && new_tokens <= 500 )); then
                        SETTINGS_TOKENS="$new_tokens"
                        print_success "Max Tokens가 $new_tokens로 설정되었습니다"
                    else
                        print_error "1-500 범위의 숫자를 입력하세요"
                    fi
                fi
                read -p "계속하려면 Enter를 누르세요..."
                ;;
            4)
                echo
                echo "프리셋 선택:"
                echo "1) Conservative (temp=0.3, topk=20) - 보수적이고 안전한"
                echo "2) Focused (temp=0.5, topk=50) - 집중적이고 일관된"
                echo "3) Balanced (temp=0.8, topk=200) - 균형잡힌 창의성"
                echo "4) Creative (temp=1.0, topk=none) - 창의적이고 다양한"
                echo "5) Wild (temp=1.2, topk=none) - 매우 창의적, 예측불가"
                echo
                read -p "프리셋 선택 (1-5): " -n 1 -r preset
                echo
                case $preset in
                    1) SETTINGS_TEMP="0.3"; SETTINGS_TOPK="20"; print_success "Conservative 프리셋 적용" ;;
                    2) SETTINGS_TEMP="0.5"; SETTINGS_TOPK="50"; print_success "Focused 프리셋 적용" ;;
                    3) SETTINGS_TEMP="0.8"; SETTINGS_TOPK="200"; print_success "Balanced 프리셋 적용" ;;
                    4) SETTINGS_TEMP="1.0"; SETTINGS_TOPK="none"; print_success "Creative 프리셋 적용" ;;
                    5) SETTINGS_TEMP="1.2"; SETTINGS_TOPK="none"; print_success "Wild 프리셋 적용" ;;
                    *) print_error "올바른 선택지를 입력하세요" ;;
                esac
                read -p "계속하려면 Enter를 누르세요..."
                ;;
            5)
                SETTINGS_TEMP="0.8"
                SETTINGS_TOPK="200" 
                SETTINGS_TOKENS="100"
                print_success "설정이 기본값으로 초기화되었습니다"
                read -p "계속하려면 Enter를 누르세요..."
                ;;
            0)
                break
                ;;
            *)
                print_error "올바른 선택지를 입력하세요"
                read -p "계속하려면 Enter를 누르세요..."
                ;;
        esac
    done
}

# 함수: 빠른 테스트 실행
run_quick_test() {
    echo -e "${CYAN}${BOLD}🚀 빠른 테스트 실행${NC}"
    echo "────────────────────────────────────────"
    echo
    
    local test_prompts=(
        "Once upon a time"
        "The future of AI"
        "Hello, my name is"
        "ROMEO:"
    )
    
    echo "테스트할 프롬프트를 선택하세요:"
    for i in "${!test_prompts[@]}"; do
        echo "$((i+1))) ${test_prompts[$i]}"
    done
    echo "$((${#test_prompts[@]}+1))) 직접 입력"
    echo
    
    read -p "선택하세요 (1-$((${#test_prompts[@]}+1))): " -n 1 -r
    echo
    
    local selected_prompt=""
    
    if [[ $REPLY =~ ^[1-4]$ ]]; then
        selected_prompt="${test_prompts[$((REPLY-1))]}"
    elif [[ $REPLY == "$((${#test_prompts[@]}+1))" ]]; then
        echo
        read -p "프롬프트를 입력하세요: " selected_prompt
    else
        print_error "올바른 선택지를 입력하세요"
        read -p "계속하려면 Enter를 누르세요..."
        return 1
    fi
    
    if [[ -z "$selected_prompt" ]]; then
        print_error "프롬프트가 비어있습니다"
        read -p "계속하려면 Enter를 누르세요..."
        return 1
    fi
    
    echo
    print_step "텍스트 생성 중..."
    echo "프롬프트: \"$selected_prompt\""
    echo "설정: temp=$SETTINGS_TEMP, top-k=$SETTINGS_TOPK, tokens=$SETTINGS_TOKENS"
    echo
    
    # 테스트 실행
    local topk_param=""
    if [[ "$SETTINGS_TOPK" != "none" ]]; then
        topk_param="--top-k $SETTINGS_TOPK"
    fi
    
    if python test_model.py \
        --prompt "$selected_prompt" \
        --max-tokens "$SETTINGS_TOKENS" \
        --temperature "$SETTINGS_TEMP" \
        $topk_param; then
        print_success "테스트 완료!"
    else
        print_fail "테스트 실행 중 오류가 발생했습니다"
    fi
    
    echo
    read -p "계속하려면 Enter를 누르세요..."
}

# 함수: 대화형 테스트 실행
run_interactive_test() {
    echo -e "${GREEN}${BOLD}💬 대화형 테스트 시작${NC}"
    echo "────────────────────────────────────────"
    echo
    echo "대화형 모드에서 실시간으로 모델과 대화할 수 있습니다."
    echo "설정 변경, 템플릿 사용 등 다양한 기능을 제공합니다."
    echo
    
    read -p "대화형 모드를 시작하시겠습니까? (Y/n): " -n 1 -r
    echo
    
    if [[ $REPLY =~ ^[Nn]$ ]]; then
        return 0
    fi
    
    print_step "대화형 테스트 시작..."
    
    if python interactive_test.py; then
        print_success "대화형 테스트 완료!"
    else
        print_fail "대화형 테스트 중 오류가 발생했습니다"
    fi
    
    echo
    read -p "계속하려면 Enter를 누르세요..."
}

# 함수: 배치 테스트 실행
run_batch_test() {
    echo -e "${PURPLE}${BOLD}📊 배치 테스트 실행${NC}"
    echo "────────────────────────────────────────"
    echo
    echo "대량의 텍스트를 생성하고 분석합니다."
    echo
    echo "테스트 유형을 선택하세요:"
    echo "1) 기본 배치 테스트 (10개 샘플)"
    echo "2) 대용량 배치 테스트 (50개 샘플)"
    echo "3) 매개변수 비교 테스트"
    echo "4) 성능 벤치마크"
    echo "5) 사용자 정의 설정"
    echo "0) 돌아가기"
    echo
    
    read -p "선택하세요 (0-5): " -n 1 -r
    echo
    
    case $REPLY in
        1)
            print_step "기본 배치 테스트 실행 중..."
            python batch_test.py --num-samples 10
            ;;
        2)
            print_step "대용량 배치 테스트 실행 중..."
            python batch_test.py --num-samples 50 --output "batch_results_$(date +%Y%m%d_%H%M%S).csv"
            ;;
        3)
            print_step "매개변수 비교 테스트 실행 중..."
            python batch_test.py --compare-settings
            ;;
        4)
            print_step "성능 벤치마크 실행 중..."
            python batch_test.py --benchmark
            ;;
        5)
            echo
            read -p "샘플 수를 입력하세요 (1-100): " num_samples
            if [[ "$num_samples" =~ ^[0-9]+$ ]] && (( num_samples >= 1 && num_samples <= 100 )); then
                local output_file="custom_batch_$(date +%Y%m%d_%H%M%S).csv"
                print_step "사용자 정의 배치 테스트 실행 중..."
                
                local topk_param=""
                if [[ "$SETTINGS_TOPK" != "none" ]]; then
                    topk_param="--top-k $SETTINGS_TOPK"
                fi
                
                python batch_test.py \
                    --num-samples "$num_samples" \
                    --max-tokens "$SETTINGS_TOKENS" \
                    --temperature "$SETTINGS_TEMP" \
                    $topk_param \
                    --output "$output_file"
            else
                print_error "올바른 범위(1-100)의 숫자를 입력하세요"
            fi
            ;;
        0)
            return 0
            ;;
        *)
            print_error "올바른 선택지를 입력하세요"
            ;;
    esac
    
    echo
    read -p "계속하려면 Enter를 누르세요..."
}

# 함수: 결과 파일 보기
view_results() {
    echo -e "${BLUE}${BOLD}📁 결과 파일 보기${NC}"
    echo "────────────────────────────────────────"
    echo
    
    # 결과 파일들 검색
    local result_files=($(ls -t *.csv *.json gpt2_session_*.json batch_test_results_*.json 2>/dev/null || true))
    
    if [[ ${#result_files[@]} -eq 0 ]]; then
        print_warning "결과 파일이 없습니다"
        echo "먼저 배치 테스트나 대화형 테스트를 실행하세요."
        read -p "계속하려면 Enter를 누르세요..."
        return 0
    fi
    
    echo "최근 결과 파일들 (최신순):"
    for i in "${!result_files[@]}"; do
        local file="${result_files[$i]}"
        local size=$(ls -lh "$file" | awk '{print $5}')
        local date=$(ls -l "$file" | awk '{print $6, $7, $8}')
        echo "$((i+1))) $file ($size, $date)"
    done
    echo
    
    read -p "보기할 파일 번호를 선택하세요 (1-${#result_files[@]}): " -n 1 -r
    echo
    
    if [[ $REPLY =~ ^[1-9]$ ]] && (( REPLY <= ${#result_files[@]} )); then
        local selected_file="${result_files[$((REPLY-1))]}"
        
        echo
        echo "파일: $selected_file"
        echo "────────────────────────────────────────"
        
        # 파일 타입에 따라 다른 방식으로 표시
        if [[ "$selected_file" == *.csv ]]; then
            echo "CSV 파일 미리보기 (첫 10줄):"
            head -n 10 "$selected_file" | column -t -s ','
            echo
            echo "전체 파일을 보려면: ${YELLOW}open $selected_file${NC} 또는 ${YELLOW}cat $selected_file${NC}"
        elif [[ "$selected_file" == *.json ]]; then
            echo "JSON 파일 미리보기:"
            if command -v jq >/dev/null 2>&1; then
                head -c 1000 "$selected_file" | jq '.' 2>/dev/null || head -c 1000 "$selected_file"
            else
                head -c 1000 "$selected_file"
            fi
            echo
            echo "전체 파일을 보려면: ${YELLOW}open $selected_file${NC} 또는 ${YELLOW}cat $selected_file${NC}"
        fi
        
    else
        print_error "올바른 번호를 선택하세요"
    fi
    
    echo
    read -p "계속하려면 Enter를 누르세요..."
}

# 함수: 도움말 표시
show_help() {
    echo -e "${YELLOW}${BOLD}📖 도움말${NC}"
    echo "────────────────────────────────────────"
    echo
    echo -e "${BOLD}테스트 유형별 설명:${NC}"
    echo
    echo -e "${GREEN}1. 빠른 테스트${NC}"
    echo "   • 단일 프롬프트로 즉시 텍스트 생성"
    echo "   • 설정 확인 및 간단한 검증에 적합"
    echo
    echo -e "${GREEN}2. 대화형 테스트${NC}"
    echo "   • 실시간 대화 모드"
    echo "   • 설정 실시간 변경 가능"
    echo "   • 템플릿 및 프리셋 지원"
    echo "   • 세션 저장 기능"
    echo
    echo -e "${GREEN}3. 배치 테스트${NC}"
    echo "   • 대량 텍스트 생성 및 분석"
    echo "   • CSV/JSON 결과 저장"
    echo "   • 통계 및 품질 분석"
    echo "   • 매개변수 비교 기능"
    echo
    echo -e "${BOLD}매개변수 설명:${NC}"
    echo
    echo -e "${PURPLE}Temperature${NC} (창의성 조절)"
    echo "   • 0.1-0.5: 보수적, 예측 가능한 텍스트"
    echo "   • 0.6-0.8: 균형잡힌 창의성 (권장)"
    echo "   • 0.9-1.5: 창의적, 다양한 텍스트"
    echo "   • 1.6-2.0: 매우 창의적, 예측 불가능"
    echo
    echo -e "${PURPLE}Top-k${NC} (토큰 선택 범위)"
    echo "   • 1-20: 매우 집중적, 일관된 텍스트"
    echo "   • 50-100: 집중적이면서 다양한 텍스트"
    echo "   • 200-500: 균형잡힌 선택 (권장)"
    echo "   • none: 모든 토큰 고려, 최대 다양성"
    echo
    echo -e "${PURPLE}Max Tokens${NC} (생성 길이)"
    echo "   • 50-100: 짧은 텍스트 (문장 1-2개)"
    echo "   • 100-200: 보통 길이 (문단 1개)"
    echo "   • 200-500: 긴 텍스트 (여러 문단)"
    echo
    echo -e "${BOLD}파일 위치:${NC}"
    echo "   • 모델: model_apple_silicon.pt 또는 model.pt"
    echo "   • 결과: *.csv, *.json, gpt2_session_*.json"
    echo "   • 로그: 터미널 출력 참조"
    echo
    read -p "계속하려면 Enter를 누르세요..."
}

# 함수: 메인 메뉴
show_main_menu() {
    while true; do
        clear
        print_header
        show_system_info
        show_current_settings
        
        echo -e "${BOLD}${WHITE}🎯 테스트 메뉴${NC}"
        echo "────────────────────────────────────────"
        echo "1) 🚀 빠른 테스트 (단일 프롬프트)"
        echo "2) 💬 대화형 테스트 (실시간 채팅)"
        echo "3) 📊 배치 테스트 (대량 생성)"
        echo "4) ⚙️  생성 설정 변경"
        echo "5) 📁 결과 파일 보기"
        echo "6) 📖 도움말"
        echo "0) 🚪 종료"
        echo
        
        read -p "메뉴를 선택하세요 (0-6): " -n 1 -r
        echo
        
        case $REPLY in
            1)
                run_quick_test
                ;;
            2)
                run_interactive_test
                ;;
            3)
                run_batch_test
                ;;
            4)
                change_settings
                ;;
            5)
                view_results
                ;;
            6)
                show_help
                ;;
            0)
                echo
                print_info "GPT-2 테스트를 종료합니다"
                echo "훌륭한 테스트였습니다! 🎉"
                exit 0
                ;;
            *)
                print_error "올바른 메뉴 번호를 선택하세요 (0-6)"
                read -p "계속하려면 Enter를 누르세요..."
                ;;
        esac
    done
}

# 함수: 초기화
initialize() {
    print_step "GPT-2 테스트 환경 초기화 중..."
    
    # 가상환경 확인 및 활성화
    check_and_activate_venv
    
    # 모델 파일 찾기
    find_model_file
    
    # 테스트 스크립트 확인
    check_test_scripts
    
    print_success "초기화 완료!"
    sleep 1
}

# 메인 함수
main() {
    # 시그널 핸들러 설정
    trap 'echo -e "\n${YELLOW}테스트가 중단되었습니다${NC}"; exit 130' INT
    
    # 초기화
    initialize
    
    # 메인 메뉴 시작
    show_main_menu
}

# 스크립트 실행
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    main "$@"
fi