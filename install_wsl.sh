#!/bin/bash

# Script de instalação automatizada para WSL
# Tech Challenge: Fine-tuning de LLM com GPU AMD e ROCm

set -e  # Parar em caso de erro

# Cores para output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Função para log
log() {
    echo -e "${GREEN}[$(date +'%Y-%m-%d %H:%M:%S')] $1${NC}"
}

warn() {
    echo -e "${YELLOW}[$(date +'%Y-%m-%d %H:%M:%S')] WARNING: $1${NC}"
}

error() {
    echo -e "${RED}[$(date +'%Y-%m-%d %H:%M:%S')] ERROR: $1${NC}"
}

info() {
    echo -e "${BLUE}[$(date +'%Y-%m-%d %H:%M:%S')] INFO: $1${NC}"
}

# Verificar se está no WSL
check_wsl() {
    log "Verificando ambiente WSL..."
    
    if [[ -f /proc/version ]] && grep -qi microsoft /proc/version; then
        log "✅ WSL detectado"
        return 0
    else
        error "❌ Este script deve ser executado no WSL"
        exit 1
    fi
}

# Verificar se é Ubuntu
check_ubuntu() {
    log "Verificando distribuição Linux..."
    
    if [[ -f /etc/os-release ]]; then
        source /etc/os-release
        if [[ "$NAME" == "Ubuntu" ]]; then
            log "✅ Ubuntu detectado: $VERSION"
            return 0
        else
            warn "⚠️ Distribuição não Ubuntu detectada: $NAME"
            warn "Este script foi testado no Ubuntu. Outras distribuições podem ter problemas."
        fi
    else
        warn "⚠️ Não foi possível detectar a distribuição Linux"
    fi
}

# Atualizar sistema
update_system() {
    log "Atualizando sistema..."
    
    sudo apt update -y
    sudo apt upgrade -y
    
    log "Instalando dependências básicas..."
    sudo apt install -y git wget curl build-essential python3 python3-pip python3-venv
    
    log "✅ Sistema atualizado"
}

# Verificar GPU
check_gpu() {
    log "Verificando GPU..."
    
    # Verificar GPU AMD
    if lspci | grep -i amd > /dev/null; then
        log "✅ GPU AMD detectada"
        AMD_GPU=true
    else
        log "ℹ️ GPU AMD não detectada"
        AMD_GPU=false
    fi
    
    # Verificar GPU NVIDIA
    if lspci | grep -i nvidia > /dev/null; then
        log "✅ GPU NVIDIA detectada"
        NVIDIA_GPU=true
    else
        log "ℹ️ GPU NVIDIA não detectada"
        NVIDIA_GPU=false
    fi
    
    if [[ "$AMD_GPU" == false && "$NVIDIA_GPU" == false ]]; then
        warn "⚠️ Nenhuma GPU detectada. O treinamento será executado na CPU (muito mais lento)."
    fi
}

# Instalar ROCm (se GPU AMD)
install_rocm() {
    if [[ "$AMD_GPU" == true ]]; then
        log "Instalando ROCm para GPU AMD..."
        
        # Baixar instalador ROCm
        wget https://repo.radeon.com/amdgpu-install/5.7.3/ubuntu/jammy/amdgpu-install_5.7.3.50703-1_all.deb
        
        # Instalar
        sudo apt install ./amdgpu-install_5.7.3.50703-1_all.deb
        
        # Instalar ROCm
        sudo amdgpu-install --usecase=hiplibsdk,rocm -y
        
        # Adicionar usuário ao grupo video
        sudo usermod -a -G video $LOGNAME
        
        # Adicionar variáveis de ambiente
        echo 'export PATH=$PATH:/opt/rocm/bin' >> ~/.bashrc
        echo 'export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/opt/rocm/lib' >> ~/.bashrc
        
        # Recarregar bashrc
        source ~/.bashrc
        
        # Verificar instalação
        if command -v rocm-smi &> /dev/null; then
            log "✅ ROCm instalado com sucesso"
            rocm-smi
        else
            error "❌ Falha na instalação do ROCm"
        fi
    else
        log "ℹ️ Pulando instalação do ROCm (GPU AMD não detectada)"
    fi
}

# Criar ambiente virtual
create_venv() {
    log "Criando ambiente virtual Python..."
    
    python3 -m venv venv
    source venv/bin/activate
    
    # Atualizar pip
    pip install --upgrade pip
    
    log "✅ Ambiente virtual criado"
}

# Instalar dependências Python
install_python_deps() {
    log "Instalando dependências Python..."
    
    # Instalar PyTorch baseado na GPU disponível
    if [[ "$AMD_GPU" == true ]]; then
        log "Instalando PyTorch com suporte a ROCm..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm5.7
    elif [[ "$NVIDIA_GPU" == true ]]; then
        log "Instalando PyTorch com suporte a CUDA..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
    else
        log "Instalando PyTorch CPU..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
    fi
    
    # Instalar outras dependências
    pip install -r requirements.txt
    
    log "✅ Dependências Python instaladas"
}

# Configurar Accelerate
setup_accelerate() {
    log "Configurando Accelerate..."
    
    # Criar arquivo de configuração automática
    cat > accelerate_config.yaml << EOF
compute_environment: LOCAL_MACHINE
distributed_type: NO
downcast_bf16: 'no'
gpu_ids: '0'
machine_rank: 0
main_training_function: main
mixed_precision: fp16
num_machines: 1
num_processes: 1
rdzv_backend: static
same_network: true
tpu_env: []
tpu_use_cluster: false
tpu_use_sudo: false
use_cpu: false
EOF
    
    # Se não tiver GPU, usar CPU
    if [[ "$AMD_GPU" == false && "$NVIDIA_GPU" == false ]]; then
        sed -i 's/use_cpu: false/use_cpu: true/' accelerate_config.yaml
        sed -i 's/mixed_precision: fp16/mixed_precision: no/' accelerate_config.yaml
    fi
    
    # Copiar configuração para o local correto
    mkdir -p ~/.cache/huggingface/accelerate
    cp accelerate_config.yaml ~/.cache/huggingface/accelerate/default_config.yaml
    
    log "✅ Accelerate configurado"
}

# Verificar instalação
verify_installation() {
    log "Verificando instalação..."
    
    # Executar script de verificação
    python setup_environment.py
    
    log "✅ Verificação concluída"
}

# Preparar dataset
prepare_dataset() {
    log "Preparando dataset..."
    
    if [[ -f "download_dataset.py" ]]; then
        python download_dataset.py
        log "✅ Dataset preparado"
    else
        warn "⚠️ Script download_dataset.py não encontrado"
        log "ℹ️ Você precisará baixar o dataset manualmente"
    fi
}

# Teste rápido
run_quick_test() {
    log "Executando teste rápido..."
    
    if [[ -f "test_quick.py" ]]; then
        python test_quick.py
        log "✅ Teste rápido concluído"
    else
        warn "⚠️ Script test_quick.py não encontrado"
    fi
}

# Mostrar próximos passos
show_next_steps() {
    log "🎉 Instalação concluída!"
    
    echo ""
    echo "=== PRÓXIMOS PASSOS ==="
    echo ""
    echo "1. Ativar ambiente virtual:"
    echo "   source venv/bin/activate"
    echo ""
    echo "2. Executar teste rápido:"
    echo "   python test_quick.py"
    echo ""
    echo "3. Executar Tech Challenge:"
    echo "   python tech_challenge.py"
    echo ""
    echo "4. Monitorar recursos:"
    echo "   htop  # CPU e memória"
    if [[ "$AMD_GPU" == true ]]; then
        echo "   rocm-smi  # GPU AMD"
    fi
    echo ""
    echo "=== CONFIGURAÇÕES RECOMENDADAS ==="
    echo ""
    if [[ "$AMD_GPU" == false && "$NVIDIA_GPU" == false ]]; then
        echo "⚠️ Executando na CPU - considere reduzir:"
        echo "   - num_train_epochs: 1"
        echo "   - per_device_train_batch_size: 1"
        echo "   - max_seq_length: 256"
    fi
    echo ""
    echo "=== TROUBLESHOOTING ==="
    echo ""
    echo "Se encontrar problemas:"
    echo "1. python setup_environment.py"
    echo "2. Verificar logs em logs/"
    echo "3. Consultar WSL_SETUP.md"
    echo ""
}

# Função principal
main() {
    log "🚀 Iniciando instalação do Tech Challenge no WSL"
    
    check_wsl
    check_ubuntu
    update_system
    check_gpu
    install_rocm
    create_venv
    install_python_deps
    setup_accelerate
    verify_installation
    prepare_dataset
    run_quick_test
    show_next_steps
    
    log "✅ Instalação concluída com sucesso!"
}

# Executar função principal
main "$@"
