# Guia Completo: Como Rodar o Projeto no WSL

## 🎯 Visão Geral

Este projeto implementa fine-tuning de LLMs usando GPU AMD com ROCm. No WSL, você pode executar o projeto com aceleração por GPU (se tiver GPU AMD) ou na CPU (mais lento, mas funcional).

## 📋 Pré-requisitos

### 1. WSL2 Instalado
```powershell
# No PowerShell como administrador
wsl --install
wsl --set-default-version 2
```

### 2. Ubuntu 20.04+ no WSL
```powershell
# Instalar Ubuntu
wsl --install -d Ubuntu
```

### 3. GPU AMD (Opcional, mas recomendado)
- GPU AMD compatível com ROCm (RX 5000+, RX 6000+, RX 7000+)
- Drivers AMD instalados no Windows

## 🚀 Configuração Passo a Passo

### Passo 1: Acessar o WSL
```bash
# Abrir WSL
wsl

# Ou abrir Ubuntu diretamente
wsl -d Ubuntu
```

### Passo 2: Atualizar o Sistema
```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y git wget curl build-essential
```

### Passo 3: Instalar Python e Ferramentas
```bash
# Instalar Python 3.10+
sudo apt install -y python3 python3-pip python3-venv

# Verificar versão
python3 --version
pip3 --version
```

### Passo 4: Clonar o Projeto
```bash
# Navegar para diretório desejado
cd ~
mkdir projetos
cd projetos

# Clonar o projeto (substitua pela URL correta)
git clone <URL_DO_REPOSITORIO>
cd LLM-Fine-Tuning-Tech-Challenge
```

### Passo 5: Criar Ambiente Virtual
```bash
# Criar ambiente virtual
python3 -m venv venv

# Ativar ambiente virtual
source venv/bin/activate

# Verificar se está ativo (deve mostrar o caminho do venv)
which python
```

### Passo 6: Configurar GPU AMD (Se disponível)

#### Verificar se a GPU é detectada no WSL:
```bash
# Verificar se a GPU está disponível
lspci | grep -i amd
nvidia-smi  # Se tiver GPU NVIDIA
```

#### Instalar ROCm (apenas se tiver GPU AMD):
```bash
# Adicionar repositório ROCm
wget https://repo.radeon.com/amdgpu-install/5.7.3/ubuntu/jammy/amdgpu-install_5.7.3.50703-1_all.deb
sudo apt install ./amdgpu-install_5.7.3.50703-1_all.deb

# Instalar ROCm
sudo amdgpu-install --usecase=hiplibsdk,rocm

# Adicionar usuário ao grupo video
sudo usermod -a -G video $LOGNAME

# Adicionar variáveis de ambiente
echo 'export PATH=$PATH:/opt/rocm/bin' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/opt/rocm/lib' >> ~/.bashrc
source ~/.bashrc

# Verificar instalação
rocm-smi
```

### Passo 7: Instalar Dependências Python

#### Se tiver GPU AMD com ROCm:
```bash
# Instalar PyTorch com ROCm
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm5.7

# Instalar outras dependências
pip install -r requirements.txt
```

#### Se não tiver GPU ou quiser usar CPU:
```bash
# Instalar PyTorch CPU
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Instalar outras dependências
pip install -r requirements.txt
```

### Passo 8: Verificar Instalação
```bash
# Executar script de verificação
python setup_environment.py
```

### Passo 9: Configurar Accelerate
```bash
# Configurar accelerate
accelerate config

# Selecionar as opções:
# - Distributed mode: NO
# - Machine rank: 0
# - GPU: 0 (se tiver GPU) ou CPU (se não tiver)
# - Mixed precision: fp16 (se tiver GPU) ou no (se CPU)
# - CPU offload: NO
```

### Passo 10: Preparar Dataset
```bash
# Baixar dataset
python download_dataset.py
```

## 🎮 Executando o Projeto

### Teste Rápido
```bash
# Testar se tudo está funcionando
python test_quick.py
```

### Execução Completa
```bash
# Executar o pipeline completo
python tech_challenge.py
```

### Execução por Etapas
```python
# Editar tech_challenge.py para executar apenas partes específicas
from tech_challenge import AmazonTitlesFineTuner, TrainingConfig

# Configuração
config = TrainingConfig()
fine_tuner = AmazonTitlesFineTuner(config)

# Apenas teste baseline
baseline_response = fine_tuner.baseline_test()

# Apenas fine-tuning
fine_tuner.train()

# Apenas teste do modelo fine-tuned
finetuned_response = fine_tuner.test_finetuned_model()
```

## ⚙️ Configurações para Diferentes Ambientes

### Para GPU AMD (Recomendado)
```python
# Configurações otimizadas para GPU
per_device_train_batch_size: int = 2
gradient_accumulation_steps: int = 4
fp16: bool = True
```

### Para CPU (Mais lento)
```python
# Configurações para CPU
per_device_train_batch_size: int = 1
gradient_accumulation_steps: int = 16
fp16: bool = False
num_train_epochs: int = 1  # Reduzir épocas
```

## 🔧 Troubleshooting WSL

### Problema: GPU não detectada
```bash
# Verificar se WSL2 está usando GPU
wsl --list --verbose

# Verificar drivers no Windows
# Instalar drivers AMD mais recentes no Windows
```

### Problema: Erro de memória
```bash
# Aumentar memória do WSL
# Criar arquivo .wslconfig no Windows:
# [wsl2]
# memory=16GB
# swap=8GB
```

### Problema: ROCm não funciona
```bash
# Verificar compatibilidade da GPU
rocm-smi

# Se não funcionar, usar versão CPU
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### Problema: Performance lenta
```bash
# Verificar se está usando WSL2
wsl --list --verbose

# Se estiver usando WSL1, converter para WSL2
wsl --set-version Ubuntu 2
```

## 📊 Comparação de Performance

| Ambiente | Tempo Estimado | Memória | GPU |
|----------|----------------|---------|-----|
| WSL2 + GPU AMD | 3-5 horas | 16GB+ | ✅ |
| WSL2 + CPU | 24-48 horas | 8GB+ | ❌ |
| Windows + CPU | 24-48 horas | 8GB+ | ❌ |

## 🎯 Dicas de Otimização

### 1. Configurar WSL para melhor performance
```powershell
# No Windows, criar arquivo .wslconfig em %USERPROFILE%
[wsl2]
memory=16GB
swap=8GB
processors=8
```

### 2. Usar SSD para melhor I/O
- Certifique-se de que o projeto está em um SSD
- Evite executar em drives de rede

### 3. Monitorar recursos
```bash
# Monitorar uso de CPU e memória
htop

# Monitorar GPU (se disponível)
rocm-smi
```

## 🚨 Limitações do WSL

1. **GPU AMD**: Suporte limitado, pode não funcionar com todas as GPUs
2. **Performance**: Pode ser ligeiramente mais lento que Linux nativo
3. **Compatibilidade**: Algumas bibliotecas podem ter problemas

## 📞 Suporte

Se encontrar problemas:

1. **Verificar logs**: Execute `python setup_environment.py` para diagnóstico
2. **Testar GPU**: Execute `rocm-smi` para verificar GPU
3. **Verificar WSL**: Execute `wsl --list --verbose` para verificar versão
4. **Reiniciar WSL**: Execute `wsl --shutdown` e abra novamente

## 🎉 Próximos Passos

Após a configuração bem-sucedida:

1. Execute `python test_quick.py` para verificar tudo
2. Execute `python tech_challenge.py` para o treinamento completo
3. Monitore os logs e métricas durante o treinamento
4. Analise os resultados no diretório `logs/`

---

**Boa sorte com o Tech Challenge! 🚀**
