# 🚀 Início Rápido - WSL

## ⚡ Instalação Automática (Recomendado)

### 1. Abrir WSL
```bash
wsl
```

### 2. Navegar para o projeto
```bash
cd /mnt/c/Users/leand/Documents/Projetos/LLM-Fine-Tuning-Tech-Challenge
```

### 3. Executar script de instalação
```bash
bash install_wsl.sh
```

## 🔧 Instalação Manual

### 1. Atualizar sistema
```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y git wget curl build-essential python3 python3-pip python3-venv
```

### 2. Criar ambiente virtual
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Instalar dependências
```bash
# Para GPU AMD
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm5.7

# Para CPU (se não tiver GPU)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Outras dependências
pip install -r requirements.txt
```

### 4. Configurar Accelerate
```bash
accelerate config
# Selecionar: NO, 0, 0, fp16, NO
```

### 5. Preparar dataset
```bash
python download_dataset.py
```

## 🎮 Executar

### Teste rápido
```bash
python test_quick.py
```

### Execução completa
```bash
python tech_challenge.py
```

## 📊 Performance Esperada

| Hardware | Tempo Estimado |
|----------|----------------|
| GPU AMD | 3-5 horas |
| CPU | 24-48 horas |

## 🔧 Troubleshooting

### GPU não detectada
```bash
lspci | grep -i amd
rocm-smi
```

### Erro de memória
```bash
# Reduzir batch size no tech_challenge.py
per_device_train_batch_size: int = 1
```

### WSL lento
```bash
# Verificar versão
wsl --list --verbose
# Converter para WSL2 se necessário
wsl --set-version Ubuntu 2
```

## 📚 Documentação Completa

Consulte `WSL_SETUP.md` para instruções detalhadas.

---

**Boa sorte! 🎯**
