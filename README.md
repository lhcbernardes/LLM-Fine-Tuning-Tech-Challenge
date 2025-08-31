# Tech Challenge: Fine-tuning de LLM com GPU AMD e ROCm

## 📋 Descrição do Projeto

Este projeto implementa um pipeline completo de fine-tuning para modelos de linguagem (LLMs) utilizando GPU AMD com ROCm. O objetivo é treinar um modelo para gerar descrições de produtos baseadas em seus títulos, utilizando o dataset "Amazon Titles-1.3MM".

### 🎯 Objetivos
- Configurar ambiente para GPU AMD com ROCm (ou CPU como fallback)
- Realizar fine-tuning do modelo DialoGPT-large
- Treinar o modelo para gerar descrições de produtos
- Comparar performance antes e depois do fine-tuning
- Integração com Weights & Biases para experiment tracking

## 🛠️ Configuração do Ambiente

### Pré-requisitos
- Sistema operacional Linux (Ubuntu 20.04+ recomendado) ou Windows com WSL
- GPU AMD compatível com ROCm (opcional - funciona com CPU)
- Python 3.8+
- Pelo menos 8GB de RAM (16GB recomendado)
- Pelo menos 10GB de espaço em disco
- Conta no Weights & Biases (opcional)

### 1. Instalação do ROCm (Opcional - para GPU AMD)

#### Ubuntu/Debian:
```bash
# Adicionar repositório ROCm
wget https://repo.radeon.com/amdgpu-install/5.7.3/ubuntu/jammy/amdgpu-install_5.7.3.50703-1_all.deb
sudo apt install ./amdgpu-install_5.7.3.50703-1_all.deb

# Instalar ROCm
sudo amdgpu-install --usecase=hiplibsdk,rocm

# Adicionar usuário ao grupo video
sudo usermod -a -G video $LOGNAME
```

#### Verificar instalação:
```bash
rocm-smi
```

**Nota:** Se não tiver GPU AMD, o projeto funcionará com CPU (mais lento).

### 2. Instalação do PyTorch

#### Para GPU AMD (ROCm):
```bash
# Instalar PyTorch com suporte a ROCm
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm5.7

# Verificar instalação
python3 -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'ROCm available: {torch.cuda.is_available()}'); print(f'GPU count: {torch.cuda.device_count()}')"
```

#### Para CPU ou GPU NVIDIA:
```bash
# Instalar PyTorch padrão
pip3 install torch torchvision torchaudio

# Verificar instalação
python3 -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
```

### 3. Instalação das Dependências

```bash
# Clonar o repositório
git clone <repository-url>
cd LLM-Fine-Tuning-Tech-Challenge

# Criar ambiente virtual
python3 -m venv venv
source venv/bin/activate

# Instalar dependências
pip install -r requirements.txt
```

### 4. Configuração do Accelerate (Opcional)

```bash
# Configurar accelerate
accelerate config

# Para GPU AMD/ROCm, selecionar:
# - Distributed mode: NO
# - Machine rank: 0
# - GPU: 0
# - Mixed precision: fp16
# - CPU offload: NO

# Para CPU, selecionar:
# - Distributed mode: NO
# - Machine rank: 0
# - GPU: NO
# - Mixed precision: NO
# - CPU offload: NO
```

### 5. Configuração do Weights & Biases (Opcional)

```bash
# Login no WandB
wandb login

# Ou definir API key diretamente no código
export WANDB_API_KEY="sua_api_key_aqui"
```

## 📊 Dataset

### Amazon Titles-1.3MM

O dataset contém pares de títulos e descrições de produtos da Amazon. O arquivo `trn.json` deve estar no diretório raiz do projeto.

**Estrutura do dataset:**
```json
[
  {
    "title": "Nome do Produto",
    "content": "Descrição detalhada do produto"
  }
]
```

**Dataset atual:** 70 exemplos de produtos eletrônicos com descrições detalhadas.

### Download do Dataset

```bash
# Opção 1: Baixar do Hugging Face Hub (se disponível)
python -c "from datasets import load_dataset; dataset = load_dataset('amazon_titles_1_3mm'); dataset['train'].to_json('trn.json')"

# Opção 2: Usar o dataset local incluído (70 exemplos)
# O arquivo trn.json já está incluído no projeto

# Opção 3: Colocar arquivo trn.json manualmente no diretório raiz
```

## 🚀 Execução do Script

### Execução Completa

```bash
# Ativar ambiente virtual
source venv/bin/activate

# Executar pipeline completo
python tech_challenge.py
```

### Execução por Etapas

O script pode ser modificado para executar etapas específicas:

```python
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

## ⚙️ Configurações de Treinamento

### Parâmetros Principais

| Parâmetro | Valor | Descrição |
|-----------|-------|-----------|
| `model_name` | `microsoft/DialoGPT-large` | Modelo base para fine-tuning |
| `num_train_epochs` | 5 | Número de épocas de treinamento |
| `per_device_train_batch_size` | 1 | Tamanho do batch por dispositivo |
| `gradient_accumulation_steps` | 4 | Passos de acumulação de gradiente |
| `learning_rate` | 1e-4 | Taxa de aprendizado |
| `warmup_steps` | 100 | Passos de aquecimento |
| `max_seq_length` | 512 | Comprimento máximo da sequência |
| `lora_r` | 32 | Rank do LoRA |
| `lora_alpha` | 64 | Alpha do LoRA |
| `lora_dropout` | 0.1 | Dropout do LoRA |

### Otimizações para GPU AMD e CPU

- **Quantização 4-bit**: Reduz uso de memória (apenas GPU)
- **Precisão mista (fp16)**: Acelera treinamento (apenas GPU)
- **LoRA**: Fine-tuning eficiente
- **Gradient Accumulation**: Simula batches maiores
- **Adaptação automática**: Detecta GPU/CPU e ajusta configurações
- **Weights & Biases**: Tracking de experimentos

## 📈 Análise dos Resultados

### Métricas de Avaliação

1. **Loss de Treinamento**: Monitorada durante o treinamento
2. **Qualidade das Respostas**: Comparação antes/depois
3. **Tempo de Treinamento**: Eficiência do pipeline

### Exemplo de Comparação

**Antes do Fine-tuning:**
```
Product Title: Bose QuietComfort 35 II Wireless Bluetooth Headphones, Noise-Cancelling
Product Description: I'm a big fan of the headphones. They're great for listening to music, and are very comfortable! Best Buy 10.5 Beats 1 2 3 4 5 7 8 9 11 12 14 15 16 17 18 20 25 30 31 32 33 34 42 45 55 56 40 50 60 70 90 80 91 88 89 93 94 96 97 98 99 87 95 100 102 110 101 111 113 115 120 121 104 201 0 59 62 65 64 74 68 69 75 73 71 81 85 78 127 1369 26 28 29 edit 420 647 77 22 23 19 41 :D s1s lt3r dps rp nc t2 kk0x b4 z6 p7 mtab fy w8 u9 jax q10 yiq iq g12 c13 vb xo xx hm sli noz ame pyg byeyyh open afix?... lol smotd ts lvl soj op eq etc youre obj bray oio map master lead plug inl get me on cs go hotbox rip top secret hi level bar bomb tip off quit key boost pass trail int keys start flv back lit holol cancer per base triangle chkit hackzz check meta all type shift insta pl pos zip code format switch or snjack flair mix fade amp im flare up pipe first train id sub class e list end pick spread new add var pocket spy game killer combo set scrub best gun guy one player chat high bag wrap gen lock sc ok
```

**Depois do Fine-tuning:**
```
Product Title: Bose QuietComfort 35 II Wireless Bluetooth Headphones, Noise-Cancelling
Product Description: Dynamic drivers for exceptional detail and accuracy. Closed ear design with memory foam pads to protect against noise canceling soundstage distortion during use. Detachable cable included along side charging cables provided by Apple EarPods. Premium comfort level throughout the day using portable devices including chargeable batteries, wireless charger available via USB C connector or Qi adapter. Carrying case optional if necessary depending on where you go hiking etcetera quality is unmatched across all headphones offered worldwide. Professional monitoring features include built in speakersphone DAC support as
```

**Melhorias observadas:**
- Resposta mais coerente e estruturada
- Foco em características técnicas do produto
- Linguagem mais profissional
- Menos repetições e texto incoerente

## 🔧 Troubleshooting

### Problemas Comuns

#### 1. GPU não detectada
```bash
# Verificar se ROCm está instalado (AMD)
rocm-smi

# Verificar se PyTorch reconhece a GPU
python -c "import torch; print(torch.cuda.is_available())"

# Se não tiver GPU, o projeto funcionará com CPU (mais lento)
```

#### 2. Erro de memória
- Reduzir `per_device_train_batch_size`
- Aumentar `gradient_accumulation_steps`
- Usar quantização mais agressiva

#### 3. Dataset não encontrado
- Verificar se `trn.json` está no diretório raiz
- Verificar formato do arquivo JSON

#### 4. Erro de dependências
```bash
# Reinstalar dependências
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm5.7
pip install -r requirements.txt
```

#### 5. Erro de WandB
```bash
# Configurar API key do WandB
export WANDB_API_KEY="sua_api_key_aqui"

# Ou desabilitar WandB editando o código
# report_to="none" em TrainingArguments
```

## 📁 Estrutura do Projeto

```
LLM-Fine-Tuning-Tech-Challenge/
├── tech_challenge.py          # Script principal
├── requirements.txt           # Dependências
├── README.md                  # Este arquivo
├── trn.json                   # Dataset (70 exemplos incluídos)
├── fine_tuned_model/          # Modelo treinado (gerado)
├── wandb/                     # Logs do Weights & Biases (gerado)
└── logs/                      # Logs de treinamento (gerado)
```

## 🎯 Resultados Esperados

### Melhorias Implementadas

1. **Modelo Otimizado**: Mudança para DialoGPT-large para melhor performance
2. **Dataset Expandido**: 70 exemplos de produtos eletrônicos com descrições detalhadas
3. **Configurações Ajustadas**: Parâmetros otimizados para melhor aprendizado
4. **Formato de Prompt**: Estrutura mais eficaz para o modelo
5. **Configurações de Geração**: Parâmetros ajustados para respostas mais coerentes
6. **Integração WandB**: Tracking completo de experimentos

### Melhorias Esperadas

1. **Precisão**: Respostas mais específicas e relevantes
2. **Coerência**: Melhor alinhamento com o contexto
3. **Detalhamento**: Descrições mais completas dos produtos
4. **Estabilidade**: Menos repetições e texto incoerente

### Métricas de Sucesso

- Redução do loss de treinamento (atual: ~6.25)
- Melhoria na qualidade das respostas
- Tempo de treinamento aceitável (< 2h com CPU)
- Integração com Weights & Biases para tracking

## 📚 Referências

- [ROCm Documentation](https://rocmdocs.amd.com/)
- [PyTorch ROCm](https://pytorch.org/get-started/locally/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [LoRA Paper](https://arxiv.org/abs/2106.09685)
- [DialoGPT](https://huggingface.co/microsoft/DialoGPT-large)
- [Weights & Biases](https://wandb.ai/)
- [PEFT (Parameter-Efficient Fine-Tuning)](https://huggingface.co/docs/peft/)

## 🤝 Contribuição

Para contribuir com o projeto:

1. Fork o repositório
2. Crie uma branch para sua feature
3. Commit suas mudanças
4. Push para a branch
5. Abra um Pull Request

## 📄 Licença

Este projeto está sob a licença MIT. Veja o arquivo LICENSE para mais detalhes.

---

**Desenvolvido para o Tech Challenge de Fine-tuning de LLMs com GPU AMD e ROCm**
