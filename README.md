# Tech Challenge: Fine-tuning de LLM com GPU AMD e ROCm

## 📋 Descrição do Projeto

Este projeto implementa um pipeline completo de fine-tuning para modelos de linguagem (LLMs) utilizando GPU AMD com ROCm. O objetivo é treinar um modelo para gerar descrições de produtos baseadas em seus títulos, utilizando o dataset "Amazon Titles-1.3MM".

### 🎯 Objetivos
- Configurar ambiente para GPU AMD com ROCm
- Realizar fine-tuning do modelo Mistral-7B-Instruct-v0.2
- Treinar o modelo para gerar descrições de produtos
- Comparar performance antes e depois do fine-tuning

## 🛠️ Configuração do Ambiente

### Pré-requisitos
- Sistema operacional Linux (Ubuntu 20.04+ recomendado)
- GPU AMD compatível com ROCm
- Python 3.8+
- Pelo menos 16GB de RAM
- Pelo menos 50GB de espaço em disco

### 1. Instalação do ROCm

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

### 2. Instalação do PyTorch com ROCm

```bash
# Instalar PyTorch com suporte a ROCm
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm5.7

# Verificar instalação
python3 -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'ROCm available: {torch.cuda.is_available()}'); print(f'GPU count: {torch.cuda.device_count()}')"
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

### 4. Configuração do Accelerate

```bash
# Configurar accelerate para ROCm
accelerate config

# Selecionar as seguintes opções:
# - Distributed mode: NO
# - Machine rank: 0
# - GPU: 0
# - Mixed precision: fp16
# - CPU offload: NO
```

## 📊 Dataset

### Amazon Titles-1.3MM

O dataset contém pares de títulos e descrições de produtos da Amazon. O arquivo `trn.json` deve estar no diretório raiz do projeto.

**Estrutura do dataset:**
```json
{
  "title": "Nome do Produto",
  "content": "Descrição detalhada do produto"
}
```

### Download do Dataset

```bash
# Opção 1: Baixar do Hugging Face Hub (se disponível)
python -c "from datasets import load_dataset; dataset = load_dataset('amazon_titles_1_3mm'); dataset['train'].to_json('trn.json')"

# Opção 2: Colocar arquivo trn.json manualmente no diretório raiz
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
| `model_name` | `mistralai/Mistral-7B-Instruct-v0.2` | Modelo base para fine-tuning |
| `num_train_epochs` | 3 | Número de épocas de treinamento |
| `per_device_train_batch_size` | 2 | Tamanho do batch por dispositivo |
| `learning_rate` | 2e-4 | Taxa de aprendizado |
| `max_seq_length` | 512 | Comprimento máximo da sequência |
| `lora_r` | 16 | Rank do LoRA |
| `lora_alpha` | 32 | Alpha do LoRA |

### Otimizações para GPU AMD

- **Quantização 4-bit**: Reduz uso de memória
- **Precisão mista (fp16)**: Acelera treinamento
- **LoRA**: Fine-tuning eficiente
- **Gradient Accumulation**: Simula batches maiores

## 📈 Análise dos Resultados

### Métricas de Avaliação

1. **Loss de Treinamento**: Monitorada durante o treinamento
2. **Qualidade das Respostas**: Comparação antes/depois
3. **Tempo de Treinamento**: Eficiência do pipeline

### Exemplo de Comparação

**Antes do Fine-tuning:**
```
Pergunta: Qual é a descrição para o produto com o título 'Bose QuietComfort 35 II Wireless Bluetooth Headphones, Noise-Cancelling'?

Resposta: [Resposta genérica do modelo base]
```

**Depois do Fine-tuning:**
```
Pergunta: Qual é a descrição para o produto com o título 'Bose QuietComfort 35 II Wireless Bluetooth Headphones, Noise-Cancelling'?

Resposta: [Descrição específica e detalhada do produto]
```

## 🔧 Troubleshooting

### Problemas Comuns

#### 1. GPU não detectada
```bash
# Verificar se ROCm está instalado
rocm-smi

# Verificar se PyTorch reconhece a GPU
python -c "import torch; print(torch.cuda.is_available())"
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

## 📁 Estrutura do Projeto

```
LLM-Fine-Tuning-Tech-Challenge/
├── tech_challenge.py          # Script principal
├── requirements.txt           # Dependências
├── README.md                  # Este arquivo
├── trn.json                   # Dataset (não incluído)
├── fine_tuned_model/          # Modelo treinado (gerado)
└── logs/                      # Logs de treinamento (gerado)
```

## 🎯 Resultados Esperados

### Melhorias Esperadas

1. **Precisão**: Respostas mais específicas e relevantes
2. **Coerência**: Melhor alinhamento com o contexto
3. **Detalhamento**: Descrições mais completas dos produtos

### Métricas de Sucesso

- Redução do loss de treinamento
- Melhoria na qualidade das respostas
- Tempo de treinamento aceitável (< 24h)

## 📚 Referências

- [ROCm Documentation](https://rocmdocs.amd.com/)
- [PyTorch ROCm](https://pytorch.org/get-started/locally/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [LoRA Paper](https://arxiv.org/abs/2106.09685)
- [Mistral AI](https://mistral.ai/)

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
