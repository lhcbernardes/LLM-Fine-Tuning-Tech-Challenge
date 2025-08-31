# 🚀 Quick Start - Tech Challenge

## ⚡ Execução Rápida (Linux)

### 1. Instalação Automatizada
```bash
# Clonar o projeto
git clone <repository-url>
cd LLM-Fine-Tuning-Tech-Challenge

# Executar instalação automatizada
chmod +x install.sh
./install.sh
```

### 2. Execução Manual (se preferir)
```bash
# Verificar ambiente
python setup_environment.py

# Preparar dataset
python download_dataset.py

# Testar ambiente
python test_quick.py

# Executar Tech Challenge
python tech_challenge.py
```

## 🎯 O que o Tech Challenge faz

1. **Carrega o modelo Mistral-7B-Instruct-v0.2**
2. **Testa o modelo original** com um prompt de produto
3. **Executa fine-tuning** usando o dataset Amazon Titles-1.3MM
4. **Testa o modelo treinado** com o mesmo prompt
5. **Compara os resultados** antes e depois do treinamento

## 📊 Resultados Esperados

### Antes do Fine-tuning:
```
Pergunta: Qual é a descrição para o produto com o título 'Bose QuietComfort 35 II Wireless Bluetooth Headphones, Noise-Cancelling'?

Resposta: [Resposta genérica do modelo base]
```

### Depois do Fine-tuning:
```
Pergunta: Qual é a descrição para o produto com o título 'Bose QuietComfort 35 II Wireless Bluetooth Headphones, Noise-Cancelling'?

Resposta: [Descrição específica e detalhada do produto]
```

## ⚙️ Configurações Principais

| Configuração | Valor | Descrição |
|--------------|-------|-----------|
| Modelo | Mistral-7B-Instruct-v0.2 | Modelo base |
| Dataset | Amazon Titles-1.3MM | Dados de treinamento |
| Épocas | 3 | Ciclos de treinamento |
| Batch Size | 2 | Exemplos por batch |
| Learning Rate | 2e-4 | Taxa de aprendizado |
| LoRA Rank | 16 | Eficiência do fine-tuning |

## 🔧 Troubleshooting Rápido

### GPU não detectada
```bash
# Verificar ROCm
rocm-smi

# Verificar PyTorch
python -c "import torch; print(torch.cuda.is_available())"
```

### Erro de memória
```bash
# Reduzir batch size no tech_challenge.py
per_device_train_batch_size: int = 1
```

### Dataset não encontrado
```bash
# Baixar dataset
python download_dataset.py
```

## 📁 Estrutura do Projeto

```
LLM-Fine-Tuning-Tech-Challenge/
├── tech_challenge.py          # Script principal
├── requirements.txt           # Dependências
├── README.md                  # Documentação completa
├── WINDOWS_SETUP.md           # Guia Windows
├── install.sh                 # Instalação automatizada
├── setup_environment.py       # Verificação de ambiente
├── download_dataset.py        # Preparação do dataset
├── test_quick.py              # Teste rápido
├── accelerate_config.yaml     # Configuração Accelerate
└── .gitignore                 # Arquivos ignorados
```

## ⏱️ Tempos Estimados

| Ambiente | Tempo de Treinamento |
|----------|---------------------|
| GPU AMD + ROCm | 2-4 horas |
| CPU Linux | 24-48 horas |
| CPU Windows | 48-72 horas |

## 🎉 Sucesso!

Quando o script terminar, você verá:

```
=== TECH CHALLENGE CONCLUÍDO COM SUCESSO! ===
Modelo salvo em: ./fine_tuned_model
Comparação dos resultados salvos nos logs acima.
```

## 📞 Suporte

- **Linux + GPU AMD**: Use `install.sh`
- **Windows**: Veja `WINDOWS_SETUP.md`
- **Problemas**: Execute `python setup_environment.py`

---

**Boa sorte no Tech Challenge! 🚀**
