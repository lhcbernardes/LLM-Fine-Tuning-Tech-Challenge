#!/usr/bin/env python3
"""
Tech Challenge: Fine-tuning de LLM com GPU AMD e ROCm
Dataset: Amazon Titles-1.3MM
Modelo: Mistral-7B-Instruct-v0.2

Este script implementa um pipeline completo de fine-tuning para um modelo de linguagem
utilizando GPU AMD com ROCm, focando em tarefas de descrição de produtos.
"""

import os
import json
import torch
import logging
from typing import Dict, List, Optional
from dataclasses import dataclass

# Configurar API key do WandB
os.environ["WANDB_API_KEY"] = "8de7b2b79e9734ce0c3bd0f64e7f999dede7ed25"

# Hugging Face libraries
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig,
    pipeline,
    Trainer,
    DataCollatorForLanguageModeling
)
from datasets import Dataset, load_dataset
from peft import LoraConfig, get_peft_model, TaskType
import accelerate

# Configuração de logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@dataclass
class TrainingConfig:
    """Configurações de treinamento centralizadas"""
    model_name: str = "microsoft/DialoGPT-large"  # Modelo maior para melhor performance
    dataset_name: str = "amazon_titles_1_3mm"
    output_dir: str = "./fine_tuned_model"
    num_train_epochs: int = 5  # Mais épocas para melhor aprendizado
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 4  # Mais atualizações frequentes
    learning_rate: float = 1e-4  # Learning rate otimizado
    warmup_steps: int = 100
    logging_steps: int = 5
    save_steps: int = 50
    eval_steps: int = 50
    max_seq_length: int = 512  # Mais contexto
    lora_r: int = 32  # Maior capacidade de adaptação
    lora_alpha: int = 64  # Proporcional ao r
    lora_dropout: float = 0.1  # Dropout adequado

class AmazonTitlesFineTuner:
    """Classe principal para fine-tuning do modelo com dataset Amazon Titles"""
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = self._setup_device()
        self.model = None
        self.tokenizer = None
        self.trainer = None
        
    def _setup_device(self) -> torch.device:
        """Configura o dispositivo (GPU AMD com ROCm ou CPU)"""
        if torch.cuda.is_available():
            device = torch.device("cuda:0")
            logger.info(f"GPU detectada: {torch.cuda.get_device_name(0)}")
            logger.info(f"Memória GPU: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        else:
            device = torch.device("cpu")
            logger.warning("GPU não detectada. Usando CPU (treinamento será mais lento)")
        
        return device
    
    def _load_model_and_tokenizer(self):
        """Carrega o modelo e tokenizer com configurações otimizadas para GPU AMD"""
        logger.info(f"Carregando modelo: {self.config.model_name}")
        
        # Verificar se CUDA está disponível
        if torch.cuda.is_available():
            logger.info("CUDA detectada - usando quantização 4-bit")
            # Configuração de quantização para otimizar uso de memória
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16
            )
            
            # Carregamento do modelo com quantização
            self.model = AutoModelForCausalLM.from_pretrained(
                self.config.model_name,
                quantization_config=bnb_config,
                device_map="auto",
                torch_dtype=torch.float16,
                trust_remote_code=True
            )
        else:
            logger.info("CUDA não disponível - usando modelo sem quantização")
            # Carregamento do modelo sem quantização para CPU
            self.model = AutoModelForCausalLM.from_pretrained(
                self.config.model_name,
                torch_dtype=torch.float32,  # Usar float32 para CPU
                trust_remote_code=True
            )
        
        # Carregamento do tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name,
            trust_remote_code=True
        )
        
        # Configuração do padding token se necessário
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.model.config.pad_token_id = self.tokenizer.eos_token_id
        
        logger.info("Modelo e tokenizer carregados com sucesso")
    
    def _load_amazon_dataset(self) -> Dataset:
        """Carrega e prepara o dataset Amazon Titles-1.3MM"""
        logger.info("Carregando dataset Amazon Titles-1.3MM")
        
        try:
            # Tentativa de carregar o dataset do Hugging Face Hub
            dataset = load_dataset("amazon_titles_1_3mm", split="train")
        except Exception as e:
            logger.warning(f"Erro ao carregar dataset do Hub: {e}")
            logger.info("Tentando carregar arquivo local trn.json...")
            
            # Fallback para arquivo local
            if os.path.exists("trn.json"):
                with open("trn.json", "r", encoding="utf-8") as f:
                    data = json.load(f)
                dataset = Dataset.from_list(data)
            else:
                raise FileNotFoundError(
                    "Dataset não encontrado. Baixe o arquivo trn.json do dataset Amazon Titles-1.3MM"
                )
        
        logger.info(f"Dataset carregado com {len(dataset)} exemplos")
        return dataset
    
    def _format_prompt(self, title: str, content: str) -> str:
        """Formata um exemplo do dataset em prompt de instrução"""
        return f"""<|endoftext|>
Product Title: {title}
Product Description: {content}
<|endoftext|>"""
    
    def _prepare_dataset(self, dataset: Dataset) -> Dataset:
        """Prepara o dataset para treinamento formatando os prompts"""
        logger.info("Preparando dataset para treinamento...")
        
        def format_example(example):
            title = example.get("title", "")
            content = example.get("content", "")
            
            # Filtra exemplos vazios ou muito curtos
            if not title or not content or len(title) < 10 or len(content) < 20:
                return None
            
            formatted_prompt = self._format_prompt(title, content)
            
            # Tokenizar o texto
            tokenized = self.tokenizer(
                formatted_prompt,
                truncation=True,
                max_length=self.config.max_seq_length,
                padding=False,
                return_tensors=None
            )
            
            return {
                "input_ids": tokenized["input_ids"],
                "attention_mask": tokenized["attention_mask"]
            }
        
        # Aplica formatação e filtra exemplos inválidos
        formatted_dataset = dataset.map(
            format_example,
            remove_columns=dataset.column_names,
            desc="Formatando prompts"
        ).filter(lambda x: x["input_ids"] is not None)
        
        logger.info(f"Dataset preparado com {len(formatted_dataset)} exemplos válidos")
        return formatted_dataset
    
    def _setup_lora_config(self) -> LoraConfig:
        """Configura LoRA para fine-tuning eficiente"""
        # Para DialoGPT, usar apenas módulos suportados
        target_modules = ["c_attn", "c_proj", "c_fc"]
        
        logger.info(f"Usando módulos LoRA para DialoGPT: {target_modules}")
        
        return LoraConfig(
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            target_modules=target_modules,
            lora_dropout=self.config.lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM
        )
    
    def _setup_training_arguments(self) -> TrainingArguments:
        """Configura argumentos de treinamento otimizados para GPU AMD ou CPU"""
        # Configurações baseadas na disponibilidade de GPU
        if torch.cuda.is_available():
            fp16_setting = True
            dataloader_pin_memory = False
        else:
            fp16_setting = False
            dataloader_pin_memory = False
            
        return TrainingArguments(
            output_dir=self.config.output_dir,
            num_train_epochs=self.config.num_train_epochs,
            per_device_train_batch_size=self.config.per_device_train_batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate,
            warmup_steps=self.config.warmup_steps,
            logging_steps=self.config.logging_steps,
            save_steps=self.config.save_steps,
            eval_steps=self.config.eval_steps,
            eval_strategy="no",  # Desabilitar avaliação durante treinamento
            save_strategy="steps",
            load_best_model_at_end=False,  # Desabilitar carregamento do melhor modelo
            greater_is_better=False,
            fp16=fp16_setting,  # Usar precisão mista apenas se GPU disponível
            dataloader_pin_memory=dataloader_pin_memory,
            remove_unused_columns=False,
            report_to="wandb",  # Reativar WandB
            run_name="amazon-titles-finetuning",
            logging_dir=f"{self.config.output_dir}/logs"
        )
    
    def baseline_test(self, test_title: str = "Bose QuietComfort 35 II Wireless Bluetooth Headphones, Noise-Cancelling"):
        """Testa o modelo original antes do fine-tuning"""
        logger.info("=== TESTE BASELINE (Antes do Fine-tuning) ===")
        
        if self.model is None or self.tokenizer is None:
            self._load_model_and_tokenizer()
        
        # Cria pipeline de inferência
        pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            max_new_tokens=300,
            temperature=0.3,  # Reduzido para respostas mais coerentes
            do_sample=True,
            top_p=0.9,  # Nucleus sampling
            top_k=50,   # Top-k sampling
            repetition_penalty=1.2,  # Evitar repetições
            pad_token_id=self.tokenizer.eos_token_id
        )
        
        # Prompt de teste
        test_prompt = f"""<|endoftext|>
Product Title: {test_title}
Product Description:"""
        
        logger.info(f"Prompt de teste: {test_prompt}")
        
        # Gera resposta
        result = pipe(test_prompt)
        baseline_response = result[0]['generated_text']
        
        logger.info(f"Resposta do modelo original:\n{baseline_response}")
        return baseline_response
    
    def train(self):
        """Executa o processo completo de fine-tuning"""
        logger.info("=== INICIANDO FINE-TUNING ===")
        
        # Passo 1: Carregar modelo e tokenizer
        self._load_model_and_tokenizer()
        
        # Passo 2: Carregar e preparar dataset
        dataset = self._load_amazon_dataset()
        prepared_dataset = self._prepare_dataset(dataset)
        
        # Passo 3: Configurar LoRA
        lora_config = self._setup_lora_config()
        self.model = get_peft_model(self.model, lora_config)
        
        # Passo 4: Configurar argumentos de treinamento
        training_args = self._setup_training_arguments()
        
        # Passo 5: Configurar trainer
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,
            pad_to_multiple_of=8
        )
        
        self.trainer = Trainer(
            model=self.model,
            train_dataset=prepared_dataset,
            tokenizer=self.tokenizer,
            args=training_args,
            data_collator=data_collator
        )
        
        # Passo 6: Executar treinamento
        logger.info("Iniciando treinamento...")
        self.trainer.train()
        
        # Passo 7: Salvar modelo
        logger.info(f"Salvando modelo em {self.config.output_dir}")
        self.trainer.save_model()
        self.tokenizer.save_pretrained(self.config.output_dir)
        
        logger.info("Fine-tuning concluído com sucesso!")
    
    def test_finetuned_model(self, test_title: str = "Bose QuietComfort 35 II Wireless Bluetooth Headphones, Noise-Cancelling"):
        """Testa o modelo após o fine-tuning"""
        logger.info("=== TESTE DO MODELO FINE-TUNED ===")
        
        # Carrega o modelo fine-tuned
        model_path = self.config.output_dir
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Modelo fine-tuned não encontrado em {model_path}")
        
        # Carrega modelo e tokenizer fine-tuned
        if torch.cuda.is_available():
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                device_map="auto",
                torch_dtype=torch.float16,
                trust_remote_code=True
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float32,
                trust_remote_code=True
            )
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True
        )
        
        # Cria pipeline de inferência
        pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            max_new_tokens=300,
            temperature=0.3,  # Reduzido para respostas mais coerentes
            do_sample=True,
            top_p=0.9,  # Nucleus sampling
            top_k=50,   # Top-k sampling
            repetition_penalty=1.2,  # Evitar repetições
            pad_token_id=self.tokenizer.eos_token_id
        )
        
        # Prompt de teste
        test_prompt = f"""<|endoftext|>
Product Title: {test_title}
Product Description:"""
        
        logger.info(f"Prompt de teste: {test_prompt}")
        
        # Gera resposta
        result = pipe(test_prompt)
        finetuned_response = result[0]['generated_text']
        
        logger.info(f"Resposta do modelo fine-tuned:\n{finetuned_response}")
        return finetuned_response
    
    def run_complete_pipeline(self):
        """Executa o pipeline completo do Tech Challenge"""
        logger.info("=== TECH CHALLENGE: PIPELINE COMPLETO ===")
        
        try:
            # Passo 1: Teste baseline
            baseline_response = self.baseline_test()
            
            # Passo 2: Fine-tuning
            self.train()
            
            # Passo 3: Teste do modelo fine-tuned
            finetuned_response = self.test_finetuned_model()
            
            # Passo 4: Comparação dos resultados
            logger.info("=== COMPARAÇÃO DOS RESULTADOS ===")
            logger.info("Modelo Original (Baseline):")
            logger.info(baseline_response)
            logger.info("\n" + "="*50 + "\n")
            logger.info("Modelo Fine-tuned:")
            logger.info(finetuned_response)
            
            return baseline_response, finetuned_response
            
        except Exception as e:
            logger.error(f"Erro durante o pipeline: {e}")
            raise

def main():
    """Função principal"""
    # Configuração do projeto
    config = TrainingConfig()
    
    # Criação da instância do fine-tuner
    fine_tuner = AmazonTitlesFineTuner(config)
    
    # Execução do pipeline completo
    baseline_response, finetuned_response = fine_tuner.run_complete_pipeline()
    
    print("\n" + "="*80)
    print("TECH CHALLENGE CONCLUÍDO COM SUCESSO!")
    print("="*80)
    print(f"Modelo salvo em: {config.output_dir}")
    print("Comparação dos resultados salvos nos logs acima.")

if __name__ == "__main__":
    main()
