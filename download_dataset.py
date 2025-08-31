#!/usr/bin/env python3
"""
Script auxiliar para download e preparação do dataset Amazon Titles-1.3MM
"""

import os
import json
import requests
from datasets import load_dataset, Dataset
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def download_amazon_dataset():
    """Tenta baixar o dataset Amazon Titles-1.3MM"""
    
    logger.info("Tentando baixar dataset Amazon Titles-1.3MM...")
    
    try:
        # Tentativa 1: Carregar do Hugging Face Hub
        logger.info("Tentando carregar do Hugging Face Hub...")
        dataset = load_dataset("amazon_titles_1_3mm", split="train")
        
        # Salvar como JSON
        dataset.to_json("trn.json")
        logger.info(f"Dataset baixado com sucesso! {len(dataset)} exemplos salvos em trn.json")
        
        return True
        
    except Exception as e:
        logger.warning(f"Erro ao carregar do Hub: {e}")
        
        # Tentativa 2: URL alternativa (se disponível)
        urls = [
            "https://huggingface.co/datasets/amazon_titles_1_3mm/resolve/main/trn.json",
            "https://raw.githubusercontent.com/username/amazon-titles/main/trn.json"
        ]
        
        for url in urls:
            try:
                logger.info(f"Tentando baixar de: {url}")
                response = requests.get(url, timeout=30)
                response.raise_for_status()
                
                with open("trn.json", "w", encoding="utf-8") as f:
                    f.write(response.text)
                
                logger.info("Dataset baixado com sucesso!")
                return True
                
            except Exception as e:
                logger.warning(f"Erro ao baixar de {url}: {e}")
                continue
        
        logger.error("Não foi possível baixar o dataset automaticamente.")
        logger.info("Por favor, baixe manualmente o arquivo trn.json e coloque-o no diretório raiz.")
        return False

def create_sample_dataset():
    """Cria um dataset de exemplo para testes"""
    
    logger.info("Criando dataset de exemplo...")
    
    sample_data = [
        {
            "title": "Bose QuietComfort 35 II Wireless Bluetooth Headphones, Noise-Cancelling",
            "content": "Experience the world's most effective noise cancelling headphones. Bose QuietComfort 35 II wireless headphones are engineered with world-class noise cancellation that makes quiet sound quieter and music sound better. The QC35 II are the same as the award-winning QC35 headphones, but with added Google Assistant and Amazon Alexa voice control. Three levels of world-class noise cancellation let you adjust the amount of outside noise you hear, or turn it off completely to hear the world around you. The noise cancelling technology continuously monitors, measures and reacts to outside noise, then cancels it with opposite signals."
        },
        {
            "title": "Sony WH-1000XM4 Wireless Noise Canceling Headphones",
            "content": "Industry-leading noise canceling with Dual Noise Sensor technology. Next-level music with Edge-AI, co-developed with Sony Music Studios Tokyo. Up to 30-hour battery life with quick charge (10 min charge for 5 hours of playback). Touch Control settings to pause play skip tracks, control volume, activate your voice assistant, and answer or end calls. Speak-to-chat technology automatically reduces volume during conversations. Superior call quality with precise voice pickup. Wearing detection pauses playback when headphones are removed. Seamless multiple-device pairing. Adaptive Sound Control provides a personalized listening experience."
        },
        {
            "title": "Apple AirPods Pro (2nd Generation) Wireless Earbuds",
            "content": "Active Noise Cancellation reduces unwanted background noise. Adaptive Transparency lets outside sounds in while reducing loud environmental noise. Personalized Spatial Audio with dynamic head tracking places sound all around you. Sweat and water resistant (IPX4). Force sensor lets you easily control your entertainment, answer or end calls, and more. Up to 6 hours of listening time with Active Noise Cancellation enabled (up to 30 hours total with charging case). MagSafe Charging Case provides more than 24 hours of total listening time. Lightning connector or MagSafe charger compatible."
        },
        {
            "title": "Samsung Galaxy Buds2 Pro True Wireless Earbuds",
            "content": "Intelligent Active Noise Cancellation automatically adjusts to your environment. Hi-Fi 24bit Audio delivers studio-quality sound. 360 Audio with head tracking for immersive sound experience. Auto Switch seamlessly switches between Galaxy devices. IPX7 water resistance for worry-free use. Up to 29 hours of total playtime with charging case. Wireless charging compatible. Voice Detect automatically switches to Ambient mode when you start talking. SmartThings Find helps locate your earbuds if lost."
        },
        {
            "title": "Jabra Elite 85t Wireless Bluetooth Earbuds",
            "content": "Advanced Active Noise Cancellation with 11 levels of ANC. HearThrough technology lets you hear your surroundings without removing earbuds. 12mm speakers for powerful, clear sound. Up to 25 hours of battery life with charging case. IPX4 water resistance. Wireless charging compatible. MySound personalizes audio to your hearing profile. MyControls lets you customize button functions. Find My Jabra helps locate lost earbuds. Premium comfort with secure fit design."
        }
    ]
    
    # Salvar como JSON
    with open("trn.json", "w", encoding="utf-8") as f:
        json.dump(sample_data, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Dataset de exemplo criado com {len(sample_data)} exemplos em trn.json")
    return True

def validate_dataset():
    """Valida o formato do dataset"""
    
    if not os.path.exists("trn.json"):
        logger.error("Arquivo trn.json não encontrado!")
        return False
    
    try:
        with open("trn.json", "r", encoding="utf-8") as f:
            data = json.load(f)
        
        if not isinstance(data, list):
            logger.error("Dataset deve ser uma lista de objetos")
            return False
        
        if len(data) == 0:
            logger.error("Dataset está vazio")
            return False
        
        # Validar estrutura dos primeiros exemplos
        for i, item in enumerate(data[:5]):
            if not isinstance(item, dict):
                logger.error(f"Item {i} não é um dicionário")
                return False
            
            if "title" not in item or "content" not in item:
                logger.error(f"Item {i} não possui campos 'title' e 'content'")
                return False
            
            if not isinstance(item["title"], str) or not isinstance(item["content"], str):
                logger.error(f"Item {i} possui campos 'title' ou 'content' que não são strings")
                return False
        
        logger.info(f"Dataset válido! {len(data)} exemplos encontrados")
        logger.info("Estrutura dos primeiros exemplos:")
        for i, item in enumerate(data[:3]):
            logger.info(f"  Exemplo {i+1}:")
            logger.info(f"    Título: {item['title'][:50]}...")
            logger.info(f"    Conteúdo: {item['content'][:100]}...")
        
        return True
        
    except json.JSONDecodeError as e:
        logger.error(f"Erro ao decodificar JSON: {e}")
        return False
    except Exception as e:
        logger.error(f"Erro ao validar dataset: {e}")
        return False

def main():
    """Função principal"""
    
    logger.info("=== PREPARAÇÃO DO DATASET AMAZON TITLES-1.3MM ===")
    
    # Verificar se o dataset já existe
    if os.path.exists("trn.json"):
        logger.info("Arquivo trn.json já existe. Validando...")
        if validate_dataset():
            logger.info("Dataset já está pronto para uso!")
            return
        else:
            logger.warning("Dataset existente é inválido. Tentando baixar novamente...")
    
    # Tentar baixar o dataset
    if download_amazon_dataset():
        if validate_dataset():
            logger.info("Dataset baixado e validado com sucesso!")
            return
    
    # Se não conseguir baixar, criar dataset de exemplo
    logger.info("Criando dataset de exemplo para testes...")
    create_sample_dataset()
    validate_dataset()
    
    logger.info("=== PREPARAÇÃO CONCLUÍDA ===")
    logger.info("Agora você pode executar: python tech_challenge.py")

if __name__ == "__main__":
    main()
