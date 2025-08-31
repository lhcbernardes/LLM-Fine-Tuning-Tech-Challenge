#!/usr/bin/env python3
"""
Script para configuração e verificação do ambiente ROCm para GPU AMD
"""

import os
import sys
import subprocess
import platform
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def check_system_info():
    """Verifica informações do sistema"""
    logger.info("=== INFORMAÇÕES DO SISTEMA ===")
    
    system = platform.system()
    release = platform.release()
    machine = platform.machine()
    
    logger.info(f"Sistema Operacional: {system}")
    logger.info(f"Versão: {release}")
    logger.info(f"Arquitetura: {machine}")
    
    if system != "Linux":
        logger.warning("Este script é otimizado para Linux. Outros sistemas podem ter problemas.")
    
    return system == "Linux"

def check_rocm_installation():
    """Verifica se o ROCm está instalado"""
    logger.info("=== VERIFICANDO INSTALAÇÃO ROCm ===")
    
    try:
        # Verificar se rocm-smi está disponível
        result = subprocess.run(["rocm-smi"], capture_output=True, text=True, timeout=10)
        
        if result.returncode == 0:
            logger.info("✅ ROCm detectado!")
            logger.info("Informações da GPU:")
            logger.info(result.stdout)
            return True
        else:
            logger.error("❌ ROCm não está funcionando corretamente")
            logger.error(f"Erro: {result.stderr}")
            return False
            
    except FileNotFoundError:
        logger.error("❌ ROCm não está instalado ou não está no PATH")
        return False
    except subprocess.TimeoutExpired:
        logger.error("❌ Timeout ao executar rocm-smi")
        return False
    except Exception as e:
        logger.error(f"❌ Erro ao verificar ROCm: {e}")
        return False

def check_python_packages():
    """Verifica se os pacotes Python necessários estão instalados"""
    logger.info("=== VERIFICANDO PACOTES PYTHON ===")
    
    required_packages = [
        "torch",
        "transformers",
        "datasets",
        "accelerate",
        "trl",
        "peft",
        "bitsandbytes"
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            logger.info(f"✅ {package}")
        except ImportError:
            logger.error(f"❌ {package} - NÃO INSTALADO")
            missing_packages.append(package)
    
    if missing_packages:
        logger.warning(f"Pacotes faltando: {', '.join(missing_packages)}")
        logger.info("Execute: pip install -r requirements.txt")
        return False
    
    return True

def check_pytorch_rocm():
    """Verifica se o PyTorch tem suporte a ROCm"""
    logger.info("=== VERIFICANDO PYTORCH ROCm ===")
    
    try:
        import torch
        
        logger.info(f"PyTorch version: {torch.__version__}")
        
        # Verificar se CUDA (ROCm) está disponível
        if torch.cuda.is_available():
            logger.info("✅ PyTorch com suporte a GPU detectado!")
            logger.info(f"Número de GPUs: {torch.cuda.device_count()}")
            
            for i in range(torch.cuda.device_count()):
                gpu_name = torch.cuda.get_device_name(i)
                gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1e9
                logger.info(f"  GPU {i}: {gpu_name} ({gpu_memory:.1f} GB)")
            
            # Teste simples de GPU
            try:
                x = torch.randn(100, 100).cuda()
                y = torch.randn(100, 100).cuda()
                z = torch.mm(x, y)
                logger.info("✅ Teste de GPU bem-sucedido!")
                return True
            except Exception as e:
                logger.error(f"❌ Erro no teste de GPU: {e}")
                return False
        else:
            logger.warning("⚠️ PyTorch não detectou GPU. Verifique a instalação do ROCm.")
            return False
            
    except ImportError:
        logger.error("❌ PyTorch não está instalado")
        return False
    except Exception as e:
        logger.error(f"❌ Erro ao verificar PyTorch: {e}")
        return False

def check_accelerate_config():
    """Verifica configuração do Accelerate"""
    logger.info("=== VERIFICANDO CONFIGURAÇÃO ACCELERATE ===")
    
    try:
        from accelerate.utils import get_config_file_path
        
        config_path = get_config_file_path()
        
        if os.path.exists(config_path):
            logger.info(f"✅ Configuração Accelerate encontrada em: {config_path}")
            
            # Ler configuração
            with open(config_path, 'r') as f:
                config_content = f.read()
            
            if "mixed_precision: fp16" in config_content:
                logger.info("✅ Precisão mista configurada (fp16)")
            else:
                logger.warning("⚠️ Precisão mista não configurada")
            
            return True
        else:
            logger.warning("⚠️ Configuração Accelerate não encontrada")
            logger.info("Execute: accelerate config")
            return False
            
    except Exception as e:
        logger.error(f"❌ Erro ao verificar Accelerate: {e}")
        return False

def install_rocm_ubuntu():
    """Instruções para instalar ROCm no Ubuntu"""
    logger.info("=== INSTRUÇÕES PARA INSTALAR ROCm (UBUNTU) ===")
    
    commands = [
        "sudo apt update",
        "sudo apt install wget gnupg2",
        "wget https://repo.radeon.com/amdgpu-install/5.7.3/ubuntu/jammy/amdgpu-install_5.7.3.50703-1_all.deb",
        "sudo apt install ./amdgpu-install_5.7.3.50703-1_all.deb",
        "sudo amdgpu-install --usecase=hiplibsdk,rocm",
        "sudo usermod -a -G video $LOGNAME",
        "echo 'export PATH=$PATH:/opt/rocm/bin' >> ~/.bashrc",
        "echo 'export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/opt/rocm/lib' >> ~/.bashrc",
        "source ~/.bashrc"
    ]
    
    logger.info("Execute os seguintes comandos:")
    for cmd in commands:
        logger.info(f"  {cmd}")
    
    logger.info("\nApós a instalação, reinicie o sistema e execute este script novamente.")

def install_pytorch_rocm():
    """Instruções para instalar PyTorch com ROCm"""
    logger.info("=== INSTRUÇÕES PARA INSTALAR PYTORCH ROCm ===")
    
    commands = [
        "pip uninstall torch torchvision torchaudio",
        "pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm5.7"
    ]
    
    logger.info("Execute os seguintes comandos:")
    for cmd in commands:
        logger.info(f"  {cmd}")

def setup_accelerate():
    """Configura o Accelerate"""
    logger.info("=== CONFIGURANDO ACCELERATE ===")
    
    logger.info("Execute: accelerate config")
    logger.info("Selecione as seguintes opções:")
    logger.info("  - Distributed mode: NO")
    logger.info("  - Machine rank: 0")
    logger.info("  - GPU: 0")
    logger.info("  - Mixed precision: fp16")
    logger.info("  - CPU offload: NO")

def main():
    """Função principal"""
    logger.info("=== VERIFICAÇÃO DO AMBIENTE ROCm ===")
    
    # Verificações
    system_ok = check_system_info()
    rocm_ok = check_rocm_installation()
    pytorch_ok = check_pytorch_rocm()
    packages_ok = check_python_packages()
    accelerate_ok = check_accelerate_config()
    
    # Resumo
    logger.info("\n=== RESUMO ===")
    logger.info(f"Sistema Linux: {'✅' if system_ok else '❌'}")
    logger.info(f"ROCm instalado: {'✅' if rocm_ok else '❌'}")
    logger.info(f"PyTorch ROCm: {'✅' if pytorch_ok else '❌'}")
    logger.info(f"Pacotes Python: {'✅' if packages_ok else '❌'}")
    logger.info(f"Accelerate configurado: {'✅' if accelerate_ok else '❌'}")
    
    # Recomendações
    logger.info("\n=== RECOMENDAÇÕES ===")
    
    if not system_ok:
        logger.info("⚠️ Considere usar Linux para melhor compatibilidade")
    
    if not rocm_ok:
        logger.info("❌ ROCm não está instalado")
        install_rocm_ubuntu()
    
    if not pytorch_ok:
        logger.info("❌ PyTorch com ROCm não está funcionando")
        install_pytorch_rocm()
    
    if not packages_ok:
        logger.info("❌ Pacotes Python faltando")
        logger.info("Execute: pip install -r requirements.txt")
    
    if not accelerate_ok:
        logger.info("❌ Accelerate não configurado")
        setup_accelerate()
    
    # Verificação final
    all_ok = system_ok and rocm_ok and pytorch_ok and packages_ok and accelerate_ok
    
    if all_ok:
        logger.info("\n🎉 AMBIENTE CONFIGURADO COM SUCESSO!")
        logger.info("Você pode executar: python tech_challenge.py")
    else:
        logger.info("\n⚠️ AMBIENTE INCOMPLETO")
        logger.info("Siga as recomendações acima antes de executar o Tech Challenge")

if __name__ == "__main__":
    main()
