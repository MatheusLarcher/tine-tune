import os
import subprocess
import sys
import shutil

MODELO = "microsoft/Phi-4-reasoning"
EPOCHS = 10


def run(cmd):
    print(f"\n>>> Executando:\n{cmd}\n")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print("\n❌ ERRO — Execução falhou")
        sys.exit(1)

# ===============================================
# 1) INSTALAR TORCH CUDA 12
# ===============================================
print("\n=== Instalando PyTorch CUDA 12.1 ===")
run("pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")

# ===============================================
# 2) OUTRAS DEPENDÊNCIAS
# ===============================================
print("\n=== Instalando requirements.txt ===")
run("pip install -r requirements.txt")

# ===============================================
# 3) TREINO LORA
# ===============================================
print("\n=== Treinando modelo LoRA (epochs=" + str(EPOCHS) + ") ===")
run(
    "python train_autoparts_lora.py "
    "--base_model " + MODELO + " "
    "--train_file train.jsonl "
    "--output_dir ./phi_autoparts_lora "
    "--epochs " + str(EPOCHS)
)

# ===============================================
# 4) MERGE FINAL
# ===============================================
print("\n=== Fazendo merge completo dos pesos (epochs=" + str(EPOCHS) + ") ===")
run(
    "python train_autoparts_lora.py "
    "--base_model " + MODELO + " "
    "--train_file train.jsonl "
    "--output_dir ./phi_autoparts_lora "
    "--epochs " + str(EPOCHS) + " "
    "--merge_full"
)

# ===============================================
# 5) CONVERTER PARA GGUF
# ===============================================
print("\n=== Convertendo HF → GGUF ===")

LLAMA_CONVERTER = r"C:\Users\Matheus\Documents\GitHub\llama.cpp\convert_hf_to_gguf.py"

if not os.path.exists(LLAMA_CONVERTER):
    print("❌ ERRO: Caminho do convert_hf_to_gguf.py não encontrado!")
    print("Verifique o caminho:", LLAMA_CONVERTER)
    sys.exit(1)

run(f"python \"{LLAMA_CONVERTER}\" phi_autoparts_lora/merged --outfile phi_autoparts.gguf")

# ===============================================
# 6) CRIAR MODELO OLLAMA
# ===============================================
print("\n=== Gerando Modelfile ===")

MODELPATH = "Modelfile"

modelfile_content = """FROM ./phi_autoparts.gguf
PARAMETER temperature 0.2
PARAMETER num_ctx 4096
TEMPLATE \"\"\"
{{ .Prompt }}
\"\"\"
"""

with open(MODELPATH, "w", encoding="utf-8") as f:
    f.write(modelfile_content)

print("Modelfile criado com sucesso!")

print("\n=== Criando modelo no Ollama ===")
run("ollama create phi_autoparts -f Modelfile")

# ===============================================
# 7) TESTAR MODELO
# ===============================================
print("\n=== Testando modelo ===")
run("ollama run phi_autoparts")

print("\n🎉 Processo completo com sucesso!")
