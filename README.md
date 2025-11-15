# 1) Torch com CUDA 12
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 2) Resto das libs
pip install -r requirements.txt

# 3) Treinar
python train_autoparts_lora.py --base_model microsoft/Phi-4-mini-instruct --train_file train.jsonl --output_dir ./phi_autoparts_lora --epochs 10

# 4) Merge
python train_autoparts_lora.py --base_model microsoft/Phi-4-mini-instruct --train_file train.jsonl --output_dir ./phi_autoparts_lora --epochs 10 --merge_full

# 5) converter para GGUF
python C:\Users\Matheus\Documents\GitHub\llama.cpp\convert_hf_to_gguf.py phi_autoparts_lora\merged --outfile phi_autoparts.gguf


 # 6) criar o Modelfile
✅ Passo 1 — Crie um arquivo chamado Modelfile

Dentro da pasta:

C:\Users\Matheus\Documents\GitHub\test_fine


crie um arquivo chamado:

Modelfile


com o seguinte conteúdo:

FROM ./phi_autoparts.gguf
PARAMETER temperature 0.2
PARAMETER num_ctx 4096
TEMPLATE """
{{ .Prompt }}
"""

ollama create phi_autoparts -f Modelfile

# 7) Testar
ollama run phi_autoparts
