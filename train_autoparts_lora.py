import argparse
import os
from pathlib import Path
import torch

print(torch.cuda.is_available(), torch.cuda.get_device_name(0))

from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig, PeftModel

def detect_dtype():
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability()
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.float32

def find_all_linear_names(model):
    """
    Coleta nomes de módulos lineares (inclui 4-bit/8-bit do bitsandbytes) exceto 'lm_head'.
    Funciona de forma geral (Phi, Llama, Mistral, etc.)
    """
    import bitsandbytes as bnb
    linear_cls = (torch.nn.Linear, bnb.nn.Linear4bit, bnb.nn.Linear8bitLt)
    lora_module_names = set()
    for name, module in model.named_modules():
        if isinstance(module, linear_cls) and "lm_head" not in name:
            lora_module_names.add(name.split(".")[-1])
    # alguns modelos têm nomes redundantes; manter estável
    return sorted(list(lora_module_names))

def build_dataset(tokenizer, train_file, max_samples=None):
    ds = load_dataset("json", data_files=train_file, split="train")
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))

    def render_examples(batch):
        texts = []
        for msgs in batch["messages"]:
            # Usa o chat template nativo do tokenizer
            text = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=False  # SFT: incluímos o assistant target no próprio texto
            )
            texts.append(text)
        return {"text": texts}

    ds = ds.map(render_examples, batched=True, remove_columns=ds.column_names)
    return ds

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, required=True,
                        help="Ex.: microsoft/Phi-3.5-mini-instruct, meta-llama/Llama-3.1-8B-Instruct, mistralai/Mistral-7B-Instruct")
    parser.add_argument("--train_file", type=str, default="train.jsonl")
    parser.add_argument("--output_dir", type=str, default="./output_lora")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--max_seq_len", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--merge_full", action="store_true", help="Faz merge do LoRA e salva pesos completos em ./merged")
    args = parser.parse_args()

    dtype = detect_dtype()
    compute_dtype = torch.bfloat16 if dtype == torch.bfloat16 else torch.float16

    print(f"Loading tokenizer: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print(f"Loading base model (4bit): {args.base_model}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    # Descobre módulos lineares para LoRA automaticamente
    target_modules = find_all_linear_names(model)
    print(f"LoRA targeting {len(target_modules)} linear modules: {target_modules[:10]}{'...' if len(target_modules)>10 else ''}")

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=target_modules,
        task_type="CAUSAL_LM",
    )

    print("Building dataset...")
    train_ds = build_dataset(tokenizer, args.train_file, args.max_samples)

    sft_config = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_steps=20,
        save_steps=200,
        save_total_limit=2,
        bf16=(dtype==torch.bfloat16),
        fp16=(dtype==torch.float16),
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        max_length=args.max_seq_len,
        packing=True,
        dataset_text_field="text",
        report_to=[],
    )

    print("Starting SFTTrainer...")
    trainer = SFTTrainer(
        model=model,
        peft_config=peft_config,
        train_dataset=train_ds,
        args=sft_config,
        processing_class=tokenizer,
    )

    trainer.train()
    trainer.model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Adapter (LoRA) salvo em: {args.output_dir}")

    if args.merge_full:
        merged_dir = Path(args.output_dir) / "merged"
        merged_dir.mkdir(parents=True, exist_ok=True)
        print("Reloading base model in full precision for merge...")
        base_full = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
        )
        lora_loaded = PeftModel.from_pretrained(base_full, args.output_dir)
        merged = lora_loaded.merge_and_unload()
        merged.save_pretrained(merged_dir)
        tokenizer.save_pretrained(merged_dir)
        print(f"Pesos completos (merged) salvos em: {merged_dir}")

if __name__ == "__main__":
    main()
