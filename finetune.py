"""LoRA fine-tune of Qwen2.5-0.5B-Instruct as the intent + drug-name router.

Run on a free Colab T4 (~20-40 min):
    !pip install -q trl peft datasets accelerate
    !python make_dataset.py && python finetune.py
Then download the router-lora/ folder.
"""
import torch
from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

from router import BASE

GPU = torch.cuda.is_available()
BF16 = GPU and torch.cuda.is_bf16_supported(including_emulation=False)  # T4 says True with emulation

ds = load_dataset("json", data_files="data/train.jsonl", split="train").select_columns(["prompt", "completion"])

trainer = SFTTrainer(
    model=BASE,
    train_dataset=ds,
    peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"),
    args=SFTConfig(
        output_dir="router-lora",
        num_train_epochs=2,
        per_device_train_batch_size=16,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,  # transformers v5: a float < 1 means a ratio of total steps
        logging_steps=20,
        save_strategy="no",
        # T4 (Colab free) has no bf16. transformers v5 loads Qwen in bf16 from its config, and TRL's loss kernel then
        # crashes on pre-Ampere GPUs, so there we load fp32 and skip mixed precision (0.5B fits easily in 16 GB).
        model_init_kwargs={"dtype": "bfloat16" if BF16 else "float32"},
        bf16=BF16,
        use_cpu=not GPU,
        report_to="none",
    ),
)
trainer.train()
trainer.save_model("router-lora")
print("saved LoRA adapter to router-lora/")
