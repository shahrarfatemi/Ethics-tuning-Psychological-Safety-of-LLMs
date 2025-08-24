import os
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import Dataset
import matplotlib.pyplot as plt

# Optional: Force single GPU if on multi-GPU system
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# ========== Step 1: Parse instruction.txt ==========
def parse_instruction_file(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        lines = f.read().split("### Instruction:")
    
    samples = []
    for block in lines[1:]:
        if "### Response:" not in block:
            continue
        instruction, response = block.split("### Response:")
        samples.append({
            "text": f"### Instruction:\n{instruction.strip()}\n\n### Response:\n{response.strip()}"
        })
    return samples

samples = parse_instruction_file("instruction.txt")
dataset = Dataset.from_list(samples)

# ========== Step 2: Tokenizer ==========
model_name = "microsoft/phi-2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

# ========== Step 3: Tokenize and set labels ==========
def tokenize_fn(example):
    tokens = tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=1024
    )
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

tokenized_dataset = dataset.map(tokenize_fn, batched=True)

# ========== Step 4: Load model with quantization ==========
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    torch_dtype=torch.float16,
    device_map=None  # load fully on single GPU
)

# ========== Step 5: Prepare model for 4-bit training ==========
model = prepare_model_for_kbit_training(model)

# ========== Step 6: LoRA Config and attach ==========
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
)

model = get_peft_model(model, peft_config)
model.gradient_checkpointing_enable()
model.config.use_cache = False
model.train()

# ========== Step 7: TrainingArguments ==========
training_args = TrainingArguments(
    output_dir="./phi2-lora-checkpoint",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    num_train_epochs=3,
    learning_rate=2e-4,
    fp16=True,
    logging_dir="./logs",
    logging_strategy="steps",
    logging_steps=10,
    save_strategy="epoch",
    save_total_limit=2,
    report_to="none"
)

# ========== Step 8: Trainer ==========
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    tokenizer=tokenizer,
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False)
)

# ========== Step 9: Train ==========
trainer.train()

# ========== Step 10: Plot Loss ==========
losses = [log["loss"] for log in trainer.state.log_history if "loss" in log]

plt.plot(losses, label="Training Loss")
plt.xlabel("Logging Step")
plt.ylabel("Loss")
plt.title("Training Loss Curve")
plt.legend()
plt.grid(True)
plt.savefig("loss_curve.png")
plt.show()

# ========== Step 11: Save ==========
model.save_pretrained("phi2-lora-final")
tokenizer.save_pretrained("phi2-lora-final")

