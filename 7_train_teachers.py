from transformers import (
    GPT2Config, GPT2LMHeadModel, 
    LlamaConfig, LlamaForCausalLM, 
    GPTJConfig, GPTJForCausalLM
)
from transformers import Trainer, TrainingArguments, DataCollatorForLanguageModeling
from transformers import GPT2TokenizerFast
from transformers import set_seed
from torch.utils.data import Subset
from random import sample, seed
from pathlib import Path
import yaml
import argparse

from custom_dataset import CustomDataset

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=str, default="./gpt-705M.yaml", help="Configuration file path")
parser.add_argument("--lr", type=float, default=None, help="Learning rate")
parser.add_argument("--model_name", type=str, default=None, help="Model name")
parser.add_argument("--resume-from-checkpoint", default=None, help="Optional Trainer checkpoint to resume from.")
parser.add_argument(
    "--final-save-only",
    action="store_true",
    help="Skip intermediate Trainer checkpoints and only save the final model/tokenizer.",
)
args = parser.parse_args()

with open(args.config, 'r') as f:
    config = yaml.safe_load(f)

# Override config parameters if provided as command-line arguments
if args.lr:
    config['training']['lr'] = args.lr
if args.model_name:
    config['model']['name'] = args.model_name

SEQ_LENGTH = config['data']['seq_length']
set_seed(config['training'].get('seed', 2023))

tokenizer_path = config['data']['tokenizer_path']
tokenizer = GPT2TokenizerFast(tokenizer_file= str(tokenizer_path))
tokenizer.bos_token = "<s>"
tokenizer.eos_token = "</s>"
tokenizer.pad_token = "<pad>"
tokenizer.model_max_length = SEQ_LENGTH

# in the original code I had random_chunk = False
# random_chunk=True is expected to improve the model performance a bit
train_dataset = CustomDataset(config['data']['train_path'], SEQ_LENGTH, tokenizer=tokenizer, random_chunk=True)
full_eval_dataset = CustomDataset(config['data']['eval_path'], SEQ_LENGTH, tokenizer=tokenizer, offset=0)

seed(2023) # we fix the same subset for all models
eval_samples = min(config['data']['eval_samples'], len(full_eval_dataset))
eval_indices = sample(range(len(full_eval_dataset)), eval_samples)
eval_dataset = Subset(full_eval_dataset, eval_indices)

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer, mlm=False,
)

# Dynamic Model Configuration
if config['model']['type'] == "Llama":
    model_config = LlamaConfig(
        vocab_size=tokenizer.vocab_size,
        max_position_embeddings=2*tokenizer.model_max_length,
        hidden_size=config['model']['hidden_size'],
        intermediate_size=config['model']['intermediate_size'],
        num_hidden_layers=config['model']['n_layer'],
        num_attention_heads=config['model']['n_head'],
        tie_word_embeddings=config['model'].get('tie_word_embeddings', False),
        pad_token_id=tokenizer.convert_tokens_to_ids("<pad>"),
    )
    model = LlamaForCausalLM(model_config)
elif config['model']['type'] == "GPT2":
    model_config = GPT2Config(
        vocab_size=tokenizer.vocab_size,
        n_positions=2*tokenizer.model_max_length,
        n_embd=config['model']['hidden_size'],
        n_layer=config['model']['n_layer'],
        n_head=config['model']['n_head'],
        n_inner=config['model'].get('intermediate_size'),
        bos_token_id=tokenizer.convert_tokens_to_ids("<s>"),
        eos_token_id=tokenizer.convert_tokens_to_ids("</s>"),
        pad_token_id=tokenizer.convert_tokens_to_ids("<pad>"),
    )
    model = GPT2LMHeadModel(model_config)
elif config['model']['type'] == "GPTJ":
    model_config = GPTJConfig(
        vocab_size=tokenizer.vocab_size,
        n_positions=2*tokenizer.model_max_length,
        n_embd=config['model']['hidden_size'],
        n_layer=config['model']['n_layer'],
        n_head=config['model']['n_head'],
        n_inner=config['model'].get('intermediate_size'),
        tie_word_embeddings=config['model']['tie_word_embeddings'],
        bos_token_id=tokenizer.convert_tokens_to_ids("<s>"),
        eos_token_id=tokenizer.convert_tokens_to_ids("</s>"),
        pad_token_id=tokenizer.convert_tokens_to_ids("<pad>"),
    )
    model = GPTJForCausalLM(model_config)
else:
    raise ValueError(f"Unsupported model type: {config['model']['type']}")

print(f'model parameters = {model.num_parameters()}')


output_dir = Path(config['logging']['output_dir']) / config['model']['name']
output_dir.mkdir(parents=True, exist_ok=True)

accumulation_steps = config['training']['gradient_accumulation_steps']
per_device_bsz = config['training']['batch_size'] // accumulation_steps

training_args = TrainingArguments(
    output_dir=output_dir,
    overwrite_output_dir=True,
    save_strategy="no" if args.final_save_only else "epoch",
    eval_strategy="epoch",
    num_train_epochs=config['training']['num_epochs'],
    max_steps=config['training'].get('max_steps', -1),
    seed=config['training'].get('seed', 2023),
    data_seed=config['training'].get('seed', 2023),
    gradient_accumulation_steps=accumulation_steps,
    per_device_train_batch_size=per_device_bsz,
    save_total_limit=None if args.final_save_only else 1,
    warmup_steps=config['training']['warmup_steps'], 
    lr_scheduler_type="cosine",
    learning_rate=float(config['training']['lr']),
    logging_steps=20,
    report_to=[],
    fp16=config['training']['fp16'],
    load_best_model_at_end=not args.final_save_only,
    metric_for_best_model="eval_loss",
    torch_compile = config['training'].get('torch_compile', False),
)

trainer = Trainer(
    model=model,
    args=training_args,
    data_collator=data_collator,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
)


if __name__ == "__main__":

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
