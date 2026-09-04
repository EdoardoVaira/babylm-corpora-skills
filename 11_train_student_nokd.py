from transformers import (
    GPT2TokenizerFast,
    LlamaConfig,
    LlamaForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    set_seed,
)

from pathlib import Path

import argparse
from torch.utils.data import Subset
from random import sample, seed as random_seed

from custom_dataset import CustomDataset


DEFAULT_LR = 2.5e-4
DEFAULT_BATCH_SIZE = 32
DEFAULT_SEQ_LENGTH = 128
DEFAULT_NUM_EPOCHS = 6
DEFAULT_WARMUP_STEPS = 200
DEFAULT_WEIGHT_DECAY = 0.1
DEFAULT_EVAL_SAMPLES = 8192


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the 58M student model without distillation.")
    parser.add_argument("--train-path", default="corpus_split/train.txt")
    parser.add_argument("--eval-path", default="corpus_split/val.txt")
    parser.add_argument("--tokenizer-path", default="models/tokenizer-clean.json")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--model-name", default="Baby-Llama-58M-NoKD")
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--seq-length", type=int, default=DEFAULT_SEQ_LENGTH)
    parser.add_argument("--num-epochs", type=int, default=DEFAULT_NUM_EPOCHS)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Cap total optimizer steps (overrides --num-epochs when > 0).",
    )
    parser.add_argument("--warmup-steps", type=int, default=DEFAULT_WARMUP_STEPS)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--eval-samples", type=int, default=DEFAULT_EVAL_SAMPLES)
    parser.add_argument("--fp16", action="store_true", default=True)
    parser.add_argument("--no-fp16", dest="fp16", action="store_false")
    parser.add_argument(
        "--final-save-only",
        action="store_true",
        help="Skip intermediate Trainer checkpoints and only save the final model/tokenizer.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_output = Path(args.output_dir) if args.output_dir else Path("./models") / args.model_name

    set_seed(args.seed)
    random_seed(args.seed)

    tokenizer = GPT2TokenizerFast(tokenizer_file=args.tokenizer_path)
    tokenizer.bos_token = "<s>"
    tokenizer.eos_token = "</s>"
    tokenizer.pad_token = "<pad>"
    tokenizer.model_max_length = args.seq_length

    train_dataset = CustomDataset(
        data_path=args.train_path,
        seq_length=args.seq_length,
        tokenizer=tokenizer,
        random_chunk=True,
    )

    val_dataset = CustomDataset(
        data_path=args.eval_path,
        seq_length=args.seq_length,
        tokenizer=tokenizer,
        random_chunk=False,
    )

    eval_indices = sample(range(len(val_dataset)), min(args.eval_samples, len(val_dataset)))
    eval_dataset = Subset(val_dataset, eval_indices)

    config = LlamaConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=512,
        num_hidden_layers=16,
        intermediate_size=1024,
        num_attention_heads=8,
        bos_token_id=tokenizer.convert_tokens_to_ids("<s>"),
        eos_token_id=tokenizer.convert_tokens_to_ids("</s>"),
        pad_token_id=tokenizer.convert_tokens_to_ids("<pad>"),
        max_position_embeddings=2 * args.seq_length,
    )

    model = LlamaForCausalLM(config)
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    print(f"model num parameters: student = {model.num_parameters()}")

    training_args = TrainingArguments(
        output_dir=model_output,
        overwrite_output_dir=True,
        save_strategy="no" if args.final_save_only else "epoch",
        eval_strategy="epoch",
        num_train_epochs=args.num_epochs,
        max_steps=args.max_steps,
        report_to=[],
        seed=args.seed,
        data_seed=args.seed,
        gradient_accumulation_steps=1,
        per_device_train_batch_size=args.batch_size,
        save_total_limit=None if args.final_save_only else 1,
        warmup_steps=args.warmup_steps,
        lr_scheduler_type="cosine",
        learning_rate=args.lr,
        logging_steps=20,
        fp16=args.fp16,
        load_best_model_at_end=not args.final_save_only,
        metric_for_best_model="eval_loss",
        weight_decay=args.weight_decay,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(model_output)
    tokenizer.save_pretrained(model_output)


if __name__ == "__main__":
    main()
