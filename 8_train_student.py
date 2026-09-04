from transformers import (
    GPT2LMHeadModel, GPT2TokenizerFast,
    LlamaForCausalLM, LlamaConfig, GPTJForCausalLM,
    Trainer, TrainingArguments,
    DataCollatorForLanguageModeling,
    set_seed
)

from pathlib import Path

import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Subset
from random import sample, seed as random_seed

from custom_dataset import CustomDataset

#############
LR = 2.5e-4
BATCH_SIZE = 32
SEQ_LENGTH = 128
TEMPERATURE = 2.0
ALPHA = 0.5
#############

PATH = Path("./")

teacher_dir1 = PATH / 'models/Llama-360M'
teacher_dir2 = PATH / 'models/GPTJ-705M'

MODEL_NAME = f'Baby-Llama-58M'
MODEL_OUTPUT = Path('./models') / MODEL_NAME
EVAL_SAMPLES = 8192

parser = argparse.ArgumentParser(description="Train the 58M student model with teacher distillation.")
parser.add_argument("--train-path", default="corpus_split/train.txt")
parser.add_argument("--eval-path", default="corpus_split/val.txt")
parser.add_argument("--tokenizer-path", default="models/tokenizer-clean.json")
parser.add_argument("--teacher-llama-dir", default="models/Llama-360M")
parser.add_argument("--teacher-gpt-dir", default="models/GPT2-705M")
parser.add_argument("--teacher-gpt-type", choices=("GPT2", "GPTJ"), default="GPT2")
parser.add_argument("--output-dir", default=None)
parser.add_argument("--model-name", default=MODEL_NAME)
parser.add_argument("--seed", type=int, default=2023)
parser.add_argument(
    "--max-steps",
    type=int,
    default=-1,
    help="Cap total optimizer steps (overrides the 6-epoch default when > 0).",
)
parser.add_argument("--resume-from-checkpoint", default=None)
parser.add_argument(
    "--final-save-only",
    action="store_true",
    help="Skip intermediate Trainer checkpoints and only save the final model/tokenizer.",
)
args = parser.parse_args()
model_output = Path(args.output_dir) if args.output_dir else Path("./models") / args.model_name

set_seed(args.seed)
random_seed(args.seed)


# Load your tokenizer
tokenizer = GPT2TokenizerFast(tokenizer_file=args.tokenizer_path)
tokenizer.bos_token = "<s>"
tokenizer.eos_token = "</s>"
tokenizer.pad_token = "<pad>"
tokenizer.model_max_length = SEQ_LENGTH

# Load datasets
train_dataset = CustomDataset(
    data_path=args.train_path,
    seq_length=SEQ_LENGTH,
    tokenizer=tokenizer,
    random_chunk=True  # Using random chunks for training
)

val_dataset = CustomDataset(
    data_path=args.eval_path,
    seq_length=SEQ_LENGTH,
    tokenizer=tokenizer,
    random_chunk=False  # No random chunks for validation
)

# Sample evaluation subset if needed
eval_indices = sample(range(len(val_dataset)), min(EVAL_SAMPLES, len(val_dataset)))
eval_dataset = Subset(val_dataset, eval_indices)

tokenizer.model_max_length = SEQ_LENGTH

config = LlamaConfig(
    vocab_size=tokenizer.vocab_size,
    hidden_size=512,
    num_hidden_layers=16,
    intermediate_size=1024,
    num_attention_heads=8,
    bos_token_id=tokenizer.convert_tokens_to_ids("<s>"),
    eos_token_id=tokenizer.convert_tokens_to_ids("</s>"),
    pad_token_id=tokenizer.convert_tokens_to_ids("<pad>"),
    max_position_embeddings=2*SEQ_LENGTH,
)

student = LlamaForCausalLM(config)
# student = LlamaForCausalLM.from_pretrained(student_dir)


teacher1 = LlamaForCausalLM.from_pretrained(args.teacher_llama_dir)
if args.teacher_gpt_type == "GPT2":
    teacher2 = GPT2LMHeadModel.from_pretrained(args.teacher_gpt_dir)
else:
    teacher2 = GPTJForCausalLM.from_pretrained(args.teacher_gpt_dir)
teachers = [teacher1, teacher2]


data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer, mlm=False,
)


print(f'model num parameters: student = {student.num_parameters()}')
print(f'model num parameters: teacher1 = {teacher1.num_parameters()}')
print(f'model num parameters: teacher2 = {teacher2.num_parameters()}')



#  Distillation Trainer
#  We modified the Trainer from this repo https://github.com/philschmid/knowledge-distillation-transformers-pytorch-sagemaker
# to work with an ensemble of teachers


class DistillationTrainingArguments(TrainingArguments):
    def __init__(self, *args, alpha=0.5, temperature=2.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.alpha = alpha
        self.temperature = temperature


class DistillationTrainer(Trainer):
    def __init__(self, *args, teacher_models=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.teachers = teacher_models
        for teacher in self.teachers:
            # place each teacher on same device as student
            self._move_model_to_device(teacher, self.model.device)
            teacher.eval()

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # compute student output
        outputs_student = model(**inputs)
        student_loss = outputs_student.loss

        # compute teacher output
        with torch.no_grad():
            all_teacher_logits = []
            for teacher in self.teachers:
                outputs_teacher = teacher(**inputs)
                all_teacher_logits.append(outputs_teacher.logits)
            avg_teacher_logits = torch.stack(all_teacher_logits).mean(dim=0)

        # assert size
        assert outputs_student.logits.size() == avg_teacher_logits.size()

        # Soften probabilities and compute distillation loss
        loss_function = nn.KLDivLoss(reduction="batchmean")
        loss_logits = (
            loss_function(
                F.log_softmax(outputs_student.logits / self.args.temperature, dim=-1),
                F.softmax(avg_teacher_logits / self.args.temperature, dim=-1),
            )
            * (self.args.temperature ** 2)
        )
        # Return weighted student loss
        loss = self.args.alpha * student_loss + (1.0 - self.args.alpha) * loss_logits
        return (loss, outputs_student) if return_outputs else loss


training_args = DistillationTrainingArguments(
    output_dir=model_output,
    overwrite_output_dir=True,
    save_strategy="no" if args.final_save_only else "epoch",
    eval_strategy="epoch",
    num_train_epochs=6,
    max_steps=args.max_steps,
    report_to=[],
    seed=args.seed,
    data_seed=args.seed,
    gradient_accumulation_steps=1,
    per_device_train_batch_size=BATCH_SIZE,
    save_total_limit=None if args.final_save_only else 1,
    warmup_steps=200, 
    lr_scheduler_type="cosine",
    learning_rate=LR,
    logging_steps=20,
    fp16=True,
    load_best_model_at_end=not args.final_save_only,
    metric_for_best_model="eval_loss",
    weight_decay=0.1,
    alpha=ALPHA,
    temperature=TEMPERATURE,
)


trainer = DistillationTrainer(
        student,
        training_args,
        teacher_models=teachers,
        data_collator=data_collator,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,

    )

trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

trainer.save_model(model_output)
tokenizer.save_pretrained(model_output)
