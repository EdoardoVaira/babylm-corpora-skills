import os
from pathlib import Path

# Point EVAL_REPO at your babylm-eval "strict" checkout
# (github.com/babylm-org/babylm-eval).
EVAL_REPO = Path(os.environ.get("EVAL_REPO", "babylm-eval/strict"))
DATASET_FILE = EVAL_REPO / "evaluation_pipeline/sentence_zero_shot/dataset.py"
READING_FILE = EVAL_REPO / "evaluation_pipeline/reading/evaluation_functions.py"


DATASET_INIT_OLD = """        self.processor: ProcessorMixin = AutoProcessor.from_pretrained(args.model_path_or_name, padding_side="right", revision=args.revision_name, trust_remote_code=True)
        self.tokenizer = self.processor.tokenizer if hasattr(self.processor, "tokenizer") else self.processor

        if self.tokenizer.pad_token_id is None:
"""

DATASET_INIT_NEW = """        self.processor: ProcessorMixin = AutoProcessor.from_pretrained(args.model_path_or_name, padding_side="right", revision=args.revision_name, trust_remote_code=True)
        self.tokenizer = self.processor.tokenizer if hasattr(self.processor, "tokenizer") else self.processor
        self.max_length = getattr(self.tokenizer, "model_max_length", None)
        if not isinstance(self.max_length, int) or self.max_length <= 0 or self.max_length > 1_000_000:
            self.max_length = None
        if self.max_length is not None:
            self.tokenizer.truncation_side = "left"

        if self.tokenizer.pad_token_id is None:
"""

DATASET_CAUSAL_OLD = """    def process_causal_sentences(self: CompletionRankingDataset, sentence_dict: dict[str, list[str] | list[None]], image: Image | None):
        \"\"\"Helper function for processing the dictionary associated with an individual
        datapoint for inference with a causal LM.

        Args:
            sentence_dict (dict[str, Any]): The dictionary associated with the datapoint
        \"\"\"
        sentences = sentence_dict[\"sentences\"]
        completions = sentence_dict[\"completions\"]

        processed_sentence_dict = {}
        for sentence_idx, (sentence, completion) in enumerate(zip(sentences, completions)):
            # Basic outputs
            if image is None:
                tokenizer_output = self.processor(text=sentence, return_offsets_mapping=True)
                sentence_tokens = tokenizer_output[\"input_ids\"]
            else:
                if self.image_token is not None:
                    image_sentence = self.image_template.format(image_token=self.image_token, text=sentence)
                else:
                    image_sentence = sentence
                tokenizer_output = self.processor(text=image_sentence, images=image, return_offsets_mapping=True)
                sentence_tokens = self.processor(text=sentence, return_offsets_mapping=True)[\"input_ids\"]
            tokens = tokenizer_output[\"input_ids\"]
            attention_mask = tokenizer_output[\"attention_mask\"]
            offset_mapping = tokenizer_output['offset_mapping']
            embed_image = torch.FloatTensor(tokenizer_output[\"pixel_values\"]) if image is not None else None
            if len(tokens) == 1 and len(sentence) != 0:
                if sentence_tokens:
                    sentence_tokens = sentence_tokens[0]
                tokens = tokens[0]
                attention_mask = attention_mask[0]
                offset_mapping = offset_mapping[0]

            # Phrase mask (to determine the exact tokens associated with the completion/suffix)
            start_idx = len(tokens) - len(sentence_tokens)
            start_char_idx = len(sentence) - len(completion) + offset_mapping[start_idx][0]
            phrase_indices = []
            for i, (start, end) in enumerate(offset_mapping[start_idx:]):
                # If token overlaps with our phrase's character span
                if end > start_char_idx:
                    phrase_indices.append(i+start_idx)

            phrase_mask = [0 for _ in range(len(tokens))]
            for token_idx in phrase_indices:
                phrase_mask[token_idx] = 1

            processed_sentence_dict[f'sentence_{sentence_idx}_tokens'] = torch.LongTensor(tokens)
            processed_sentence_dict[f'sentence_{sentence_idx}_attn_mask'] = torch.LongTensor(attention_mask)
            processed_sentence_dict[f'sentence_{sentence_idx}_phrase_mask'] = torch.LongTensor(phrase_mask)
            processed_sentence_dict[f'sentence_{sentence_idx}_image'] = embed_image

        return processed_sentence_dict
"""

DATASET_CAUSAL_NEW = """    def process_causal_sentences(self: CompletionRankingDataset, sentence_dict: dict[str, list[str] | list[None]], image: Image | None):
        \"\"\"Helper function for processing the dictionary associated with an individual
        datapoint for inference with a causal LM.

        Args:
            sentence_dict (dict[str, Any]): The dictionary associated with the datapoint
        \"\"\"
        sentences = sentence_dict[\"sentences\"]
        completions = sentence_dict[\"completions\"]

        processed_sentence_dict = {}
        for sentence_idx, (sentence, completion) in enumerate(zip(sentences, completions)):
            tokenization_kwargs = {\"return_offsets_mapping\": True}
            if self.max_length is not None:
                tokenization_kwargs[\"truncation\"] = True
                tokenization_kwargs[\"max_length\"] = self.max_length

            if image is None:
                tokenizer_output = self.processor(text=sentence, **tokenization_kwargs)
            else:
                if self.image_token is not None:
                    image_sentence = self.image_template.format(image_token=self.image_token, text=sentence)
                else:
                    image_sentence = sentence
                tokenizer_output = self.processor(text=image_sentence, images=image, **tokenization_kwargs)

            tokens = tokenizer_output[\"input_ids\"]
            attention_mask = tokenizer_output[\"attention_mask\"]
            offset_mapping = tokenizer_output[\"offset_mapping\"]
            embed_image = torch.FloatTensor(tokenizer_output[\"pixel_values\"]) if image is not None else None

            if len(tokens) == 1 and len(sentence) != 0:
                tokens = tokens[0]
                attention_mask = attention_mask[0]
                offset_mapping = offset_mapping[0]

            start_char_idx = len(sentence) - len(completion)
            phrase_indices = []
            for i, (start, end) in enumerate(offset_mapping):
                if end > start_char_idx:
                    phrase_indices.append(i)

            if not phrase_indices:
                raise ValueError(f\"Could not locate completion tokens after truncation for: {sentence}\")

            phrase_mask = [0 for _ in range(len(tokens))]
            for token_idx in phrase_indices:
                phrase_mask[token_idx] = 1

            processed_sentence_dict[f'sentence_{sentence_idx}_tokens'] = torch.LongTensor(tokens)
            processed_sentence_dict[f'sentence_{sentence_idx}_attn_mask'] = torch.LongTensor(attention_mask)
            processed_sentence_dict[f'sentence_{sentence_idx}_phrase_mask'] = torch.LongTensor(phrase_mask)
            processed_sentence_dict[f'sentence_{sentence_idx}_image'] = embed_image

        return processed_sentence_dict
"""

READING_HELPER_OLD = """DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')


def get_p(sentence, word, model, tokenizer):  # gets p of word (word) given context. Relies on model and tokenizer.
"""

READING_HELPER_NEW = """DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')


def _get_context_limit(tokenizer):
    max_length = getattr(tokenizer, \"model_max_length\", None)
    if isinstance(max_length, int) and 0 < max_length <= 1_000_000:
        return max_length
    return None


def _tokenize_with_context_limit(tokenizer, text, **kwargs):
    max_length = _get_context_limit(tokenizer)
    if max_length is not None:
        tokenizer.truncation_side = \"left\"
        kwargs = dict(kwargs)
        kwargs.setdefault(\"truncation\", True)
        kwargs.setdefault(\"max_length\", max_length)
    return tokenizer(text, **kwargs)


def get_p(sentence, word, model, tokenizer):  # gets p of word (word) given context. Relies on model and tokenizer.
"""

READING_REPLACEMENTS = {
    'tokenizer(sentence, return_tensors="pt")': '_tokenize_with_context_limit(tokenizer, sentence, return_tensors="pt")',
    'tokenizer("".join([sentence, "".join([tokenizer.mask_token for _ in range(num_mask_tokens)])]), return_tensors="pt")': '_tokenize_with_context_limit(tokenizer, "".join([sentence, "".join([tokenizer.mask_token for _ in range(num_mask_tokens)])]), return_tensors="pt")',
}


def patch_dataset_file() -> None:
    text = DATASET_FILE.read_text()
    if DATASET_INIT_OLD in text:
        text = text.replace(DATASET_INIT_OLD, DATASET_INIT_NEW)
    if DATASET_CAUSAL_OLD in text:
        text = text.replace(DATASET_CAUSAL_OLD, DATASET_CAUSAL_NEW)
    DATASET_FILE.write_text(text)
    print(f"Patched {DATASET_FILE}")


def patch_reading_file() -> None:
    text = READING_FILE.read_text()
    if READING_HELPER_OLD in text:
        text = text.replace(READING_HELPER_OLD, READING_HELPER_NEW)
    for old, new in READING_REPLACEMENTS.items():
        text = text.replace(old, new)
    READING_FILE.write_text(text)
    print(f"Patched {READING_FILE}")


def main() -> None:
    patch_dataset_file()
    patch_reading_file()


if __name__ == "__main__":
    main()
