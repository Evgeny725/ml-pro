
import os

# =====================
# General settings
# =====================
RANDOM_STATE = 555

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(BASE_DIR, 'csv_input')
OUTPUT_DIR = os.path.join(BASE_DIR, 'csv_output')
CACHE_DIR = os.path.join(OUTPUT_DIR, 'cache')
# Trainer checkpoints, deleted right after each model is evaluated
TRAIN_TMP_DIR = os.path.join(OUTPUT_DIR, 'training_tmp')

# None = default HuggingFace cache (~/.cache/huggingface): the model weights take 6 GB and kept out of project folder
HF_CACHE_DIR = None

TRAIN_FILE = 'in_domain_train.csv'
TEST_FILE = 'in_domain_dev.csv'
ID_COL = 'id'
TEXT_COL = 'sentence'
TARGET_COL = 'acceptable'

# percent of in_domain_train.csv used as validation train/val = 90/10
VAL_SIZE = 0.1

RESULTS_CSV = os.path.join(OUTPUT_DIR, 'model_results.csv')
RESULTS_COLUMNS = [
    'run_id', 'timestamp_start', 'timestamp_end', 'duration_min',
    'model', 'split', 'hyperparameters',
    'accuracy', 'precision', 'recall', 'f1', 'mcc',
]

# as main RuCoLA metric to choose best checkpoint config
PRIMARY_METRIC = 'mcc'

# Precomputed cache in csv_output
USE_CACHE = True
# to track cache hashes (GPT scores and model predictions). change when need to re calc new cache
CACHE_VERSION = 'v1'



# =====================
# Part 1: BERT fine tuning
# =====================
BERT_MODELS = [
    # there is no hugging face tokenizer_config.json ai-forever/ruBert-base, so we got lowercased text by default;
    # but the model itself recognises cases, so we do this exlicitly 'do_lower_case': False
    {'name': 'ruBert-base', 'model_id': 'ai-forever/ruBert-base', 'tokenizer_kwargs': {'do_lower_case': False}},
    {'name': 'rubert-base-cased', 'model_id': 'DeepPavlov/rubert-base-cased', 'tokenizer_kwargs': {}},
]

BERT_PARAMS = {
    'max_length': 64,
    'batch_size': 16,
    'eval_batch_size': 64,
    'learning_rate': 2e-5,
    'epochs': 3,
    'weight_decay': 0.01,
    'warmup_ratio': 0.1,
    'fp16': False,
}

# =====================
# Part 2: RuGPT3 zero- / few-shot
# =====================
GPT_MODELS = {
    # token_budget = max number of prompt tokens in one scoring batch (batches are built by length,
    # so short prompts go in large batches); the budget keeps the model memory below the card limit
    # Windows somehow silently spills it into system memory and process gets slower

    'small': {
        'name': 'rugpt3small',
        'model_id': 'ai-forever/rugpt3small_based_on_gpt2',
        'token_budget': 2048,
    },
    'large': {
        'name': 'rugpt3large',
        'model_id': 'ai-forever/rugpt3large_based_on_gpt2',
        'token_budget': 1024,
    },
}

# model keys that go through the full prompt grid on the validation split;
# the best configuration is chosen per model, large model does not depend on the prompt that suits the small model
GPT_GRID_MODELS = ['small', 'large']
# model keys scored with their best configuration on train / val / test
GPT_FINAL_MODELS = ['small', 'large']

GPT_PARAMS = {
    'max_length': 1024,  # ruGPT3 context window 2048 tokens
    'max_batch_size': 64,
}

# number of few-shot examples to test
FEW_SHOT_K = [0, 1, 2, 4]
# labels of the few-shot examples in prompt order (1 = acceptable, 0 = unacceptable)
FEW_SHOT_LABELS = {
    1: [1],
    2: [1, 0],
    4: [1, 0, 1, 0],
}

# answer words for the label values, scored as next "after prompt" token
GPT_LABEL_WORDS = {1: 'Да', 0: 'Нет'}

# prompt templates:  prompt = instruction + few-shot examples + query.
# {sentence} is replaced with the sentence, {label} with the answer word
# so the model knows the format to continue
GPT_TEMPLATES = {
    't1': {
        'instruction': 'Определи, грамматически ли правильно составлено предложение на русском языке.',
        'example': 'Предложение: {sentence}\nОтвет (Да или Нет): {label}',
        'query': 'Предложение: {sentence}\nОтвет (Да или Нет):',
    },
    't2': {
        'instruction': '',
        'example': 'Предложение: {sentence}\nЭто предложение грамматически правильно: {label}',
        'query': 'Предложение: {sentence}\nЭто предложение грамматически правильно:',
    },
    't3': {
        'instruction': 'Ты редактор и проверяешь предложения на грамотность русского языка. '
                        'На каждое предложение отвечай только Да или Нет.',
        'example': 'В этом предложении нет грамматических ошибок: {sentence}\nОтвет: {label}',
        'query': 'В этом предложении нет грамматических ошибок: {sentence}\nОтвет:',
    },
    't4': {
        'instruction': 'Напиши Да, если предложение построено по правилам русского языка, '
                        'и Нет, если в нём есть ошибка.',
        'example': 'Предложение: {sentence}\nОтвет: {label}',
        'query': 'Предложение: {sentence}\nОтвет:',
    },
}

# =====================
# Part 3: RuT5 finetune
# =====================
T5_MODELS = [
    {'name': 'ruT5-base', 'model_id': 'ai-forever/ruT5-base', 'tokenizer_kwargs': {}},
]

T5_PARAMS = {
    'max_input_length': 64,
    'max_new_tokens': 10,  # generation limit, the target is one or two tokens
    'batch_size': 16,
    'eval_batch_size': 32,  # small: T5 training takes ~4.6 GB of the 6 GB card
    'learning_rate': 1e-4,  # the best value in the RuCoLA baseline grid {1e-4, 1e-3}
    'epochs': 5,  # with constant learning rate the validation MCC peaks on epoch 3
    'weight_decay': 1e-4,
    'fp16': False,
}

# text-to-text labels as in the RuCoLA baseline: the input is the sentence, the target is the word
T5_LABEL_WORDS = {1: 'yes', 0: 'no'}
