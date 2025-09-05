from transformers import AutoTokenizer
from datasets import load_dataset
from datasets import Dataset
from utils.processing import format_reasoning_prompt

def load_gsm8k_dataset(model_id, **kwargs):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    dataset = load_dataset("openai/gsm8k", "main", split="train")

    def format_prompt(item):
        sample = {
            "prompt": format_reasoning_prompt(tokenizer, item["question"]),
            "ground_truth": item["answer"].split("####")[-1].strip(),
            "dataset": "gsm8k",
            **kwargs
        }
        return sample

    return dataset.map(lambda item: format_prompt(item))

def load_countdown_3_4_dataset(model_id, **kwargs):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    dataset = load_dataset("Jiayi-Pan/Countdown-Tasks-3to4", split="train")

    def format_prompt(item):
        task = f"Using the numbers {item['nums']}, create an equation that equals {item['target']}. You can use basic arithmetic operations (+, -, *, /) one or multiple times but each number can only be used once"
        example = "(1 + 2) / 3"
        sample = {
            "prompt": format_reasoning_prompt(tokenizer, task, example),
            "ground_truth": item["target"],
            "dataset": "countdown",
            **kwargs
        }
        return sample

    return dataset.map(lambda item: format_prompt(item))

def load_aime_dataset(model_id, **kwargs):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    dataset = load_dataset("di-zhang-fdu/AIME_1983_2024", split="train")

    def format_prompt(item):
        sample = {
            "prompt": format_reasoning_prompt(tokenizer, item["Question"]),
            "ground_truth": str(item["Answer"]),
            "dataset": "aime",
            **kwargs
        }
        return sample

    return dataset.map(lambda item: format_prompt(item))