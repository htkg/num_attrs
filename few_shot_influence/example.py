import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.append(str(Path(__file__).parents[1].resolve()))
from src.str_parser import QuantityParser


class Args(argparse.Namespace):
    transformer: str


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--transformer", type=str, default="meta-llama/Llama-3.1-8B")
    args = parser.parse_args(namespace=Args())

    if torch.cuda.device_count() > 1:
        device_map = "balanced_low_0"
    else:
        device_map = "auto"

    tokenizer = AutoTokenizer.from_pretrained(args.transformer)
    model = AutoModelForCausalLM.from_pretrained(
        args.transformer,
        device_map=device_map,
        torch_dtype="auto",
    )
    model.eval()

    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id

    seed = 42
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    prompt = "What is the area of Sapporo? One word answer only: "
    questions = [prompt]
    inputs = tokenizer(questions, padding=True, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=10,
            do_sample=False,
            temperature=None,
            top_k=None,
            top_p=None,
            pad_token_id=tokenizer.pad_token_id,
        )

    decoded_answers = tokenizer.batch_decode(outputs, skip_special_tokens=True)

    for question, answer in zip(questions, decoded_answers):
        answer = answer.replace(question, "").strip()
        answer = answer.replace("\n", "\\n")
        parsed = QuantityParser()(answer)
        print(f"Question: `{question}`, Answer: `{answer}`, Parsed: `{parsed}`")


    prompt = """Q: What is the area of Anaheim?
A: 131

Q: What is the area of Saanen?
A: 120

Q: What is the area of Yazd?
A: 131

Q: What is the area of Gdynia?
A: 135

Q: What is the area of Sapporo?
A: """

    questions = [prompt]
    inputs = tokenizer(questions, padding=True, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=10,
            do_sample=False,
            temperature=None,
            top_k=None,
            top_p=None,
            pad_token_id=tokenizer.pad_token_id,
        )

    decoded_answers = tokenizer.batch_decode(outputs, skip_special_tokens=True)

    for question, answer in zip(questions, decoded_answers):
        answer = answer.replace(question, "").strip()
        answer = answer.replace("\n", "\\n")
        parsed = QuantityParser()(answer)
        print(f"Question: `{question}`, Answer: `{answer}`, Parsed: `{parsed}`")
