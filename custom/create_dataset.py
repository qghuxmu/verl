import pandas as pd
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer

split = "train"
data_fpath = "/public/home/ldk/model_cards/SimpleRL-Zoo-Data/simplelr_qwen_level3to5"
model_fpath = "/public/home/ldk/model_cards/Qwen2.5-7B"

dataset = load_dataset(data_fpath, data_files=f"{split}.parquet", split="train")
tokenizer = AutoTokenizer.from_pretrained(model_fpath)

output = []
for instance in dataset.to_list():
    if "question" in instance:
        question = instance["question"]
    else:
        question = instance["extra_info"].pop("question")
        instance["question"] = question
    messages = [
        {"role": "user", "content": question + "\nPlease reason step by step, and put your final answer within \\boxed{{}}."},
    ]
    if len(output) == 0:
        print((tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True),))
    instance["prompt"] = messages
    output.append(instance)


print(len(output))
print(output[0])

output = Dataset.from_list(output)
output.to_parquet(f"{split}.parquet")