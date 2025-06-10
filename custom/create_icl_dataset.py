import pandas as pd
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer
import random
import copy
random.seed(42)

data_fpath = "/public/home/ldk/model_cards/SimpleRL-Zoo-Data/simplelr_qwen_level3to5"
deepmath_fpath = "/public/home/ldk/model_cards/DeepMath-103K"
model_fpath = "/public/home/ldk/model_cards/Qwen2.5-7B"
target_length = 7000
target_number = 64
target_icl_size = 4
target_base_size = 4

dataset = load_dataset(data_fpath, data_files="train.parquet", split="train")
deepmath = load_dataset(deepmath_fpath, split="train")
tokenizer = AutoTokenizer.from_pretrained(model_fpath)

def compute_word_cnt(text):
    return len(text.split())

deepmath = deepmath.to_list()
random.shuffle(deepmath)

demonstrations = []

def extract_rationale(text):
    return text.split("</think>")[0].strip()

def count_specific_word(s, target):
    count = 0
    for word in s.split():
        if word == target:
            count += 1
    return count

question_set = set()
for instance in dataset:
    question_set.add(instance["question"].lower().strip())

# sample short responses
for instance in deepmath:
    if instance["question"].lower().strip() in question_set:
        continue
    if instance["final_answer"].lower().strip() in ["yes", "no", "true", "false", "a", "b", "c", "d", "e", "\\infty", "0", "1", "2", "\\mathbf{\\alpha}", "\\mathbf{\\beta}", "\\mathbf{\\sigma}"]:
        continue
    shortest_solution = min([instance["r1_solution_1"], instance["r1_solution_2"], instance["r1_solution_3"]], key=lambda x: compute_word_cnt(x))
    shortest_solution = extract_rationale(shortest_solution)
    if len(shortest_solution.split("\n")) < 32 and len(shortest_solution) < target_length and all(count_specific_word(shortest_solution, special_string) > 3  for special_string in ["Wait,", "Alternatively,"]) and "\\boxed" in shortest_solution[-100:]:
        demonstrations.append({
            "question": instance["question"],
            "solution": shortest_solution
        })
        # print((demonstrations[-1]["solution"], instance["final_answer"]))
        if len(demonstrations) >= target_number:
            break

print(f"{len(demonstrations)} demonstration found")

# for demo in demonstrations:
#     print(demo["solution"][-512:])
#     print("-------------")

prompt =  "\nPlease reason step by step, and put your final answer within \\boxed{{}}."

output = []
for instance in dataset.to_list():
    question = instance["question"]
    # base
    messages = [
        {"role": "user", "content": question + prompt},
    ]
    copied_instance = copy.deepcopy(instance)
    copied_instance["prompt"] = messages
    output += [copied_instance] * target_base_size
    # icl
    for rand_demo in random.sample(demonstrations, k=target_icl_size):
        messages = [
            {"role": "user", "content": rand_demo["question"] + prompt},
            {"role": "assistant", "content": rand_demo["solution"]},
            {"role": "user", "content": question + prompt},
        ]
        
        copied_instance = copy.deepcopy(instance)
        copied_instance["prompt"] = messages
        output.append(copied_instance)

print(len(output))
for instance in output[:8]:
    query = tokenizer.apply_chat_template(instance["prompt"], tokenize=False, add_generation_prompt=True)
    print(query[-512:])
    print("--------------")

output = Dataset.from_list(output)
output.to_parquet("train_icl.parquet")