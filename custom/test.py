import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
import argparse
import json
import jsonlines
import logging
from typing import List, Dict
from pathlib import Path
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

def load_data(data_path: str) -> List[Dict]:
    """Load data from various formats"""
    try:
        with jsonlines.open(data_path) as reader:
            return list(reader)
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        raise

def main():
    data_path = "train_icl.parquet"
    model_path = "/public/home/ldk/model_cards/Qwen2.5-3B"

    # Load data
    logger.info(f"Loading data from {data_path}")
    dataset = load_dataset("parquet", data_files=data_path, split="train")
    logger.info(f"Loaded {len(dataset)} examples")
    
    # Initialize tokenizer and model
    logger.info("Initializing tokenizer and model")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    # Prepare prompts
    logger.info("Creating prompts")
    prompts = [
        tokenizer.apply_chat_template(instance["prompt"], tokenize=False, add_generation_prompt=True) for instance in dataset.to_list()[13:14]
    ]

    # Show example prompt
    logger.info(f"Example prompt:\n{prompts[0][:500] + '...' + prompts[0][-500:]}")  # Show first 500 chars

    logger.info(f"Initializing LLM from {model_path}")
    llm = LLM(
        model=model_path,
        swap_space=8,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=16384,
        gpu_memory_utilization=0.8,
        trust_remote_code=True
    )
    
    # Set up sampling parameters
    sampling_params = SamplingParams(
        temperature=1.0,
        top_p=0.9,
        top_k=30,
        min_p=0,
        max_tokens=4096,
        n=8,
        skip_special_tokens=False,
        include_stop_str_in_output=True
    )
    
    # Generate outputs
    results = llm.generate(prompts, sampling_params, use_tqdm=True)
    
    # Process results
    logger.info("Processing results")
    for output in results[0].outputs:
        print((output.text,))
        print("---------------")
    
    logger.info("Generation complete")

if __name__ == "__main__":
    main()