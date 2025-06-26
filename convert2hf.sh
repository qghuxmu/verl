#!/bin/bash

project_name=${PROJECT_NAME}
experiment_name=${EXPERIMENT_NAME}

for step in $(seq 10 10 140); do
    echo "Merging model at global_step_$step..."

    local_dir="/home/v-qingguohu/yaoxiang-wang-yeyuninterns-out/qingguo/${project_name}/${experiment_name}/global_step_${step}/actor"
    target_dir="${local_dir}/huggingface"

    # 判断local_dir是否存在
    if [ ! -d "$local_dir" ]; then
        echo "Local directory $local_dir does not exist, skipping..."
        continue
    fi

    # 判断target_dir是否存在
    if [ -d "$target_dir" ]; then
        echo "Target directory $target_dir already exists, skipping..."
        continue
    fi

    python scripts/model_merger.py merge \
        --backend fsdp \
        --local_dir "$local_dir" \
        --target_dir "$target_dir"
done
