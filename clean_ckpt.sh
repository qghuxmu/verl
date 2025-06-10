#!/bin/bash

base_path="/public/home/ldk/users/wat/verl/checkpoints/simplerl_icl/qwen3_1.7b_math35_icl"

# 查找所有 global_step_ 开头的目录
find "${base_path}" -maxdepth 1 -type d -name "global_step_*" | while read step_dir; do
    target_dir="${step_dir}/actor"
    
    if [ ! -d "${target_dir}" ]; then
        echo "跳过不存在的目录: ${target_dir}"
        continue
    fi

    echo "正在清理: ${target_dir}"
    find "${target_dir}" -maxdepth 1 -type f -exec rm -f {} +
    echo "已完成: ${target_dir}"
done

echo "所有 global_step 目录清理完成"