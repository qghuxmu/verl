
for i in 10 20 30 40 50 60 70 80 90 100 110 120 130 132
do
ckpt_dir=/public/home/ldk/users/wat/verl/checkpoints/simplerl_icl/qwen3_1.7b_math35_icl/global_step_${i}/actor

echo $i

python scripts/model_merger.py merge \
    --backend fsdp \
    --local_dir $ckpt_dir \
    --target_dir $ckpt_dir/huggingface
done