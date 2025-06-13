set -x

export VLLM_ATTENTION_BACKEND=XFORMERS
export HYDRA_FULL_ERROR=1

math_train_path=./custom/train_icl.parquet
math_test_path=./custom/test.parquet
model_path=Qwen/Qwen3-4B-Base
reward_fn_path=./custom/verl_math_verify.py

train_files="['$math_train_path']"
test_files="['$math_test_path']"

echo "node count: $AZUREML_NODE_COUNT"
echo "gpu per node: $GPU_PER_NODE_COUNT"
echo "node rank: $NODE_RANK"
echo "master addr: $MASTER_ADDR"


if [ $NODE_RANK -eq 0 ]; then
    ray start --head --port=6379
else
    ray start --address=$MASTER_ADDR:6379
fi


WANDB_MODE=offline ray job submit --runtime-env=verl/trainer/runtime_env.yaml --no-wait -- \
    python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="$train_files" \
    data.val_files="$test_files" \
    data.train_batch_size=1024 \
    data.max_prompt_length=4096 \
    data.max_response_length=4096 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path=$model_path \
    actor_rollout_ref.actor.optim.lr=5e-7 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=256 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=15360 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.0001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0.001 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=15360 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=15360 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.kl_ctrl.kl_coef=0.001 \
    custom_reward_function.path=$reward_fn_path \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name='simplerl_icl' \
    trainer.experiment_name='qwen3_1.7b_math35_icl' \
    trainer.n_gpus_per_node=$GPU_PER_NODE_COUNT \
    trainer.nnodes=$AZUREML_NODE_COUNT \
    trainer.val_before_train=True \
    trainer.save_freq=10 \
    trainer.test_freq=10 \
    trainer.total_epochs=2


# WANDB_MODE=offline python3 -m torch.distributed.run --nnodes=$AZUREML_NODE_COUNT --nproc_per_node=$GPU_PER_NODE_COUNT \
#     --node_rank=$NODE_RANK --master_addr=$MASTER_ADDR --master_port=$6379 -m verl.trainer.main_ppo \
#     algorithm.adv_estimator=grpo \
#     data.train_files="$train_files" \
#     data.val_files="$test_files" \
#     data.train_batch_size=1024 \
#     data.max_prompt_length=4096 \
#     data.max_response_length=4096 \
#     data.filter_overlong_prompts=True \
#     data.truncation='error' \
#     actor_rollout_ref.model.path=$model_path \
#     actor_rollout_ref.actor.optim.lr=5e-7 \
#     actor_rollout_ref.model.use_remove_padding=True \
#     actor_rollout_ref.actor.ppo_mini_batch_size=256 \
#     actor_rollout_ref.actor.use_dynamic_bsz=True \
#     actor_rollout_ref.actor.ppo_max_token_len_per_gpu=15360 \
#     actor_rollout_ref.actor.use_kl_loss=True \
#     actor_rollout_ref.actor.kl_loss_coef=0.0001 \
#     actor_rollout_ref.actor.kl_loss_type=low_var_kl \
#     actor_rollout_ref.actor.entropy_coeff=0.001 \
#     actor_rollout_ref.model.enable_gradient_checkpointing=True \
#     actor_rollout_ref.actor.fsdp_config.param_offload=False \
#     actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
#     actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
#     actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=15360 \
#     actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
#     actor_rollout_ref.rollout.name=vllm \
#     actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
#     actor_rollout_ref.rollout.n=8 \
#     actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
#     actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=15360 \
#     actor_rollout_ref.ref.fsdp_config.param_offload=True \
#     algorithm.kl_ctrl.kl_coef=0.001 \
#     custom_reward_function.path=$reward_fn_path \
#     trainer.critic_warmup=0 \
#     trainer.logger=['console','wandb'] \
#     trainer.project_name='simplerl_icl' \
#     trainer.experiment_name='qwen3_1.7b_math35_icl' \
#     trainer.val_before_train=True \
#     trainer.save_freq=10 \
#     trainer.test_freq=10 \
#     trainer.total_epochs=2