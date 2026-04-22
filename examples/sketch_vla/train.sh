#!/bin/bash

# ========== 必需参数 ==========
config_yaml=/home/zhaoxiangyu/starVLA/examples/sketch_vla/sketchvla.yaml  # 训练配置文件（必需）

# ========== 可选覆盖参数（命令行优先级高于 YAML 文件中的值）==========
# Framework_name=QwenOFT
# base_vlm=playground/Pretrained_models/Qwen2.5-VL-3B-Instruct
# data_root=playground/Datasets/MY_DATA_ROOT
# data_mix=my_dataset
# run_root_dir=./results/Checkpoints
# run_id=my_robot_experiment

# 创建输出目录
# output_dir=${run_root_dir}/${run_id}
# mkdir -p ${output_dir}
# cp $0 ${output_dir}/

# 启动训练
# --config_yaml 是唯一必需的参数，其余 --xxx 参数都是可选的命令行覆盖
# 如果你已经在 YAML 文件中配置好了所有参数，可以省略下面的覆盖参数
accelerate launch \
  --config_file starVLA/config/deepseeds/deepspeed_zero3.yaml \
  --num_processes 2 \
  starVLA/training/train_starvla.py \
  --config_yaml ${config_yaml} \
#   --framework.name ${Framework_name} \
#   --framework.qwenvl.base_vlm ${base_vlm} \
#   --datasets.vla_data.data_root_dir ${data_root} \
#   --datasets.vla_data.data_mix ${data_mix} \
#   --datasets.vla_data.per_device_batch_size 4 \
#   --trainer.max_train_steps 100000 \
#   --trainer.save_interval 10000 \
#   --run_root_dir ${run_root_dir} \
#   --run_id ${run_id}