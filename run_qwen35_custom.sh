#!/bin/bash

# Qwen3.5 自定义模型评测脚本

# 设置环境变量（请根据您的实际配置修改）
export QWEN_API_BASE="http://localhost:8000/v1"
export QWEN_API_KEY=""
export QWEN_MODEL_PATH=""

# 运行评测（英文版本）
python eval_screenspot_pro.py \
    --model_type qwen35_custom \
    --screenspot_imgs /path/to/screenspot/images \
    --screenspot_test /path/to/screenspot/test \
    --task all \
    --inst_style all \
    --language en \
    --gt_type all \
    --log_path ./results/qwen35_custom_en.json
