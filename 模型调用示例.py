import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from transformers import AutoTokenizer, AutoProcessor
from transformers import Qwen2_5_VLForConditionalGeneration,AutoModelForVision2Seq
from qwen_vl_utils import process_vision_info
import re
import json
from peft import LoraConfig, TaskType, get_peft_model, PeftModel
import os
import csv

# ======================
# 加载模型和处理器
# ======================
model_name_ori = "/HTC/rws/Qwen/Qwen3-VL-32B-Instruct"  # 原始模型
# 加载分词器，不参与神经网络计算
tokenizer = AutoTokenizer.from_pretrained(model_name_ori, use_fast=False, trust_remote_code=True)
# 统一处理模型的所有输入（文本、图片、视频），最后转换成模型能接受的 Tensor。这个在多模态里比AutoTokenizer更重要
processor = AutoProcessor.from_pretrained(model_name_ori)
# 1.根据config加载模型架构   2.从model-00001-of-00015.safetensors等文件这里加载预训练权重
# 其内部大致就是：
# ① 读取 config.json
# config = AutoConfig.from_pretrained(model_name)
# ② 创建空模型（随机参数）
# model = Qwen3VLForConditionalGeneration(config)
# ③ 读取 model.safetensors
# weights = load_file("model.safetensors")
# ④ 把权重填进去
# model.load_state_dict(weights)
model_ori = AutoModelForVision2Seq.from_pretrained(model_name_ori,
                                                             torch_dtype=torch.bfloat16,
                                                             device_map="auto",  # 自动分配到 GPU（更高效）
                                                             trust_remote_code=True)