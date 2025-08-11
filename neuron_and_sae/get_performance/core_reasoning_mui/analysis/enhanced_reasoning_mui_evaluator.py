#!/usr/bin/env python3
"""
增强版 Reasoning MUI 评估器
专门设计用于反映模型在推理任务上的能力，包含更详细的分析指标

核心理念：
1. 高效性：用更少的神经元激活解决同样的问题 = 模型能力更强
2. 精确性：有效推理步骤中激活神经元的比例更高 = 推理更专注
3. 稳定性：在不同问题上保持一致的推理模式 = 泛化能力更强

Author: Assistant  
Date: 2025-08-05
"""

import argparse
import json
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import os
from collections import defaultdict, Counter
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from utils_neuron import MODEL_PATHS
import re
from datetime import datetime

def convert_numpy_types(obj):
    """将NumPy类型转换为Python原生类型以便JSON序列化"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_numpy_types(item) for item in obj)
    else:
        return obj

class EnhancedReasoningMUIEvaluator:
    """增强版推理MUI评估器"""
    
    def __init__(self, model_name, window_size=32, stride=16, 
                 neuron_threshold=0.01, effectiveness_threshold=0.1, 
                 top_k_neurons=500):
        self.model_name = model_name
        self.window_size = window_size
        self.stride = stride
        self.neuron_threshold = neuron_threshold
        self.effectiveness_threshold = effectiveness_threshold
        self.top_k_neurons = top_k_neurons
        
        # 加载模型
        self._load_model()
        
        # 扩展的推理任务集合
        self.reasoning_samples = {
            "GSM8K": [
                ("A bakery sold 23 cupcakes in the morning and 17 cupcakes in the afternoon. How many cupcakes did they sell in total?", "40", "arithmetic"),
                ("If a book costs $15 and I buy 3 books, how much money do I need?", "$45", "multiplication"),
                ("Sarah has 48 stickers. She wants to put them equally into 6 albums. How many stickers will be in each album?", "8", "division"),
                ("A parking lot has 8 rows of cars. Each row has 12 cars. How many cars are in the parking lot?", "96", "multiplication"),
                ("Tom bought 5 packs of gum. Each pack has 6 pieces. He gave away 8 pieces. How many pieces does he have left?", "22", "multi_step"),
            ],
            "MATH": [
                ("Solve for x: 2x + 5 = 11", "x = 3", "algebra"),
                ("What is the area of a rectangle with length 8 and width 5?", "40", "geometry"),
                ("If f(x) = 2x + 1, what is f(5)?", "11", "function"),
                ("What is 25% of 80?", "20", "percentage"),
                ("Solve: 3x - 7 = 2x + 4", "x = 11", "algebra"),
            ],
            "Logic": [
                ("If all cats are animals and Fluffy is a cat, what can we conclude about Fluffy?", "Fluffy is an animal", "deduction"),
                ("Complete the pattern: 2, 4, 8, 16, ?", "32", "pattern"),
                ("If it rains, then the ground gets wet. The ground is wet. Did it rain?", "We cannot conclude it rained", "logic"),
                ("Which number comes next: 1, 1, 2, 3, 5, 8, ?", "13", "sequence"),
                ("All birds can fly. Penguins are birds. Can penguins fly?", "No, this creates a contradiction", "reasoning"),
            ]
        }
        
        print(f"✅ 增强版推理MUI评估器初始化完成")
        print(f"模型: {model_name}")
        print(f"神经元阈值: {neuron_threshold}")
        print(f"有效性阈值: {effectiveness_threshold}")
    
    def _load_model(self):
        """加载模型 - 使用增强的数值稳定性配置"""
        print(f"===================Loading Model {self.model_name}=================")
        
        if self.model_name not in MODEL_PATHS:
            raise ValueError(f"模型 {self.model_name} 不在 MODEL_PATHS 中")
        
        model_path = MODEL_PATHS[self.model_name]
        if not os.path.exists(model_path):
            raise ValueError(f"模型路径不存在: {model_path}")
        
        # 清理GPU缓存
        torch.cuda.empty_cache()
        
        # 使用更安全的数据类型
        load_type = torch.bfloat16  # bfloat16比float16更稳定
        
        # 加载tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, 
            padding_side="left", 
            trust_remote_code=True
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token
        print("✅ Tokenizer加载成功")
        
        # 配置模型使用更安全的设置
        model_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        model_config.torch_dtype = load_type
        model_config.attn_implementation = "eager"  # 使用eager attention避免flash attention的数值问题
        print("✅ Config加载成功")
        
        # 加载模型
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, 
            torch_dtype=load_type,
            config=model_config,
            device_map="auto",
            trust_remote_code=True
        ).eval()
        
        # 设置安全的生成配置
        self.model.generation_config.use_cache = True
        self.model.generation_config.do_sample = False  # 使用贪心解码避免采样的数值问题
        
        # 确保所有参数都不需要梯度
        for param in self.model.parameters():
            param.requires_grad = False
        
        print("✅ 模型加载完成")
        
        # 获取模型配置
        self.num_layers = self.model.config.num_hidden_layers
        self.hidden_size = self.model.config.hidden_size
        
        # 安全地获取unembedding矩阵
        try:
            vocab_size = self.tokenizer.vocab_size
            if hasattr(self.model, 'lm_head') and self.model.lm_head is not None:
                # 使用bfloat16并进行数值范围检查
                unembedding_weight = self.model.lm_head.weight.data.T.to(load_type)
                
                # 检查数值稳定性
                if torch.isfinite(unembedding_weight).all():
                    self.unembedding = unembedding_weight[:, :vocab_size]
                    print("✅ Unembedding矩阵获取成功")
                else:
                    print("⚠️ Unembedding矩阵包含非有限值，将不使用")
                    self.unembedding = None
            else:
                print("⚠️ 模型没有lm_head，将不使用unembedding")
                self.unembedding = None
        except Exception as e:
            print(f"⚠️ 无法获取unembedding矩阵: {e}")
            self.unembedding = None
    
    def prepare_reasoning_text(self, question, answer):
        """准备推理文本"""
        if 'qwen' in self.model_name:
            messages = [{"role": "user", "content": question}]
            prompt_text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            full_text = prompt_text + answer
        else:
            full_text = f"Question: {question}\nAnswer: {answer}"
        
        return full_text
    
    def extract_activations_with_positions(self, text):
        """提取激活并记录位置信息 - 使用更安全的方法"""
        print(f"🔄 提取激活: {text[:50]}...")
        
        # 安全地分词
        try:
            inputs = self.tokenizer([text], return_tensors="pt", truncation=True, max_length=2048)
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
            input_ids = inputs["input_ids"]
            seq_length = input_ids.size(1)
            
            # 检查输入长度是否合理
            if seq_length < 5:
                print("⚠️ 输入序列过短")
                return None, None, None
            
            print(f"   序列长度: {seq_length}")
        except Exception as e:
            print(f"❌ 分词失败: {e}")
            return None, None, None
        
        # 安全地找到问题和答案的分界点
        question_end_tokens = ["?", "：", ":", "Answer", "答案"]
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0])
        
        question_end_pos = seq_length // 2  # 默认中点
        try:
            for i, token in enumerate(tokens):
                if any(end_marker in str(token) for end_marker in question_end_tokens):
                    question_end_pos = i + 1  # 问题结束位置
                    break
        except Exception as e:
            print(f"⚠️ 分界点查找失败，使用默认值: {e}")
        
        print(f"   问题结束位置: {question_end_pos}")
        
        # 设置更安全的激活收集 - 直接收集MLP输出而不是激活函数
        collected_activations = {n: [] for n in range(self.num_layers)}
        
        def create_safe_hook(layer_idx):
            def hook_fn(module, input, output):
                try:
                    # 获取输出并立即detach
                    if isinstance(output, tuple):
                        activation = output[0].detach()
                    else:
                        activation = output.detach()
                    
                    # 立即检查数值稳定性
                    if torch.isfinite(activation).all():
                        # 转换为bfloat16并移动到CPU释放GPU内存
                        safe_activation = activation.to(torch.bfloat16).cpu()
                        collected_activations[layer_idx].append(safe_activation)
                    else:
                        print(f"⚠️ 层{layer_idx}激活包含非有限值，跳过")
                        
                except Exception as e:
                    print(f"⚠️ 层{layer_idx}激活收集失败: {e}")
                    
            return hook_fn
        
        # 只监控部分关键层以减少内存占用和计算量
        sample_layers = list(range(0, self.num_layers, max(1, self.num_layers // 8)))
        hooks = []
        
        try:
            # 注册hooks到MLP输出而不是激活函数
            for layer_idx in sample_layers:
                if hasattr(self.model.model.layers[layer_idx], 'mlp'):
                    hook = self.model.model.layers[layer_idx].mlp.register_forward_hook(
                        create_safe_hook(layer_idx)
                    )
                    hooks.append(hook)
            
            print(f"   注册了 {len(hooks)} 个监控层")
            
            # 执行前向传播
            with torch.no_grad():
                try:
                    # 使用更保守的推理参数
                    outputs = self.model(**inputs)
                    print("   ✅ 前向传播完成")
                except Exception as e:
                    print(f"❌ 前向传播失败: {e}")
                    return None, None, None
            
        finally:
            # 确保清理hooks
            for hook in hooks:
                try:
                    hook.remove()
                except:
                    pass
        
        # 安全地处理收集的激活
        processed_activations = []
        valid_layers = 0
        
        for layer_idx in range(self.num_layers):
            if layer_idx in collected_activations and len(collected_activations[layer_idx]) > 0:
                try:
                    layer_activation = collected_activations[layer_idx][0].to("cuda")
                    
                    # 再次检查数值稳定性
                    if not torch.isfinite(layer_activation).all():
                        print(f"⚠️ 层{layer_idx}激活包含非有限值，进行修复")
                        
                        # 用零替换NaN和Inf
                        layer_activation = torch.where(
                            torch.isfinite(layer_activation),
                            layer_activation,
                            torch.zeros_like(layer_activation)
                        )
                    
                    # 数值范围钳制（bfloat16安全范围）
                    layer_activation = torch.clamp(layer_activation, -65504, 65504)
                    
                    processed_activations.append(layer_activation)
                    valid_layers += 1
                    
                except Exception as e:
                    print(f"⚠️ 层{layer_idx}激活处理失败: {e}")
                    # 添加零激活作为占位符
                    if len(processed_activations) < layer_idx + 1:
                        processed_activations.extend([None] * (layer_idx + 1 - len(processed_activations)))
                    processed_activations[layer_idx] = None
            else:
                # 添加None占位符
                if len(processed_activations) < layer_idx + 1:
                    processed_activations.extend([None] * (layer_idx + 1 - len(processed_activations)))
                processed_activations[layer_idx] = None
        
        if valid_layers == 0:
            print("❌ 没有有效的激活数据")
            return None, None, None
        
        # 构建位置信息
        position_info = {
            "total_length": seq_length,
            "question_end_pos": question_end_pos,
            "answer_start_pos": question_end_pos,
            "answer_length": max(1, seq_length - question_end_pos),
            "tokens": tokens,
            "valid_layers": valid_layers,
            "sample_layers": sample_layers
        }
        
        print(f"   ✅ 激活提取成功，有效层数: {valid_layers}, 答案长度: {position_info['answer_length']}")
        return processed_activations, input_ids[0], position_info
    
    def compute_enhanced_neuron_scores(self, activations, input_ids, position_info):
        """计算增强的神经元分数 - 增强数值安全性"""
        if activations is None or not activations:
            return {}
        
        scores = defaultdict(lambda: defaultdict(dict))
        valid_activations = [act for act in activations if act is not None]
        
        if not valid_activations:
            print("⚠️ 没有有效的激活数据")
            return {}
        
        # 获取基本信息
        first_valid_activation = valid_activations[0]
        batch_size = first_valid_activation.shape[0]
        seq_length = first_valid_activation.shape[1]
        
        # 分析不同区域
        question_region = (0, position_info["question_end_pos"])
        answer_region = (position_info["answer_start_pos"], seq_length)
        
        print(f"   计算增强神经元分数:")
        print(f"     问题区域: {question_region}")
        print(f"     答案区域: {answer_region}")
        print(f"     有效激活层数: {len(valid_activations)}")
        
        # 使用采样层
        sample_layers = position_info.get("sample_layers", list(range(0, len(activations), max(1, len(activations) // 8))))
        
        for layer_idx in sample_layers:
            if layer_idx >= len(activations) or activations[layer_idx] is None:
                continue
                
            layer_activation = activations[layer_idx]  # [batch_size, seq_length, hidden_size]
            
            # 验证层激活的有效性
            if not self._validate_layer_activation(layer_activation, layer_idx):
                continue
            
            # 分别处理问题和答案区域
            for region_name, (start_pos, end_pos) in [("question", question_region), ("answer", answer_region)]:
                if start_pos >= seq_length or end_pos <= start_pos:
                    continue
                
                region_scores = []
                valid_end_pos = min(end_pos, seq_length, len(input_ids))
                
                # 采样位置以减少计算量
                positions = list(range(max(0, start_pos), valid_end_pos))
                sample_positions = positions[::max(1, len(positions) // 10)]  # 最多采样10个位置
                if valid_end_pos - 1 not in sample_positions and valid_end_pos - 1 < seq_length:
                    sample_positions.append(valid_end_pos - 1)
                
                for pos in sample_positions:
                    try:
                        pos_activation = layer_activation[0, pos, :]  # [hidden_size]
                        
                        # 数值安全检查
                        if not torch.isfinite(pos_activation).all():
                            print(f"⚠️ 位置{pos}激活包含非有限值，跳过")
                            continue
                        
                        # 计算激活强度统计
                        activation_magnitude = torch.norm(pos_activation).item()
                        if not np.isfinite(activation_magnitude):
                            continue
                        
                        activation_sparsity = (torch.abs(pos_activation) > self.neuron_threshold).float().mean().item()
                        if not np.isfinite(activation_sparsity):
                            continue
                        
                        # 采样神经元（减少计算量）
                        hidden_size = pos_activation.size(0)
                        step_size = max(1, hidden_size // 50)  # 最多采样50个神经元
                        pos_neuron_scores = []
                        
                        for neuron_idx in range(0, hidden_size, step_size):
                            try:
                                activate_score = pos_activation[neuron_idx].item()
                                
                                # 检查激活分数的有效性
                                if not (np.isfinite(activate_score) and abs(activate_score) < 1e6):
                                    continue
                                
                                # 计算logit贡献
                                logit_contrib = activate_score  # 默认值
                                if (self.unembedding is not None and 
                                    pos < len(input_ids) and 
                                    abs(activate_score) > self.neuron_threshold):
                                    
                                    try:
                                        token_id = input_ids[pos].item()
                                        if (0 <= token_id < self.unembedding.size(1) and 
                                            neuron_idx < self.unembedding.size(0)):
                                            
                                            # 安全的矩阵乘法
                                            unembedding_val = self.unembedding[neuron_idx, token_id].item()
                                            if np.isfinite(unembedding_val):
                                                logit_contrib = activate_score * unembedding_val
                                                
                                                # 再次检查结果
                                                if not (np.isfinite(logit_contrib) and abs(logit_contrib) < 1e6):
                                                    logit_contrib = activate_score
                                        
                                    except Exception as e:
                                        pass  # 保持默认值
                                
                                # 最终数值安全检查
                                if (np.isfinite(activate_score) and np.isfinite(logit_contrib) and
                                    abs(activate_score) < 1e3 and abs(logit_contrib) < 1e3):
                                    
                                    pos_neuron_scores.append({
                                        'activate_score': float(activate_score),
                                        'logit_score': float(logit_contrib),
                                        'neuron_idx': neuron_idx,
                                        'position': pos
                                    })
                                    
                                    scores[layer_idx][region_name][(pos, neuron_idx)] = {
                                        'activate_score': float(activate_score),
                                        'logit_score': float(logit_contrib),
                                        'region': region_name,
                                        'position_in_region': pos - start_pos
                                    }
                                    
                            except Exception as e:
                                continue  # 跳过有问题的神经元
                        
                        # 记录位置级别的统计
                        if pos_neuron_scores:
                            try:
                                active_scores = [s['activate_score'] for s in pos_neuron_scores]
                                region_scores.append({
                                    'position': pos,
                                    'activation_magnitude': float(activation_magnitude),
                                    'activation_sparsity': float(activation_sparsity),
                                    'num_active_neurons': len([s for s in active_scores if abs(s) > self.neuron_threshold]),
                                    'mean_activation': float(np.mean(active_scores)),
                                    'max_activation': float(np.max([abs(s) for s in active_scores]))
                                })
                            except Exception as e:
                                print(f"⚠️ 位置{pos}统计计算失败: {e}")
                                continue
                                
                    except Exception as e:
                        print(f"⚠️ 位置{pos}处理失败: {e}")
                        continue
                
                # 存储区域统计
                if region_scores:
                    try:
                        scores[layer_idx][f"{region_name}_stats"] = {
                            'mean_magnitude': float(np.mean([s['activation_magnitude'] for s in region_scores])),
                            'mean_sparsity': float(np.mean([s['activation_sparsity'] for s in region_scores])),
                            'total_active_neurons': int(sum([s['num_active_neurons'] for s in region_scores])),
                            'position_count': len(region_scores)
                        }
                    except Exception as e:
                        print(f"⚠️ 区域{region_name}统计失败: {e}")
        
        # 计算总体统计
        total_scores = 0
        for layer_data in scores.values():
            for region_name in ['question', 'answer']:
                if region_name in layer_data and isinstance(layer_data[region_name], dict):
                    total_scores += len(layer_data[region_name])
        
        print(f"   ✅ 计算了 {total_scores} 个神经元分数")
        return scores
    
    def _validate_layer_activation(self, activation, layer_idx):
        """验证层激活的有效性"""
        try:
            if activation is None:
                return False
                
            if not isinstance(activation, torch.Tensor):
                return False
                
            if activation.numel() == 0:
                return False
                
            if not torch.isfinite(activation).any():
                print(f"⚠️ 层{layer_idx}激活全为非有限值")
                return False
                
            if torch.abs(activation).max() > 1e6:
                print(f"⚠️ 层{layer_idx}激活值过大")
                return False
                
            return True
            
        except Exception as e:
            print(f"⚠️ 层{layer_idx}激活验证失败: {e}")
            return False
    
    def analyze_reasoning_pattern(self, neuron_scores, position_info, question_type="unknown"):
        """分析推理模式"""
        if not neuron_scores:
            return {}
        
        # 统计各区域的激活情况
        question_neurons = 0
        answer_neurons = 0
        question_layers = set()
        answer_layers = set()
        
        layer_activation_pattern = []
        
        for layer_idx, layer_data in neuron_scores.items():
            if isinstance(layer_data, dict):
                # 统计该层的激活
                q_count = len(layer_data.get('question', {}))
                a_count = len(layer_data.get('answer', {}))
                
                question_neurons += q_count
                answer_neurons += a_count
                
                if q_count > 0:
                    question_layers.add(layer_idx)
                if a_count > 0:
                    answer_layers.add(layer_idx)
                
                layer_activation_pattern.append({
                    'layer': layer_idx,
                    'question_neurons': q_count,
                    'answer_neurons': a_count,
                    'total_neurons': q_count + a_count,
                    'answer_ratio': a_count / (q_count + a_count) if (q_count + a_count) > 0 else 0
                })
        
        # 计算推理效率指标
        total_neurons = question_neurons + answer_neurons
        answer_focus_ratio = answer_neurons / total_neurons if total_neurons > 0 else 0
        
        # 计算激活分布
        activation_distribution = {
            'total_active_neurons': total_neurons,
            'question_neurons': question_neurons,
            'answer_neurons': answer_neurons,
            'answer_focus_ratio': answer_focus_ratio,  # 答案区域神经元占比（越高越好）
            'question_layers': len(question_layers),
            'answer_layers': len(answer_layers),
            'layer_overlap': len(question_layers & answer_layers),
            'layer_specialization': len(answer_layers - question_layers) / max(1, len(answer_layers))  # 答案专用层比例
        }
        
        # 计算推理效率
        answer_length = position_info.get('answer_length', 1)
        activation_density = total_neurons / max(1, position_info.get('total_length', 1))  # 激活密度
        reasoning_efficiency = {
            'neurons_per_answer_token': answer_neurons / max(1, answer_length),  # 每个答案token的神经元数（越少越好）
            'total_neurons_per_answer_token': total_neurons / max(1, answer_length),
            'activation_density': activation_density,  # 激活密度
            'reasoning_focus': answer_focus_ratio * (1 / max(0.1, activation_density))  # 综合推理专注度
        }
        
        # 分析激活强度模式
        intensity_stats = self._analyze_activation_intensity(neuron_scores)
        
        # 推理类型特异性分析
        type_analysis = self._analyze_by_question_type(neuron_scores, question_type, answer_length)
        
        return {
            'activation_distribution': activation_distribution,
            'reasoning_efficiency': reasoning_efficiency,
            'intensity_stats': intensity_stats,
            'type_analysis': type_analysis,
            'layer_pattern': layer_activation_pattern,
            'position_info': position_info
        }
    
    def _analyze_activation_intensity(self, neuron_scores):
        """分析激活强度模式"""
        all_activations = []
        question_activations = []
        answer_activations = []
        
        for layer_data in neuron_scores.values():
            if isinstance(layer_data, dict):
                for region in ['question', 'answer']:
                    if region in layer_data:
                        for neuron_data in layer_data[region].values():
                            activation = abs(neuron_data['activate_score'])
                            all_activations.append(activation)
                            if region == 'question':
                                question_activations.append(activation)
                            else:
                                answer_activations.append(activation)
        
        def compute_stats(activations):
            if not activations:
                return {'mean': 0, 'std': 0, 'max': 0, 'percentile_95': 0}
            arr = np.array(activations)
            return {
                'mean': np.mean(arr),
                'std': np.std(arr),
                'max': np.max(arr),
                'percentile_95': np.percentile(arr, 95),
                'above_threshold_ratio': np.mean(arr > self.neuron_threshold)
            }
        
        return {
            'overall': compute_stats(all_activations),
            'question_region': compute_stats(question_activations),
            'answer_region': compute_stats(answer_activations),
            'answer_vs_question_intensity': (
                np.mean(answer_activations) / max(0.001, np.mean(question_activations))
                if question_activations and answer_activations else 1.0
            )
        }
    
    def _analyze_by_question_type(self, neuron_scores, question_type, answer_length):
        """根据问题类型分析激活模式"""
        # 不同类型的预期模式
        type_expectations = {
            'arithmetic': {'expected_answer_focus': 0.7, 'expected_efficiency': 'high'},
            'algebra': {'expected_answer_focus': 0.6, 'expected_efficiency': 'medium'},
            'geometry': {'expected_answer_focus': 0.5, 'expected_efficiency': 'medium'},
            'logic': {'expected_answer_focus': 0.4, 'expected_efficiency': 'low'},
            'multi_step': {'expected_answer_focus': 0.8, 'expected_efficiency': 'low'},
            'unknown': {'expected_answer_focus': 0.5, 'expected_efficiency': 'medium'}
        }
        
        expectation = type_expectations.get(question_type, type_expectations['unknown'])
        
        # 计算实际指标
        total_neurons = sum(
            len(layer_data.get('question', {})) + len(layer_data.get('answer', {}))
            for layer_data in neuron_scores.values()
            if isinstance(layer_data, dict)
        )
        
        answer_neurons = sum(
            len(layer_data.get('answer', {}))
            for layer_data in neuron_scores.values()
            if isinstance(layer_data, dict)
        )
        
        actual_answer_focus = answer_neurons / max(1, total_neurons)
        
        return {
            'question_type': question_type,
            'expected_answer_focus': expectation['expected_answer_focus'],
            'actual_answer_focus': actual_answer_focus,
            'focus_alignment': 1 - abs(actual_answer_focus - expectation['expected_answer_focus']),
            'efficiency_expectation': expectation['expected_efficiency'],
            'neurons_per_token': total_neurons / max(1, answer_length)
        }
    
    def compute_enhanced_rmui_score(self, analysis_result):
        """计算增强的R-MUI分数"""
        if not analysis_result:
            return 0.0, {}
        
        # 提取核心指标
        activation_dist = analysis_result.get('activation_distribution', {})
        efficiency = analysis_result.get('reasoning_efficiency', {})
        intensity = analysis_result.get('intensity_stats', {})
        type_analysis = analysis_result.get('type_analysis', {})
        
        # 1. 效率分数 (0-1，越高越好)
        # 基于"用更少神经元解决问题"的原则
        neurons_per_token = efficiency.get('neurons_per_answer_token', 1000)
        efficiency_score = 1 / (1 + neurons_per_token / 100)  # 归一化，100个神经元/token为基准
        
        # 2. 专注度分数 (0-1，越高越好)  
        # 基于"答案区域激活比例更高"的原则
        answer_focus = activation_dist.get('answer_focus_ratio', 0.5)
        focus_score = answer_focus
        
        # 3. 激活质量分数 (0-1，越高越好)
        # 基于激活强度和分布
        intensity_ratio = intensity.get('answer_vs_question_intensity', 1.0)
        intensity_score = min(1.0, intensity_ratio / 2.0)  # 答案区域激活强度是问题区域2倍时达到满分
        
        # 4. 类型适应性分数 (0-1，越高越好)
        focus_alignment = type_analysis.get('focus_alignment', 0.5)
        
        # 5. 层分化分数 (0-1，越高越好)
        # 有专门处理答案的层是好事
        layer_specialization = activation_dist.get('layer_specialization', 0)
        
        # 综合计算R-MUI分数
        weights = {
            'efficiency': 0.3,      # 效率最重要
            'focus': 0.25,          # 专注度第二重要  
            'intensity': 0.2,       # 激活强度
            'adaptation': 0.15,     # 类型适应
            'specialization': 0.1   # 层分化
        }
        
        component_scores = {
            'efficiency_score': efficiency_score,
            'focus_score': focus_score,
            'intensity_score': intensity_score,
            'adaptation_score': focus_alignment,
            'specialization_score': layer_specialization
        }
        
        # 加权求和
        rmui_score = (
            weights['efficiency'] * efficiency_score +
            weights['focus'] * focus_score +
            weights['intensity'] * intensity_score +
            weights['adaptation'] * focus_alignment +
            weights['specialization'] * layer_specialization
        )
        
        # 额外奖励：在低激活神经元数量下达到高专注度
        efficiency_bonus = 0
        if neurons_per_token < 50 and answer_focus > 0.7:
            efficiency_bonus = 0.1
        
        final_rmui = min(1.0, rmui_score + efficiency_bonus)
        
        detailed_scores = {
            **component_scores,
            'rmui_base_score': rmui_score,
            'efficiency_bonus': efficiency_bonus,
            'final_rmui_score': final_rmui,
            'weights': weights,
            'key_metrics': {
                'neurons_per_answer_token': neurons_per_token,
                'answer_focus_ratio': answer_focus,
                'intensity_ratio': intensity_ratio,
                'total_active_neurons': activation_dist.get('total_active_neurons', 0)
            }
        }
        
        return final_rmui, detailed_scores
    
    def evaluate_reasoning_task(self, task_name, num_samples=None):
        """评估推理任务"""
        if task_name not in self.reasoning_samples:
            return {"error": f"未知任务: {task_name}"}
        
        samples = self.reasoning_samples[task_name]
        if num_samples:
            samples = samples[:num_samples]
        
        print(f"\n🎯 评估任务: {task_name}")
        print(f"样本数: {len(samples)}")
        
        task_results = []
        success_count = 0
        
        for i, (question, answer, q_type) in enumerate(samples):
            print(f"\n--- 样本 {i+1}/{len(samples)} ---")
            print(f"问题: {question[:80]}...")
            print(f"答案: {answer}")
            print(f"类型: {q_type}")
            
            try:
                # 1. 准备文本
                full_text = self.prepare_reasoning_text(question, answer)
                
                # 2. 提取增强激活
                activations, input_ids, position_info = self.extract_activations_with_positions(full_text)
                
                if activations is None:
                    print("   ⚠️ 激活提取失败，跳过")
                    continue
                
                # 3. 计算增强神经元分数
                neuron_scores = self.compute_enhanced_neuron_scores(activations, input_ids, position_info)
                
                # 4. 分析推理模式
                analysis_result = self.analyze_reasoning_pattern(neuron_scores, position_info, q_type)
                
                # 5. 计算增强R-MUI分数
                rmui_score, detailed_scores = self.compute_enhanced_rmui_score(analysis_result)
                
                sample_result = {
                    "sample_id": i,
                    "question": question,
                    "answer": answer,
                    "question_type": q_type,
                    "rmui_score": rmui_score,
                    "detailed_scores": detailed_scores,
                    "reasoning_analysis": analysis_result,
                    "position_info": position_info,
                    "thresholds": {
                        "neuron_threshold": self.neuron_threshold,
                        "effectiveness_threshold": self.effectiveness_threshold
                    },
                    "status": "success"
                }
                
                task_results.append(sample_result)
                success_count += 1
                
                # 打印关键指标
                key_metrics = detailed_scores.get('key_metrics', {})
                print(f"   ✅ R-MUI分数: {rmui_score:.4f}")
                print(f"      效率分数: {detailed_scores.get('efficiency_score', 0):.3f}")
                print(f"      专注度分数: {detailed_scores.get('focus_score', 0):.3f}")
                print(f"      神经元/token: {key_metrics.get('neurons_per_answer_token', 0):.1f}")
                print(f"      答案专注度: {key_metrics.get('answer_focus_ratio', 0):.2%}")
                print(f"      总激活神经元: {key_metrics.get('total_active_neurons', 0)}")
                
            except Exception as e:
                print(f"   ❌ 样本处理失败: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        # 汇总结果
        if success_count == 0:
            return {"error": "所有样本都处理失败"}
        
        # 计算任务级统计
        rmui_scores = [r["rmui_score"] for r in task_results]
        efficiency_scores = [r["detailed_scores"]["efficiency_score"] for r in task_results]
        focus_scores = [r["detailed_scores"]["focus_score"] for r in task_results]
        
        neurons_per_token_list = [
            r["detailed_scores"]["key_metrics"]["neurons_per_answer_token"] 
            for r in task_results
        ]
        
        task_summary = {
            "task_name": task_name,
            "total_samples": len(samples),
            "successful_samples": success_count,
            "success_rate": success_count / len(samples),
            
            # 核心指标
            "avg_rmui_score": np.mean(rmui_scores),
            "std_rmui_score": np.std(rmui_scores),
            "min_rmui_score": np.min(rmui_scores),
            "max_rmui_score": np.max(rmui_scores),
            
            # 分解指标
            "avg_efficiency_score": np.mean(efficiency_scores),
            "avg_focus_score": np.mean(focus_scores),
            "avg_neurons_per_token": np.mean(neurons_per_token_list),
            "median_neurons_per_token": np.median(neurons_per_token_list),
            
            # 能力指标
            "reasoning_capability": {
                "efficiency_level": "high" if np.mean(neurons_per_token_list) < 50 else "medium" if np.mean(neurons_per_token_list) < 100 else "low",
                "focus_level": "high" if np.mean(focus_scores) > 0.7 else "medium" if np.mean(focus_scores) > 0.5 else "low",
                "consistency": "high" if np.std(rmui_scores) < 0.1 else "medium" if np.std(rmui_scores) < 0.2 else "low"
            },
            
            "sample_results": task_results,
            "model": self.model_name,
            "evaluation_timestamp": datetime.now().isoformat()
        }
        
        return task_summary
    
    def evaluate_multiple_tasks(self, tasks=None, num_samples_per_task=None):
        """评估多个任务"""
        if tasks is None:
            tasks = ["GSM8K", "MATH", "Logic"]
        
        print(f"🚀 开始增强版多任务推理能力评估...")
        print(f"任务列表: {tasks}")
        print(f"每个任务样本数: {num_samples_per_task or 'all'}")
        
        all_results = {}
        
        for task in tasks:
            print(f"\n{'='*80}")
            try:
                task_result = self.evaluate_reasoning_task(task, num_samples_per_task)
                all_results[task] = task_result
                
                if "error" not in task_result:
                    print(f"📊 {task} 任务汇总:")
                    print(f"   平均R-MUI分数: {task_result['avg_rmui_score']:.4f}")
                    print(f"   平均效率分数: {task_result['avg_efficiency_score']:.4f}")
                    print(f"   平均专注度分数: {task_result['avg_focus_score']:.4f}")
                    print(f"   神经元效率: {task_result['avg_neurons_per_token']:.1f} neurons/token")
                    print(f"   推理能力: 效率-{task_result['reasoning_capability']['efficiency_level']}, 专注-{task_result['reasoning_capability']['focus_level']}, 一致性-{task_result['reasoning_capability']['consistency']}")
                    print(f"   成功样本: {task_result['successful_samples']}/{task_result['total_samples']}")
                else:
                    print(f"❌ {task} 任务失败: {task_result['error']}")
                    
            except Exception as e:
                print(f"❌ 任务 {task} 评估出错: {e}")
                all_results[task] = {"error": str(e)}
        
        # 计算跨任务综合统计
        successful_tasks = [r for r in all_results.values() if "error" not in r]
        
        if successful_tasks:
            # 综合能力评估
            overall_rmui = np.mean([r["avg_rmui_score"] for r in successful_tasks])
            overall_efficiency = np.mean([r["avg_efficiency_score"] for r in successful_tasks])
            overall_focus = np.mean([r["avg_focus_score"] for r in successful_tasks])
            overall_neurons_per_token = np.mean([r["avg_neurons_per_token"] for r in successful_tasks])
            
            # 跨任务一致性
            task_rmui_scores = [r["avg_rmui_score"] for r in successful_tasks]
            cross_task_consistency = 1 - np.std(task_rmui_scores) / max(0.001, np.mean(task_rmui_scores))
            
            # 任务类型分析
            task_type_performance = {}
            for task_name, result in all_results.items():
                if "error" not in result:
                    task_type_performance[task_name] = {
                        "rmui_score": result["avg_rmui_score"],
                        "efficiency": result["reasoning_capability"]["efficiency_level"],
                        "focus": result["reasoning_capability"]["focus_level"],
                        "sample_count": result["successful_samples"]
                    }
            
            # 模型推理能力等级评定
            def rate_capability(score):
                if score >= 0.8:
                    return "excellent"
                elif score >= 0.6:
                    return "good"
                elif score >= 0.4:
                    return "average"
                else:
                    return "poor"
            
            summary = {
                "overall_metrics": {
                    "avg_rmui_score": overall_rmui,
                    "avg_efficiency_score": overall_efficiency,
                    "avg_focus_score": overall_focus,
                    "avg_neurons_per_token": overall_neurons_per_token,
                    "cross_task_consistency": cross_task_consistency,
                    "overall_success_rate": np.mean([r["success_rate"] for r in successful_tasks])
                },
                
                "reasoning_capability_assessment": {
                    "overall_rating": rate_capability(overall_rmui),
                    "efficiency_rating": rate_capability(overall_efficiency),
                    "focus_rating": rate_capability(overall_focus),
                    "consistency_rating": rate_capability(cross_task_consistency),
                    "neuron_efficiency": "high" if overall_neurons_per_token < 50 else "medium" if overall_neurons_per_token < 100 else "low"
                },
                
                "task_type_performance": task_type_performance,
                "successful_tasks": len(successful_tasks),
                "total_tasks": len(tasks),
                "task_results": all_results,
                
                "evaluation_info": {
                    "model": self.model_name,
                    "implementation": "enhanced_reasoning_mui",
                    "neuron_threshold": self.neuron_threshold,
                    "effectiveness_threshold": self.effectiveness_threshold,
                    "evaluation_timestamp": datetime.now().isoformat(),
                    "version": "1.0"
                }
            }
        else:
            summary = {
                "error": "所有任务都失败",
                "task_results": all_results
            }
        
        return summary

def safe_test_enhanced_reasoning_mui():
    """安全测试增强版推理MUI评估器"""
    print("🧪 安全测试增强版推理MUI评估器...")
    
    # 使用较小的数学模型进行测试
    test_models = ["qwen2.5-math-1.5b"]  # 从小模型开始测试
    
    for model_name in test_models:
        print(f"\n🔍 测试模型: {model_name}")
        
        try:
            # 创建评估器
            evaluator = EnhancedReasoningMUIEvaluator(
                model_name=model_name,
                neuron_threshold=0.01,
                effectiveness_threshold=0.1,
                top_k_neurons=100  # 减少神经元数量
            )
            
            # 测试单个简单样本
            simple_question = "What is 5 + 3?"
            simple_answer = "8"
            
            print(f"📝 测试问题: {simple_question}")
            
            # 1. 准备文本
            full_text = evaluator.prepare_reasoning_text(simple_question, simple_answer)
            print(f"✅ 文本准备完成: {len(full_text)} 字符")
            
            # 2. 提取激活
            activations, input_ids, position_info = evaluator.extract_activations_with_positions(full_text)
            
            if activations is None:
                print("❌ 激活提取失败")
                continue
            
            print("✅ 激活提取成功")
            
            # 3. 计算神经元分数
            neuron_scores = evaluator.compute_enhanced_neuron_scores(activations, input_ids, position_info)
            
            if not neuron_scores:
                print("❌ 神经元分数计算失败")
                continue
                
            print("✅ 神经元分数计算成功")
            
            # 4. 分析推理模式
            analysis_result = evaluator.analyze_reasoning_pattern(neuron_scores, position_info, "arithmetic")
            
            if not analysis_result:
                print("❌ 推理模式分析失败")
                continue
                
            print("✅ 推理模式分析成功")
            
            # 5. 计算MUI分数
            rmui_score, detailed_scores = evaluator.compute_enhanced_rmui_score(analysis_result)
            
            print(f"✅ R-MUI分数计算成功: {rmui_score:.4f}")
            print(f"   效率分数: {detailed_scores.get('efficiency_score', 0):.3f}")
            print(f"   专注度分数: {detailed_scores.get('focus_score', 0):.3f}")
            
            key_metrics = detailed_scores.get('key_metrics', {})
            print(f"   神经元/token: {key_metrics.get('neurons_per_answer_token', 0):.1f}")
            print(f"   答案专注度: {key_metrics.get('answer_focus_ratio', 0):.2%}")
            
            print(f"🎉 模型 {model_name} 测试成功!")
            
            # 清理资源
            del evaluator
            torch.cuda.empty_cache()
            
            return True
            
        except Exception as e:
            print(f"❌ 模型 {model_name} 测试失败: {e}")
            import traceback
            traceback.print_exc()
            
            # 尝试清理资源
            try:
                if 'evaluator' in locals():
                    del evaluator
                torch.cuda.empty_cache()
            except:
                pass
            
            continue
    
    print("❌ 所有模型测试都失败")
    return False

def main():
    parser = argparse.ArgumentParser(description='Enhanced Reasoning MUI Evaluation')
    parser.add_argument('--model', type=str, default='qwen2.5-math-1.5b', help='Model name')
    parser.add_argument('--tasks', type=str, nargs='+', default=['GSM8K'], 
                       help='Tasks to evaluate')
    parser.add_argument('--num_samples', type=int, default=2, help='Number of samples per task')
    parser.add_argument('--neuron_threshold', type=float, default=0.01, help='Neuron activation threshold')
    parser.add_argument('--effectiveness_threshold', type=float, default=0.1, help='Effectiveness threshold')
    parser.add_argument('--output', type=str, default='enhanced_rmui_results.json', help='Output file')
    parser.add_argument('--test_only', action='store_true', help='Run safety test only')
    
    args = parser.parse_args()
    
    # 如果只是测试模式
    if args.test_only:
        success = safe_test_enhanced_reasoning_mui()
        if success:
            print("✅ 安全测试通过，可以进行完整评估")
        else:
            print("❌ 安全测试失败，请检查配置")
        return
    
    try:
        # 创建增强评估器
        evaluator = EnhancedReasoningMUIEvaluator(
            model_name=args.model,
            neuron_threshold=args.neuron_threshold,
            effectiveness_threshold=args.effectiveness_threshold,
            top_k_neurons=500
        )
        
        # 执行评估
        results = evaluator.evaluate_multiple_tasks(
            tasks=args.tasks,
            num_samples_per_task=args.num_samples
        )
        
        # 转换NumPy类型
        results = convert_numpy_types(results)
        
        # 保存结果
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        # 打印详细摘要
        if "error" not in results:
            print(f"\n{'='*80}")
            print(f"🎉 增强版推理MUI评估完成!")
            print(f"{'='*80}")
            
            overall = results["overall_metrics"]
            capability = results["reasoning_capability_assessment"]
            
            print(f"\n📊 总体指标:")
            print(f"   R-MUI分数: {overall['avg_rmui_score']:.4f}")
            print(f"   效率分数: {overall['avg_efficiency_score']:.4f}")
            print(f"   专注度分数: {overall['avg_focus_score']:.4f}")
            print(f"   神经元效率: {overall['avg_neurons_per_token']:.1f} neurons/token")
            print(f"   跨任务一致性: {overall['cross_task_consistency']:.4f}")
            
            print(f"\n🏆 推理能力评级:")
            print(f"   总体能力: {capability['overall_rating'].upper()}")
            print(f"   效率等级: {capability['efficiency_rating'].upper()}")
            print(f"   专注等级: {capability['focus_rating'].upper()}")
            print(f"   一致性等级: {capability['consistency_rating'].upper()}")
            print(f"   神经元效率: {capability['neuron_efficiency'].upper()}")
            
            print(f"\n📋 任务表现:")
            for task_name, perf in results["task_type_performance"].items():
                print(f"   {task_name}: R-MUI={perf['rmui_score']:.3f}, 效率={perf['efficiency']}, 专注={perf['focus']}, 样本={perf['sample_count']}")
            
            print(f"\n💾 详细结果已保存到: {args.output}")
            
            # 给出推理能力总结
            print(f"\n💡 模型推理能力总结:")
            if capability['overall_rating'] == 'excellent':
                print(f"   🌟 该模型具有卓越的推理能力，能够高效、专注地解决各类推理问题")
            elif capability['overall_rating'] == 'good':
                print(f"   ✅ 该模型具有良好的推理能力，在大多数推理任务上表现优秀")
            elif capability['overall_rating'] == 'average':
                print(f"   ⚠️ 该模型的推理能力中等，有改进空间")
            else:
                print(f"   ❌ 该模型的推理能力较弱，需要进一步优化")
                
            if overall['avg_neurons_per_token'] < 50:
                print(f"   ⚡ 模型表现出高神经元效率，能用较少的激活完成推理")
            else:
                print(f"   🔋 模型的神经元效率有待提升，推理过程激活了较多神经元")
        else:
            print(f"❌ 评估出错: {results['error']}")
            
    except Exception as e:
        print(f"❌ 评估过程出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
