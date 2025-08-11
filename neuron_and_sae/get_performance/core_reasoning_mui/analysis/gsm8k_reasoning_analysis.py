#!/usr/bin/env python3
"""
GSM8K Reasoning MUI 数据集分析器
专门分析同一个模型在GSM8K数据集不同问题上的reasoning MUI差异

功能：
1. 加载GSM8K数据集样本
2. 使用qwen2.5-7b模型进行推理MUI评估
3. 分析不同类型数学问题的MUI模式差异
4. 生成详细的分析报告
"""

import json
import os
import re
import time
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict

from enhanced_reasoning_mui_evaluator import EnhancedReasoningMUIEvaluator, convert_numpy_types


class GSM8KReasoningMUIAnalyzer:
    """GSM8K数据集推理MUI分析器"""
    
    def __init__(self, model_name: str = "qwen2.5-7b"):
        self.model_name = model_name
        self.evaluator = None
        
        # GSM8K样本数据 - 不同类型的数学问题
        self.gsm8k_samples = [
            # 基础算术
            {
                "question": "A bakery sold 23 cupcakes in the morning and 17 cupcakes in the afternoon. How many cupcakes did they sell in total?",
                "answer": "40",
                "problem_type": "basic_arithmetic",
                "operations": ["addition"],
                "difficulty": "easy"
            },
            {
                "question": "Sarah has 48 stickers. She wants to put them equally into 6 albums. How many stickers will be in each album?",
                "answer": "8", 
                "problem_type": "basic_arithmetic",
                "operations": ["division"],
                "difficulty": "easy"
            },
            
            # 单步乘法
            {
                "question": "If a book costs $15 and I buy 3 books, how much money do I need?",
                "answer": "45",
                "problem_type": "basic_arithmetic", 
                "operations": ["multiplication"],
                "difficulty": "easy"
            },
            {
                "question": "A parking lot has 8 rows of cars. Each row has 12 cars. How many cars are in the parking lot?",
                "answer": "96",
                "problem_type": "basic_arithmetic",
                "operations": ["multiplication"], 
                "difficulty": "easy"
            },
            
            # 多步骤计算
            {
                "question": "Tom bought 5 packs of gum. Each pack has 6 pieces. He gave away 8 pieces. How many pieces does he have left?",
                "answer": "22",
                "problem_type": "multi_step",
                "operations": ["multiplication", "subtraction"],
                "difficulty": "medium"
            },
            {
                "question": "Lisa earns $12 per hour. She worked 7 hours on Monday and 5 hours on Tuesday. How much money did she earn in total?",
                "answer": "144", 
                "problem_type": "multi_step",
                "operations": ["multiplication", "addition"],
                "difficulty": "medium"
            },
            
            # 比例和分数
            {
                "question": "A recipe calls for 2 cups of flour for every 3 cups of sugar. If you use 8 cups of flour, how many cups of sugar do you need?",
                "answer": "12",
                "problem_type": "ratio_proportion",
                "operations": ["proportion"],
                "difficulty": "medium"
            },
            {
                "question": "In a class of 30 students, 2/5 are boys. How many girls are in the class?",
                "answer": "18",
                "problem_type": "fraction_percentage", 
                "operations": ["fraction", "subtraction"],
                "difficulty": "medium"
            },
            
            # 复杂应用题
            {
                "question": "A store is having a 25% off sale. If a jacket originally costs $80, and there's an additional $5 discount coupon, what is the final price?",
                "answer": "55",
                "problem_type": "complex_word_problem",
                "operations": ["percentage", "subtraction"],
                "difficulty": "hard"
            },
            {
                "question": "Mike saves $15 every week. After 8 weeks, he spends 3/5 of his savings on a bicycle. How much money does he have left?",
                "answer": "48",
                "problem_type": "complex_word_problem",
                "operations": ["multiplication", "fraction", "subtraction"],
                "difficulty": "hard"
            },
            
            # 几何和测量
            {
                "question": "A rectangular garden is 12 meters long and 8 meters wide. What is the area of the garden?",
                "answer": "96",
                "problem_type": "geometry_measurement",
                "operations": ["multiplication"],
                "difficulty": "medium"
            },
            {
                "question": "A circular pool has a radius of 5 meters. If each person needs 2 square meters of space, how many people can swim in the pool? (Use π ≈ 3.14)",
                "answer": "39",
                "problem_type": "geometry_measurement", 
                "operations": ["area_calculation", "division"],
                "difficulty": "hard"
            }
        ]
        
        print(f"🔬 初始化GSM8K推理MUI分析器")
        print(f"模型: {model_name}")
        print(f"样本数量: {len(self.gsm8k_samples)}")
        print(f"问题类型: {len(set(s['problem_type'] for s in self.gsm8k_samples))} 种")
    
    def initialize_evaluator(self):
        """初始化推理MUI评估器"""
        if self.evaluator is None:
            print("🚀 初始化增强版推理MUI评估器...")
            self.evaluator = EnhancedReasoningMUIEvaluator(
                model_name=self.model_name,
                neuron_threshold=0.01,
                effectiveness_threshold=0.1,
                top_k_neurons=500
            )
            print("✅ 评估器初始化完成")
    
    def analyze_single_sample(self, sample_idx: int, sample: Dict) -> Optional[Dict]:
        """分析单个GSM8K样本 - 包含详细的激活和计算过程"""
        try:
            print(f"\n📝 分析样本 {sample_idx + 1}: {sample['question'][:60]}...")
            print(f"   类型: {sample['problem_type']}, 难度: {sample['difficulty']}")
            print(f"   操作: {', '.join(sample['operations'])}")
            
            # 准备推理文本
            full_text = self.evaluator.prepare_reasoning_text(
                sample["question"], 
                sample["answer"]
            )
            
            # 提取激活并记录详细过程
            start_time = time.time()
            activations, input_ids, position_info = self.evaluator.extract_activations_with_positions(full_text)
            
            if activations is None:
                print("   ❌ 激活提取失败")
                return None
            
            extraction_time = time.time() - start_time
            print(f"   ⏱️ 激活提取耗时: {extraction_time:.2f}秒")
            
            # 详细分析每个chunk的激活过程
            detailed_activation_analysis = self._analyze_chunk_activations(
                activations, input_ids, position_info, full_text
            )
            
            # 计算神经元分数
            neuron_scores = self.evaluator.compute_enhanced_neuron_scores(
                activations, input_ids, position_info
            )
            
            if not neuron_scores:
                print("   ❌ 神经元分数计算失败")
                return None
            
            # 分析推理模式
            analysis_result = self.evaluator.analyze_reasoning_pattern(
                neuron_scores, position_info, sample["problem_type"]
            )
            
            # 详细计算MUI分数过程
            rmui_score, detailed_scores, computation_steps = self._compute_detailed_rmui(
                analysis_result, neuron_scores, position_info
            )
            
            # 构建详细结果
            result = {
                "sample_id": sample_idx,
                "question": sample["question"],
                "answer": sample["answer"],
                "problem_type": sample["problem_type"],
                "operations": sample["operations"],
                "difficulty": sample["difficulty"],
                "rmui_score": float(rmui_score),
                "detailed_scores": convert_numpy_types(detailed_scores),
                "analysis_result": convert_numpy_types(analysis_result),
                "position_info": convert_numpy_types(position_info),
                "detailed_activation_analysis": convert_numpy_types(detailed_activation_analysis),
                "mui_computation_steps": convert_numpy_types(computation_steps),
                "processing_time": {
                    "extraction_time": float(extraction_time),
                    "total_time": float(time.time() - start_time)
                },
                "success": True
            }
            
            # 打印详细指标
            self._print_detailed_metrics(result, detailed_activation_analysis, computation_steps)
            
            return result
            
        except Exception as e:
            print(f"   ❌ 样本分析失败: {e}")
            import traceback
            traceback.print_exc()
            return {
                "sample_id": sample_idx,
                "error": str(e),
                "success": False
            }
    
    def _analyze_chunk_activations(self, activations: Dict, input_ids, position_info: Dict, full_text: str) -> Dict:
        """详细分析每个chunk的神经元激活过程"""
        print("   🔍 开始详细分析chunk激活...")
        
        # 解析位置信息
        question_start = position_info.get("question_start", 0)
        question_end = position_info.get("question_end", len(input_ids) // 2)
        answer_start = position_info.get("answer_start", question_end)
        answer_end = position_info.get("answer_end", len(input_ids))
        
        # 分割tokens为chunk
        tokens = self.evaluator.tokenizer.convert_ids_to_tokens(input_ids)
        
        chunk_analysis = {
            "total_tokens": len(tokens),
            "question_tokens": tokens[question_start:question_end],
            "answer_tokens": tokens[answer_start:answer_end],
            "chunks": [],
            "layer_wise_analysis": {},
            "activation_timeline": []
        }
        
        # 定义chunk大小（可以根据需要调整）
        chunk_size = 5
        
        print(f"      📊 Token分布:")
        print(f"         总tokens: {len(tokens)}")
        print(f"         问题tokens: {question_end - question_start}")
        print(f"         答案tokens: {answer_end - answer_start}")
        
        # 分析每个chunk
        for chunk_idx in range(0, len(tokens), chunk_size):
            chunk_end = min(chunk_idx + chunk_size, len(tokens))
            chunk_tokens = tokens[chunk_idx:chunk_end]
            
            # 确定chunk类型
            if chunk_end <= question_end:
                chunk_type = "question"
            elif chunk_idx >= answer_start:
                chunk_type = "answer"
            else:
                chunk_type = "transition"
            
            # 分析这个chunk在每层的激活
            chunk_activations = {}
            total_chunk_neurons = 0
            
            # 获取激活字典的键列表
            activation_keys = list(activations.keys())
            
            for layer_idx in activation_keys:
                try:
                    layer_activations = activations[layer_idx]
                    if len(layer_activations) > chunk_idx:
                        # 提取这个chunk位置的激活
                        chunk_layer_activations = layer_activations[chunk_idx:chunk_end]
                        
                        # 计算激活统计
                        active_neurons = []
                        for pos_idx, pos_activations in enumerate(chunk_layer_activations):
                            if hasattr(pos_activations, 'nonzero'):
                                active_indices = pos_activations.nonzero()[0]
                                active_neurons.extend(active_indices.tolist())
                            elif hasattr(pos_activations, '__iter__'):
                                # 如果是其他可迭代类型
                                for idx, val in enumerate(pos_activations):
                                    if abs(val) > 0.01:  # 阈值过滤
                                        active_neurons.append(idx)
                        
                        unique_active_neurons = len(set(active_neurons))
                        total_chunk_neurons += unique_active_neurons
                        
                        chunk_activations[f"layer_{layer_idx}"] = {
                            "active_neurons": unique_active_neurons,
                            "activation_intensity": float(np.mean([abs(val) for val in active_neurons])) if active_neurons else 0.0,
                            "top_neurons": sorted(set(active_neurons))[:10] if active_neurons else []
                        }
                except Exception as e:
                    print(f"         ⚠️ 层{layer_idx}处理失败: {e}")
                    continue
            
            chunk_info = {
                "chunk_id": len(chunk_analysis["chunks"]),
                "start_pos": chunk_idx,
                "end_pos": chunk_end,
                "tokens": chunk_tokens,
                "decoded_text": self.evaluator.tokenizer.decode([input_ids[i] for i in range(chunk_idx, chunk_end)]),
                "chunk_type": chunk_type,
                "total_active_neurons": total_chunk_neurons,
                "layer_activations": chunk_activations,
                "avg_neurons_per_layer": total_chunk_neurons / len(activation_keys) if len(activation_keys) > 0 else 0
            }
            
            chunk_analysis["chunks"].append(chunk_info)
            
            # 记录激活时间线
            chunk_analysis["activation_timeline"].append({
                "position": chunk_idx,
                "chunk_type": chunk_type,
                "active_neurons": total_chunk_neurons,
                "decoded_text": chunk_info["decoded_text"][:20] + "..." if len(chunk_info["decoded_text"]) > 20 else chunk_info["decoded_text"]
            })
        
        # 按层分析激活模式
        activation_keys = list(activations.keys())
        for layer_idx in activation_keys:
            layer_activation_summary = {
                "total_positions": 0,
                "question_neurons": 0,
                "answer_neurons": 0,
                "peak_activation_position": -1,
                "peak_activation_value": 0
            }
            
            for chunk in chunk_analysis["chunks"]:
                layer_key = f"layer_{layer_idx}"
                if layer_key in chunk["layer_activations"]:
                    layer_activation_summary["total_positions"] += 1
                    neurons = chunk["layer_activations"][layer_key]["active_neurons"]
                    
                    if chunk["chunk_type"] == "question":
                        layer_activation_summary["question_neurons"] += neurons
                    elif chunk["chunk_type"] == "answer":
                        layer_activation_summary["answer_neurons"] += neurons
                    
                    if neurons > layer_activation_summary["peak_activation_value"]:
                        layer_activation_summary["peak_activation_value"] = neurons
                        layer_activation_summary["peak_activation_position"] = chunk["start_pos"]
            
            chunk_analysis["layer_wise_analysis"][f"layer_{layer_idx}"] = layer_activation_summary
        
        print(f"      ✅ 分析了 {len(chunk_analysis['chunks'])} 个chunks")
        print(f"      📈 激活时间线记录了 {len(chunk_analysis['activation_timeline'])} 个时间点")
        
        return chunk_analysis
    
    def _compute_detailed_rmui(self, analysis_result: Dict, neuron_scores: Dict, position_info: Dict) -> Tuple[float, Dict, Dict]:
        """详细计算R-MUI分数，记录每个计算步骤"""
        print("   🧮 开始详细R-MUI计算...")
        
        computation_steps = {
            "step_1_raw_metrics": {},
            "step_2_normalization": {},
            "step_3_component_scores": {},
            "step_4_weighted_combination": {},
            "step_5_final_score": {}
        }
        
        # 步骤1: 提取原始指标
        activation_dist = analysis_result.get("activation_distribution", {})
        
        raw_metrics = {
            "total_active_neurons": activation_dist.get("total_active_neurons", 0),
            "question_neurons": activation_dist.get("question_neurons", 0),
            "answer_neurons": activation_dist.get("answer_neurons", 0),
            "answer_focus_ratio": activation_dist.get("answer_focus_ratio", 0),
            "layer_overlap": activation_dist.get("layer_overlap", 0),
            "layer_specialization": activation_dist.get("layer_specialization", 0)
        }
        
        computation_steps["step_1_raw_metrics"] = raw_metrics
        print(f"      📊 原始指标提取完成")
        
        # 步骤2: 归一化处理
        answer_length = position_info.get("answer_end", 0) - position_info.get("answer_start", 0)
        neurons_per_token = raw_metrics["answer_neurons"] / max(answer_length, 1)
        
        # 效率归一化 (神经元使用效率)
        efficiency_raw = 1.0 / (1.0 + neurons_per_token / 100.0)  # 基准100神经元/token
        
        # 专注度归一化
        focus_raw = raw_metrics["answer_focus_ratio"]
        
        # 强度归一化 (激活强度)
        intensity_raw = min(raw_metrics["total_active_neurons"] / 10000.0, 1.0)  # 基准10000神经元
        
        # 适应性归一化 (层间协调)
        adaptation_raw = raw_metrics["layer_overlap"] / max(len(neuron_scores), 1)
        
        # 专业化归一化
        specialization_raw = raw_metrics["layer_specialization"]
        
        normalization_results = {
            "efficiency_raw": efficiency_raw,
            "focus_raw": focus_raw,
            "intensity_raw": intensity_raw,
            "adaptation_raw": adaptation_raw,
            "specialization_raw": specialization_raw,
            "neurons_per_token": neurons_per_token
        }
        
        computation_steps["step_2_normalization"] = normalization_results
        print(f"      🔄 归一化处理完成")
        
        # 步骤3: 计算组件分数
        efficiency_score = efficiency_raw
        focus_score = focus_raw
        intensity_score = intensity_raw * 2.0  # 放大强度的影响
        adaptation_score = adaptation_raw
        specialization_score = specialization_raw
        
        component_scores = {
            "efficiency_score": efficiency_score,
            "focus_score": focus_score,
            "intensity_score": intensity_score,
            "adaptation_score": adaptation_score,
            "specialization_score": specialization_score
        }
        
        computation_steps["step_3_component_scores"] = component_scores
        print(f"      🎯 组件分数计算完成")
        
        # 步骤4: 加权组合
        weights = {
            "efficiency": 0.3,
            "focus": 0.25,
            "intensity": 0.2,
            "adaptation": 0.15,
            "specialization": 0.1
        }
        
        weighted_scores = {
            "efficiency_weighted": efficiency_score * weights["efficiency"],
            "focus_weighted": focus_score * weights["focus"],
            "intensity_weighted": intensity_score * weights["intensity"],
            "adaptation_weighted": adaptation_score * weights["adaptation"],
            "specialization_weighted": specialization_score * weights["specialization"]
        }
        
        base_rmui_score = sum(weighted_scores.values())
        
        computation_steps["step_4_weighted_combination"] = {
            "weights": weights,
            "weighted_scores": weighted_scores,
            "base_rmui_score": base_rmui_score
        }
        print(f"      ⚖️ 加权组合完成")
        
        # 步骤5: 最终调整和分数
        # 应用效率奖励/惩罚
        efficiency_bonus = 0
        if efficiency_score > 0.8:
            efficiency_bonus = 0.1 * (efficiency_score - 0.8)
        elif efficiency_score < 0.2:
            efficiency_bonus = -0.1 * (0.2 - efficiency_score)
        
        final_rmui_score = base_rmui_score + efficiency_bonus
        final_rmui_score = max(0.0, min(1.0, final_rmui_score))  # 确保在[0,1]范围内
        
        computation_steps["step_5_final_score"] = {
            "base_score": base_rmui_score,
            "efficiency_bonus": efficiency_bonus,
            "final_score": final_rmui_score,
            "score_range_check": "✅ 在有效范围[0,1]内"
        }
        
        # 构建详细分数字典
        detailed_scores = {
            **component_scores,
            "rmui_base_score": base_rmui_score,
            "efficiency_bonus": efficiency_bonus,
            "final_rmui_score": final_rmui_score,
            "weights": weights,
            "key_metrics": {
                "neurons_per_answer_token": neurons_per_token,
                "answer_focus_ratio": raw_metrics["answer_focus_ratio"],
                "intensity_ratio": intensity_raw * 2.0,
                "total_active_neurons": raw_metrics["total_active_neurons"]
            }
        }
        
        print(f"      ✅ R-MUI详细计算完成: {final_rmui_score:.4f}")
        
        return final_rmui_score, detailed_scores, computation_steps
    
    def _print_detailed_metrics(self, result: Dict, chunk_analysis: Dict, computation_steps: Dict):
        """打印详细的分析指标"""
        print(f"   📈 详细分析结果:")
        
        # 基本信息
        print(f"      🎯 R-MUI分数: {result['rmui_score']:.4f}")
        
        # Chunk激活概览
        total_chunks = len(chunk_analysis["chunks"])
        question_chunks = len([c for c in chunk_analysis["chunks"] if c["chunk_type"] == "question"])
        answer_chunks = len([c for c in chunk_analysis["chunks"] if c["chunk_type"] == "answer"])
        
        print(f"      📦 Chunk分析:")
        print(f"         总chunks: {total_chunks}")
        print(f"         问题chunks: {question_chunks}")
        print(f"         答案chunks: {answer_chunks}")
        
        # 激活强度分布
        chunk_neurons = [c["total_active_neurons"] for c in chunk_analysis["chunks"]]
        if chunk_neurons:
            print(f"         平均激活/chunk: {np.mean(chunk_neurons):.1f}")
            print(f"         最大激活/chunk: {max(chunk_neurons)}")
            print(f"         激活变异系数: {np.std(chunk_neurons)/np.mean(chunk_neurons):.2f}")
        
        # 计算步骤摘要
        step_3 = computation_steps["step_3_component_scores"]
        print(f"      🧮 组件分数:")
        print(f"         效率: {step_3['efficiency_score']:.3f}")
        print(f"         专注: {step_3['focus_score']:.3f}")
        print(f"         强度: {step_3['intensity_score']:.3f}")
        print(f"         适应: {step_3['adaptation_score']:.3f}")
        print(f"         专业: {step_3['specialization_score']:.3f}")
        
        # 关键指标
        key_metrics = result["detailed_scores"]["key_metrics"]
        print(f"      📊 关键指标:")
        print(f"         神经元/token: {key_metrics['neurons_per_answer_token']:.1f}")
        print(f"         答案专注度: {key_metrics['answer_focus_ratio']:.2%}")
        print(f"         总激活神经元: {key_metrics['total_active_neurons']}")
        
        # 最活跃的chunks
        most_active_chunks = sorted(chunk_analysis["chunks"], 
                                  key=lambda x: x["total_active_neurons"], 
                                  reverse=True)[:3]
        print(f"      🔥 最活跃chunks:")
        for i, chunk in enumerate(most_active_chunks, 1):
            print(f"         {i}. 位置{chunk['start_pos']}-{chunk['end_pos']}: {chunk['total_active_neurons']} 神经元")
            print(f"            文本: \"{chunk['decoded_text'][:30]}...\"")

    def analyze_all_samples(self) -> Dict:
        """分析所有GSM8K样本"""
        print(f"\n🔬 开始分析 {len(self.gsm8k_samples)} 个GSM8K样本...")
        
        # 初始化评估器
        self.initialize_evaluator()
        
        results = []
        successful_analyses = 0
        
        for i, sample in enumerate(self.gsm8k_samples):
            result = self.analyze_single_sample(i, sample)
            if result and result.get("success", False):
                successful_analyses += 1
            results.append(result)
        
        print(f"\n📊 分析完成!")
        print(f"   成功分析: {successful_analyses}/{len(self.gsm8k_samples)}")
        print(f"   成功率: {successful_analyses/len(self.gsm8k_samples)*100:.1f}%")
        
        # 生成综合分析
        analysis_summary = self.generate_comprehensive_analysis(results)
        
        return {
            "model_name": self.model_name,
            "total_samples": len(self.gsm8k_samples),
            "successful_samples": successful_analyses,
            "success_rate": successful_analyses / len(self.gsm8k_samples),
            "sample_results": results,
            "analysis_summary": analysis_summary,
            "evaluation_timestamp": datetime.now().isoformat()
        }
    
    def generate_comprehensive_analysis(self, results: List[Dict]) -> Dict:
        """生成综合分析报告"""
        print("\n📈 生成综合分析报告...")
        
        # 过滤成功的结果
        successful_results = [r for r in results if r and r.get("success", False)]
        
        if not successful_results:
            return {"error": "没有成功的分析结果"}
        
        # 按问题类型分组
        type_groups = defaultdict(list)
        difficulty_groups = defaultdict(list)
        operation_groups = defaultdict(list)
        
        for result in successful_results:
            type_groups[result["problem_type"]].append(result)
            difficulty_groups[result["difficulty"]].append(result)
            
            for op in result["operations"]:
                operation_groups[op].append(result)
        
        # 计算各维度统计
        def compute_group_stats(group_dict, group_name):
            stats = {}
            for group_key, group_results in group_dict.items():
                if not group_results:
                    continue
                
                rmui_scores = [r["rmui_score"] for r in group_results]
                efficiency_scores = [r["detailed_scores"]["efficiency_score"] for r in group_results]
                focus_scores = [r["detailed_scores"]["focus_score"] for r in group_results]
                neurons_per_token = [r["detailed_scores"]["key_metrics"]["neurons_per_answer_token"] for r in group_results]
                answer_focus_ratios = [r["detailed_scores"]["key_metrics"]["answer_focus_ratio"] for r in group_results]
                
                stats[group_key] = {
                    "sample_count": len(group_results),
                    "avg_rmui_score": float(np.mean(rmui_scores)),
                    "std_rmui_score": float(np.std(rmui_scores)),
                    "min_rmui_score": float(np.min(rmui_scores)),
                    "max_rmui_score": float(np.max(rmui_scores)),
                    "avg_efficiency_score": float(np.mean(efficiency_scores)),
                    "avg_focus_score": float(np.mean(focus_scores)),
                    "avg_neurons_per_token": float(np.mean(neurons_per_token)),
                    "median_neurons_per_token": float(np.median(neurons_per_token)),
                    "avg_answer_focus_ratio": float(np.mean(answer_focus_ratios)),
                    "efficiency_rating": self._rate_performance(np.mean(efficiency_scores)),
                    "focus_rating": self._rate_performance(np.mean(focus_scores)),
                    "samples": [r["sample_id"] for r in group_results]
                }
            
            return stats
        
        # 生成各维度分析
        problem_type_analysis = compute_group_stats(type_groups, "problem_type")
        difficulty_analysis = compute_group_stats(difficulty_groups, "difficulty")
        operation_analysis = compute_group_stats(operation_groups, "operation")
        
        # 计算总体统计
        all_rmui = [r["rmui_score"] for r in successful_results]
        all_efficiency = [r["detailed_scores"]["efficiency_score"] for r in successful_results]
        all_focus = [r["detailed_scores"]["focus_score"] for r in successful_results]
        all_neurons_per_token = [r["detailed_scores"]["key_metrics"]["neurons_per_answer_token"] for r in successful_results]
        
        overall_stats = {
            "avg_rmui_score": float(np.mean(all_rmui)),
            "std_rmui_score": float(np.std(all_rmui)),
            "avg_efficiency_score": float(np.mean(all_efficiency)),
            "avg_focus_score": float(np.mean(all_focus)),
            "avg_neurons_per_token": float(np.mean(all_neurons_per_token)),
            "overall_rating": self._rate_performance(np.mean(all_rmui))
        }
        
        # 找出最佳和最差表现
        best_performance = max(successful_results, key=lambda x: x["rmui_score"])
        worst_performance = min(successful_results, key=lambda x: x["rmui_score"])
        
        # 分析MUI差异模式
        mui_patterns = self._analyze_mui_patterns(successful_results)
        
        return {
            "overall_statistics": overall_stats,
            "problem_type_analysis": problem_type_analysis,
            "difficulty_analysis": difficulty_analysis,
            "operation_analysis": operation_analysis,
            "performance_comparison": {
                "best_performance": {
                    "sample_id": best_performance["sample_id"],
                    "question": best_performance["question"][:100] + "...",
                    "problem_type": best_performance["problem_type"],
                    "rmui_score": best_performance["rmui_score"],
                    "efficiency_score": best_performance["detailed_scores"]["efficiency_score"],
                    "neurons_per_token": best_performance["detailed_scores"]["key_metrics"]["neurons_per_answer_token"]
                },
                "worst_performance": {
                    "sample_id": worst_performance["sample_id"], 
                    "question": worst_performance["question"][:100] + "...",
                    "problem_type": worst_performance["problem_type"],
                    "rmui_score": worst_performance["rmui_score"],
                    "efficiency_score": worst_performance["detailed_scores"]["efficiency_score"],
                    "neurons_per_token": worst_performance["detailed_scores"]["key_metrics"]["neurons_per_answer_token"]
                }
            },
            "mui_patterns": mui_patterns,
            "insights": self._generate_insights(problem_type_analysis, difficulty_analysis, operation_analysis)
        }
    
    def _rate_performance(self, score: float) -> str:
        """性能评级"""
        if score >= 0.8:
            return "excellent"
        elif score >= 0.6:
            return "good"
        elif score >= 0.4:
            return "average"
        else:
            return "poor"
    
    def _analyze_mui_patterns(self, results: List[Dict]) -> Dict:
        """分析MUI差异模式"""
        patterns = {
            "efficiency_vs_difficulty": {},
            "focus_vs_complexity": {},
            "neuron_usage_patterns": {}
        }
        
        # 难度与效率关系
        difficulty_efficiency = defaultdict(list)
        for result in results:
            difficulty = result["difficulty"]
            efficiency = result["detailed_scores"]["efficiency_score"]
            difficulty_efficiency[difficulty].append(efficiency)
        
        for diff, efficiencies in difficulty_efficiency.items():
            patterns["efficiency_vs_difficulty"][diff] = {
                "avg_efficiency": float(np.mean(efficiencies)),
                "samples": len(efficiencies)
            }
        
        # 复杂度与专注度关系
        complexity_focus = {}
        for result in results:
            operations_count = len(result["operations"])
            focus_score = result["detailed_scores"]["focus_score"]
            if operations_count not in complexity_focus:
                complexity_focus[operations_count] = []
            complexity_focus[operations_count].append(focus_score)
        
        for ops_count, focus_scores in complexity_focus.items():
            patterns["focus_vs_complexity"][f"{ops_count}_operations"] = {
                "avg_focus": float(np.mean(focus_scores)),
                "samples": len(focus_scores)
            }
        
        # 神经元使用模式
        neuron_usage = [r["detailed_scores"]["key_metrics"]["neurons_per_answer_token"] for r in results]
        patterns["neuron_usage_patterns"] = {
            "mean": float(np.mean(neuron_usage)),
            "std": float(np.std(neuron_usage)),
            "min": float(np.min(neuron_usage)),
            "max": float(np.max(neuron_usage)),
            "coefficient_of_variation": float(np.std(neuron_usage) / np.mean(neuron_usage))
        }
        
        return patterns
    
    def _generate_insights(self, type_analysis: Dict, difficulty_analysis: Dict, operation_analysis: Dict) -> List[str]:
        """生成洞察"""
        insights = []
        
        # 问题类型洞察
        if type_analysis:
            best_type = max(type_analysis.keys(), key=lambda k: type_analysis[k]["avg_rmui_score"])
            worst_type = min(type_analysis.keys(), key=lambda k: type_analysis[k]["avg_rmui_score"])
            insights.append(f"模型在{best_type}类型问题上表现最好 (R-MUI: {type_analysis[best_type]['avg_rmui_score']:.3f})")
            insights.append(f"模型在{worst_type}类型问题上表现最差 (R-MUI: {type_analysis[worst_type]['avg_rmui_score']:.3f})")
        
        # 难度洞察
        if difficulty_analysis:
            for difficulty in ['easy', 'medium', 'hard']:
                if difficulty in difficulty_analysis:
                    avg_neurons = difficulty_analysis[difficulty]["avg_neurons_per_token"]
                    insights.append(f"{difficulty}难度问题平均消耗 {avg_neurons:.1f} 神经元/token")
        
        # 效率洞察
        if operation_analysis:
            efficient_ops = [op for op, data in operation_analysis.items() 
                           if data["avg_neurons_per_token"] < 100]
            if efficient_ops:
                insights.append(f"最高效的操作类型: {', '.join(efficient_ops)}")
        
        return insights
    
    def save_results(self, results: Dict, output_file: str = None):
        """保存分析结果"""
        if output_file is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = f"gsm8k_reasoning_mui_analysis_{self.model_name}_{timestamp}.json"
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        print(f"💾 分析结果已保存到: {output_file}")
        return output_file
    
    def generate_visualization(self, results: Dict, save_dir: str = "gsm8k_analysis_plots"):
        """生成可视化图表"""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            
            os.makedirs(save_dir, exist_ok=True)
            
            successful_results = [r for r in results["sample_results"] if r and r.get("success", False)]
            
            if not successful_results:
                print("⚠️ 没有成功的结果用于可视化")
                return
            
            # 设置图表样式
            plt.style.use('default')
            sns.set_palette("husl")
            
            # 1. 不同问题类型的R-MUI分数分布
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            
            # R-MUI分数 vs 问题类型
            problem_types = [r["problem_type"] for r in successful_results]
            rmui_scores = [r["rmui_score"] for r in successful_results]
            
            ax1 = axes[0, 0]
            type_score_data = defaultdict(list)
            for ptype, score in zip(problem_types, rmui_scores):
                type_score_data[ptype].append(score)
            
            ax1.boxplot([type_score_data[ptype] for ptype in type_score_data.keys()], 
                       labels=[ptype.replace('_', '\n') for ptype in type_score_data.keys()])
            ax1.set_title('R-MUI Score by Problem Type')
            ax1.set_ylabel('R-MUI Score')
            ax1.tick_params(axis='x', rotation=45)
            
            # 神经元效率 vs 难度
            difficulties = [r["difficulty"] for r in successful_results]
            neurons_per_token = [r["detailed_scores"]["key_metrics"]["neurons_per_answer_token"] for r in successful_results]
            
            ax2 = axes[0, 1]
            diff_neuron_data = defaultdict(list)
            for diff, neurons in zip(difficulties, neurons_per_token):
                diff_neuron_data[diff].append(neurons)
            
            ax2.boxplot([diff_neuron_data[diff] for diff in ['easy', 'medium', 'hard'] if diff in diff_neuron_data],
                       labels=[diff for diff in ['easy', 'medium', 'hard'] if diff in diff_neuron_data])
            ax2.set_title('Neurons per Token by Difficulty')
            ax2.set_ylabel('Neurons per Token')
            
            # 效率分数 vs 专注度分数
            efficiency_scores = [r["detailed_scores"]["efficiency_score"] for r in successful_results]
            focus_scores = [r["detailed_scores"]["focus_score"] for r in successful_results]
            
            ax3 = axes[1, 0]
            scatter = ax3.scatter(efficiency_scores, focus_scores, 
                                c=[hash(r["problem_type"]) for r in successful_results], 
                                alpha=0.7, s=60)
            ax3.set_xlabel('Efficiency Score')
            ax3.set_ylabel('Focus Score')
            ax3.set_title('Efficiency vs Focus Score')
            
            # R-MUI分数分布直方图
            ax4 = axes[1, 1]
            ax4.hist(rmui_scores, bins=10, alpha=0.7, edgecolor='black')
            ax4.set_xlabel('R-MUI Score')
            ax4.set_ylabel('Frequency')
            ax4.set_title('Distribution of R-MUI Scores')
            ax4.axvline(np.mean(rmui_scores), color='red', linestyle='--', 
                       label=f'Mean: {np.mean(rmui_scores):.3f}')
            ax4.legend()
            
            plt.tight_layout()
            plt.savefig(f"{save_dir}/gsm8k_reasoning_mui_analysis.png", dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"📊 可视化图表已保存到: {save_dir}/gsm8k_reasoning_mui_analysis.png")
            
        except Exception as e:
            print(f"⚠️ 可视化生成失败: {e}")
    
    def print_summary_report(self, results: Dict):
        """打印总结报告"""
        print(f"\n{'='*80}")
        print(f"🎯 GSM8K Reasoning MUI 分析报告")
        print(f"{'='*80}")
        
        print(f"\n📊 基本信息:")
        print(f"   模型: {results['model_name']}")
        print(f"   总样本数: {results['total_samples']}")
        print(f"   成功样本数: {results['successful_samples']}")
        print(f"   成功率: {results['success_rate']*100:.1f}%")
        
        summary = results.get("analysis_summary", {})
        overall = summary.get("overall_statistics", {})
        
        if overall:
            print(f"\n📈 总体表现:")
            print(f"   平均R-MUI分数: {overall['avg_rmui_score']:.4f}")
            print(f"   标准差: {overall['std_rmui_score']:.4f}")
            print(f"   平均效率分数: {overall['avg_efficiency_score']:.4f}")
            print(f"   平均专注度分数: {overall['avg_focus_score']:.4f}")
            print(f"   平均神经元/token: {overall['avg_neurons_per_token']:.1f}")
            print(f"   总体评级: {overall['overall_rating'].upper()}")
        
        # 问题类型分析
        type_analysis = summary.get("problem_type_analysis", {})
        if type_analysis:
            print(f"\n🎭 问题类型分析:")
            for ptype, data in type_analysis.items():
                print(f"   {ptype}:")
                print(f"     样本数: {data['sample_count']}")
                print(f"     平均R-MUI: {data['avg_rmui_score']:.4f}")
                print(f"     效率评级: {data['efficiency_rating']}")
                print(f"     神经元/token: {data['avg_neurons_per_token']:.1f}")
        
        # 难度分析
        difficulty_analysis = summary.get("difficulty_analysis", {})
        if difficulty_analysis:
            print(f"\n⚡ 难度分析:")
            for difficulty in ['easy', 'medium', 'hard']:
                if difficulty in difficulty_analysis:
                    data = difficulty_analysis[difficulty]
                    print(f"   {difficulty.upper()}:")
                    print(f"     平均R-MUI: {data['avg_rmui_score']:.4f}")
                    print(f"     神经元/token: {data['avg_neurons_per_token']:.1f}")
                    print(f"     专注度: {data['avg_answer_focus_ratio']:.2%}")
        
        # 最佳和最差表现
        performance = summary.get("performance_comparison", {})
        if performance:
            print(f"\n🏆 表现对比:")
            best = performance.get("best_performance", {})
            worst = performance.get("worst_performance", {})
            
            if best:
                print(f"   最佳表现 (样本{best['sample_id']}):")
                print(f"     R-MUI: {best['rmui_score']:.4f}")
                print(f"     类型: {best['problem_type']}")
                print(f"     神经元/token: {best['neurons_per_token']:.1f}")
            
            if worst:
                print(f"   最差表现 (样本{worst['sample_id']}):")
                print(f"     R-MUI: {worst['rmui_score']:.4f}")
                print(f"     类型: {worst['problem_type']}")
                print(f"     神经元/token: {worst['neurons_per_token']:.1f}")
        
        # 洞察
        insights = summary.get("insights", [])
        if insights:
            print(f"\n💡 关键洞察:")
            for insight in insights:
                print(f"   • {insight}")
        
        print(f"\n{'='*80}")


def main():
    """主函数"""
    print("🔬 开始GSM8K Reasoning MUI数据集分析...")
    
    # 创建分析器
    analyzer = GSM8KReasoningMUIAnalyzer(model_name="qwen2.5-7b")
    
    try:
        # 执行完整分析
        results = analyzer.analyze_all_samples()
        
        # 保存结果
        output_file = analyzer.save_results(results)
        
        # 生成可视化
        analyzer.generate_visualization(results)
        
        # 打印总结报告
        analyzer.print_summary_report(results)
        
        print(f"\n🎉 GSM8K Reasoning MUI分析完成!")
        print(f"📋 详细结果: {output_file}")
        print(f"📊 可视化图表: gsm8k_analysis_plots/")
        
        return results
        
    except Exception as e:
        print(f"❌ 分析过程出错: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    main()
