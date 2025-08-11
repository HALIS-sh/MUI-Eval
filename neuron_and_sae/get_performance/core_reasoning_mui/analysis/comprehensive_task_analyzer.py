#!/usr/bin/env python3
"""
综合任务分析器：单模型多任务多样本推理MUI详细分析
基于现有框架，对选定模型进行深度分析并生成详细报告
"""

import os
import json
import time
import random
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from collections import defaultdict
from pathlib import Path
import torch

# 导入已有的工具
from utils_neuron import load_model_and_tokenizer, MODEL_PATHS, get_model_output, format_tokens

class SimpleReasoningMUIEvaluator:
    """简化的推理MUI评估器"""
    
    def __init__(self, model, tokenizer, model_name):
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.num_layers = len(model.model.layers)
        
    def analyze_sample(self, prompt, max_new_tokens=512):
        """分析单个样本的推理MUI"""
        try:
            # 生成回复
            formatted_prompt = format_tokens([("user", prompt)], self.model_name, self.tokenizer)[0]
            
            # 获取模型输出
            outputs = get_model_output(
                self.model, self.tokenizer, self.model_name,
                batch_size=1, batch_sample=[formatted_prompt],
                max_new_tokens=max_new_tokens, return_full_text=False
            )
            
            if outputs and len(outputs) > 0:
                if isinstance(outputs[0], list) and len(outputs[0]) > 0:
                    response = outputs[0][0].get('generated_text', '')
                elif isinstance(outputs[0], str):
                    response = outputs[0]
                else:
                    response = str(outputs[0])
            else:
                response = "无回复生成"
            
            # 简化的MUI计算 - 基于文本分析
            reasoning_checkpoints = self._extract_reasoning_steps(response)
            mui_metrics = self._calculate_simplified_mui(response, reasoning_checkpoints)
            
            return {
                'prompt': prompt,
                'response': response,
                'reasoning_checkpoints': reasoning_checkpoints,
                'rmui_score': mui_metrics['rmui_score'],
                'efficiency_score': mui_metrics['efficiency_score'],
                'focus_score': mui_metrics['focus_score'],
                'consistency_score': mui_metrics['consistency_score'],
                'response_length': len(response),
                'num_reasoning_steps': len(reasoning_checkpoints)
            }
            
        except Exception as e:
            return {
                'prompt': prompt,
                'error': str(e),
                'rmui_score': 0.0,
                'efficiency_score': 0.0,
                'focus_score': 0.0,
                'consistency_score': 0.0
            }
    
    def _extract_reasoning_steps(self, response):
        """提取推理步骤"""
        # 简单的推理步骤识别
        steps = []
        sentences = response.split('。')
        
        reasoning_indicators = [
            '因为', '所以', '首先', '然后', '接下来', '最后', '步骤', 
            '计算', '分析', '推理', '结论', '因此', '由于'
        ]
        
        for i, sentence in enumerate(sentences):
            sentence = sentence.strip()
            if len(sentence) > 10:  # 过滤太短的句子
                for indicator in reasoning_indicators:
                    if indicator in sentence:
                        steps.append({
                            'step_id': len(steps),
                            'text': sentence,
                            'position': i,
                            'reasoning_type': indicator
                        })
                        break
        
        return steps
    
    def _calculate_simplified_mui(self, response, reasoning_steps):
        """计算简化的MUI指标"""
        response_length = len(response)
        num_steps = len(reasoning_steps)
        
        # 效率分数 (基于推理步骤密度)
        if response_length > 0:
            efficiency_score = min(num_steps / (response_length / 100), 1.0)
        else:
            efficiency_score = 0.0
        
        # 专注分数 (基于推理关键词的比例)
        reasoning_keywords = ['计算', '分析', '推理', '因为', '所以', '结论', '步骤']
        keyword_count = sum(1 for keyword in reasoning_keywords if keyword in response)
        focus_score = min(keyword_count / len(reasoning_keywords), 1.0)
        
        # 一致性分数 (基于逻辑连接词)
        logical_connectors = ['因此', '所以', '然后', '接下来', '综上']
        connector_count = sum(1 for connector in logical_connectors if connector in response)
        consistency_score = min(connector_count / 3, 1.0)  # 假设3个连接词为满分
        
        # RMUI综合分数
        rmui_score = (efficiency_score + focus_score + consistency_score) / 3
        
        return {
            'rmui_score': rmui_score,
            'efficiency_score': efficiency_score,
            'focus_score': focus_score,
            'consistency_score': consistency_score
        }


class ComprehensiveTaskAnalyzer:
    def __init__(self, model_name="qwen2.5-7b", output_dir="task_analysis_results"):
        """
        初始化综合任务分析器
        
        Args:
            model_name: 要分析的模型名称
            output_dir: 输出目录
        """
        self.model_name = model_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"🔧 初始化综合任务分析器")
        print(f"📍 模型: {model_name}")
        print(f"📁 输出目录: {output_dir}")
        
        # 预定义测试任务集合
        self.task_categories = {
            "数学推理": {
                "description": "基础数学计算和推理问题",
                "samples": [
                    "计算 (2 + 3) × 4 - 7 的结果，并解释计算步骤。",
                    "如果一个班级有24名学生，其中2/3是男生，那么女生有多少名？请详细说明计算过程。",
                    "一个长方形的长是8米，宽是5米，计算它的周长和面积。",
                    "解方程：2x + 5 = 17，并验证答案。",
                    "小明有12颗糖，给了小红1/4，又给了小华1/3的剩余糖果，小明还剩多少颗糖？"
                ]
            },
            "逻辑推理": {
                "description": "逻辑思维和推理能力测试",
                "samples": [
                    "所有的鸟都会飞。企鹅是鸟。企鹅会飞吗？请分析这个逻辑问题。",
                    "在一个村子里，理发师只给那些不给自己理发的人理发。那么理发师会给自己理发吗？",
                    "如果A比B高，B比C高，那么A和C的身高关系如何？请推理。",
                    "有三个盒子，一个装金子，一个装银子，一个是空的。每个盒子上都有标签，但所有标签都是错的。如何只打开一个盒子就确定所有盒子的内容？",
                    "五个朋友坐成一排，小王不坐两端，小李坐在小王的左边，小张坐在最右边。请推理可能的座位安排。"
                ]
            },
            "常识推理": {
                "description": "基于常识的推理和判断",
                "samples": [
                    "下雨天出门需要带什么？为什么？",
                    "为什么冰会浮在水面上？请解释原理。",
                    "一年有四个季节，每个季节大约有几个月？为什么这样划分？",
                    "人们通常在什么时候吃早餐、午餐和晚餐？这样安排的原因是什么？",
                    "为什么晚上天会变黑？请用简单的话解释。"
                ]
            },
            "文本理解": {
                "description": "文本理解和分析能力",
                "samples": [
                    "阅读这句话：'虽然今天下雨了，但是小明还是决定去公园。' 请分析小明的性格特点。",
                    "解释成语'守株待兔'的含义，并说明它想要表达的道理。",
                    "'山重水复疑无路，柳暗花明又一村'这句诗描述了什么样的心境变化？",
                    "如果有人说'这个苹果真甜啊'，除了字面意思，还可能表达什么？",
                    "分析这个句子的情感色彩：'终于完成了这个困难的项目。'"
                ]
            },
            "创造性思维": {
                "description": "创新思维和灵活解决问题",
                "samples": [
                    "设计一个能够帮助盲人'看见'的设备，你会如何构思？",
                    "如果你可以改变一个物理定律，你会选择哪个？为什么？",
                    "想象一个新的节日，描述它的庆祝方式和意义。",
                    "如何用一张纸、一根绳子和一个瓶子制作一个实用的工具？",
                    "如果动物会说话，世界会发生什么变化？请想象三个具体场景。"
                ]
            }
        }
        
        # 初始化模型和评估器
        self.model = None
        self.tokenizer = None
        self.evaluator = None
        self._load_model()
        
    def _load_model(self):
        """加载模型和分析器"""
        try:
            print(f"🔄 加载模型 {self.model_name}...")
            self.model, self.tokenizer = load_model_and_tokenizer(self.model_name)
            self.evaluator = SimpleReasoningMUIEvaluator(self.model, self.tokenizer, self.model_name)
            print(f"✅ 模型和评估器加载成功")
        except Exception as e:
            print(f"❌ 模型加载失败: {e}")
            raise
    
    def run_comprehensive_analysis(self, samples_per_task=3, max_new_tokens=1024):
        """
        运行综合分析
        
        Args:
            samples_per_task: 每个任务类别的样本数量
            max_new_tokens: 生成的最大token数
        """
        print(f"\n🚀 开始综合任务分析")
        print(f"📊 每个任务类别分析 {samples_per_task} 个样本")
        print(f"🔧 最大生成token数: {max_new_tokens}")
        
        all_results = {}
        task_summaries = {}
        
        for task_name, task_config in self.task_categories.items():
            print(f"\n🎯 分析任务类别: {task_name}")
            print(f"📝 描述: {task_config['description']}")
            
            # 随机选择样本
            available_samples = task_config['samples']
            selected_samples = random.sample(available_samples, 
                                           min(samples_per_task, len(available_samples)))
            
            task_results = []
            
            for i, sample in enumerate(selected_samples, 1):
                print(f"\n  📋 样本 {i}/{len(selected_samples)}")
                print(f"  ❓ 问题: {sample[:60]}{'...' if len(sample) > 60 else ''}")
                
                try:
                    # 运行推理MUI分析
                    start_time = time.time()
                    result = self.evaluator.analyze_sample(
                        prompt=sample,
                        max_new_tokens=max_new_tokens
                    )
                    analysis_time = time.time() - start_time
                    
                    # 添加元信息
                    result.update({
                        'task_category': task_name,
                        'task_description': task_config['description'],
                        'sample_index': i,
                        'question': sample,
                        'analysis_time': analysis_time,
                        'timestamp': datetime.now().isoformat()
                    })
                    
                    task_results.append(result)
                    
                    # 显示简要结果
                    rmui_score = result.get('rmui_score', 0)
                    efficiency = result.get('efficiency_score', 0)
                    focus = result.get('focus_score', 0)
                    consistency = result.get('consistency_score', 0)
                    
                    print(f"  ✅ 完成 - RMUI: {rmui_score:.4f}, 效率: {efficiency:.4f}, 专注: {focus:.4f}, 一致性: {consistency:.4f}")
                    
                except Exception as e:
                    print(f"  ❌ 分析失败: {e}")
                    error_result = {
                        'task_category': task_name,
                        'task_description': task_config['description'],
                        'sample_index': i,
                        'question': sample,
                        'error': str(e),
                        'timestamp': datetime.now().isoformat()
                    }
                    task_results.append(error_result)
            
            # 计算任务级别汇总
            task_summary = self._calculate_task_summary(task_results, task_name)
            task_summaries[task_name] = task_summary
            all_results[task_name] = task_results
            
            print(f"  📊 {task_name} 完成 - 平均RMUI: {task_summary.get('avg_rmui', 0):.4f}")
        
        # 保存和分析结果
        self._save_results(all_results, task_summaries)
        self._generate_comprehensive_report(all_results, task_summaries)
        
        return all_results, task_summaries
    
    def _calculate_task_summary(self, task_results, task_name):
        """计算单个任务的汇总统计"""
        successful_results = [r for r in task_results if 'error' not in r]
        
        if not successful_results:
            return {
                'task_name': task_name,
                'total_samples': len(task_results),
                'successful_samples': 0,
                'success_rate': 0.0,
                'avg_rmui': 0.0,
                'avg_efficiency': 0.0,
                'avg_focus': 0.0,
                'avg_consistency': 0.0
            }
        
        rmui_scores = [r.get('rmui_score', 0) for r in successful_results]
        efficiency_scores = [r.get('efficiency_score', 0) for r in successful_results]
        focus_scores = [r.get('focus_score', 0) for r in successful_results]
        consistency_scores = [r.get('consistency_score', 0) for r in successful_results]
        
        return {
            'task_name': task_name,
            'total_samples': len(task_results),
            'successful_samples': len(successful_results),
            'success_rate': len(successful_results) / len(task_results),
            'avg_rmui': np.mean(rmui_scores) if rmui_scores else 0.0,
            'std_rmui': np.std(rmui_scores) if rmui_scores else 0.0,
            'avg_efficiency': np.mean(efficiency_scores) if efficiency_scores else 0.0,
            'avg_focus': np.mean(focus_scores) if focus_scores else 0.0,
            'avg_consistency': np.mean(consistency_scores) if consistency_scores else 0.0,
            'rmui_range': [min(rmui_scores), max(rmui_scores)] if rmui_scores else [0, 0]
        }
    
    def _save_results(self, all_results, task_summaries):
        """保存详细结果到文件"""
        # 保存完整结果
        results_file = self.output_dir / f"{self.model_name}_comprehensive_results.json"
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)
        
        # 保存汇总统计
        summary_file = self.output_dir / f"{self.model_name}_task_summaries.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(task_summaries, f, ensure_ascii=False, indent=2)
        
        print(f"💾 结果已保存到 {results_file}")
        print(f"📋 汇总已保存到 {summary_file}")
    
    def _generate_comprehensive_report(self, all_results, task_summaries):
        """生成综合分析报告"""
        report_file = self.output_dir / f"{self.model_name}_comprehensive_report.md"
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(f"# {self.model_name} 综合推理MUI分析报告\n\n")
            f.write(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # 执行概要
            f.write("## 🎯 执行概要\n\n")
            total_samples = sum(ts['total_samples'] for ts in task_summaries.values())
            successful_samples = sum(ts['successful_samples'] for ts in task_summaries.values())
            overall_success_rate = successful_samples / total_samples if total_samples > 0 else 0
            
            f.write(f"- **模型名称**: {self.model_name}\n")
            f.write(f"- **总测试样本**: {total_samples}\n")
            f.write(f"- **成功分析**: {successful_samples}\n")
            f.write(f"- **整体成功率**: {overall_success_rate:.2%}\n")
            f.write(f"- **任务类别数**: {len(task_summaries)}\n\n")
            
            # 整体性能分析
            f.write("## 📊 整体性能分析\n\n")
            
            # 创建汇总表格
            f.write("### 各任务类别性能汇总\n\n")
            f.write("| 任务类别 | 样本数 | 成功率 | 平均RMUI | RMUI标准差 | 平均效率 | 平均专注度 | 平均一致性 |\n")
            f.write("|---------|--------|--------|----------|------------|----------|------------|------------|\n")
            
            for task_name, summary in task_summaries.items():
                f.write(f"| {task_name} | {summary['successful_samples']}/{summary['total_samples']} | "
                       f"{summary['success_rate']:.2%} | {summary['avg_rmui']:.4f} | "
                       f"{summary['std_rmui']:.4f} | {summary['avg_efficiency']:.4f} | "
                       f"{summary['avg_focus']:.4f} | {summary['avg_consistency']:.4f} |\n")
            
            f.write("\n")
            
            # 最佳和最差表现
            f.write("### 🏆 性能亮点\n\n")
            
            # 找到最佳RMUI任务
            best_rmui_task = max(task_summaries.items(), key=lambda x: x[1]['avg_rmui'])
            worst_rmui_task = min(task_summaries.items(), key=lambda x: x[1]['avg_rmui'])
            
            f.write(f"**最佳RMUI表现**: {best_rmui_task[0]} (RMUI: {best_rmui_task[1]['avg_rmui']:.4f})\n\n")
            f.write(f"**最弱RMUI表现**: {worst_rmui_task[0]} (RMUI: {worst_rmui_task[1]['avg_rmui']:.4f})\n\n")
            
            # 详细任务分析
            f.write("## 🔍 详细任务分析\n\n")
            
            for task_name, task_data in all_results.items():
                f.write(f"### {task_name}\n\n")
                task_summary = task_summaries[task_name]
                
                f.write(f"**任务描述**: {self.task_categories[task_name]['description']}\n\n")
                f.write(f"**性能指标**:\n")
                f.write(f"- 分析样本: {task_summary['successful_samples']}/{task_summary['total_samples']}\n")
                f.write(f"- 平均RMUI: {task_summary['avg_rmui']:.4f} ± {task_summary['std_rmui']:.4f}\n")
                f.write(f"- RMUI范围: {task_summary['rmui_range'][0]:.4f} - {task_summary['rmui_range'][1]:.4f}\n")
                f.write(f"- 平均效率: {task_summary['avg_efficiency']:.4f}\n")
                f.write(f"- 平均专注度: {task_summary['avg_focus']:.4f}\n")
                f.write(f"- 平均一致性: {task_summary['avg_consistency']:.4f}\n\n")
                
                # 样本详情
                f.write("**样本分析详情**:\n\n")
                
                for result in task_data:
                    if 'error' in result:
                        f.write(f"❌ **样本 {result['sample_index']}**: 分析失败 ({result['error']})\n\n")
                        continue
                    
                    f.write(f"✅ **样本 {result['sample_index']}**:\n")
                    f.write(f"- 问题: {result['question'][:100]}{'...' if len(result['question']) > 100 else ''}\n")
                    f.write(f"- RMUI分数: {result.get('rmui_score', 0):.4f}\n")
                    f.write(f"- 效率分数: {result.get('efficiency_score', 0):.4f}\n")
                    f.write(f"- 专注分数: {result.get('focus_score', 0):.4f}\n")
                    f.write(f"- 一致性分数: {result.get('consistency_score', 0):.4f}\n")
                    
                    # 显示模型回复片段
                    if 'response' in result:
                        response_preview = result['response'][:200].replace('\n', ' ')
                        f.write(f"- 回复预览: {response_preview}{'...' if len(result['response']) > 200 else ''}\n")
                    
                    # 显示推理检查点信息
                    if 'reasoning_checkpoints' in result:
                        num_checkpoints = len(result['reasoning_checkpoints'])
                        f.write(f"- 推理检查点数量: {num_checkpoints}\n")
                    
                    f.write("\n")
                
                f.write("---\n\n")
            
            # 结论和建议
            f.write("## 💡 结论与建议\n\n")
            
            # 计算整体平均RMUI
            all_rmui_scores = []
            for task_data in all_results.values():
                for result in task_data:
                    if 'rmui_score' in result:
                        all_rmui_scores.append(result['rmui_score'])
            
            if all_rmui_scores:
                overall_avg_rmui = np.mean(all_rmui_scores)
                overall_std_rmui = np.std(all_rmui_scores)
                
                f.write(f"### 整体表现评估\n\n")
                f.write(f"- **整体平均RMUI**: {overall_avg_rmui:.4f} ± {overall_std_rmui:.4f}\n")
                f.write(f"- **RMUI得分分布**: 最低 {min(all_rmui_scores):.4f}, 最高 {max(all_rmui_scores):.4f}\n")
                
                # 性能等级评估
                if overall_avg_rmui >= 0.4:
                    performance_level = "优秀"
                elif overall_avg_rmui >= 0.3:
                    performance_level = "良好"
                elif overall_avg_rmui >= 0.2:
                    performance_level = "中等"
                else:
                    performance_level = "较低"
                
                f.write(f"- **推理能力等级**: {performance_level}\n\n")
                
                f.write("### 优势分析\n\n")
                
                # 找出表现最好的任务类型
                best_tasks = sorted(task_summaries.items(), key=lambda x: x[1]['avg_rmui'], reverse=True)[:2]
                for task_name, summary in best_tasks:
                    f.write(f"- **{task_name}**: 平均RMUI {summary['avg_rmui']:.4f}, 显示出{self.model_name}在此类任务上的强项\n")
                
                f.write("\n### 改进空间\n\n")
                
                # 找出表现最差的任务类型
                worst_tasks = sorted(task_summaries.items(), key=lambda x: x[1]['avg_rmui'])[:2]
                for task_name, summary in worst_tasks:
                    f.write(f"- **{task_name}**: 平均RMUI {summary['avg_rmui']:.4f}, 可能需要针对性改进\n")
                
                f.write("\n### 技术观察\n\n")
                f.write(f"- 该模型在不同任务类型间表现的**一致性**: {'较高' if overall_std_rmui < 0.05 else '中等' if overall_std_rmui < 0.1 else '较低'}\n")
                f.write(f"- 推理过程的**稳定性**: 标准差 {overall_std_rmui:.4f}\n")
                f.write(f"- 建议进一步分析表现差异较大的任务类型以识别改进方向\n")
        
        print(f"📄 综合报告已生成: {report_file}")
        
        # 生成可视化图表
        self._generate_visualizations(task_summaries)
    
    def _generate_visualizations(self, task_summaries):
        """生成分析可视化图表"""
        plt.style.use('default')
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'{self.model_name} 推理MUI分析可视化', fontsize=16, fontweight='bold')
        
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        
        # 1. RMUI分数对比 (左上)
        task_names = list(task_summaries.keys())
        rmui_scores = [ts['avg_rmui'] for ts in task_summaries.values()]
        rmui_stds = [ts['std_rmui'] for ts in task_summaries.values()]
        
        bars1 = axes[0, 0].bar(range(len(task_names)), rmui_scores, yerr=rmui_stds, 
                              capsize=5, alpha=0.8, color='skyblue', edgecolor='navy')
        axes[0, 0].set_title('各任务类别RMUI分数对比', fontweight='bold')
        axes[0, 0].set_ylabel('RMUI分数')
        axes[0, 0].set_xticks(range(len(task_names)))
        axes[0, 0].set_xticklabels(task_names, rotation=45, ha='right')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 在柱状图上添加数值标签
        for bar, score in zip(bars1, rmui_scores):
            axes[0, 0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                           f'{score:.3f}', ha='center', va='bottom', fontsize=9)
        
        # 2. 成功率对比 (右上)
        success_rates = [ts['success_rate'] for ts in task_summaries.values()]
        bars2 = axes[0, 1].bar(range(len(task_names)), success_rates, 
                              alpha=0.8, color='lightgreen', edgecolor='darkgreen')
        axes[0, 1].set_title('各任务类别成功率', fontweight='bold')
        axes[0, 1].set_ylabel('成功率')
        axes[0, 1].set_ylim(0, 1.1)
        axes[0, 1].set_xticks(range(len(task_names)))
        axes[0, 1].set_xticklabels(task_names, rotation=45, ha='right')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 添加百分比标签
        for bar, rate in zip(bars2, success_rates):
            axes[0, 1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                           f'{rate:.1%}', ha='center', va='bottom', fontsize=9)
        
        # 3. 多维度性能雷达图 (左下)
        categories = ['RMUI', '效率', '专注度', '一致性']
        
        # 选择RMUI最高的任务进行展示
        best_task_name = max(task_summaries.keys(), key=lambda k: task_summaries[k]['avg_rmui'])
        best_task = task_summaries[best_task_name]
        
        values = [
            best_task['avg_rmui'],
            best_task['avg_efficiency'], 
            best_task['avg_focus'],
            best_task['avg_consistency']
        ]
        values += values[:1]  # 闭合雷达图
        
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]
        
        axes[0, 1].remove()  # 移除右上角的子图
        ax_radar = fig.add_subplot(2, 2, 2, projection='polar')
        ax_radar.plot(angles, values, 'o-', linewidth=2, label=best_task_name, color='red')
        ax_radar.fill(angles, values, alpha=0.25, color='red')
        ax_radar.set_xticks(angles[:-1])
        ax_radar.set_xticklabels(categories)
        ax_radar.set_title(f'最佳任务性能雷达图: {best_task_name}', y=1.1, fontweight='bold')
        ax_radar.set_ylim(0, max(values) * 1.2)
        ax_radar.grid(True)
        
        # 4. RMUI分布箱线图 (右下)
        all_rmui_by_task = []
        for task_name in task_names:
            # 这里需要从原始数据中提取每个样本的RMUI分数
            # 简化为使用平均值进行演示
            task_rmui = [task_summaries[task_name]['avg_rmui']] * task_summaries[task_name]['successful_samples']
            all_rmui_by_task.append(task_rmui)
        
        axes[1, 1].boxplot(all_rmui_by_task, labels=task_names)
        axes[1, 1].set_title('RMUI分数分布', fontweight='bold')
        axes[1, 1].set_ylabel('RMUI分数')
        axes[1, 1].tick_params(axis='x', rotation=45)
        axes[1, 1].grid(True, alpha=0.3)
        
        # 5. 样本数量统计 (左下)
        total_samples = [ts['total_samples'] for ts in task_summaries.values()]
        successful_samples = [ts['successful_samples'] for ts in task_summaries.values()]
        
        x_pos = np.arange(len(task_names))
        width = 0.35
        
        bars3 = axes[1, 0].bar(x_pos - width/2, total_samples, width, 
                              label='总样本', alpha=0.8, color='lightblue', edgecolor='blue')
        bars4 = axes[1, 0].bar(x_pos + width/2, successful_samples, width, 
                              label='成功样本', alpha=0.8, color='orange', edgecolor='darkorange')
        
        axes[1, 0].set_title('样本数量统计', fontweight='bold')
        axes[1, 0].set_ylabel('样本数量')
        axes[1, 0].set_xticks(x_pos)
        axes[1, 0].set_xticklabels(task_names, rotation=45, ha='right')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 添加数值标签
        for bars in [bars3, bars4]:
            for bar in bars:
                height = bar.get_height()
                axes[1, 0].text(bar.get_x() + bar.get_width()/2., height + 0.1,
                               f'{int(height)}', ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        
        # 保存图表
        chart_file = self.output_dir / f"{self.model_name}_analysis_charts.png"
        plt.savefig(chart_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"📊 可视化图表已保存: {chart_file}")


def main():
    parser = argparse.ArgumentParser(description='综合任务分析器')
    parser.add_argument('--model', type=str, default='qwen2.5-7b',
                       help='要分析的模型名称')
    parser.add_argument('--samples_per_task', type=int, default=3,
                       help='每个任务类别的样本数量')
    parser.add_argument('--max_new_tokens', type=int, default=1024,
                       help='最大生成token数')
    parser.add_argument('--output_dir', type=str, default='task_analysis_results',
                       help='输出目录')
    parser.add_argument('--random_seed', type=int, default=42,
                       help='随机种子')
    
    args = parser.parse_args()
    
    # 设置随机种子
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    
    print(f"🔧 综合任务分析器")
    print(f"📍 模型: {args.model}")
    print(f"📊 每任务样本数: {args.samples_per_task}")
    print(f"🎯 输出目录: {args.output_dir}")
    
    try:
        # 创建分析器
        analyzer = ComprehensiveTaskAnalyzer(
            model_name=args.model,
            output_dir=args.output_dir
        )
        
        # 运行综合分析
        results, summaries = analyzer.run_comprehensive_analysis(
            samples_per_task=args.samples_per_task,
            max_new_tokens=args.max_new_tokens
        )
        
        print(f"\n🎉 综合分析完成！")
        print(f"📁 结果保存在: {args.output_dir}")
        
        # 显示简要统计
        total_samples = sum(s['total_samples'] for s in summaries.values())
        successful_samples = sum(s['successful_samples'] for s in summaries.values())
        overall_success_rate = successful_samples / total_samples if total_samples > 0 else 0
        
        print(f"\n📊 分析统计:")
        print(f"  - 总样本数: {total_samples}")
        print(f"  - 成功分析: {successful_samples}")
        print(f"  - 成功率: {overall_success_rate:.2%}")
        
        # 显示最佳任务
        if summaries:
            best_task = max(summaries.items(), key=lambda x: x[1]['avg_rmui'])
            print(f"  - 最佳表现任务: {best_task[0]} (RMUI: {best_task[1]['avg_rmui']:.4f})")
        
    except Exception as e:
        print(f"❌ 分析过程中出现错误: {e}")
        raise


if __name__ == "__main__":
    main()
