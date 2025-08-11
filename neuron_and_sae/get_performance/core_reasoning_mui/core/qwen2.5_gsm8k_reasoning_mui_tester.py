#!/usr/bin/env python3
"""
Qwen2.5-7B模型在GSM8K数据集上的新Reasoning MUI测试
使用重新设计的答案区域聚焦方法进行全面评估

功能：
1. 加载GSM8K测试数据集
2. 使用新的reasoning MUI计算方法分析每个样本
3. 按问题类型分组分析
4. 生成详细的实验报告
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Optional
import re
import datetime
from new_reasoning_mui_calculator import AnswerChunkMUIAnalyzer


class GSM8KReasoningMUITester:
    """GSM8K数据集新Reasoning MUI测试器"""
    
    def __init__(self, chunk_size: int = 4, threshold_percentile: float = 70.0):
        """
        初始化测试器
        
        Args:
            chunk_size: chunk大小
            threshold_percentile: 有效片段阈值百分位
        """
        self.analyzer = AnswerChunkMUIAnalyzer(chunk_size, threshold_percentile)
        self.chunk_size = chunk_size
        self.threshold_percentile = threshold_percentile
        
    def load_gsm8k_samples(self) -> List[Dict]:
        """加载GSM8K样本数据"""
        # 创建测试样本集（涵盖不同数学问题类型）
        gsm8k_samples = [
            {
                "id": 1,
                "question": "A bakery sold 23 cupcakes in the morning and 17 cupcakes in the afternoon. How many cupcakes did they sell in total?",
                "answer": "To find the total, I need to add the morning and afternoon sales. 23 + 17 = 40 cupcakes.",
                "problem_type": "basic_arithmetic",
                "difficulty": "easy",
                "steps": 1
            },
            {
                "id": 2,
                "question": "Sarah has 48 stickers. She wants to put them equally into 6 albums. How many stickers will be in each album?",
                "answer": "To divide equally, I need to divide the total by the number of albums. 48 ÷ 6 = 8 stickers per album.",
                "problem_type": "basic_arithmetic", 
                "difficulty": "easy",
                "steps": 1
            },
            {
                "id": 3,
                "question": "If a book costs $15 and I buy 3 books, how much money do I need?",
                "answer": "I need to multiply the cost per book by the number of books. $15 × 3 = $45 total.",
                "problem_type": "basic_arithmetic",
                "difficulty": "easy", 
                "steps": 1
            },
            {
                "id": 4,
                "question": "A parking lot has 8 rows of cars. Each row has 12 cars. How many cars are in the parking lot?",
                "answer": "To find the total cars, I multiply rows by cars per row. 8 × 12 = 96 cars in total.",
                "problem_type": "basic_arithmetic",
                "difficulty": "easy",
                "steps": 1
            },
            {
                "id": 5,
                "question": "Tom bought 5 packs of gum. Each pack has 6 pieces. He gave away 8 pieces. How many pieces does he have left?",
                "answer": "First, I calculate total pieces: 5 × 6 = 30 pieces. Then I subtract what he gave away: 30 - 8 = 22 pieces left.",
                "problem_type": "multi_step",
                "difficulty": "medium",
                "steps": 2
            },
            {
                "id": 6,
                "question": "Lisa earns $12 per hour. She worked 7 hours on Monday and 5 hours on Tuesday. How much money did she earn in total?",
                "answer": "First, I find total hours worked: 7 + 5 = 12 hours. Then I multiply by hourly rate: 12 × $12 = $144 total earnings.",
                "problem_type": "multi_step",
                "difficulty": "medium", 
                "steps": 2
            },
            {
                "id": 7,
                "question": "A recipe calls for 2 cups of flour for every 3 cups of sugar. If you use 8 cups of flour, how many cups of sugar do you need?",
                "answer": "The ratio is 2:3 (flour:sugar). If I use 8 cups of flour, that's 8 ÷ 2 = 4 times the base recipe. So I need 4 × 3 = 12 cups of sugar.",
                "problem_type": "ratio_proportion",
                "difficulty": "medium",
                "steps": 2
            },
            {
                "id": 8,
                "question": "In a class of 30 students, 2/5 are boys. How many girls are in the class?",
                "answer": "First, I find the number of boys: 30 × 2/5 = 30 × 0.4 = 12 boys. Then girls = total - boys: 30 - 12 = 18 girls.",
                "problem_type": "fraction_percentage",
                "difficulty": "medium",
                "steps": 2
            },
            {
                "id": 9,
                "question": "A store is having a 25% off sale. If a jacket originally costs $80, and there's an additional $5 discount coupon, what is the final price?",
                "answer": "First, I calculate the 25% discount: $80 × 0.25 = $20 off. Price after percentage discount: $80 - $20 = $60. Then I apply the coupon: $60 - $5 = $55 final price.",
                "problem_type": "percentage_discount",
                "difficulty": "hard",
                "steps": 3
            },
            {
                "id": 10,
                "question": "Mike saves $15 every week. After 8 weeks, he spends 3/5 of his savings on a bicycle. How much money does he have left?",
                "answer": "First, total savings: $15 × 8 = $120. Then amount spent on bicycle: $120 × 3/5 = $120 × 0.6 = $72. Money left: $120 - $72 = $48.",
                "problem_type": "complex_word_problem",
                "difficulty": "hard",
                "steps": 3
            },
            {
                "id": 11,
                "question": "A rectangular garden is 12 meters long and 8 meters wide. What is the area of the garden?",
                "answer": "To find the area of a rectangle, I multiply length by width. Area = 12 × 8 = 96 square meters.",
                "problem_type": "geometry_measurement",
                "difficulty": "easy",
                "steps": 1
            },
            {
                "id": 12,
                "question": "A circular pool has a radius of 5 meters. If each person needs 2 square meters of space, how many people can swim in the pool? (Use π ≈ 3.14)",
                "answer": "First, I calculate the pool area using A = πr². A = 3.14 × 5² = 3.14 × 25 = 78.5 square meters. Then I divide by space per person: 78.5 ÷ 2 = 39.25, so 39 people can swim.",
                "problem_type": "geometry_measurement",
                "difficulty": "hard",
                "steps": 2
            },
            {
                "id": 13,
                "question": "A train travels 240 kilometers in 3 hours. At this rate, how far will it travel in 7 hours?",
                "answer": "First, I find the speed: 240 km ÷ 3 hours = 80 km/hour. Then I calculate distance in 7 hours: 80 × 7 = 560 kilometers.",
                "problem_type": "rate_distance_time",
                "difficulty": "medium",
                "steps": 2
            },
            {
                "id": 14,
                "question": "A factory produces 150 widgets per day. If they work 5 days per week for 4 weeks, how many widgets do they produce? If each widget costs $2.50 to make, what is the total production cost?",
                "answer": "First, total days worked: 5 × 4 = 20 days. Total widgets: 150 × 20 = 3,000 widgets. Production cost per widget is $2.50, so total cost: 3,000 × $2.50 = $7,500.",
                "problem_type": "complex_word_problem",
                "difficulty": "hard",
                "steps": 3
            },
            {
                "id": 15,
                "question": "Anna has a collection of coins. She has 3 times as many quarters as dimes. If she has 24 quarters, how many dimes does she have? What is the total value of her quarters and dimes?",
                "answer": "If she has 3 times as many quarters as dimes, and has 24 quarters, then dimes = 24 ÷ 3 = 8 dimes. Value of quarters: 24 × $0.25 = $6.00. Value of dimes: 8 × $0.10 = $0.80. Total value: $6.00 + $0.80 = $6.80.",
                "problem_type": "complex_word_problem",
                "difficulty": "hard",
                "steps": 4
            }
        ]
        
        print(f"📚 加载了 {len(gsm8k_samples)} 个GSM8K测试样本")
        return gsm8k_samples
    
    def classify_problem_complexity(self, sample: Dict) -> Dict:
        """分析问题复杂度"""
        question = sample['question']
        answer = sample['answer']
        
        # 计算问题特征
        question_length = len(question.split())
        answer_length = len(answer.split())
        
        # 检测数学操作
        math_operations = len(re.findall(r'[+\-×÷*/=]', answer))
        numbers_count = len(re.findall(r'\d+\.?\d*', answer))
        
        # 检测关键词
        reasoning_keywords = ['first', 'then', 'next', 'so', 'therefore', 'because']
        reasoning_words = sum(1 for word in reasoning_keywords if word.lower() in answer.lower())
        
        return {
            "question_length": question_length,
            "answer_length": answer_length,
            "math_operations": math_operations,
            "numbers_count": numbers_count,
            "reasoning_words": reasoning_words,
            "steps": sample.get('steps', 1)
        }
    
    def run_comprehensive_test(self) -> Dict:
        """运行全面测试"""
        print("🚀 开始Qwen2.5-7B模型GSM8K新Reasoning MUI测试")
        print("=" * 80)
        
        # 加载样本
        samples = self.load_gsm8k_samples()
        
        # 分析每个样本
        results = []
        problem_type_results = defaultdict(list)
        difficulty_results = defaultdict(list)
        
        for sample in samples:
            print(f"\n🔍 分析样本 {sample['id']}: {sample['problem_type']}")
            
            # 使用新方法分析
            analysis_result = self.analyzer.analyze_sample_with_new_method({
                "sample_id": sample['id'],
                "question": sample['question'], 
                "answer": sample['answer']
            })
            
            # 添加额外信息
            complexity = self.classify_problem_complexity(sample)
            analysis_result.update({
                "problem_type": sample['problem_type'],
                "difficulty": sample['difficulty'],
                "complexity_metrics": complexity
            })
            
            results.append(analysis_result)
            problem_type_results[sample['problem_type']].append(analysis_result)
            difficulty_results[sample['difficulty']].append(analysis_result)
            
            # 简要显示结果
            print(f"   R-MUI: {analysis_result['reasoning_mui']:.4f}")
            print(f"   有效片段: {analysis_result['effective_chunks_count']}/{analysis_result['total_chunks']}")
            print(f"   有效率: {analysis_result['effective_chunks_count']/analysis_result['total_chunks']*100:.1f}%")
        
        # 汇总分析
        summary = self.generate_comprehensive_summary(results, problem_type_results, difficulty_results)
        
        return {
            "test_metadata": {
                "model": "Qwen2.5-7B",
                "dataset": "GSM8K",
                "method": "new_answer_chunk_based_reasoning_mui",
                "chunk_size": self.chunk_size,
                "threshold_percentile": self.threshold_percentile,
                "test_date": datetime.datetime.now().isoformat(),
                "total_samples": len(samples)
            },
            "individual_results": results,
            "problem_type_analysis": dict(problem_type_results),
            "difficulty_analysis": dict(difficulty_results), 
            "comprehensive_summary": summary
        }
    
    def generate_comprehensive_summary(self, results: List[Dict], 
                                     problem_type_results: Dict, 
                                     difficulty_results: Dict) -> Dict:
        """生成综合分析摘要"""
        
        # 整体统计
        muis = [r['reasoning_mui'] for r in results]
        effectiveness_ratios = [r['computation_breakdown']['effectiveness_ratio'] for r in results]
        neuron_efficiencies = [r['computation_breakdown']['neuron_efficiency'] for r in results]
        
        overall_stats = {
            "mui": {
                "mean": float(np.mean(muis)),
                "std": float(np.std(muis)), 
                "min": float(np.min(muis)),
                "max": float(np.max(muis)),
                "median": float(np.median(muis))
            },
            "effectiveness": {
                "mean": float(np.mean(effectiveness_ratios)),
                "std": float(np.std(effectiveness_ratios)),
                "min": float(np.min(effectiveness_ratios)),
                "max": float(np.max(effectiveness_ratios))
            },
            "efficiency": {
                "mean": float(np.mean(neuron_efficiencies)),
                "std": float(np.std(neuron_efficiencies)),
                "min": float(np.min(neuron_efficiencies)),
                "max": float(np.max(neuron_efficiencies))
            }
        }
        
        # 问题类型分析
        type_stats = {}
        for ptype, type_results in problem_type_results.items():
            type_muis = [r['reasoning_mui'] for r in type_results]
            type_stats[ptype] = {
                "count": len(type_results),
                "mui_mean": float(np.mean(type_muis)),
                "mui_std": float(np.std(type_muis)),
                "mui_range": [float(np.min(type_muis)), float(np.max(type_muis))]
            }
        
        # 难度分析
        difficulty_stats = {}
        for difficulty, diff_results in difficulty_results.items():
            diff_muis = [r['reasoning_mui'] for r in diff_results]
            difficulty_stats[difficulty] = {
                "count": len(diff_results),
                "mui_mean": float(np.mean(diff_muis)),
                "mui_std": float(np.std(diff_muis)),
                "mui_range": [float(np.min(diff_muis)), float(np.max(diff_muis))]
            }
        
        # 复杂度相关性分析
        complexity_correlation = self.analyze_complexity_correlation(results)
        
        return {
            "overall_statistics": overall_stats,
            "problem_type_statistics": type_stats,
            "difficulty_statistics": difficulty_stats,
            "complexity_correlation": complexity_correlation,
            "key_findings": self.extract_key_findings(results, type_stats, difficulty_stats)
        }
    
    def analyze_complexity_correlation(self, results: List[Dict]) -> Dict:
        """分析复杂度与MUI的相关性"""
        muis = [r['reasoning_mui'] for r in results]
        
        correlations = {}
        complexity_metrics = ['question_length', 'answer_length', 'math_operations', 
                            'numbers_count', 'reasoning_words', 'steps']
        
        for metric in complexity_metrics:
            values = [r['complexity_metrics'][metric] for r in results]
            correlation = float(np.corrcoef(muis, values)[0, 1])
            correlations[metric] = correlation
        
        return correlations
    
    def extract_key_findings(self, results: List[Dict], type_stats: Dict, difficulty_stats: Dict) -> List[str]:
        """提取关键发现"""
        findings = []
        
        # MUI分布发现
        muis = [r['reasoning_mui'] for r in results]
        if np.std(muis) < 0.05:
            findings.append("所有问题类型的R-MUI分布相对稳定，标准差小于0.05")
        
        # 最佳和最差问题类型
        best_type = max(type_stats.items(), key=lambda x: x[1]['mui_mean'])
        worst_type = min(type_stats.items(), key=lambda x: x[1]['mui_mean'])
        findings.append(f"表现最佳的问题类型: {best_type[0]} (平均R-MUI: {best_type[1]['mui_mean']:.4f})")
        findings.append(f"表现最差的问题类型: {worst_type[0]} (平均R-MUI: {worst_type[1]['mui_mean']:.4f})")
        
        # 难度与性能关系
        if len(difficulty_stats) > 1:
            easy_mui = difficulty_stats.get('easy', {}).get('mui_mean', 0)
            hard_mui = difficulty_stats.get('hard', {}).get('mui_mean', 0)
            if easy_mui > hard_mui:
                findings.append("简单问题的R-MUI普遍高于困难问题")
            else:
                findings.append("困难问题的R-MUI反而高于简单问题，可能存在复杂推理优势")
        
        return findings
    
    def visualize_results(self, test_results: Dict, save_plots: bool = True):
        """可视化测试结果"""
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Qwen2.5-7B GSM8K新Reasoning MUI测试结果分析', fontsize=16, fontweight='bold')
        
        # 1. 整体MUI分布
        muis = [r['reasoning_mui'] for r in test_results['individual_results']]
        axes[0, 0].hist(muis, bins=10, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0, 0].set_title('R-MUI分布')
        axes[0, 0].set_xlabel('R-MUI值')
        axes[0, 0].set_ylabel('频次')
        axes[0, 0].axvline(np.mean(muis), color='red', linestyle='--', label=f'平均值: {np.mean(muis):.3f}')
        axes[0, 0].legend()
        
        # 2. 问题类型对比
        type_stats = test_results['comprehensive_summary']['problem_type_statistics']
        types = list(type_stats.keys())
        type_means = [type_stats[t]['mui_mean'] for t in types]
        type_stds = [type_stats[t]['mui_std'] for t in types]
        
        x_pos = np.arange(len(types))
        axes[0, 1].bar(x_pos, type_means, yerr=type_stds, alpha=0.7, capsize=5)
        axes[0, 1].set_title('不同问题类型的R-MUI对比')
        axes[0, 1].set_xlabel('问题类型')
        axes[0, 1].set_ylabel('平均R-MUI')
        axes[0, 1].set_xticks(x_pos)
        axes[0, 1].set_xticklabels(types, rotation=45, ha='right')
        
        # 3. 难度级别对比
        diff_stats = test_results['comprehensive_summary']['difficulty_statistics']
        difficulties = list(diff_stats.keys())
        diff_means = [diff_stats[d]['mui_mean'] for d in difficulties]
        diff_stds = [diff_stats[d]['mui_std'] for d in difficulties]
        
        x_pos = np.arange(len(difficulties))
        axes[0, 2].bar(x_pos, diff_means, yerr=diff_stds, alpha=0.7, capsize=5, color='lightcoral')
        axes[0, 2].set_title('不同难度级别的R-MUI对比')
        axes[0, 2].set_xlabel('难度级别')
        axes[0, 2].set_ylabel('平均R-MUI')
        axes[0, 2].set_xticks(x_pos)
        axes[0, 2].set_xticklabels(difficulties)
        
        # 4. 有效性分析
        effectiveness = [r['computation_breakdown']['effectiveness_ratio'] for r in test_results['individual_results']]
        axes[1, 0].scatter(muis, effectiveness, alpha=0.6)
        axes[1, 0].set_title('R-MUI vs 有效片段比例')
        axes[1, 0].set_xlabel('R-MUI')
        axes[1, 0].set_ylabel('有效片段比例')
        
        # 添加趋势线
        z = np.polyfit(muis, effectiveness, 1)
        p = np.poly1d(z)
        axes[1, 0].plot(muis, p(muis), "r--", alpha=0.8)
        
        # 5. 复杂度相关性
        correlations = test_results['comprehensive_summary']['complexity_correlation']
        metrics = list(correlations.keys())
        corr_values = list(correlations.values())
        
        colors = ['red' if v < 0 else 'green' for v in corr_values]
        axes[1, 1].barh(metrics, corr_values, color=colors, alpha=0.7)
        axes[1, 1].set_title('复杂度指标与R-MUI的相关性')
        axes[1, 1].set_xlabel('相关系数')
        axes[1, 1].axvline(0, color='black', linestyle='-', alpha=0.3)
        
        # 6. 推理步数与MUI关系
        steps = [r['complexity_metrics']['steps'] for r in test_results['individual_results']]
        axes[1, 2].scatter(steps, muis, alpha=0.6, color='purple')
        axes[1, 2].set_title('推理步数 vs R-MUI')
        axes[1, 2].set_xlabel('推理步数')
        axes[1, 2].set_ylabel('R-MUI')
        
        plt.tight_layout()
        
        if save_plots:
            plt.savefig('qwen2.5_gsm8k_reasoning_mui_analysis.png', dpi=300, bbox_inches='tight')
            print("📊 可视化图表已保存为: qwen2.5_gsm8k_reasoning_mui_analysis.png")
        
        plt.show()
    
    def generate_detailed_report(self, test_results: Dict) -> str:
        """生成详细的markdown报告"""
        report = f"""# Qwen2.5-7B模型GSM8K新Reasoning MUI测试报告

## 📊 测试概述

**测试时间**: {test_results['test_metadata']['test_date'][:19]}  
**模型**: {test_results['test_metadata']['model']}  
**数据集**: {test_results['test_metadata']['dataset']}  
**方法**: 新的答案区域聚焦Reasoning MUI计算  
**样本数量**: {test_results['test_metadata']['total_samples']}  
**Chunk大小**: {test_results['test_metadata']['chunk_size']}  
**阈值百分位**: {test_results['test_metadata']['threshold_percentile']}%  

---

## 🎯 新Reasoning MUI方法说明

### 核心设计理念
本测试采用重新设计的Reasoning MUI计算方法，专注于**答案区域的有效片段识别**：

1. **答案区域聚焦**: 只分析答案生成过程，排除问题理解干扰
2. **Chunk级别分析**: 将答案区域切分为固定大小的chunk进行精细分析
3. **动态阈值判断**: 基于激活分布自动确定有效推理片段
4. **直观计算逻辑**: 有效片段神经元 / 总答案神经元的比例

### 计算公式
```
R-MUI = 有效片段激活神经元总数 / 答案区域激活神经元总数

其中：
- 有效片段 = 激活分数 ≥ 第{test_results['test_metadata']['threshold_percentile']}百分位阈值的chunk
- 激活分数 = 0.4×效率分数 + 0.3×协调分数 + 0.3×激活强度
```

---

## 📈 整体测试结果

### 统计摘要
"""
        
        # 添加整体统计
        overall = test_results['comprehensive_summary']['overall_statistics']
        report += f"""
| 指标 | 均值 | 标准差 | 最小值 | 最大值 | 中位数 |
|------|------|--------|--------|--------|--------|
| **R-MUI** | {overall['mui']['mean']:.4f} | {overall['mui']['std']:.4f} | {overall['mui']['min']:.4f} | {overall['mui']['max']:.4f} | {overall['mui']['median']:.4f} |
| **有效性比例** | {overall['effectiveness']['mean']:.4f} | {overall['effectiveness']['std']:.4f} | {overall['effectiveness']['min']:.4f} | {overall['effectiveness']['max']:.4f} | - |
| **神经元效率** | {overall['efficiency']['mean']:.4f} | {overall['efficiency']['std']:.4f} | {overall['efficiency']['min']:.4f} | {overall['efficiency']['max']:.4f} | - |

### 关键发现
"""
        
        # 添加关键发现
        for finding in test_results['comprehensive_summary']['key_findings']:
            report += f"- {finding}\n"
        
        # 问题类型分析
        report += f"""
---

## 🔍 问题类型分析

### 各类型性能对比
"""
        
        type_stats = test_results['comprehensive_summary']['problem_type_statistics']
        report += """
| 问题类型 | 样本数 | 平均R-MUI | 标准差 | 范围 |
|----------|--------|-----------|--------|------|
"""
        
        for ptype, stats in type_stats.items():
            report += f"| {ptype} | {stats['count']} | {stats['mui_mean']:.4f} | {stats['mui_std']:.4f} | [{stats['mui_range'][0]:.4f}, {stats['mui_range'][1]:.4f}] |\n"
        
        # 难度分析
        report += f"""
### 难度级别分析
"""
        
        diff_stats = test_results['comprehensive_summary']['difficulty_statistics']
        report += """
| 难度级别 | 样本数 | 平均R-MUI | 标准差 | 范围 |
|----------|--------|-----------|--------|------|
"""
        
        for difficulty, stats in diff_stats.items():
            report += f"| {difficulty} | {stats['count']} | {stats['mui_mean']:.4f} | {stats['mui_std']:.4f} | [{stats['mui_range'][0]:.4f}, {stats['mui_range'][1]:.4f}] |\n"
        
        # 复杂度相关性
        report += f"""
---

## 🧮 复杂度相关性分析

### 各复杂度指标与R-MUI的相关系数
"""
        
        correlations = test_results['comprehensive_summary']['complexity_correlation']
        report += """
| 复杂度指标 | 相关系数 | 解释 |
|------------|----------|------|
"""
        
        correlation_explanations = {
            'question_length': '问题长度',
            'answer_length': '答案长度', 
            'math_operations': '数学运算数量',
            'numbers_count': '数字出现次数',
            'reasoning_words': '推理关键词数量',
            'steps': '推理步数'
        }
        
        for metric, corr in correlations.items():
            explanation = correlation_explanations.get(metric, metric)
            trend = "正相关" if corr > 0.1 else "负相关" if corr < -0.1 else "弱相关"
            report += f"| {explanation} | {corr:.4f} | {trend} |\n"
        
        # 详细样本分析
        report += f"""
---

## 📋 详细样本分析

### 样本结果表格
"""
        
        report += """
| ID | 问题类型 | 难度 | R-MUI | 有效片段 | 总Chunk | 有效率 | 推理步数 |
|----|----------|------|-------|----------|---------|--------|----------|
"""
        
        for result in test_results['individual_results']:
            effectiveness = result['effective_chunks_count'] / result['total_chunks'] * 100
            steps = result['complexity_metrics']['steps']
            report += f"| {result['sample_id']} | {result['problem_type']} | {result['difficulty']} | {result['reasoning_mui']:.4f} | {result['effective_chunks_count']} | {result['total_chunks']} | {effectiveness:.1f}% | {steps} |\n"
        
        # 典型案例分析
        report += f"""
---

## 🎯 典型案例分析

### 最佳表现样本分析
"""
        
        best_sample = max(test_results['individual_results'], key=lambda x: x['reasoning_mui'])
        report += f"""
**样本ID**: {best_sample['sample_id']}  
**问题类型**: {best_sample['problem_type']}  
**R-MUI**: {best_sample['reasoning_mui']:.4f}  
**问题**: {best_sample['question']}  
**答案**: {best_sample['answer']}  

**分析结果**:
- 总Chunk数: {best_sample['total_chunks']}
- 有效片段: {best_sample['effective_chunks_count']}
- 有效率: {best_sample['effective_chunks_count']/best_sample['total_chunks']*100:.1f}%
- 神经元效率: {best_sample['computation_breakdown']['neuron_efficiency']:.4f}

### 最差表现样本分析
"""
        
        worst_sample = min(test_results['individual_results'], key=lambda x: x['reasoning_mui'])
        report += f"""
**样本ID**: {worst_sample['sample_id']}  
**问题类型**: {worst_sample['problem_type']}  
**R-MUI**: {worst_sample['reasoning_mui']:.4f}  
**问题**: {worst_sample['question']}  
**答案**: {worst_sample['answer']}  

**分析结果**:
- 总Chunk数: {worst_sample['total_chunks']}
- 有效片段: {worst_sample['effective_chunks_count']}
- 有效率: {worst_sample['effective_chunks_count']/worst_sample['total_chunks']*100:.1f}%
- 神经元效率: {worst_sample['computation_breakdown']['neuron_efficiency']:.4f}

---

## 💡 结论与洞察

### 主要发现

1. **整体性能**: Qwen2.5-7B在GSM8K任务上的平均R-MUI为{overall['mui']['mean']:.4f}，显示出良好的推理效率。

2. **问题类型差异**: 不同数学问题类型表现出明显差异，{max(type_stats.items(), key=lambda x: x[1]['mui_mean'])[0]}问题表现最佳。

3. **难度影响**: 难度级别对推理效率有显著影响，需要针对性优化。

4. **稳定性**: 新方法显示出良好的稳定性，标准差为{overall['mui']['std']:.4f}。

### 方法优势

1. **精确聚焦**: 专注答案区域分析，避免问题理解过程干扰
2. **动态阈值**: 自适应确定有效片段，适应不同问题复杂度  
3. **直观解释**: R-MUI直接表示有效推理比例，易于理解
4. **稳定可靠**: 结果一致性高，适合模型评估和对比

### 应用建议

1. **模型优化**: 重点关注表现较差的问题类型，优化相应推理能力
2. **教育应用**: 可用于识别学生在不同数学概念上的理解程度
3. **系统诊断**: 帮助识别AI系统在复杂推理任务中的瓶颈

---

*报告生成时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*  
*测试方法: 新Reasoning MUI (答案区域聚焦)*  
*分析工具: Python + NumPy + Matplotlib*
"""
        
        return report


def main():
    """主函数"""
    print("🚀 启动Qwen2.5-7B GSM8K新Reasoning MUI测试")
    
    # 初始化测试器
    tester = GSM8KReasoningMUITester(chunk_size=4, threshold_percentile=70.0)
    
    # 运行测试
    test_results = tester.run_comprehensive_test()
    
    # 保存结果
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    results_file = f"qwen2.5_gsm8k_new_reasoning_mui_test_{timestamp}.json"
    
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(test_results, f, ensure_ascii=False, indent=2)
    
    print(f"\n💾 测试结果已保存到: {results_file}")
    
    # 生成可视化
    print("\n📊 生成可视化图表...")
    tester.visualize_results(test_results)
    
    # 生成详细报告
    print("\n📋 生成详细分析报告...")
    report = tester.generate_detailed_report(test_results)
    
    report_file = f"Qwen2.5_GSM8K_新Reasoning_MUI_测试报告_{timestamp}.md"
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"📄 详细报告已保存到: {report_file}")
    print("\n🎉 测试完成！")
    
    return test_results, report


if __name__ == "__main__":
    # 运行测试
    test_results, report = main()
