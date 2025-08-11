#!/usr/bin/env python3
"""
GSM8K Reasoning MUI 计算过程详细展示
基于已有的分析结果，详细展示每个样本的MUI计算步骤

功能：
1. 解构现有分析结果中的计算过程
2. 详细展示每个组件分数的计算原理
3. 分析不同问题类型的神经元激活模式差异
"""

import json
import numpy as np
from typing import Dict, List, Optional


class MUIComputationDetailAnalyzer:
    """MUI计算过程详细分析器"""
    
    def __init__(self, results_file: str = "gsm8k_reasoning_mui_analysis_qwen2.5-7b_20250805_195300.json"):
        """初始化分析器"""
        self.results_file = results_file
        self.results = self.load_results()
        
    def load_results(self) -> Dict:
        """加载分析结果"""
        try:
            with open(self.results_file, 'r', encoding='utf-8') as f:
                results = json.load(f)
            print(f"✅ 成功加载结果文件: {self.results_file}")
            return results
        except Exception as e:
            print(f"❌ 加载结果文件失败: {e}")
            return {}
    
    def analyze_mui_computation_details(self, sample_id: int):
        """详细分析MUI计算过程"""
        sample_results = self.results.get("sample_results", [])
        
        # 查找样本
        target_sample = None
        for sample in sample_results:
            if sample.get("sample_id") == sample_id and sample.get("success", False):
                target_sample = sample
                break
        
        if not target_sample:
            print(f"❌ 未找到样本ID {sample_id}")
            return
        
        print(f"\n" + "="*100)
        print(f"🧮 样本 {sample_id} MUI计算过程详细分析")
        print("="*100)
        
        # 基本信息
        print(f"\n📝 样本信息:")
        print(f"   问题: {target_sample['question']}")
        print(f"   答案: {target_sample['answer']}")
        print(f"   类型: {target_sample['problem_type']}")
        print(f"   难度: {target_sample['difficulty']}")
        print(f"   操作: {', '.join(target_sample['operations'])}")
        
        # 获取详细分数和分析结果
        detailed_scores = target_sample.get("detailed_scores", {})
        analysis_result = target_sample.get("analysis_result", {})
        position_info = target_sample.get("position_info", {})
        
        # 重构计算过程
        self._reconstruct_computation_process(detailed_scores, analysis_result, position_info)
        
        # 分析神经元激活模式
        self._analyze_neuron_activation_patterns(analysis_result, position_info)
        
        # 分析推理效率特点
        self._analyze_reasoning_efficiency(detailed_scores, target_sample)
        
        return target_sample
    
    def _reconstruct_computation_process(self, detailed_scores: Dict, analysis_result: Dict, position_info: Dict):
        """重构MUI计算过程"""
        print(f"\n🧮 MUI计算过程重构:")
        
        # 步骤1: 原始数据提取
        activation_dist = analysis_result.get("activation_distribution", {})
        
        total_neurons = activation_dist.get("total_active_neurons", 0)
        question_neurons = activation_dist.get("question_neurons", 0)
        answer_neurons = activation_dist.get("answer_neurons", 0)
        answer_focus_ratio = activation_dist.get("answer_focus_ratio", 0)
        layer_overlap = activation_dist.get("layer_overlap", 0)
        layer_specialization = activation_dist.get("layer_specialization", 0)
        
        print(f"\n   📊 步骤1 - 原始指标提取:")
        print(f"      总激活神经元: {total_neurons}")
        print(f"      问题区域神经元: {question_neurons}")
        print(f"      答案区域神经元: {answer_neurons}")
        print(f"      答案专注比例: {answer_focus_ratio:.4f}")
        print(f"      层间重叠度: {layer_overlap}")
        print(f"      层专业化度: {layer_specialization}")
        
        # 步骤2: 归一化计算
        answer_length = position_info.get("answer_length", 1)
        neurons_per_token = answer_neurons / max(answer_length, 1)
        
        # 效率指标计算
        efficiency_raw = 1.0 / (1.0 + neurons_per_token / 100.0)
        
        # 专注度指标
        focus_raw = answer_focus_ratio
        
        # 强度指标 
        intensity_raw = min(total_neurons / 10000.0, 1.0)
        
        # 适应性指标
        valid_layers = len(position_info.get("sample_layers", []))
        adaptation_raw = layer_overlap / max(valid_layers, 1)
        
        # 专业化指标
        specialization_raw = layer_specialization
        
        print(f"\n   🔄 步骤2 - 归一化处理:")
        print(f"      答案长度: {answer_length} tokens")
        print(f"      神经元密度: {neurons_per_token:.2f} 神经元/token")
        print(f"      效率原始值: {efficiency_raw:.4f}")
        print(f"      专注度原始值: {focus_raw:.4f}")
        print(f"      强度原始值: {intensity_raw:.4f}")
        print(f"      适应性原始值: {adaptation_raw:.4f}")
        print(f"      专业化原始值: {specialization_raw:.4f}")
        
        # 步骤3: 组件分数计算
        efficiency_score = detailed_scores.get("efficiency_score", 0)
        focus_score = detailed_scores.get("focus_score", 0)
        intensity_score = detailed_scores.get("intensity_score", 0)
        adaptation_score = detailed_scores.get("adaptation_score", 0)
        specialization_score = detailed_scores.get("specialization_score", 0)
        
        print(f"\n   🎯 步骤3 - 组件分数:")
        print(f"      效率分数: {efficiency_score:.4f} (神经元使用效率)")
        print(f"      专注度分数: {focus_score:.4f} (答案区域专注程度)")
        print(f"      强度分数: {intensity_score:.4f} (整体激活强度)")
        print(f"      适应性分数: {adaptation_score:.4f} (多层协调能力)")
        print(f"      专业化分数: {specialization_score:.4f} (层间专业化程度)")
        
        # 步骤4: 加权组合
        weights = detailed_scores.get("weights", {})
        
        weighted_efficiency = efficiency_score * weights.get("efficiency", 0.3)
        weighted_focus = focus_score * weights.get("focus", 0.25)
        weighted_intensity = intensity_score * weights.get("intensity", 0.2)
        weighted_adaptation = adaptation_score * weights.get("adaptation", 0.15)
        weighted_specialization = specialization_score * weights.get("specialization", 0.1)
        
        base_score = weighted_efficiency + weighted_focus + weighted_intensity + weighted_adaptation + weighted_specialization
        
        print(f"\n   ⚖️ 步骤4 - 加权组合:")
        print(f"      效率权重: {weights.get('efficiency', 0.3)} → 贡献: {weighted_efficiency:.4f}")
        print(f"      专注权重: {weights.get('focus', 0.25)} → 贡献: {weighted_focus:.4f}")
        print(f"      强度权重: {weights.get('intensity', 0.2)} → 贡献: {weighted_intensity:.4f}")
        print(f"      适应权重: {weights.get('adaptation', 0.15)} → 贡献: {weighted_adaptation:.4f}")
        print(f"      专业权重: {weights.get('specialization', 0.1)} → 贡献: {weighted_specialization:.4f}")
        print(f"      基础R-MUI分数: {base_score:.4f}")
        
        # 步骤5: 最终调整
        efficiency_bonus = detailed_scores.get("efficiency_bonus", 0)
        final_score = detailed_scores.get("final_rmui_score", 0)
        
        print(f"\n   ✅ 步骤5 - 最终调整:")
        print(f"      效率奖励/惩罚: {efficiency_bonus:.4f}")
        print(f"      最终R-MUI分数: {final_score:.4f}")
        print(f"      分数有效性: ✅ 在[0,1]范围内" if 0 <= final_score <= 1 else "❌ 超出有效范围")
    
    def _analyze_neuron_activation_patterns(self, analysis_result: Dict, position_info: Dict):
        """分析神经元激活模式"""
        print(f"\n🧠 神经元激活模式分析:")
        
        activation_dist = analysis_result.get("activation_distribution", {})
        neuron_distribution = analysis_result.get("neuron_distribution", {})
        
        # 基本分布信息
        print(f"\n   📊 激活分布:")
        print(f"      总激活神经元: {activation_dist.get('total_active_neurons', 0)}")
        print(f"      问题区域: {activation_dist.get('question_neurons', 0)} ({activation_dist.get('question_neurons', 0)/max(activation_dist.get('total_active_neurons', 1), 1)*100:.1f}%)")
        print(f"      答案区域: {activation_dist.get('answer_neurons', 0)} ({activation_dist.get('answer_focus_ratio', 0)*100:.1f}%)")
        
        # 层级分布
        question_layers = activation_dist.get('question_layers', 0)
        answer_layers = activation_dist.get('answer_layers', 0)
        layer_overlap = activation_dist.get('layer_overlap', 0)
        
        print(f"\n   🏗️ 层级激活:")
        print(f"      问题激活层数: {question_layers}")
        print(f"      答案激活层数: {answer_layers}")
        print(f"      层间重叠: {layer_overlap}")
        print(f"      层协调效率: {layer_overlap/max(question_layers, answer_layers, 1)*100:.1f}%")
        
        # 激活强度分析
        if neuron_distribution:
            print(f"\n   ⚡ 激活强度:")
            for region, neurons in neuron_distribution.items():
                if isinstance(neurons, list) and neurons:
                    avg_activation = np.mean([abs(n) for n in neurons if isinstance(n, (int, float))])
                    print(f"      {region}: 平均强度 {avg_activation:.4f}")
        
        # 专注度模式
        answer_focus = activation_dist.get('answer_focus_ratio', 0)
        if answer_focus > 0.5:
            focus_pattern = "高度专注"
        elif answer_focus > 0.3:
            focus_pattern = "中等专注"
        else:
            focus_pattern = "分散注意"
        
        print(f"\n   🎯 专注度模式: {focus_pattern}")
        print(f"      答案专注比例: {answer_focus:.1%}")
        
        # 效率评估
        answer_length = position_info.get("answer_length", 1)
        answer_neurons = activation_dist.get('answer_neurons', 0)
        efficiency = answer_neurons / max(answer_length, 1)
        
        if efficiency < 50:
            efficiency_level = "高效"
        elif efficiency < 200:
            efficiency_level = "中等"
        else:
            efficiency_level = "低效"
        
        print(f"      神经元效率: {efficiency_level} ({efficiency:.1f} 神经元/token)")
    
    def _analyze_reasoning_efficiency(self, detailed_scores: Dict, sample: Dict):
        """分析推理效率特点"""
        print(f"\n⚡ 推理效率特点分析:")
        
        # 效率分数解读
        efficiency_score = detailed_scores.get("efficiency_score", 0)
        if efficiency_score > 0.8:
            efficiency_level = "优秀"
        elif efficiency_score > 0.6:
            efficiency_level = "良好"
        elif efficiency_score > 0.4:
            efficiency_level = "一般"
        else:
            efficiency_level = "较差"
        
        print(f"\n   📈 效率评级: {efficiency_level}")
        print(f"      效率分数: {efficiency_score:.4f}")
        
        # 专注度分析
        focus_score = detailed_scores.get("focus_score", 0)
        if focus_score > 0.6:
            focus_level = "高度专注"
        elif focus_score > 0.4:
            focus_level = "中等专注"
        else:
            focus_level = "注意分散"
        
        print(f"   🎯 专注度: {focus_level}")
        print(f"      专注分数: {focus_score:.4f}")
        
        # 问题复杂度与效率关系
        operations = sample.get("operations", [])
        difficulty = sample.get("difficulty", "unknown")
        problem_type = sample.get("problem_type", "unknown")
        
        print(f"\n   🔗 复杂度-效率关系:")
        print(f"      问题类型: {problem_type}")
        print(f"      难度等级: {difficulty}")
        print(f"      操作复杂度: {len(operations)} 种操作 ({', '.join(operations)})")
        
        # 效率优化建议
        key_metrics = detailed_scores.get("key_metrics", {})
        neurons_per_token = key_metrics.get("neurons_per_answer_token", 0)
        
        print(f"\n   💡 效率特征:")
        if neurons_per_token < 100:
            print(f"      ✅ 神经元使用高效 ({neurons_per_token:.1f}/token)")
        elif neurons_per_token < 300:
            print(f"      ⚠️ 神经元使用中等 ({neurons_per_token:.1f}/token)")
        else:
            print(f"      ❌ 神经元使用冗余 ({neurons_per_token:.1f}/token)")
        
        if focus_score > 0.5:
            print(f"      ✅ 答案区域专注度高")
        else:
            print(f"      ⚠️ 答案区域专注度待提升")
        
        adaptation_score = detailed_scores.get("adaptation_score", 0)
        if adaptation_score > 0.7:
            print(f"      ✅ 多层协调良好")
        else:
            print(f"      ⚠️ 多层协调有待改善")
    
    def compare_samples_computation(self, sample_ids: List[int]):
        """对比多个样本的计算过程"""
        print(f"\n" + "="*120)
        print(f"🔀 样本MUI计算过程对比 (样本: {', '.join(map(str, sample_ids))})")
        print("="*120)
        
        sample_results = self.results.get("sample_results", [])
        target_samples = []
        
        for sample_id in sample_ids:
            for sample in sample_results:
                if sample.get("sample_id") == sample_id and sample.get("success", False):
                    target_samples.append(sample)
                    break
        
        if len(target_samples) < 2:
            print("❌ 找到的有效样本不足2个")
            return
        
        # 基本信息对比
        print(f"\n📊 基本信息对比:")
        headers = ["指标"] + [f"样本{s['sample_id']}" for s in target_samples]
        
        # 创建对比表格
        rows = [
            ["问题类型"] + [s["problem_type"] for s in target_samples],
            ["难度"] + [s["difficulty"] for s in target_samples],
            ["操作数量"] + [str(len(s["operations"])) for s in target_samples],
            ["R-MUI分数"] + [f"{s['rmui_score']:.4f}" for s in target_samples]
        ]
        
        # 打印表格
        col_width = 20
        print(f"   {'指标':<{col_width}}", end="")
        for sample in target_samples:
            print(f"{'样本' + str(sample['sample_id']):<{col_width}}", end="")
        print()
        print(f"   " + "-" * (col_width + col_width * len(target_samples)))
        
        for row in rows:
            print(f"   {row[0]:<{col_width}}", end="")
            for i in range(1, len(row)):
                print(f"{row[i]:<{col_width}}", end="")
            print()
        
        # 组件分数详细对比
        print(f"\n🎯 组件分数详细对比:")
        components = ["efficiency_score", "focus_score", "intensity_score", "adaptation_score", "specialization_score"]
        
        print(f"   {'组件':<{col_width}}", end="")
        for sample in target_samples:
            print(f"{'样本' + str(sample['sample_id']):<{col_width}}", end="")
        print()
        print(f"   " + "-" * (col_width + col_width * len(target_samples)))
        
        for component in components:
            print(f"   {component:<{col_width}}", end="")
            for sample in target_samples:
                score = sample["detailed_scores"].get(component, 0)
                print(f"{score:<{col_width}.4f}", end="")
            print()
        
        # 神经元使用效率对比
        print(f"\n🧠 神经元使用效率对比:")
        efficiency_metrics = ["neurons_per_answer_token", "answer_focus_ratio", "total_active_neurons"]
        
        for metric in efficiency_metrics:
            print(f"   {metric:<{col_width}}", end="")
            for sample in target_samples:
                key_metrics = sample["detailed_scores"].get("key_metrics", {})
                value = key_metrics.get(metric, 0)
                if "ratio" in metric:
                    print(f"{value:<{col_width}.2%}", end="")
                else:
                    print(f"{value:<{col_width}.1f}", end="")
            print()
        
        # 分析差异原因
        print(f"\n💡 差异分析:")
        rmui_scores = [s["rmui_score"] for s in target_samples]
        best_idx = rmui_scores.index(max(rmui_scores))
        worst_idx = rmui_scores.index(min(rmui_scores))
        
        best_sample = target_samples[best_idx]
        worst_sample = target_samples[worst_idx]
        
        print(f"   🏆 最佳表现 (样本{best_sample['sample_id']}):")
        print(f"      问题类型: {best_sample['problem_type']}")
        print(f"      R-MUI分数: {best_sample['rmui_score']:.4f}")
        print(f"      专注度: {best_sample['detailed_scores']['focus_score']:.4f}")
        print(f"      适应性: {best_sample['detailed_scores']['adaptation_score']:.4f}")
        
        print(f"   📉 最差表现 (样本{worst_sample['sample_id']}):")
        print(f"      问题类型: {worst_sample['problem_type']}")
        print(f"      R-MUI分数: {worst_sample['rmui_score']:.4f}")
        print(f"      专注度: {worst_sample['detailed_scores']['focus_score']:.4f}")
        print(f"      适应性: {worst_sample['detailed_scores']['adaptation_score']:.4f}")
        
        # 计算差异主要来源
        score_diff = best_sample['rmui_score'] - worst_sample['rmui_score']
        focus_diff = best_sample['detailed_scores']['focus_score'] - worst_sample['detailed_scores']['focus_score']
        adaptation_diff = best_sample['detailed_scores']['adaptation_score'] - worst_sample['detailed_scores']['adaptation_score']
        
        print(f"\n   🔍 主要差异来源:")
        print(f"      总分差距: {score_diff:.4f}")
        print(f"      专注度差距: {focus_diff:.4f} (权重0.25)")
        print(f"      适应性差距: {adaptation_diff:.4f} (权重0.15)")
        print(f"      专注度贡献: {focus_diff * 0.25:.4f}")
        print(f"      适应性贡献: {adaptation_diff * 0.15:.4f}")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="GSM8K Reasoning MUI 计算过程详细分析")
    parser.add_argument("--sample", "-s", type=int, help="分析指定样本的计算过程")
    parser.add_argument("--compare", "-c", nargs="+", type=int, help="对比多个样本的计算过程")
    parser.add_argument("--all", "-a", action="store_true", help="分析所有样本")
    
    args = parser.parse_args()
    
    analyzer = MUIComputationDetailAnalyzer()
    
    if not analyzer.results:
        print("❌ 无法加载分析结果")
        return
    
    if args.sample is not None:
        analyzer.analyze_mui_computation_details(args.sample)
    
    elif args.compare:
        analyzer.compare_samples_computation(args.compare)
    
    elif args.all:
        # 分析所有样本
        sample_results = analyzer.results.get("sample_results", [])
        successful_samples = [s for s in sample_results if s.get("success", False)]
        
        for sample in successful_samples:
            analyzer.analyze_mui_computation_details(sample["sample_id"])
            print("\n" + "="*100 + "\n")
    
    else:
        # 默认分析几个代表性样本
        print("🔬 分析代表性样本的MUI计算过程...")
        representative_samples = [0, 4, 8, 11]  # 不同类型和表现的样本
        
        for sample_id in representative_samples:
            analyzer.analyze_mui_computation_details(sample_id)
            print("\n" + "="*100 + "\n")
        
        # 最后进行对比
        analyzer.compare_samples_computation(representative_samples)


if __name__ == "__main__":
    main()
