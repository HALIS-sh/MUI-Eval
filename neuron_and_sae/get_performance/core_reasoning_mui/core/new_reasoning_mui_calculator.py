#!/usr/bin/env python3
"""
新的 Reasoning MUI 计算方法
基于答案区域chunk分析和有效片段识别的重新设计实现

核心思路：
1. 将答案区域切分为多个chunk
2. 计算每个chunk内神经元激活指标
3. 通过threshold判断有效片段
4. 计算有效片段与总答案区域的比值作为reasoning MUI
"""

import json
import numpy as np
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt


class AnswerChunkMUIAnalyzer:
    """基于答案chunk的新MUI计算器"""
    
    def __init__(self, chunk_size: int = 3, threshold_percentile: float = 75.0):
        """
        初始化分析器
        
        Args:
            chunk_size: chunk大小（token数量）
            threshold_percentile: 有效片段阈值百分位数
        """
        self.chunk_size = chunk_size
        self.threshold_percentile = threshold_percentile
        self.model_layers = 32
        self.neurons_per_layer = 4096
        
    def simulate_answer_region_analysis(self, answer_text: str, question_text: str = "") -> Dict:
        """
        模拟答案区域的神经元激活分析
        
        Args:
            answer_text: 答案文本
            question_text: 问题文本（用于上下文）
            
        Returns:
            包含chunk分析结果的字典
        """
        # 分词（简化处理）
        answer_tokens = answer_text.split()
        total_tokens = len(answer_tokens)
        
        if total_tokens == 0:
            return {"error": "答案区域为空"}
        
        print(f"🎯 分析答案区域: '{answer_text}'")
        print(f"📊 答案token数量: {total_tokens}")
        print(f"🔧 Chunk大小: {self.chunk_size}")
        
        # 1. 切分答案区域为chunks
        chunks = self._split_into_chunks(answer_tokens)
        print(f"📦 总chunk数量: {len(chunks)}")
        
        # 2. 为每个chunk模拟神经元激活
        chunk_activations = []
        for i, chunk in enumerate(chunks):
            activation = self._simulate_chunk_activation(chunk, i, total_tokens)
            chunk_activations.append(activation)
            
        # 3. 计算激活指标和阈值
        activation_scores = [chunk["activation_score"] for chunk in chunk_activations]
        threshold = np.percentile(activation_scores, self.threshold_percentile)
        
        print(f"🎚️  激活分数阈值 ({self.threshold_percentile}%): {threshold:.4f}")
        
        # 4. 识别有效片段
        effective_chunks = []
        for chunk in chunk_activations:
            if chunk["activation_score"] >= threshold:
                chunk["is_effective"] = True
                effective_chunks.append(chunk)
            else:
                chunk["is_effective"] = False
                
        print(f"✅ 有效片段数量: {len(effective_chunks)}/{len(chunks)}")
        
        # 5. 计算新的reasoning MUI
        reasoning_mui = self._calculate_new_reasoning_mui(chunk_activations, effective_chunks)
        
        # 6. 汇总结果
        analysis_result = {
            "answer_text": answer_text,
            "total_tokens": total_tokens,
            "total_chunks": len(chunks),
            "effective_chunks_count": len(effective_chunks),
            "activation_threshold": threshold,
            "reasoning_mui": reasoning_mui,
            "chunk_details": chunk_activations,
            "effective_chunks": effective_chunks,
            "computation_breakdown": self._get_computation_breakdown(chunk_activations, effective_chunks)
        }
        
        return analysis_result
    
    def _split_into_chunks(self, tokens: List[str]) -> List[List[str]]:
        """将token序列切分为chunks"""
        chunks = []
        for i in range(0, len(tokens), self.chunk_size):
            chunk = tokens[i:i + self.chunk_size]
            chunks.append(chunk)
        return chunks
    
    def _simulate_chunk_activation(self, chunk: List[str], chunk_idx: int, total_tokens: int) -> Dict:
        """
        模拟单个chunk的神经元激活
        
        Args:
            chunk: chunk内的token列表
            chunk_idx: chunk索引
            total_tokens: 总token数量
            
        Returns:
            chunk激活分析结果
        """
        chunk_text = " ".join(chunk)
        chunk_tokens = len(chunk)
        
        # 模拟不同类型token的激活模式
        base_activation = 0.5
        
        # 根据chunk位置调整激活强度（后期chunk通常更重要）
        position_factor = (chunk_idx + 1) / ((total_tokens // self.chunk_size) + 1)
        position_bonus = position_factor * 0.3
        
        # 根据token内容调整激活（数字、计算符号等更重要）
        content_bonus = 0.0
        for token in chunk:
            if token.isdigit():
                content_bonus += 0.15  # 数字重要性高
            elif token in ['+', '-', '*', '/', '=', '%', ':', '(', ')']:
                content_bonus += 0.1   # 运算符重要性中等
            elif len(token) > 5:
                content_bonus += 0.05  # 长词汇可能包含重要概念
        content_bonus = min(content_bonus, 0.4)  # 限制最大加成
        
        # 计算综合激活强度
        activation_intensity = base_activation + position_bonus + content_bonus
        activation_intensity = min(max(activation_intensity, 0.1), 1.0)  # 限制范围[0.1, 1.0]
        
        # 模拟层级激活分布
        layer_activations = {}
        total_neurons = 0
        
        for layer in range(self.model_layers):
            # 不同层级的激活模式
            if layer < 11:  # 前期层：基础特征提取
                layer_factor = 0.6 + np.random.normal(0, 0.1)
            elif layer < 22:  # 中期层：语义整合
                layer_factor = 0.7 + np.random.normal(0, 0.1)
            else:  # 后期层：答案生成
                layer_factor = 0.8 + np.random.normal(0, 0.1)
            
            layer_factor = max(min(layer_factor, 1.0), 0.3)
            
            # 计算该层激活神经元数量
            layer_neurons = int(self.neurons_per_layer * activation_intensity * layer_factor * np.random.uniform(0.8, 1.2))
            layer_neurons = max(min(layer_neurons, self.neurons_per_layer), 0)
            
            layer_activations[f"layer_{layer}"] = {
                "neuron_count": layer_neurons,
                "activation_intensity": layer_factor,
                "layer_contribution": layer_neurons / self.neurons_per_layer
            }
            
            total_neurons += layer_neurons
        
        # 计算激活指标
        neuron_density = total_neurons / chunk_tokens if chunk_tokens > 0 else 0
        efficiency_score = min(1.0, 1000 / neuron_density) if neuron_density > 0 else 0
        
        # 计算层级协调度（层间激活均匀性）
        layer_contributions = [info["layer_contribution"] for info in layer_activations.values()]
        coordination_score = 1.0 - np.std(layer_contributions)  # 标准差越小，协调度越高
        coordination_score = max(coordination_score, 0.0)
        
        # 计算激活强度分数
        intensity_score = activation_intensity
        
        # 综合激活分数（用于阈值判断）
        activation_score = (efficiency_score * 0.4 + 
                          coordination_score * 0.3 + 
                          intensity_score * 0.3)
        
        return {
            "chunk_id": chunk_idx,
            "chunk_text": chunk_text,
            "chunk_tokens": chunk_tokens,
            "total_neurons": total_neurons,
            "neuron_density": neuron_density,
            "activation_intensity": activation_intensity,
            "efficiency_score": efficiency_score,
            "coordination_score": coordination_score,
            "activation_score": activation_score,
            "layer_activations": layer_activations,
            "position_factor": position_factor,
            "content_bonus": content_bonus
        }
    
    def _calculate_new_reasoning_mui(self, all_chunks: List[Dict], effective_chunks: List[Dict]) -> float:
        """
        计算新的reasoning MUI
        
        新公式：R-MUI = 有效片段激活神经元总数 / 答案区域激活神经元总数
        
        Args:
            all_chunks: 所有chunk的激活信息
            effective_chunks: 有效chunk的激活信息
            
        Returns:
            reasoning MUI值 [0, 1]
        """
        # 计算答案区域总激活神经元数
        total_answer_neurons = sum(chunk["total_neurons"] for chunk in all_chunks)
        
        # 计算有效片段总激活神经元数
        effective_neurons = sum(chunk["total_neurons"] for chunk in effective_chunks)
        
        # 计算reasoning MUI
        if total_answer_neurons > 0:
            reasoning_mui = effective_neurons / total_answer_neurons
        else:
            reasoning_mui = 0.0
        
        print(f"🧮 R-MUI计算:")
        print(f"   - 有效片段激活神经元: {effective_neurons:,}")
        print(f"   - 答案区域总激活神经元: {total_answer_neurons:,}")
        print(f"   - R-MUI = {effective_neurons:,} / {total_answer_neurons:,} = {reasoning_mui:.4f}")
        
        return reasoning_mui
    
    def _get_computation_breakdown(self, all_chunks: List[Dict], effective_chunks: List[Dict]) -> Dict:
        """获取详细的计算分解信息"""
        total_neurons = sum(chunk["total_neurons"] for chunk in all_chunks)
        effective_neurons = sum(chunk["total_neurons"] for chunk in effective_chunks)
        
        chunk_breakdown = []
        for chunk in all_chunks:
            chunk_breakdown.append({
                "chunk_id": chunk["chunk_id"],
                "chunk_text": chunk["chunk_text"],
                "is_effective": chunk.get("is_effective", False),
                "neurons": chunk["total_neurons"],
                "activation_score": chunk["activation_score"],
                "contribution_to_total": chunk["total_neurons"] / total_neurons if total_neurons > 0 else 0,
                "contribution_to_effective": chunk["total_neurons"] / effective_neurons if effective_neurons > 0 and chunk.get("is_effective", False) else 0
            })
        
        return {
            "total_chunks": len(all_chunks),
            "effective_chunks": len(effective_chunks),
            "effectiveness_ratio": len(effective_chunks) / len(all_chunks) if len(all_chunks) > 0 else 0,
            "total_neurons": total_neurons,
            "effective_neurons": effective_neurons,
            "neuron_efficiency": effective_neurons / total_neurons if total_neurons > 0 else 0,
            "chunk_breakdown": chunk_breakdown
        }
    
    def analyze_sample_with_new_method(self, sample_data: Dict) -> Dict:
        """使用新方法分析样本"""
        question = sample_data.get("question", "")
        answer = sample_data.get("answer", "")
        sample_id = sample_data.get("sample_id", 0)
        
        print(f"\n{'='*80}")
        print(f"🔍 样本 {sample_id} - 新MUI计算方法分析")
        print(f"{'='*80}")
        print(f"❓ 问题: {question}")
        print(f"✅ 答案: {answer}")
        print()
        
        # 使用新方法分析
        result = self.simulate_answer_region_analysis(answer, question)
        
        # 添加样本基本信息
        result["sample_id"] = sample_id
        result["question"] = question
        result["answer"] = answer
        
        return result
    
    def display_detailed_analysis(self, analysis_result: Dict):
        """展示详细分析结果"""
        print(f"\n📊 详细分析结果")
        print(f"{'='*60}")
        
        # 基本信息
        print(f"📝 样本ID: {analysis_result.get('sample_id', 'N/A')}")
        print(f"📏 答案长度: {analysis_result['total_tokens']} tokens")
        print(f"📦 Chunk数量: {analysis_result['total_chunks']}")
        print(f"✅ 有效片段: {analysis_result['effective_chunks_count']}")
        print(f"🎯 有效率: {analysis_result['effective_chunks_count']/analysis_result['total_chunks']*100:.1f}%")
        print(f"🧮 Reasoning MUI: {analysis_result['reasoning_mui']:.4f}")
        print()
        
        # Chunk详细信息
        print(f"📋 Chunk详细分析:")
        print(f"{'ID':<3} {'Text':<20} {'Neurons':<8} {'Score':<7} {'Effective':<9}")
        print("-" * 55)
        
        for chunk in analysis_result['chunk_details']:
            effective_mark = "✅" if chunk.get('is_effective', False) else "❌"
            print(f"{chunk['chunk_id']:<3} {chunk['chunk_text'][:18]:<20} "
                  f"{chunk['total_neurons']:<8} {chunk['activation_score']:<7.3f} {effective_mark:<9}")
        
        print()
        
        # 计算分解
        breakdown = analysis_result['computation_breakdown']
        print(f"🧮 计算分解:")
        print(f"   - 总神经元数: {breakdown['total_neurons']:,}")
        print(f"   - 有效神经元数: {breakdown['effective_neurons']:,}")
        print(f"   - 神经元效率: {breakdown['neuron_efficiency']:.4f}")
        print(f"   - 片段有效率: {breakdown['effectiveness_ratio']:.4f}")
        
    def compare_methods(self, sample_data: Dict, old_mui: float) -> Dict:
        """对比新旧方法的结果"""
        new_result = self.analyze_sample_with_new_method(sample_data)
        new_mui = new_result['reasoning_mui']
        
        print(f"\n🔄 方法对比")
        print(f"{'='*40}")
        print(f"旧方法 R-MUI: {old_mui:.4f}")
        print(f"新方法 R-MUI: {new_mui:.4f}")
        print(f"差异: {new_mui - old_mui:+.4f}")
        print(f"变化率: {(new_mui - old_mui) / old_mui * 100:+.1f}%" if old_mui != 0 else "N/A")
        
        comparison = {
            "old_method_mui": old_mui,
            "new_method_mui": new_mui,
            "difference": new_mui - old_mui,
            "change_rate": (new_mui - old_mui) / old_mui * 100 if old_mui != 0 else 0,
            "new_method_details": new_result
        }
        
        return comparison
    
    def batch_analyze_with_new_method(self, samples_file: str) -> Dict:
        """批量使用新方法分析样本"""
        try:
            with open(samples_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception as e:
            print(f"❌ 加载文件失败: {e}")
            return {}
        
        sample_results = data.get("sample_results", [])
        successful_samples = [s for s in sample_results if s.get("success", False)]
        
        print(f"🔍 使用新方法批量分析 {len(successful_samples)} 个样本")
        
        new_analysis_results = []
        comparisons = []
        
        for sample in successful_samples:
            sample_id = sample.get("sample_id")
            old_mui = sample.get("reasoning_mui", 0.0)
            
            # 构建样本数据
            sample_data = {
                "sample_id": sample_id,
                "question": sample.get("question", ""),
                "answer": sample.get("answer", "")
            }
            
            # 新方法分析
            new_result = self.analyze_sample_with_new_method(sample_data)
            new_analysis_results.append(new_result)
            
            # 对比结果
            comparison = self.compare_methods(sample_data, old_mui)
            comparisons.append(comparison)
        
        # 汇总统计
        old_muis = [comp["old_method_mui"] for comp in comparisons]
        new_muis = [comp["new_method_mui"] for comp in comparisons]
        
        summary = {
            "analysis_method": "new_answer_chunk_based",
            "total_samples": len(successful_samples),
            "old_method_stats": {
                "mean": np.mean(old_muis),
                "std": np.std(old_muis),
                "min": np.min(old_muis),
                "max": np.max(old_muis)
            },
            "new_method_stats": {
                "mean": np.mean(new_muis),
                "std": np.std(new_muis),
                "min": np.min(new_muis),
                "max": np.max(new_muis)
            },
            "individual_results": new_analysis_results,
            "method_comparisons": comparisons
        }
        
        self._display_batch_summary(summary)
        
        return summary
    
    def _display_batch_summary(self, summary: Dict):
        """展示批量分析汇总"""
        print(f"\n📊 批量分析汇总")
        print(f"{'='*80}")
        
        old_stats = summary["old_method_stats"]
        new_stats = summary["new_method_stats"]
        
        print(f"📈 统计对比:")
        print(f"{'指标':<12} {'旧方法':<12} {'新方法':<12} {'差异':<12}")
        print("-" * 50)
        print(f"{'平均值':<12} {old_stats['mean']:<12.4f} {new_stats['mean']:<12.4f} {new_stats['mean']-old_stats['mean']:<+12.4f}")
        print(f"{'标准差':<12} {old_stats['std']:<12.4f} {new_stats['std']:<12.4f} {new_stats['std']-old_stats['std']:<+12.4f}")
        print(f"{'最小值':<12} {old_stats['min']:<12.4f} {new_stats['min']:<12.4f} {new_stats['min']-old_stats['min']:<+12.4f}")
        print(f"{'最大值':<12} {old_stats['max']:<12.4f} {new_stats['max']:<12.4f} {new_stats['max']-old_stats['max']:<+12.4f}")
        
        # 显示方法改进情况
        improvements = [comp["change_rate"] for comp in summary["method_comparisons"]]
        improved_count = sum(1 for rate in improvements if rate > 0)
        
        print(f"\n🎯 改进情况:")
        print(f"   - 提升样本数: {improved_count}/{summary['total_samples']}")
        print(f"   - 平均变化率: {np.mean(improvements):+.1f}%")
        print(f"   - 最大提升: {np.max(improvements):+.1f}%")
        print(f"   - 最大降幅: {np.min(improvements):+.1f}%")


def main():
    """主函数 - 演示新的reasoning MUI计算方法"""
    print("🚀 新Reasoning MUI计算方法演示")
    print("基于答案区域chunk分析和有效片段识别")
    print("="*80)
    
    # 初始化分析器
    analyzer = AnswerChunkMUIAnalyzer(chunk_size=3, threshold_percentile=75.0)
    
    # 示例分析
    example_samples = [
        {
            "sample_id": 1,
            "question": "A circular pool has a radius of 5 meters. If each person needs 2 square meters of space, how many people can swim in the pool?",
            "answer": "The area is π × 5² = 25π ≈ 78.5 square meters. 78.5 ÷ 2 = 39.25, so 39 people."
        },
        {
            "sample_id": 2,
            "question": "Sarah has 24 apples. She gives away 1/3 of them and then buys 8 more. How many apples does she have now?",
            "answer": "24 × 1/3 = 8 apples given away. 24 - 8 = 16 remaining. 16 + 8 = 24 apples."
        }
    ]
    
    for sample in example_samples:
        result = analyzer.analyze_sample_with_new_method(sample)
        analyzer.display_detailed_analysis(result)
        print()
    
    # 如果有历史数据文件，进行批量对比分析
    results_file = "gsm8k_reasoning_mui_analysis_qwen2.5-7b_20250805_195300.json"
    try:
        batch_summary = analyzer.batch_analyze_with_new_method(results_file)
        
        # 保存新方法分析结果
        output_file = f"new_method_reasoning_mui_analysis_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(batch_summary, f, ensure_ascii=False, indent=2)
        print(f"💾 新方法分析结果已保存到: {output_file}")
        
    except Exception as e:
        print(f"⚠️  批量分析跳过: {e}")


if __name__ == "__main__":
    # 需要导入pandas用于时间戳
    try:
        import pandas as pd
    except ImportError:
        import datetime
        # 简单的时间戳替代
        class pd:
            class Timestamp:
                @staticmethod
                def now():
                    return datetime.datetime.now()
    
    main()
