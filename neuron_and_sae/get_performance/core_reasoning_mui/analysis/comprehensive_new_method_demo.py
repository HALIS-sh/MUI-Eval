#!/usr/bin/env python3
"""
演示新Reasoning MUI计算方法的完整示例
使用包含完整推理过程的答案来展示chunk分析的效果
"""

import json
import numpy as np
from new_reasoning_mui_calculator import AnswerChunkMUIAnalyzer


def create_comprehensive_examples():
    """创建包含完整推理过程的示例"""
    examples = [
        {
            "sample_id": 101,
            "question": "A circular pool has a radius of 5 meters. If each person needs 2 square meters of space, how many people can swim in the pool? (Use π ≈ 3.14)",
            "answer": "First, I need to calculate the area of the circular pool. The formula for the area of a circle is A = π × r². So A = 3.14 × 5² = 3.14 × 25 = 78.5 square meters. Next, I divide the total area by the space each person needs: 78.5 ÷ 2 = 39.25. Since we can't have a fraction of a person, the answer is 39 people."
        },
        {
            "sample_id": 102,
            "question": "Sarah has 24 apples. She gives away 1/3 of them and then buys 8 more. How many apples does she have now?",
            "answer": "Sarah starts with 24 apples. She gives away 1/3 of them, which is 24 × 1/3 = 8 apples. So she has 24 - 8 = 16 apples remaining. Then she buys 8 more apples, so her final total is 16 + 8 = 24 apples."
        },
        {
            "sample_id": 103,
            "question": "A store is having a 25% off sale. If a jacket originally costs $80, and there's an additional $5 discount coupon, what is the final price?",
            "answer": "The jacket originally costs $80. With 25% off, the discount amount is $80 × 0.25 = $20. So the price after the percentage discount is $80 - $20 = $60. Then we apply the additional $5 coupon discount: $60 - $5 = $55. The final price is $55."
        },
        {
            "sample_id": 104,
            "question": "Mike saves $15 every week. After 8 weeks, he spends 3/5 of his savings on a bicycle. How much money does he have left?",
            "answer": "Mike saves $15 per week for 8 weeks. His total savings are $15 × 8 = $120. He spends 3/5 of his savings on a bicycle. The amount spent is $120 × 3/5 = $120 × 0.6 = $72. The money left is $120 - $72 = $48."
        },
        {
            "sample_id": 105,
            "question": "A rectangular garden is 12 meters long and 8 meters wide. If you want to put a fence around the entire perimeter, how many meters of fencing do you need?",
            "answer": "To find the perimeter of a rectangle, I use the formula P = 2(length + width). The length is 12 meters and the width is 8 meters. So P = 2(12 + 8) = 2 × 20 = 40 meters. Therefore, I need 40 meters of fencing."
        }
    ]
    return examples


def demonstrate_new_method():
    """演示新的reasoning MUI计算方法"""
    print("🔬 新Reasoning MUI计算方法详细演示")
    print("=" * 80)
    print()
    
    # 初始化分析器，使用不同的chunk大小和阈值
    analyzer = AnswerChunkMUIAnalyzer(chunk_size=4, threshold_percentile=70.0)
    
    examples = create_comprehensive_examples()
    
    all_results = []
    
    for example in examples:
        print(f"\n{'=' * 80}")
        print(f"🎯 示例 {example['sample_id']}: 完整推理过程分析")
        print(f"{'=' * 80}")
        
        result = analyzer.analyze_sample_with_new_method(example)
        analyzer.display_detailed_analysis(result)
        
        all_results.append(result)
        
        # 展示激活模式分析
        print(f"\n🔍 激活模式详细分析:")
        chunks = result['chunk_details']
        
        print(f"📈 神经元激活趋势:")
        for i, chunk in enumerate(chunks):
            trend = "📈" if i > 0 and chunk['total_neurons'] > chunks[i-1]['total_neurons'] else "📉" if i > 0 and chunk['total_neurons'] < chunks[i-1]['total_neurons'] else "➡️"
            effective_mark = "🎯" if chunk.get('is_effective', False) else "⚪"
            print(f"   Chunk {chunk['chunk_id']}: {chunk['total_neurons']:>6,} neurons {trend} {effective_mark}")
        
        print(f"\n🎚️ 阈值分析:")
        activation_scores = [chunk['activation_score'] for chunk in chunks]
        threshold = result['activation_threshold']
        above_threshold = sum(1 for score in activation_scores if score >= threshold)
        print(f"   - 激活分数范围: [{min(activation_scores):.3f}, {max(activation_scores):.3f}]")
        print(f"   - 阈值设定: {threshold:.3f} (第70百分位)")
        print(f"   - 超过阈值的chunk: {above_threshold}/{len(chunks)} ({above_threshold/len(chunks)*100:.1f}%)")
        
        print(f"\n💡 推理质量评估:")
        effectiveness_ratio = result['computation_breakdown']['effectiveness_ratio']
        neuron_efficiency = result['computation_breakdown']['neuron_efficiency']
        
        if effectiveness_ratio > 0.5:
            quality = "优秀 ✨"
        elif effectiveness_ratio > 0.3:
            quality = "良好 👍"
        elif effectiveness_ratio > 0.1:
            quality = "一般 ⚠️"
        else:
            quality = "较差 ❌"
            
        print(f"   - 有效片段比例: {effectiveness_ratio:.3f}")
        print(f"   - 神经元效率: {neuron_efficiency:.3f}")
        print(f"   - 推理质量评级: {quality}")
    
    # 汇总分析
    print(f"\n{'=' * 80}")
    print(f"📊 新方法整体分析汇总")
    print(f"{'=' * 80}")
    
    muis = [result['reasoning_mui'] for result in all_results]
    effectiveness_ratios = [result['computation_breakdown']['effectiveness_ratio'] for result in all_results]
    neuron_efficiencies = [result['computation_breakdown']['neuron_efficiency'] for result in all_results]
    
    print(f"📈 Reasoning MUI统计:")
    print(f"   - 平均值: {np.mean(muis):.4f}")
    print(f"   - 标准差: {np.std(muis):.4f}")
    print(f"   - 最小值: {np.min(muis):.4f}")
    print(f"   - 最大值: {np.max(muis):.4f}")
    
    print(f"\n📈 有效性指标:")
    print(f"   - 平均有效片段比例: {np.mean(effectiveness_ratios):.3f}")
    print(f"   - 平均神经元效率: {np.mean(neuron_efficiencies):.3f}")
    
    # 分析不同问题类型的表现
    print(f"\n🎯 问题类型分析:")
    for i, result in enumerate(all_results):
        sample_id = result['sample_id']
        mui = result['reasoning_mui']
        effectiveness = result['computation_breakdown']['effectiveness_ratio']
        
        problem_type = "几何计算" if "circular" in result['question'] or "rectangular" in result['question'] else \
                      "分数运算" if "/" in result['question'] or "%" in result['question'] else \
                      "多步计算" if "then" in result['question'] or "After" in result['question'] else \
                      "基础算术"
        
        print(f"   - 样本{sample_id} ({problem_type}): MUI={mui:.3f}, 有效性={effectiveness:.3f}")
    
    # 保存结果
    summary_result = {
        "analysis_method": "new_chunk_based_reasoning_mui",
        "chunk_size": analyzer.chunk_size,
        "threshold_percentile": analyzer.threshold_percentile,
        "samples_analyzed": len(all_results),
        "overall_statistics": {
            "mean_mui": float(np.mean(muis)),
            "std_mui": float(np.std(muis)),
            "min_mui": float(np.min(muis)),
            "max_mui": float(np.max(muis)),
            "mean_effectiveness": float(np.mean(effectiveness_ratios)),
            "mean_efficiency": float(np.mean(neuron_efficiencies))
        },
        "detailed_results": all_results
    }
    
    output_file = f"comprehensive_new_method_analysis_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(summary_result, f, ensure_ascii=False, indent=2)
    
    print(f"\n💾 详细分析结果已保存到: {output_file}")
    
    return summary_result


def compare_with_traditional_method():
    """对比传统方法和新方法的差异"""
    print(f"\n{'=' * 80}")
    print(f"🔄 传统方法 vs 新方法对比分析")
    print(f"{'=' * 80}")
    
    print(f"📋 方法对比:")
    print(f"{'传统方法':<15} {'新方法':<15}")
    print("-" * 32)
    print(f"{'整体评分':<15} {'chunk级评分':<15}")
    print(f"{'问题+答案全局':<15} {'仅答案区域':<15}")
    print(f"{'5个组件加权':<15} {'有效片段比例':<15}")
    print(f"{'固定权重':<15} {'动态阈值':<15}")
    print(f"{'[0,1]范围':<15} {'[0,1]范围':<15}")
    
    print(f"\n💡 新方法优势:")
    print(f"   ✅ 专注答案区域：只分析答案生成过程，避免问题理解干扰")
    print(f"   ✅ 精细粒度分析：chunk级别分析比token级别更合理")  
    print(f"   ✅ 动态阈值判断：基于激活分布自动确定有效片段")
    print(f"   ✅ 直观计算逻辑：有效神经元/总神经元的比例清晰易懂")
    print(f"   ✅ 可解释性强：每个chunk的贡献和有效性都可追踪")
    
    print(f"\n⚠️  新方法注意事项:")
    print(f"   - 需要完整的推理过程答案才能体现效果")
    print(f"   - 单一数值答案会导致MUI=1.0（全部有效）")
    print(f"   - chunk大小和阈值百分位需要根据数据调整")
    print(f"   - 适用于包含多个推理步骤的复杂答案")


if __name__ == "__main__":
    # 导入时间戳工具
    try:
        import pandas as pd
    except ImportError:
        import datetime
        class pd:
            class Timestamp:
                @staticmethod
                def now():
                    return datetime.datetime.now()
    
    # 运行完整演示
    demonstrate_new_method()
    compare_with_traditional_method()
    
    print(f"\n🎉 新Reasoning MUI计算方法演示完成！")
