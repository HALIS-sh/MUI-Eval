#!/usr/bin/env python3
"""
GSM8K Reasoning MUI 详细结果查看器
查看每个样本的详细chunk激活过程和MUI计算步骤

功能：
1. 加载分析结果文件
2. 详细展示每个样本的chunk激活过程
3. 展示R-MUI计算的每个步骤
4. 提供交互式查看功能
"""

import json
import numpy as np
from typing import Dict, List, Optional
import argparse


class DetailedMUIViewer:
    """详细MUI结果查看器"""
    
    def __init__(self, results_file: str):
        """初始化查看器"""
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
    
    def show_sample_overview(self):
        """显示所有样本概览"""
        print("\n" + "="*80)
        print("🔬 GSM8K Reasoning MUI 详细分析结果概览")
        print("="*80)
        
        sample_results = self.results.get("sample_results", [])
        successful_samples = [s for s in sample_results if s.get("success", False)]
        
        print(f"\n📊 基本信息:")
        print(f"   总样本数: {len(sample_results)}")
        print(f"   成功样本数: {len(successful_samples)}")
        print(f"   成功率: {len(successful_samples)/len(sample_results)*100:.1f}%")
        
        if not successful_samples:
            print("❌ 没有成功的样本可查看")
            return
        
        print(f"\n📋 样本列表:")
        print(f"   ID  类型                    难度    R-MUI   操作")
        print(f"   " + "-"*65)
        
        for sample in successful_samples:
            sample_id = sample["sample_id"]
            problem_type = sample["problem_type"][:18]
            difficulty = sample["difficulty"]
            rmui_score = sample["rmui_score"]
            operations = ", ".join(sample["operations"][:2])  # 最多显示2个操作
            
            print(f"   {sample_id:2d}  {problem_type:18s}  {difficulty:6s}  {rmui_score:.4f}  {operations}")
    
    def show_detailed_sample(self, sample_id: int):
        """显示指定样本的详细信息"""
        sample_results = self.results.get("sample_results", [])
        
        # 查找样本
        target_sample = None
        for sample in sample_results:
            if sample.get("sample_id") == sample_id and sample.get("success", False):
                target_sample = sample
                break
        
        if not target_sample:
            print(f"❌ 未找到样本ID {sample_id} 或样本分析失败")
            return
        
        print("\n" + "="*100)
        print(f"🔍 样本 {sample_id} 详细分析")
        print("="*100)
        
        # 基本信息
        print(f"\n📝 基本信息:")
        print(f"   问题: {target_sample['question']}")
        print(f"   答案: {target_sample['answer']}")
        print(f"   类型: {target_sample['problem_type']}")
        print(f"   难度: {target_sample['difficulty']}")
        print(f"   操作: {', '.join(target_sample['operations'])}")
        print(f"   R-MUI分数: {target_sample['rmui_score']:.4f}")
        
        # 详细激活分析
        if "detailed_activation_analysis" in target_sample:
            self._show_chunk_analysis(target_sample["detailed_activation_analysis"])
        
        # 详细计算步骤
        if "mui_computation_steps" in target_sample:
            self._show_computation_steps(target_sample["mui_computation_steps"])
        
        # 位置信息
        if "position_info" in target_sample:
            self._show_position_info(target_sample["position_info"])
    
    def _show_chunk_analysis(self, chunk_analysis: Dict):
        """显示chunk激活分析"""
        print(f"\n🧩 Chunk激活分析:")
        print(f"   总tokens: {chunk_analysis['total_tokens']}")
        print(f"   问题tokens: {len(chunk_analysis['question_tokens'])}")
        print(f"   答案tokens: {len(chunk_analysis['answer_tokens'])}")
        
        chunks = chunk_analysis.get("chunks", [])
        if not chunks:
            print("   ⚠️ 没有chunk数据")
            return
        
        print(f"\n📦 Chunk详细信息 (共{len(chunks)}个):")
        print(f"   ID  位置      类型        激活神经元  平均/层   文本预览")
        print(f"   " + "-"*80)
        
        for chunk in chunks:
            chunk_id = chunk["chunk_id"]
            position = f"{chunk['start_pos']}-{chunk['end_pos']}"
            chunk_type = chunk["chunk_type"]
            total_neurons = chunk["total_active_neurons"]
            avg_per_layer = chunk["avg_neurons_per_layer"]
            text_preview = chunk["decoded_text"][:25] + "..." if len(chunk["decoded_text"]) > 25 else chunk["decoded_text"]
            
            print(f"   {chunk_id:2d}  {position:8s}  {chunk_type:10s}  {total_neurons:8d}     {avg_per_layer:5.1f}   \"{text_preview}\"")
        
        # 显示激活时间线
        timeline = chunk_analysis.get("activation_timeline", [])
        if timeline:
            print(f"\n📈 激活时间线:")
            max_neurons = max(t["active_neurons"] for t in timeline)
            for t in timeline:
                neurons = t["active_neurons"]
                bar_length = int(20 * neurons / max_neurons) if max_neurons > 0 else 0
                bar = "█" * bar_length + "░" * (20 - bar_length)
                print(f"   位置{t['position']:2d}: {bar} {neurons:4d} 神经元 ({t['chunk_type']}) \"{t['decoded_text']}\"")
        
        # 显示层级分析
        layer_analysis = chunk_analysis.get("layer_wise_analysis", {})
        if layer_analysis:
            print(f"\n🏗️ 层级激活分析:")
            print(f"   层级    总位置  问题神经元  答案神经元  峰值位置  峰值激活")
            print(f"   " + "-"*60)
            for layer_key, data in layer_analysis.items():
                layer_num = layer_key.split("_")[1]
                total_pos = data["total_positions"]
                q_neurons = data["question_neurons"]
                a_neurons = data["answer_neurons"]
                peak_pos = data["peak_activation_position"]
                peak_val = data["peak_activation_value"]
                print(f"   {layer_num:5s}   {total_pos:6d}     {q_neurons:8d}     {a_neurons:8d}    {peak_pos:6d}    {peak_val:6d}")
    
    def _show_computation_steps(self, computation_steps: Dict):
        """显示R-MUI计算步骤"""
        print(f"\n🧮 R-MUI计算详细步骤:")
        
        # 步骤1: 原始指标
        step1 = computation_steps.get("step_1_raw_metrics", {})
        if step1:
            print(f"\n   📊 步骤1 - 原始指标提取:")
            for metric, value in step1.items():
                print(f"      {metric}: {value}")
        
        # 步骤2: 归一化
        step2 = computation_steps.get("step_2_normalization", {})
        if step2:
            print(f"\n   🔄 步骤2 - 归一化处理:")
            for metric, value in step2.items():
                if isinstance(value, float):
                    print(f"      {metric}: {value:.4f}")
                else:
                    print(f"      {metric}: {value}")
        
        # 步骤3: 组件分数
        step3 = computation_steps.get("step_3_component_scores", {})
        if step3:
            print(f"\n   🎯 步骤3 - 组件分数计算:")
            for component, score in step3.items():
                print(f"      {component}: {score:.4f}")
        
        # 步骤4: 加权组合
        step4 = computation_steps.get("step_4_weighted_combination", {})
        if step4:
            print(f"\n   ⚖️ 步骤4 - 加权组合:")
            weights = step4.get("weights", {})
            weighted_scores = step4.get("weighted_scores", {})
            
            print(f"      权重设置:")
            for component, weight in weights.items():
                print(f"         {component}: {weight}")
            
            print(f"      加权分数:")
            for component, score in weighted_scores.items():
                print(f"         {component}: {score:.4f}")
            
            print(f"      基础R-MUI分数: {step4.get('base_rmui_score', 0):.4f}")
        
        # 步骤5: 最终调整
        step5 = computation_steps.get("step_5_final_score", {})
        if step5:
            print(f"\n   ✅ 步骤5 - 最终分数:")
            print(f"      基础分数: {step5.get('base_score', 0):.4f}")
            print(f"      效率奖励: {step5.get('efficiency_bonus', 0):.4f}")
            print(f"      最终分数: {step5.get('final_score', 0):.4f}")
            print(f"      范围检查: {step5.get('score_range_check', '未知')}")
    
    def _show_position_info(self, position_info: Dict):
        """显示位置信息"""
        print(f"\n📍 位置信息:")
        for key, value in position_info.items():
            print(f"   {key}: {value}")
    
    def show_comparative_analysis(self, sample_ids: List[int]):
        """显示多个样本的对比分析"""
        if len(sample_ids) < 2:
            print("❌ 需要至少2个样本进行对比")
            return
        
        sample_results = self.results.get("sample_results", [])
        target_samples = []
        
        for sample_id in sample_ids:
            for sample in sample_results:
                if sample.get("sample_id") == sample_id and sample.get("success", False):
                    target_samples.append(sample)
                    break
        
        if len(target_samples) < 2:
            print(f"❌ 找到的有效样本不足2个")
            return
        
        print(f"\n" + "="*120)
        print(f"🔀 样本对比分析 (样本: {', '.join(map(str, sample_ids))})")
        print("="*120)
        
        # 基本信息对比
        print(f"\n📊 基本信息对比:")
        headers = ["指标"] + [f"样本{s['sample_id']}" for s in target_samples]
        
        print(f"   {'指标':<20}", end="")
        for sample in target_samples:
            print(f"{'样本' + str(sample['sample_id']):<15}", end="")
        print()
        print(f"   " + "-" * (20 + 15 * len(target_samples)))
        
        # R-MUI分数对比
        print(f"   {'R-MUI分数':<20}", end="")
        for sample in target_samples:
            print(f"{sample['rmui_score']:<15.4f}", end="")
        print()
        
        # 问题类型对比
        print(f"   {'问题类型':<20}", end="")
        for sample in target_samples:
            print(f"{sample['problem_type']:<15}", end="")
        print()
        
        # 难度对比
        print(f"   {'难度':<20}", end="")
        for sample in target_samples:
            print(f"{sample['difficulty']:<15}", end="")
        print()
        
        # 组件分数对比
        if all("detailed_scores" in s for s in target_samples):
            print(f"\n🎯 组件分数对比:")
            components = ["efficiency_score", "focus_score", "intensity_score", "adaptation_score", "specialization_score"]
            
            for component in components:
                print(f"   {component:<20}", end="")
                for sample in target_samples:
                    score = sample["detailed_scores"].get(component, 0)
                    print(f"{score:<15.4f}", end="")
                print()
        
        # Chunk激活对比
        if all("detailed_activation_analysis" in s for s in target_samples):
            print(f"\n📦 Chunk激活对比:")
            print(f"   {'指标':<20}", end="")
            for sample in target_samples:
                print(f"{'样本' + str(sample['sample_id']):<15}", end="")
            print()
            print(f"   " + "-" * (20 + 15 * len(target_samples)))
            
            # 总chunks
            print(f"   {'总chunks':<20}", end="")
            for sample in target_samples:
                chunks = len(sample["detailed_activation_analysis"]["chunks"])
                print(f"{chunks:<15d}", end="")
            print()
            
            # 平均激活/chunk
            print(f"   {'平均激活/chunk':<20}", end="")
            for sample in target_samples:
                chunks = sample["detailed_activation_analysis"]["chunks"]
                if chunks:
                    avg_activation = np.mean([c["total_active_neurons"] for c in chunks])
                    print(f"{avg_activation:<15.1f}", end="")
                else:
                    print(f"{'N/A':<15}", end="")
            print()
    
    def interactive_mode(self):
        """交互式查看模式"""
        while True:
            print(f"\n" + "="*60)
            print(f"🔍 GSM8K Reasoning MUI 详细结果查看器")
            print(f"="*60)
            print(f"1. 显示所有样本概览")
            print(f"2. 查看指定样本详细信息")
            print(f"3. 对比多个样本")
            print(f"4. 退出")
            
            try:
                choice = input(f"\n请选择操作 (1-4): ").strip()
                
                if choice == "1":
                    self.show_sample_overview()
                
                elif choice == "2":
                    sample_id = int(input("请输入样本ID: ").strip())
                    self.show_detailed_sample(sample_id)
                
                elif choice == "3":
                    sample_ids_str = input("请输入样本ID列表 (用逗号分隔): ").strip()
                    sample_ids = [int(x.strip()) for x in sample_ids_str.split(",")]
                    self.show_comparative_analysis(sample_ids)
                
                elif choice == "4":
                    print("👋 再见!")
                    break
                
                else:
                    print("❌ 无效选择，请重试")
            
            except KeyboardInterrupt:
                print("\n👋 再见!")
                break
            except Exception as e:
                print(f"❌ 错误: {e}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="GSM8K Reasoning MUI 详细结果查看器")
    parser.add_argument("--file", "-f", type=str, 
                       default="gsm8k_reasoning_mui_analysis_qwen2.5-7b_20250805_195300.json",
                       help="分析结果文件路径")
    parser.add_argument("--sample", "-s", type=int, help="直接查看指定样本ID")
    parser.add_argument("--compare", "-c", nargs="+", type=int, help="对比指定样本ID列表")
    parser.add_argument("--overview", "-o", action="store_true", help="显示概览")
    
    args = parser.parse_args()
    
    # 创建查看器
    viewer = DetailedMUIViewer(args.file)
    
    if not viewer.results:
        print("❌ 无法加载结果文件")
        return
    
    # 根据参数执行相应操作
    if args.overview:
        viewer.show_sample_overview()
    elif args.sample is not None:
        viewer.show_detailed_sample(args.sample)
    elif args.compare:
        viewer.show_comparative_analysis(args.compare)
    else:
        # 进入交互模式
        viewer.interactive_mode()


if __name__ == "__main__":
    main()
