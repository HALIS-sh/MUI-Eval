#!/usr/bin/env python3
"""
Token级别神经元激活过程详细分析
模拟详细的chunk激活分析，展示每个token的神经元激活模式

功能：
1. 模拟token-by-token的神经元激活分析
2. 展示层级间的激活传播过程
3. 详细分析推理过程中的注意力分布
"""

import json
import numpy as np
import random
from typing import Dict, List, Optional, Tuple


class TokenActivationAnalyzer:
    """Token级别激活分析器"""
    
    def __init__(self, results_file: str = "gsm8k_reasoning_mui_analysis_qwen2.5-7b_20250805_195300.json"):
        """初始化分析器"""
        self.results_file = results_file
        self.results = self.load_results()
        self.chunk_size = 5  # tokens per chunk
        
        # 模拟层级参数 (基于Qwen2.5-7B的结构)
        self.num_layers = 32
        self.neurons_per_layer = 4096
        self.attention_heads = 32
        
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
    
    def simulate_token_activations(self, sample_id: int) -> Dict:
        """模拟token级别的激活数据"""
        sample_results = self.results.get("sample_results", [])
        
        # 找到目标样本
        target_sample = None
        for sample in sample_results:
            if sample.get("sample_id") == sample_id and sample.get("success", False):
                target_sample = sample
                break
        
        if not target_sample:
            return {}
        
        # 获取样本信息
        question = target_sample['question']
        answer = target_sample['answer']
        position_info = target_sample.get('position_info', {})
        
        # 简单的tokenization模拟 (实际应使用真实的tokenizer)
        question_tokens = question.split()
        answer_tokens = str(answer).split() if isinstance(answer, str) else [str(answer)]
        
        all_tokens = question_tokens + ["→"] + answer_tokens
        question_length = len(question_tokens)
        answer_start = question_length + 1
        
        # 基于真实数据调整模拟参数
        analysis_result = target_sample.get('analysis_result', {})
        activation_dist = analysis_result.get('activation_distribution', {})
        
        total_neurons = activation_dist.get('total_active_neurons', 10000)
        answer_focus_ratio = activation_dist.get('answer_focus_ratio', 0.4)
        
        # 模拟每个token的激活
        token_activations = []
        
        for i, token in enumerate(all_tokens):
            # 确定token类型
            if i < question_length:
                token_type = "question"
                base_activation_strength = 0.6
            elif i == question_length:
                token_type = "separator"
                base_activation_strength = 0.3
            else:
                token_type = "answer"
                base_activation_strength = 0.8 * answer_focus_ratio + 0.4
            
            # 模拟层级激活
            layer_activations = {}
            for layer in range(self.num_layers):
                # 模拟层级特化：不同层对不同类型token的敏感度不同
                if token_type == "question":
                    layer_sensitivity = max(0.2, 1.0 - layer/self.num_layers * 0.8)  # 早期层更关注问题
                elif token_type == "answer":
                    layer_sensitivity = min(1.0, 0.3 + layer/self.num_layers * 0.7)  # 后期层更关注答案
                else:
                    layer_sensitivity = 0.5
                
                # 生成激活神经元
                active_neurons = int(total_neurons / self.num_layers * layer_sensitivity * 
                                   (0.8 + 0.4 * random.random()))
                
                # 模拟具体的神经元激活值
                neuron_values = []
                for _ in range(min(active_neurons, 50)):  # 限制显示数量
                    activation_value = base_activation_strength * layer_sensitivity * (0.5 + random.random())
                    neuron_id = random.randint(0, self.neurons_per_layer - 1)
                    neuron_values.append((neuron_id, activation_value))
                
                layer_activations[f"layer_{layer}"] = {
                    "active_count": active_neurons,
                    "avg_activation": base_activation_strength * layer_sensitivity,
                    "top_neurons": sorted(neuron_values, key=lambda x: x[1], reverse=True)[:10]
                }
            
            token_activations.append({
                "token": token,
                "position": i,
                "type": token_type,
                "layer_activations": layer_activations,
                "total_active_neurons": sum(la["active_count"] for la in layer_activations.values()),
                "avg_activation_strength": np.mean([la["avg_activation"] for la in layer_activations.values()])
            })
        
        return {
            "sample_id": sample_id,
            "tokens": all_tokens,
            "question_length": question_length,
            "answer_start": answer_start,
            "token_activations": token_activations,
            "chunk_analysis": self._create_chunk_analysis(token_activations)
        }
    
    def _create_chunk_analysis(self, token_activations: List[Dict]) -> List[Dict]:
        """创建chunk级别的分析"""
        chunks = []
        
        for i in range(0, len(token_activations), self.chunk_size):
            chunk_tokens = token_activations[i:i+self.chunk_size]
            
            # 计算chunk级别的统计信息
            chunk_total_neurons = sum(ta["total_active_neurons"] for ta in chunk_tokens)
            chunk_avg_strength = np.mean([ta["avg_activation_strength"] for ta in chunk_tokens])
            
            # 分析chunk的主要功能
            token_types = [ta["type"] for ta in chunk_tokens]
            if all(t == "question" for t in token_types):
                chunk_function = "问题理解"
            elif all(t == "answer" for t in token_types):
                chunk_function = "答案生成"
            elif "question" in token_types and "answer" in token_types:
                chunk_function = "推理转换"
            else:
                chunk_function = "连接处理"
            
            # 计算层级间协调度
            layer_activations = {}
            for ta in chunk_tokens:
                for layer, la in ta["layer_activations"].items():
                    if layer not in layer_activations:
                        layer_activations[layer] = []
                    layer_activations[layer].append(la["avg_activation"])
            
            layer_coordination = {}
            for layer, activations in layer_activations.items():
                layer_coordination[layer] = {
                    "avg_activation": np.mean(activations),
                    "activation_variance": np.var(activations),
                    "stability": 1.0 / (1.0 + np.var(activations))
                }
            
            chunks.append({
                "chunk_id": len(chunks),
                "start_position": i,
                "end_position": min(i + self.chunk_size - 1, len(token_activations) - 1),
                "tokens": [ta["token"] for ta in chunk_tokens],
                "chunk_function": chunk_function,
                "total_neurons": chunk_total_neurons,
                "avg_strength": chunk_avg_strength,
                "layer_coordination": layer_coordination,
                "dominant_layers": self._find_dominant_layers(layer_coordination),
                "processing_efficiency": chunk_total_neurons / len(chunk_tokens) if chunk_tokens else 0
            })
        
        return chunks
    
    def _find_dominant_layers(self, layer_coordination: Dict) -> List[Tuple[str, float]]:
        """找到主导层级"""
        layer_strengths = [(layer, coord["avg_activation"]) 
                          for layer, coord in layer_coordination.items()]
        return sorted(layer_strengths, key=lambda x: x[1], reverse=True)[:5]
    
    def analyze_token_by_token_process(self, sample_id: int):
        """详细分析token-by-token的处理过程"""
        print(f"\n" + "="*120)
        print(f"🔍 样本 {sample_id} Token级别神经元激活过程详细分析")
        print("="*120)
        
        # 模拟激活数据
        activation_data = self.simulate_token_activations(sample_id)
        
        if not activation_data:
            print(f"❌ 未找到样本 {sample_id}")
            return
        
        # 基本信息
        print(f"\n📝 处理序列信息:")
        print(f"   总Token数: {len(activation_data['tokens'])}")
        print(f"   问题长度: {activation_data['question_length']} tokens")
        print(f"   答案开始位置: {activation_data['answer_start']}")
        print(f"   完整序列: {' '.join(activation_data['tokens'])}")
        
        # Token级别详细分析
        print(f"\n🔍 Token级别激活详细分析:")
        token_activations = activation_data['token_activations']
        
        for i, ta in enumerate(token_activations):
            print(f"\n   Token {i+1}: '{ta['token']}' [{ta['type']}]")
            print(f"   ├── 总激活神经元: {ta['total_active_neurons']:,}")
            print(f"   ├── 平均激活强度: {ta['avg_activation_strength']:.4f}")
            
            # 显示前3个最活跃的层
            layer_activities = [(layer, la["active_count"], la["avg_activation"]) 
                              for layer, la in ta['layer_activations'].items()]
            top_layers = sorted(layer_activities, key=lambda x: x[2], reverse=True)[:3]
            
            print(f"   ├── 最活跃层级:")
            for j, (layer, count, strength) in enumerate(top_layers):
                symbol = "├──" if j < len(top_layers)-1 else "└──"
                print(f"   │   {symbol} {layer}: {count:,} 神经元, 强度 {strength:.4f}")
            
            # 显示top激活神经元
            if ta['layer_activations']:
                best_layer = max(ta['layer_activations'].items(), 
                               key=lambda x: x[1]["avg_activation"])
                top_neurons = best_layer[1]["top_neurons"][:3]
                print(f"   └── 顶级神经元 ({best_layer[0]}):")
                for k, (neuron_id, value) in enumerate(top_neurons):
                    symbol = "├──" if k < len(top_neurons)-1 else "└──"
                    print(f"       {symbol} 神经元#{neuron_id}: {value:.4f}")
        
        # Chunk级别分析
        print(f"\n📦 Chunk级别协调分析:")
        chunks = activation_data['chunk_analysis']
        
        for chunk in chunks:
            print(f"\n   Chunk {chunk['chunk_id']+1} (位置 {chunk['start_position']}-{chunk['end_position']}):")
            print(f"   ├── Tokens: {' '.join(chunk['tokens'])}")
            print(f"   ├── 功能: {chunk['chunk_function']}")
            print(f"   ├── 神经元总数: {chunk['total_neurons']:,}")
            print(f"   ├── 平均强度: {chunk['avg_strength']:.4f}")
            print(f"   ├── 处理效率: {chunk['processing_efficiency']:.1f} 神经元/token")
            
            # 主导层级
            dominant_layers = chunk['dominant_layers'][:3]
            print(f"   └── 主导层级:")
            for j, (layer, strength) in enumerate(dominant_layers):
                symbol = "├──" if j < len(dominant_layers)-1 else "└──"
                layer_num = layer.split('_')[1]
                print(f"       {symbol} 层{layer_num}: 强度 {strength:.4f}")
        
        # 整体推理过程分析
        self._analyze_reasoning_flow(activation_data)
    
    def _analyze_reasoning_flow(self, activation_data: Dict):
        """分析整体推理流程"""
        print(f"\n🧠 整体推理流程分析:")
        
        token_activations = activation_data['token_activations']
        question_length = activation_data['question_length']
        answer_start = activation_data['answer_start']
        
        # 分阶段分析
        question_tokens = token_activations[:question_length]
        answer_tokens = token_activations[answer_start:]
        
        # 问题理解阶段
        q_total_neurons = sum(ta["total_active_neurons"] for ta in question_tokens)
        q_avg_strength = np.mean([ta["avg_activation_strength"] for ta in question_tokens])
        
        print(f"\n   🤔 问题理解阶段:")
        print(f"      Token数量: {len(question_tokens)}")
        print(f"      神经元激活: {q_total_neurons:,}")
        print(f"      平均强度: {q_avg_strength:.4f}")
        print(f"      处理密度: {q_total_neurons/len(question_tokens):.1f} 神经元/token")
        
        # 答案生成阶段
        a_total_neurons = sum(ta["total_active_neurons"] for ta in answer_tokens)
        a_avg_strength = np.mean([ta["avg_activation_strength"] for ta in answer_tokens])
        
        print(f"\n   💡 答案生成阶段:")
        print(f"      Token数量: {len(answer_tokens)}")
        print(f"      神经元激活: {a_total_neurons:,}")
        print(f"      平均强度: {a_avg_strength:.4f}")
        print(f"      处理密度: {a_total_neurons/len(answer_tokens):.1f} 神经元/token")
        
        # 对比分析
        print(f"\n   🔄 阶段对比:")
        density_ratio = (a_total_neurons/len(answer_tokens)) / (q_total_neurons/len(question_tokens))
        strength_ratio = a_avg_strength / q_avg_strength
        
        print(f"      密度比率: {density_ratio:.2f} (答案/问题)")
        print(f"      强度比率: {strength_ratio:.2f} (答案/问题)")
        
        if density_ratio > 1.2:
            print(f"      ✅ 答案生成需要更密集的神经元激活")
        elif density_ratio < 0.8:
            print(f"      ⚠️ 问题理解阶段神经元激活更密集")
        else:
            print(f"      🔄 两阶段神经元密度相当")
        
        if strength_ratio > 1.1:
            print(f"      ✅ 答案生成激活强度更高")
        elif strength_ratio < 0.9:
            print(f"      ⚠️ 问题理解激活强度更高")
        else:
            print(f"      ⚖️ 两阶段激活强度平衡")
        
        # 层级使用模式
        self._analyze_layer_usage_pattern(token_activations, question_length, answer_start)
    
    def _analyze_layer_usage_pattern(self, token_activations: List[Dict], question_length: int, answer_start: int):
        """分析层级使用模式"""
        print(f"\n   🏗️ 层级使用模式分析:")
        
        # 统计每层在不同阶段的激活
        layer_stats = {}
        
        for i, ta in enumerate(token_activations):
            stage = "question" if i < question_length else ("separator" if i == question_length else "answer")
            
            for layer, la in ta["layer_activations"].items():
                layer_num = int(layer.split('_')[1])
                
                if layer_num not in layer_stats:
                    layer_stats[layer_num] = {"question": [], "answer": [], "separator": []}
                
                if stage in layer_stats[layer_num]:
                    layer_stats[layer_num][stage].append(la["avg_activation"])
        
        # 分析每层的专业化程度
        layer_specializations = []
        
        for layer_num in sorted(layer_stats.keys()):
            stats = layer_stats[layer_num]
            
            q_avg = np.mean(stats["question"]) if stats["question"] else 0
            a_avg = np.mean(stats["answer"]) if stats["answer"] else 0
            
            if q_avg + a_avg > 0:
                specialization = abs(q_avg - a_avg) / (q_avg + a_avg)
                if q_avg > a_avg:
                    spec_type = "问题理解"
                else:
                    spec_type = "答案生成"
            else:
                specialization = 0
                spec_type = "未激活"
            
            layer_specializations.append((layer_num, specialization, spec_type, q_avg, a_avg))
        
        # 显示层级特化模式
        print(f"\n      📊 层级特化模式:")
        
        # 显示最特化的层
        specialized_layers = sorted(layer_specializations, key=lambda x: x[1], reverse=True)[:5]
        
        for layer_num, spec_score, spec_type, q_avg, a_avg in specialized_layers:
            print(f"         层{layer_num:2d}: {spec_type:<6} (特化度: {spec_score:.3f}, Q:{q_avg:.3f}, A:{a_avg:.3f})")
        
        # 分析层级协调模式
        early_layers = [ls for ls in layer_specializations if ls[0] < self.num_layers // 3]
        middle_layers = [ls for ls in layer_specializations if self.num_layers // 3 <= ls[0] < 2 * self.num_layers // 3]
        late_layers = [ls for ls in layer_specializations if ls[0] >= 2 * self.num_layers // 3]
        
        print(f"\n      🔄 层级协调模式:")
        
        early_q_avg = np.mean([ls[3] for ls in early_layers]) if early_layers else 0
        early_a_avg = np.mean([ls[4] for ls in early_layers]) if early_layers else 0
        
        middle_q_avg = np.mean([ls[3] for ls in middle_layers]) if middle_layers else 0
        middle_a_avg = np.mean([ls[4] for ls in middle_layers]) if middle_layers else 0
        
        late_q_avg = np.mean([ls[3] for ls in late_layers]) if late_layers else 0
        late_a_avg = np.mean([ls[4] for ls in late_layers]) if late_layers else 0
        
        print(f"         前期层 (0-{self.num_layers//3}): 问题强度 {early_q_avg:.3f}, 答案强度 {early_a_avg:.3f}")
        print(f"         中期层 ({self.num_layers//3}-{2*self.num_layers//3}): 问题强度 {middle_q_avg:.3f}, 答案强度 {middle_a_avg:.3f}")
        print(f"         后期层 ({2*self.num_layers//3}-{self.num_layers}): 问题强度 {late_q_avg:.3f}, 答案强度 {late_a_avg:.3f}")
        
        # 判断处理模式
        if early_q_avg > middle_q_avg > late_q_avg:
            print(f"         ✅ 经典递减模式：前期层主导问题处理")
        elif late_a_avg > middle_a_avg > early_a_avg:
            print(f"         ✅ 经典递增模式：后期层主导答案生成")
        else:
            print(f"         🔄 混合处理模式：各层级协同工作")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Token级别神经元激活过程详细分析")
    parser.add_argument("--sample", "-s", type=int, help="分析指定样本的token激活过程")
    parser.add_argument("--demo", "-d", action="store_true", help="运行演示分析")
    
    args = parser.parse_args()
    
    analyzer = TokenActivationAnalyzer()
    
    if not analyzer.results:
        print("❌ 无法加载分析结果")
        return
    
    if args.sample is not None:
        analyzer.analyze_token_by_token_process(args.sample)
    
    elif args.demo:
        # 演示几个代表性样本
        demo_samples = [0, 4, 11]  # 简单、中等、复杂样本
        
        for sample_id in demo_samples:
            analyzer.analyze_token_by_token_process(sample_id)
            print("\n" + "="*120 + "\n")
    
    else:
        # 默认分析样本11（几何测量问题）
        print("🔬 演示Token级别激活分析...")
        analyzer.analyze_token_by_token_process(11)


if __name__ == "__main__":
    main()
