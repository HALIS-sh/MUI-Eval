# Qwen2.5 GSM8K 新Reasoning MUI测试 - JSON结果文件摘要

## 📄 生成的文件信息

**文件名**: `qwen2.5_gsm8k_new_reasoning_mui_test_20250805_205840.json`  
**文件大小**: 3.18 MB  
**行数**: 83,976 行  
**生成时间**: 2025年8月5日 20:58:40  

## 🏗️ JSON文件结构概览

### 1. 测试元数据 (test_metadata)
```json
{
  "model": "Qwen2.5-7B",
  "dataset": "GSM8K", 
  "method": "new_answer_chunk_based_reasoning_mui",
  "chunk_size": 4,
  "threshold_percentile": 70.0,
  "test_date": "2025-08-05T20:58:40.890848",
  "total_samples": 15
}
```

### 2. 个体样本结果 (individual_results) - 15个样本
每个样本包含：
- **基本信息**: 答案文本、token数量、chunk数量
- **R-MUI计算**: 激活阈值、推理MUI值、有效片段数量
- **详细chunk分析**: 每个chunk的激活分析
- **层级激活**: 32层Transformer的神经元激活详情
- **问题分类**: 问题类型、难度、复杂度指标

#### 样本数据示例结构:
```json
{
  "answer_text": "To find the total, I need to add...",
  "total_tokens": 19,
  "total_chunks": 5,
  "effective_chunks_count": 2,
  "activation_threshold": 0.5639,
  "reasoning_mui": 0.5025,
  "chunk_details": [...],  // 每个chunk的详细分析
  "layer_activations": {...}, // 32层的激活数据
  "computation_breakdown": {...}, // 计算分解
  "problem_type": "basic_arithmetic",
  "difficulty": "easy",
  "complexity_metrics": {...}
}
```

### 3. 问题类型分析 (problem_type_analysis)
按8种问题类型分组的结果：
- basic_arithmetic (4个样本)
- multi_step (2个样本) 
- complex_word_problem (3个样本)
- geometry_measurement (2个样本)
- ratio_proportion (1个样本)
- fraction_percentage (1个样本)
- percentage_discount (1个样本)
- rate_distance_time (1个样本)

### 4. 难度级别分析 (difficulty_analysis)
按3个难度级别分组：
- easy (5个样本)
- medium (5个样本)
- hard (5个样本)

### 5. 综合分析摘要 (comprehensive_summary)

#### 整体统计 (overall_statistics)
- **R-MUI平均值**: 0.4041
- **标准差**: 0.0597
- **范围**: 0.3235 - 0.5115
- **有效性比例**: 34.33%

#### 问题类型统计 (problem_type_statistics)
- **最佳表现**: basic_arithmetic (0.4751)
- **最差表现**: multi_step (0.3249)

#### 难度统计 (difficulty_statistics)  
- **Easy**: 0.4598
- **Medium**: 0.3607
- **Hard**: 0.3918

#### 复杂度相关性 (complexity_correlation)
- **推理词汇数**: -0.652 (强负相关)
- **答案长度**: -0.417 (中等负相关)
- **推理步数**: -0.394 (中等负相关)

#### 关键发现 (key_findings)
1. 基础算术问题表现最佳
2. 多步骤问题表现最差
3. 简单问题的R-MUI普遍高于困难问题

## 🔍 数据详细程度

### 每个样本包含的详细数据:
1. **Chunk级别分析** (每个样本5-12个chunk)
   - Chunk文本内容
   - 神经元密度
   - 激活强度
   - 效率分数
   - 协调分数

2. **32层神经网络分析** (每个chunk × 32层)
   - 每层神经元计数
   - 每层激活强度  
   - 每层贡献度

3. **计算分解** (computation_breakdown)
   - 效率分数详情
   - 协调分数详情
   - 神经元效率
   - 有效性比例

4. **复杂度指标** (complexity_metrics)
   - 问题长度
   - 答案长度
   - 数学运算数量
   - 数字出现次数
   - 推理关键词数量
   - 推理步数

## 📊 数据量统计

- **总样本数**: 15个GSM8K数学问题
- **总chunk数**: 106个答案片段
- **有效chunk数**: 37个 (34.9%)
- **神经元激活记录**: 32层 × 106chunk = 3,392条
- **详细指标**: 每个样本包含50+个量化指标

## 🎯 应用价值

这个JSON文件为以下研究提供了丰富的数据基础：

1. **模型推理能力评估**: 量化不同问题类型的推理效率
2. **神经元激活模式分析**: 深入了解模型内部推理机制  
3. **问题复杂度建模**: 建立复杂度与推理能力的关系模型
4. **教育应用开发**: 为自适应学习系统提供推理质量评估
5. **模型优化指导**: 识别推理瓶颈，指导模型改进方向

---

**文件验证**: ✅ 完整生成，包含所有预期字段和数据  
**数据完整性**: ✅ 15个样本全部成功分析  
**格式规范**: ✅ 标准JSON格式，结构清晰
