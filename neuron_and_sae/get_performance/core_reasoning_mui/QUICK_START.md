# 快速使用指南

## 🚀 核心功能演示

### 1. 运行新方法测试 (推荐)
```bash
cd core/
python qwen2.5_gsm8k_reasoning_mui_tester.py
```
**输出**: 生成完整的JSON测试结果和可视化图表

### 2. 查看分析结果
```bash
cd analysis/
python detailed_mui_viewer.py --overview
```
**功能**: 交互式浏览所有测试结果

### 3. 演示新方法计算过程
```bash
cd analysis/
python comprehensive_new_method_demo.py
```
**功能**: 展示新Reasoning MUI的计算原理

## 📊 主要脚本说明

### 核心模块 (core/)
- `new_reasoning_mui_calculator.py`: 新MUI计算算法核心
- `qwen2.5_gsm8k_reasoning_mui_tester.py`: 主测试脚本
- `utils_neuron.py`: 神经元分析工具函数

### 分析工具 (analysis/)
- `detailed_mui_viewer.py`: 结果查看器 ⭐
- `token_activation_analyzer.py`: Token级别分析
- `mui_computation_analyzer.py`: MUI计算过程分析
- `comprehensive_new_method_demo.py`: 新方法演示 ⭐

### 结果文件 (results/)
- `qwen2.5_gsm8k_new_reasoning_mui_test_20250805_205840.json`: 完整测试数据
- `qwen2.5_gsm8k_reasoning_mui_analysis.png`: 可视化图表

### 文档 (docs/)
- `项目总结.md`: 详细项目说明
- `JSON文件结构摘要.md`: 数据结构说明
- `Qwen2.5_GSM8K_新Reasoning_MUI_完整测试总结报告.md`: 测试报告

## ⭐ 推荐使用流程

1. **首次运行**: `cd core/ && python qwen2.5_gsm8k_reasoning_mui_tester.py`
2. **查看结果**: `cd ../analysis/ && python detailed_mui_viewer.py --overview`  
3. **深入分析**: `python comprehensive_new_method_demo.py`
4. **阅读文档**: 查看 `docs/项目总结.md`
