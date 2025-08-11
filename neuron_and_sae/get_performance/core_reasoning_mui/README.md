# Core Reasoning MUI Analysis Framework

基于答案区域聚焦的新Reasoning MUI计算方法和全面分析框架。

## 🗂️ 目录结构

```
core_reasoning_mui/
├── README.md                           # 项目说明文档
├── core/                              # 核心功能模块
│   ├── new_reasoning_mui_calculator.py   # 新MUI计算核心算法
│   ├── qwen2.5_gsm8k_reasoning_mui_tester.py  # 主要测试脚本
│   └── utils_neuron.py                    # 神经元分析工具函数
├── analysis/                          # 分析工具脚本
│   ├── comprehensive_new_method_demo.py   # 新方法完整演示
│   ├── detailed_mui_viewer.py            # 交互式结果查看器
│   ├── token_activation_analyzer.py      # Token级别激活分析
│   ├── mui_computation_analyzer.py       # MUI计算过程分析
│   ├── enhanced_reasoning_mui_evaluator.py  # 增强推理评估器
│   ├── gsm8k_reasoning_analysis.py       # GSM8K推理分析
│   └── comprehensive_task_analyzer.py    # 综合任务分析器
├── results/                           # 测试结果和可视化
│   ├── qwen2.5_gsm8k_new_reasoning_mui_test_20250805_205840.json  # 最新测试结果
│   └── qwen2.5_gsm8k_reasoning_mui_analysis.png  # 可视化图表
└── docs/                             # 文档和报告
    ├── 项目总结.md                        # 项目总结文档
    ├── JSON文件结构摘要.md                # JSON结果结构说明
    └── Qwen2.5_GSM8K_新Reasoning_MUI_完整测试总结报告.md  # 完整测试报告
```

## 🚀 快速开始

### 运行完整测试
```bash
cd core/
python qwen2.5_gsm8k_reasoning_mui_tester.py
```

### 查看测试结果
```bash
cd analysis/
python detailed_mui_viewer.py --overview
```

### 演示新方法
```bash
cd analysis/
python comprehensive_new_method_demo.py
```

## 📋 核心功能

### 1. 新Reasoning MUI计算方法
- **专注答案区域**: 只分析模型输出的答案部分
- **固定Chunk分割**: 按4个token分割进行细粒度分析
- **动态阈值**: 使用70th百分位确定有效推理片段
- **直观指标**: R-MUI = 有效片段神经元 / 总答案神经元

### 2. 全面分析框架
- **Token级别分析**: 每个token的神经元激活详情
- **Chunk级别分析**: 固定大小片段的协调分析
- **样本级别分析**: 完整问题的推理过程重构
- **类型级别分析**: 不同数学问题的模式识别

### 3. 多维度评估指标
- **推理效率**: 神经元利用效率评估
- **激活模式**: 多层激活协调分析
- **问题类型差异**: 8种数学问题类型的专门化分析
- **复杂度相关性**: 问题复杂度与推理能力的关系

## 🔧 使用指南

### 分析单个样本
```bash
cd analysis/
python detailed_mui_viewer.py -s 11  # 分析样本11
```

### Token级别激活分析
```bash
cd analysis/
python token_activation_analyzer.py -s 11
```

### MUI计算过程分析
```bash
cd analysis/
python mui_computation_analyzer.py -s 11
```

### 对比多个样本
```bash
cd analysis/
python detailed_mui_viewer.py -c 4 11  # 对比样本4和11
```

## 📊 测试结果

最新测试结果显示：
- **平均R-MUI**: 0.4041 ± 0.0597
- **测试样本**: 15个不同类型的GSM8K数学问题
- **有效片段率**: 34.33%
- **最佳问题类型**: basic_arithmetic (0.4751)
- **最差问题类型**: multi_step (0.3249)

## 🎯 主要特点

### 技术创新
1. **答案区域聚焦**: 避免问题理解过程的干扰
2. **动态阈值机制**: 自适应不同问题复杂度
3. **多层级分析**: 从token到样本的全方位分析
4. **透明计算过程**: 所有计算步骤完全可见

### 应用价值
1. **模型诊断**: 量化推理能力，识别瓶颈
2. **教育应用**: 个性化学习和诊断
3. **研究工具**: 深入理解AI推理机制
4. **优化指导**: 提供具体的改进方向

## 📚 相关文档

- `docs/项目总结.md`: 详细的项目总结和技术说明
- `docs/JSON文件结构摘要.md`: 测试结果文件的详细结构说明  
- `docs/Qwen2.5_GSM8K_新Reasoning_MUI_完整测试总结报告.md`: 完整测试报告

## 🤝 贡献指南

1. 所有核心算法在 `core/` 目录中
2. 分析工具在 `analysis/` 目录中
3. 测试结果保存在 `results/` 目录中
4. 文档和报告在 `docs/` 目录中

## 📄 许可证

本项目遵循MIT许可证。详见LICENSE文件。

---

**最后更新**: 2025年8月11日  
**版本**: v2.0 (新Reasoning MUI方法)  
**维护者**: ALEX-nlp
