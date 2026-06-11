# 手搓Transformer 🧠

本项目包含从零开始构建 **Transformer** 架构的纯手工 PyTorch 实现代码，以及一组关于如何加载现代主流大模型（如 Qwen-VL 多模态大模型）的教学示例，旨在帮助学习者彻底弄清 Transformer 模型的核心内部原理以及工业级模型的实际调用流程。

## 📁 目录结构与文件说明

### 1. `transformer.py`（纯手工实现 Transformer）
该文件不仅实现了整个标准的 Transformer（即 *Attention Is All You Need* 论文提出的架构），更重要的是附带了极为详尽的中文伴读注释。主要包含以下核心类的实现：
- **自注意力机制 (`SelfAttention`)**: 实现了 Query, Key, Value 矩阵的运算与缩放点积注意力，支持 Attention Mask 以及 Dropout 机制。详细注释了不同矩阵形状的变化。
- **多头注意力 (`MultiHeadAttention`)**: 将原本高维的特征拆分到多个 Attention Head 中计算，然后再拼接并通过线性层还原，以促使模型学习多个不同维度的上下文表达。
- **前馈神经网络 (`FeedForward`)**: 两层线性特征映射外加非线性激活 (ReLU)。
- **位置编码 (`PositionalEncoding`)**: 基于正弦（Sine）和余弦（Cosine）函数的绝对位置编码器，帮助输入序列获取次序位置信息。
- **编码器和解码器 (`EncoderLayer`, `DecoderLayer`, `Encoder`, `Decoder`)**: 将注意力、前馈网络、残差连接 (Residual Connection) 及归一化 (LayerNorm) 组装成的深度网络。
- **组装成型 (`Transformer`)**: 端到端的 Encoder-Decoder。文件末尾内置了一段用随机张量输入和 Mask 进行测试的简单前向传播脚本。

### 2. `模型调用示例.py`（预训练模型加载与解释）
这是一款基于 HuggingFace `transformers` 包快速读取并利用大参数多模态预训练模型 (`Qwen3-VL-32B-Instruct`) 的范例脚本。除了基本的导入代码外，它的价值主要在于注释中科普的关键知识点：
- **Tokenizer vs Processor**: 解析了在多模态（文本、图片、视频）场景中 `AutoTokenizer` （仅处理文本分词）与 `AutoProcessor` （统一处理多模态张量转换）的区别和各自职责。
- **底层加载揭秘**: 系统地说明了 `from_pretrained` 在底层工作流中的实质逻辑（读取配置文件新建骨架结构、读取如 `.safetensors` 的存储结构、装填权重字典 `load_state_dict`）。
- 结合大模型最佳实践进行了数据类型和内存的配置（利用 `bfloat16`、`device_map="auto"`）。

## 🚀 环境依赖与运行

**核心依赖：**
- `pytorch` / `torch` （运行基础 Transformer 必备）
- `transformers`、`accelerate`、`pandas`、`scikit-learn` 等（供本地大模型调用示例使用）

**测试手搓的 Transform 层：**
直接执行 `transformer.py` 即可查看最后一层的形状输出：
```bash
python transformer.py
# 将随机生成 Batch size=32，序列长度=20 的数据送入模型
# 预期将打印输出：torch.Size([32, 20, 10000])  —— 对应 [batch, seq_len_tgt, tgt_vocab]
```

**使用大模型示例：**
如果你需要跑通 `模型调用示例.py`，请确保你已经安装对应的三方库，并且具有运行该参数量模型所需的显存资源，同时务必匹配本地/远程 Qwen-VL 权重的位置。

---
📝 *本项目为探索大模型架构的绝佳材料，左手探究基础造轮子（造模型），右手对接产业主流工具及范式（调模型）。*
