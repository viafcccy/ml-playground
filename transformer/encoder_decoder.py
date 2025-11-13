"""
只复现前向传播，反向传播只依赖原生库无法实现，可以参考：https://github.com/karpathy/nanoGPT
"""

import numpy as np


def softmax(x, axis=-1):
    """沿最后一个轴计算 softmax"""
    # 减去最大值以保证数值稳定性
    e_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e_x / np.sum(e_x, axis=axis, keepdims=True)


def relu(x):
    """ReLU 激活函数"""
    return np.maximum(0, x)


def layer_norm(x, gamma, beta, eps=1e-5):
    """
    实现层归一化 (Layer Normalization) 的前向传播
    x 的形状：(batch_size, seq_len, d_model)
    gamma, beta 的形状：(d_model,)
    """
    mean = np.mean(x, axis=-1, keepdims=True)
    variance = np.var(x, axis=-1, keepdims=True)

    # 归一化
    x_normalized = (x - mean) / np.sqrt(variance + eps)

    # 缩放和平移
    return gamma * x_normalized + beta


def positional_encoding(seq_len, d_model):
    """生成位置编码"""
    pos = np.arange(seq_len)[:, np.newaxis]
    div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))

    pe = np.zeros((seq_len, d_model))
    pe[:, 0::2] = np.sin(pos * div_term)
    pe[:, 1::2] = np.cos(pos * div_term)
    return pe


def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    缩放点积注意力的前向传播
    Q, K, V 的形状：(..., seq_len, d_k)
    """
    d_k = Q.shape[-1]

    # 1. Q * K^T
    # (..., seq_len_q, d_k) @ (..., d_k, seq_len_k) -> (..., seq_len_q, seq_len_k)
    scores = np.matmul(Q, K.swapaxes(-2, -1))

    # 2. 缩放
    scores = scores / np.sqrt(d_k)

    # 3. 掩码 (可选)
    if mask is not None:
        # 我们使用一个很大的负数，这样 softmax 后它就接近 0
        scores = np.where(mask == 0, -1e9, scores)

    # 4. Softmax
    # (..., seq_len_q, seq_len_k)
    attention_weights = softmax(scores)

    # 5. 乘以 V
    # (..., seq_len_q, seq_len_k) @ (..., seq_len_v, d_v) -> (..., seq_len_q, d_v)
    # (seq_len_k == seq_len_v)
    output = np.matmul(attention_weights, V)

    return output, attention_weights


# --- 0. 定义超参数 ---
# 我们使用一个极简的 Transformer
batch_size = 1
seq_len_en = 3  # "I love you"
seq_len_de = 2  # 模拟 "我" 之后的 "爱"
d_model = 64    # 嵌入维度 (必须能被 h 整除)
h = 4           # 头数
d_k = d_model // h  # 16
d_ff = 128      # FFN 内部维度

# --- 1. 模拟输入 ---
# 假设 "I love you" -> [1, 2, 3]
# 假设 "<start> 我" -> [0, 10]
input_en_ids = np.array([[1, 2, 3]])  # (b=1, seq_len=3)
input_de_ids = np.array([[0, 10]])   # (b=1, seq_len=2)

# 模拟词嵌入表
vocab_size = 20
token_embeddings = np.random.rand(vocab_size, d_model)

# 模拟输入嵌入
x = token_embeddings[input_en_ids] + positional_encoding(seq_len_en, d_model)
y = token_embeddings[input_de_ids] + positional_encoding(seq_len_de, d_model)
# x.shape -> (1, 3, 64)
# y.shape -> (1, 2, 64)

# --- 2. 模拟编码器 (Encoder) ---
print("--- 编码器开始 ---")

# 2.1 编码器自注意力 (Multi-Head Self-Attention)
# 模拟权重
W_q_en = np.random.rand(d_model, d_model)
W_k_en = np.random.rand(d_model, d_model)
W_v_en = np.random.rand(d_model, d_model)
W_o_en = np.random.rand(d_model, d_model)

# 计算 Q, K, V
Q_en = x @ W_q_en
K_en = x @ W_k_en
V_en = x @ W_v_en

# (这里为了简单，省略了多头的 reshape 过程，我们假设 h=1, d_k=d_model)
# 实际上你需要 reshape Q, K, V 为 (b, h, seq_len, d_k)
# 并调用 scaled_dot_product_attention

# 假设调用了注意力函数
attn_output_en, _ = scaled_dot_product_attention(Q_en, K_en, V_en)
attn_output_en = attn_output_en @ W_o_en  # 投影回 d_model

# 2.2 Add & Norm
# 模拟 LayerNorm 的 gamma 和 beta
gamma1_en = np.ones(d_model)
beta1_en = np.zeros(d_model)
norm1_en = layer_norm(x + attn_output_en, gamma1_en, beta1_en)

# 2.3 FFN
W_1_en = np.random.rand(d_model, d_ff)
b_1_en = np.random.rand(d_ff)
W_2_en = np.random.rand(d_ff, d_model)
b_2_en = np.random.rand(d_model)

ffn_output_en = relu(norm1_en @ W_1_en + b_1_en) @ W_2_en + b_2_en

# 2.4 Add & Norm
gamma2_en = np.ones(d_model)
beta2_en = np.zeros(d_model)
# 编码器的最终输出 (Memory)
memory = layer_norm(norm1_en + ffn_output_en, gamma2_en, beta2_en)

print(f"编码器 Memory (I love you) 形状: {memory.shape}")  # (1, 3, 64)


# --- 3. 模拟解码器 (Decoder) ---
# 输入 y 是 "<start> 我"
print("\n--- 解码器开始 ---")

# 3.1 解码器带掩码的自注意力 (Masked Self-Attention)
# 模拟权重 (解码器有自己的权重)
W_q_de_m = np.random.rand(d_model, d_model)
W_k_de_m = np.random.rand(d_model, d_model)
W_v_de_m = np.random.rand(d_model, d_model)
W_o_de_m = np.random.rand(d_model, d_model)

Q_de_m = y @ W_q_de_m
K_de_m = y @ W_k_de_m
V_de_m = y @ W_v_de_m

# 创建掩码 (t=2 时，"我" 只能看 <start> 和 "我")
# 这是一个 (seq_len, seq_len) 的上三角矩阵
de_mask = np.tril(np.ones((seq_len_de, seq_len_de)))
# de_mask:
# [[1, 0],
#  [1, 1]]

attn_output_de_m, _ = scaled_dot_product_attention(
    Q_de_m, K_de_m, V_de_m, mask=de_mask)
attn_output_de_m = attn_output_de_m @ W_o_de_m

gamma1_de = np.ones(d_model)
beta1_de = np.zeros(d_model)
norm1_de = layer_norm(y + attn_output_de_m, gamma1_de, beta1_de)

# 3.2 交叉注意力 (Cross-Attention)
# 这是关键：Q 来自解码器 (norm1_de)，K 和 V 来自编码器 (memory)
print("--- 交叉注意力 ---")
print(f"  Q_cross (来自 '我') 形状: {norm1_de.shape}")
print(f"  K_cross (来自 'I love you') 形状: {memory.shape}")
print(f"  V_cross (来自 'I love you') 形状: {memory.shape}")

W_q_de_c = np.random.rand(d_model, d_model)
W_k_de_c = np.random.rand(d_model, d_model)
W_v_de_c = np.random.rand(d_model, d_model)
W_o_de_c = np.random.rand(d_model, d_model)

Q_cross = norm1_de @ W_q_de_c
K_cross = memory @ W_k_de_c  # <-- 来自编码器
V_cross = memory @ W_v_de_c  # <-- 来自编码器

# 交叉注意力不需要掩码
attn_output_de_c, cross_attn_weights = scaled_dot_product_attention(
    Q_cross, K_cross, V_cross)
attn_output_de_c = attn_output_de_c @ W_o_de_c

print(f"  交叉注意力权重形状: {cross_attn_weights.shape}")  # (1, 2, 3)
# 索引 [0, 1, :] 代表了 "我" 对 "I", "love", "you" 的注意力
# 理想情况下，"我" -> [0.9, 0.05, 0.05] (t=1, 即 <start> -> "我" 时)
# 理想情况下，"爱" -> [0.1, 0.8, 0.1] (t=2, 即 "我" -> "爱" 时)

gamma2_de = np.ones(d_model)
beta2_de = np.zeros(d_model)
norm2_de = layer_norm(norm1_de + attn_output_de_c, gamma2_de, beta2_de)

# 3.3 FFN
# (省略 FFN 和 最后的 Add&Norm, 流程同编码器)
# ...
# 假设 FFN 和 Add&Norm 完成
decoder_output = norm2_de  # (只是示例)

# --- 4. 最终输出 (Final Output) ---
W_final_logits = np.random.rand(d_model, vocab_size)

# 我们只关心最后一个时间步的预测
last_time_step_output = decoder_output[:, -1, :]  # (b, d_model)
logits = last_time_step_output @ W_final_logits  # (b, vocab_size)
probabilities = softmax(logits)

# 预测的下一个词的索引
next_word_index = np.argmax(probabilities, axis=-1)

print("\n--- 最终预测 ---")
print(f"Logits 形状: {logits.shape}")
print(f"概率分布形状: {probabilities.shape}")
print(f"预测的下一个词 (例如 '爱') 的索引: {next_word_index}")
