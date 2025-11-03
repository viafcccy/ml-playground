import math

# ----------
# 0. 辅助函数
# ----------

def sigmoid(z):
    """Sigmoid 激活函数"""
    return 1 / (1 + math.exp(-z))

# ----------
# 1. 初始化
# ----------
# 所有参数、输入和目标值都与我们推导中的一致

# 输入
x = [0.1, 0.5]
# 真实目标
y_true = 0.8

# 学习率
eta = 0.5

# 初始参数 (权重和偏置)
params = {
    'w1': 0.2, 'w2': 0.3, # -> h1
    'w3': 0.4, 'w4': 0.5, # -> h2
    'b1': 0.1,            # h1 bias
    'b2': 0.1,            # h2 bias
    'v1': 0.6, 'v2': 0.7, # -> o1
    'c1': 0.2             # o1 bias
}

# ----------
# 2. 正向传播 (Forward Pass)
# ----------
def forward_pass(x, params):
    """
    执行一次正向传播，并“缓存”所有中间值以备反向传播使用。
    """
    
    # 1. 计算隐藏层 (h1, h2)
    # z = (w * x) + b
    z_h1 = (params['w1'] * x[0]) + (params['w2'] * x[1]) + params['b1']
    a_h1 = sigmoid(z_h1) # 激活
    
    z_h2 = (params['w3'] * x[0]) + (params['w4'] * x[1]) + params['b2']
    a_h2 = sigmoid(z_h2) # 激活
    
    # 2. 计算输出层 (o1)
    # z = (v * a) + c
    z_o1 = (params['v1'] * a_h1) + (params['v2'] * a_h2) + params['c1']
    y_pred = sigmoid(z_o1) # 最终预测值
    
    # 3. 缓存所有值
    # BP 算法需要用到前向传播中的所有 z (加权输入) 和 a (激活值)
    cache = {
        'x': x,
        'z_h1': z_h1, 'a_h1': a_h1,
        'z_h2': z_h2, 'a_h2': a_h2,
        'z_o1': z_o1, 'y_pred': y_pred
    }
    return y_pred, cache

# ----------
# 3. 计算损失 (Loss)
# ----------
def calculate_loss(y_true, y_pred):
    """计算均方误差 (MSE)"""
    # E = 1/2 * (y_true - y_pred)^2
    return 0.5 * (y_true - y_pred)**2

# ----------
# 4. 反向传播 (Backward Pass)
# ----------
def backward_pass(y_true, params, cache):
    """
    执行一次反向传播，计算所有参数的梯度。
    """
    grads = {}
    
    # --- 4.1. 输出层梯度 ---
    
    # 从缓存中获取所需的值
    y_pred = cache['y_pred']
    a_h1 = cache['a_h1']
    a_h2 = cache['a_h2']
    z_o1 = cache['z_o1']

    # 计算输出层误差项: delta_o1
    # delta_k = (y_hat_k - y_k) * sigmoid'(z_k)
    # (y_hat_k - y_k)
    dE_dy_pred = y_pred - y_true 
    # sigmoid'(z_o1) = a_o1 * (1 - a_o1)
    dy_pred_dz_o1 = y_pred * (1 - y_pred) 
    # delta_o1 = dE/dz_o1
    delta_o1 = dE_dy_pred * dy_pred_dz_o1

    # 计算 v1, v2, c1 的梯度
    # dE/dv_jk = delta_k * a_j
    grads['v1'] = delta_o1 * a_h1
    grads['v2'] = delta_o1 * a_h2
    # dE/dc_k = delta_k
    grads['c1'] = delta_o1
    
    # --- 4.2. 隐藏层梯度 ---
    
    # 从缓存中获取所需的值
    z_h1 = cache['z_h1']
    z_h2 = cache['z_h2']
    x = cache['x']
    
    # 计算隐藏层误差项: delta_h1
    # delta_j = (sum_k(delta_k * v_jk)) * sigmoid'(z_j)
    # sum_k(delta_k * v_jk) -> 只有一个k(o1)
    sum_delta_v1 = delta_o1 * params['v1']
    # sigmoid'(z_h1) = a_h1 * (1 - a_h1)
    da_h1_dz_h1 = a_h1 * (1 - a_h1)
    # delta_h1 = dE/dz_h1
    delta_h1 = sum_delta_v1 * da_h1_dz_h1
    
    # 计算隐藏层误差项: delta_h2
    sum_delta_v2 = delta_o1 * params['v2']
    da_h2_dz_h2 = a_h2 * (1 - a_h2)
    # delta_h2 = dE/dz_h2
    delta_h2 = sum_delta_v2 * da_h2_dz_h2

    # 计算 w1, w2, w3, w4, b1, b2 的梯度
    # dE/dw_ij = delta_j * x_i
    grads['w1'] = delta_h1 * x[0]
    grads['w2'] = delta_h1 * x[1]
    grads['w3'] = delta_h2 * x[0]
    grads['w4'] = delta_h2 * x[1]
    # dE/db_j = delta_j
    grads['b1'] = delta_h1
    grads['b2'] = delta_h2
    
    return grads

# ----------
# 5. 更新参数
# ----------
def update_parameters(params, grads, eta):
    """
    使用梯度下降法更新所有参数。
    w_new = w_old - eta * grad
    """
    updated_params = {}
    for key, value in params.items():
        updated_params[key] = value - eta * grads[key]
    return updated_params

# ----------
# 6. 执行训练
# ----------

# 打印初始状态
print(f"--- 训练开始 ---")
print(f"初始输入: {x}, 真实目标: {y_true}")
print(f"初始参数 (w1): {params['w1']:.6f}")

# --- 第 1 步：正向传播 ---
y_pred, cache = forward_pass(x, params)
initial_loss = calculate_loss(y_true, y_pred)
print(f"\n--- 正向传播 (第 1 步) ---")
print(f"z_h1: {cache['z_h1']:.3f} -> a_h1: {cache['a_h1']:.3f}")
print(f"z_h2: {cache['z_h2']:.3f} -> a_h2: {cache['a_h2']:.3f}")
print(f"z_o1: {cache['z_o1']:.3f} -> 预测值 y_pred: {y_pred:.6f}")
print(f"初始损失 (E): {initial_loss:.6f}")

# --- 第 2 步：反向传播 ---
grads = backward_pass(y_true, params, cache)
print(f"\n--- 反向传播 (第 2 步) ---")
print(f"输出层误差 (delta_o1): {grads['c1']:.6f}")
print(f"隐藏层误差 (delta_h1): {grads['b1']:.6f}")
print(f"v1 的梯度 (grad_v1):   {grads['v1']:.6f}")
print(f"w1 的梯度 (grad_w1):   {grads['w1']:.6f}")

# --- 第 3 步：更新参数 ---
updated_params = update_parameters(params, grads, eta)
print(f"\n--- 参数更新 (第 3 步) ---")
print(f"w1 (旧): {params['w1']:.6f} -> w1 (新): {updated_params['w1']:.6f}")
print(f"v1 (旧): {params['v1']:.6f} -> v1 (新): {updated_params['v1']:.6f}")

# --- 第 4 步：用新参数验证 ---
# 我们用更新后的参数再跑一次正向传播，看看损失是否下降
y_pred_new, _ = forward_pass(x, updated_params)
new_loss = calculate_loss(y_true, y_pred_new)

print(f"\n--- 验证更新 (第 4 步) ---")
print(f"新参数的预测值: {y_pred_new:.6f}")
print(f"损失变化: {initial_loss:.6f} (旧) -> {new_loss:.6f} (新)")

if new_loss < initial_loss:
    print("\n成功！损失已降低，反向传播和更新工作正常。")
else:
    print("\n错误！损失未降低。")