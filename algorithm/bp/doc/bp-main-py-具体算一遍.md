### 本文是 main.py 具体的执行和计算过程。

### 1. 设定一个实际网络

为了让计算过程一目了然，我们使用一个最简单的结构：

* **2 个输入** ：**$x_1, x_2$**
* **1 个隐藏层（含 2 个神经元）** ：**$h_1, h_2$**
* **1 个输出层（含 1 个神经元）** ：**$o_1$**

[一个 2-2-1 神经网络结构图，并标明所有权重和偏置]

**参数和函数：**

1. **激活函数 (**$\sigma$**)：** 我们在所有地方都使用 **Sigmoid** 函数。
   * **$\sigma(z) = \frac{1}{1 + e^{-z}}$**
   * 它的导数非常方便：**$\sigma'(z) = \sigma(z) \cdot (1 - \sigma(z))$**。**(这个特性是BP算法的关键)**
2. **损失函数 (E)：** 均方误差 (MSE)。
   * **$E = \frac{1}{2}(y - \hat{y})^2$**
   * **$y$** 是真实值，**$\hat{y}$** 是我们的预测值（即 **$a_{o1}$**）。
3. **学习率 (**$\eta$**)：** 假设 **$\eta = 0.5$**。

**一组数据和初始权重（我们自己设定）：**

* **输入 (x)：** **$[x_1, x_2] = [0.1, 0.5]$**
* **真实标签 (y)：** **$[y_1] = [0.8]$**
* **初始权重和偏置（W, b）：**
  * **$w_1 = 0.2$** (从 **$x_1$** 到 **$h_1$**)
  * **$w_2 = 0.3$** (从 **$x_2$** 到 **$h_1$**)
  * **$w_3 = 0.4$** (从 **$x_1$** 到 **$h_2$**)
  * **$w_4 = 0.5$** (从 **$x_2$** 到 **$h_2$**)
  * **$b_1 = 0.1$** ( **$h_1$** 的偏置)
  * **$b_2 = 0.1$** ( **$h_2$** 的偏置)
  * **$v_1 = 0.6$** (从 **$h_1$** 到 **$o_1$**)
  * **$v_2 = 0.7$** (从 **$h_2$** 到 **$o_1$**)
  * **$c_1 = 0.2$** ( **$o_1$** 的偏置)

---

### 2. 第 0 步：前向传播 (Forward Pass)

目标： 计算出所有神经元的激活值，并算出最终的损失。

原因： BP 算法需要用到前向传播中计算出的所有激活值（$a_j$）和加权输入值（$z_j$）。我们必须先算一遍，并**“记住”**它们。

**计算隐藏层：**

* **$h_1$：**
  * **$z_{h1} = (w_1 \cdot x_1) + (w_2 \cdot x_2) + b_1 = (0.2 \cdot 0.1) + (0.3 \cdot 0.5) + 0.1$**
  * **$z_{h1} = 0.02 + 0.15 + 0.1 = 0.27$**
  * **$a_{h1} = \sigma(z_{h1}) = \sigma(0.27) \approx 0.567$**
* **$h_2$：**
  * **$z_{h2} = (w_3 \cdot x_1) + (w_4 \cdot x_2) + b_2 = (0.4 \cdot 0.1) + (0.5 \cdot 0.5) + 0.1$**
  * **$z_{h2} = 0.04 + 0.25 + 0.1 = 0.39$**
  * **$a_{h2} = \sigma(z_{h2}) = \sigma(0.39) \approx 0.596$**

**计算输出层：**

* **$o_1$：**
  * **$z_{o1} = (v_1 \cdot a_{h1}) + (v_2 \cdot a_{h2}) + c_1 = (0.6 \cdot 0.567) + (0.7 \cdot 0.596) + 0.2$**
  * **$z_{o1} \approx 0.340 + 0.417 + 0.2 = 0.957$**
  * **$\hat{y}_1 = a_{o1} = \sigma(z_{o1}) = \sigma(0.957) \approx \mathbf{0.723}$**

**计算损失 (E)：**

* **$E = \frac{1}{2}(y_1 - \hat{y}_1)^2 = \frac{1}{2}(0.8 - 0.723)^2 = \frac{1}{2}(0.077)^2 \approx \mathbf{0.00296}$**

**前向传播完成。** 我们的网络预测 **$\hat{y}_1 = 0.723$**，而目标是 **$y_1 = 0.8$**。现在开始反向传播，纠正这个错误。

---

### 3. 反向传播 (Backward Pass)

#### 第 1 部分：计算输出层 (**$\frac{\partial E}{\partial v_1}, \frac{\partial E}{\partial v_2}, \frac{\partial E}{\partial c_1}$**)

目标： 计算输出层权重 $v_1, v_2$ 和偏置 $c_1$ 的梯度。

关键公式 (来自上一节)：

* **$\frac{\partial E}{\partial v_{jk}} = \delta_k \cdot a_j$**
* **$\frac{\partial E}{\partial c_k} = \delta_k$**
* 其中 **$\delta_k = \frac{\partial E}{\partial \hat{y}_k} \cdot \frac{\partial \hat{y}_k}{\partial z_k}$**

**Step 1.1：计算输出层误差项 **$\delta_{o1}$****

* **$\frac{\partial E}{\partial \hat{y}_1}$** (损失对预测的导数):
  * **$E = \frac{1}{2}(y_1 - \hat{y}_1)^2$**
  * **$\frac{\partial E}{\partial \hat{y}_1} = (y_1 - \hat{y}_1) \cdot (-1) = (\hat{y}_1 - y_1) = (0.723 - 0.8) = \mathbf{-0.077}$**
* **$\frac{\partial \hat{y}_1}{\partial z_{o1}}$** (激活对加权输入的导数):
  * **$\hat{y}_1 = \sigma(z_{o1})$**
  * **$\frac{\partial \hat{y}_1}{\partial z_{o1}} = \sigma'(z_{o1}) = \sigma(z_{o1})(1 - \sigma(z_{o1})) = \hat{y}_1 (1 - \hat{y}_1)$**
  * **$\frac{\partial \hat{y}_1}{\partial z_{o1}} = 0.723 \cdot (1 - 0.723) = 0.723 \cdot 0.277 \approx \mathbf{0.200}$**
* **$\delta_{o1}$** (误差项)：
  * **$\delta_{o1} = \frac{\partial E}{\partial \hat{y}_1} \cdot \frac{\partial \hat{y}_1}{\partial z_{o1}} = (-0.077) \cdot (0.200) = \mathbf{-0.0154}$**
  * **原因：** 这个 **$\delta_{o1}$** 就是 **$\frac{\partial E}{\partial z_{o1}}$**。它代表“**$z_{o1}$** 变化一点点，总损失 E 会变化多少”。这是反向传播的 **起始信号** 。

**Step 1.2：计算输出层梯度**

* **$\frac{\partial E}{\partial v_1}$** (对 **$v_1$** 的梯度):
  * **公式：** **$\delta_{o1} \cdot a_{h1}$** (目标误差 **$\times$** 源激活)
  * **计算：** **$(-0.0154) \cdot 0.567 \approx \mathbf{-0.00873}$**
* **$\frac{\partial E}{\partial v_2}$** (对 **$v_2$** 的梯度):
  * **公式：** **$\delta_{o1} \cdot a_{h2}$**
  * **计算：** **$(-0.0154) \cdot 0.596 \approx \mathbf{-0.00918}$**
* **$\frac{\partial E}{\partial c_1}$** (对 **$c_1$** 的梯度):
  * **公式：** **$\delta_{o1}$**
  * **计算：** **$\mathbf{-0.0154}$**

---

#### 第 2 部分：计算隐藏层 (**$\frac{\partial E}{\partial w_1}, \dots, \frac{\partial E}{\partial b_2}$**)

目标： 计算隐藏层权重 $w_1, \dots, w_4$ 和偏置 $b_1, b_2$ 的梯度。

关键公式 (来自上一节)：

* **$\frac{\partial E}{\partial w_{ij}} = \delta_j \cdot x_i$**
* **$\frac{\partial E}{\partial b_j} = \delta_j$**
* 其中 **$\delta_j = (\sum_k \delta_k v_{jk}) \cdot \sigma'(z_j)$**

**Step 2.1：计算隐藏层误差项 **$\delta_{h1}$** 和 **$\delta_{h2}$****

* **这就是“反向传播”的真正体现！** 我们要把 **$\delta_{o1}$** 的误差**传播**回 **$h_1$** 和 **$h_2$**。
* **计算 **$\delta_{h1}$** ( **$h_1$** 的误差项):**
  * **$\sum_k \delta_k v_{jk}$** (来自 **$h_1$** 后方的**所有**误差的总和):
    * **$h_1$** 只连接到 **$o_1$**，所以 **$k$** 只有 **$o_1$** 一项。
    * **$(\delta_{o1} \cdot v_1) = (-0.0154 \cdot 0.6) = \mathbf{-0.00924}$**
  * **$\sigma'(z_{h1})$** ( **$h_1$** 自己的激活函数导数):
    * **$\sigma'(z_{h1}) = a_{h1} (1 - a_{h1}) = 0.567 \cdot (1 - 0.567) = 0.567 \cdot 0.433 \approx \mathbf{0.245}$**
  * **$\delta_{h1}$** (合并)：
    * **$\delta_{h1} = (-0.00924) \cdot (0.245) \approx \mathbf{-0.00226}$**
* **计算 **$\delta_{h2}$** ( **$h_2$** 的误差项):**
  * **$\sum_k \delta_k v_{jk}$** (来自 **$h_2$** 后方的误差):
    * **$h_2$** 只连接到 **$o_1$**。
    * **$(\delta_{o1} \cdot v_2) = (-0.0154 \cdot 0.7) = \mathbf{-0.01078}$**
  * **$\sigma'(z_{h2})$** ( **$h_2$** 自己的激活函数导数):
    * **$\sigma'(z_{h2}) = a_{h2} (1 - a_{h2}) = 0.596 \cdot (1 - 0.596) = 0.596 \cdot 0.404 \approx \mathbf{0.241}$**
  * **$\delta_{h2}$** (合并)：
    * **$\delta_{h2} = (-0.01078) \cdot (0.241) \approx \mathbf{-0.00260}$**

**Step 2.2：计算隐藏层梯度**

* **原因：** 现在我们有了 **$\delta_{h1}$** 和 **$\delta_{h2}$**，我们可以像在输出层一样，使用“目标误差 **$\times$** 源激活”规则来计算梯度。这里的“源激活”就是输入 **$x_1$** 和 **$x_2$**。
* **$\frac{\partial E}{\partial w_1}$** ( **$w_1$** 的梯度, **$x_1 \rightarrow h_1$**):
  * **公式：** **$\delta_{h1} \cdot x_1$**
  * **计算：** **$(-0.00226) \cdot 0.1 = \mathbf{-0.000226}$**
* **$\frac{\partial E}{\partial w_2}$** ( **$w_2$** 的梯度, **$x_2 \rightarrow h_1$**):
  * **公式：** **$\delta_{h1} \cdot x_2$**
  * **计算：** **$(-0.00226) \cdot 0.5 = \mathbf{-0.00113}$**
* **$\frac{\partial E}{\partial w_3}$** ( **$w_3$** 的梯度, **$x_1 \rightarrow h_2$**):
  * **公式：** **$\delta_{h2} \cdot x_1$**
  * **计算：** **$(-0.00260) \cdot 0.1 = \mathbf{-0.000260}$**
* **$\frac{\partial E}{\partial w_4}$** ( **$w_4$** 的梯度, **$x_2 \rightarrow h_2$**):
  * **公式：** **$\delta_{h2} \cdot x_2$**
  * **计算：** **$(-0.00260) \cdot 0.5 = \mathbf{-0.00130}$**
* **$\frac{\partial E}{\partial b_1}$** ( **$b_1$** 的梯度):
  * **公式：** **$\delta_{h1}$**
  * **计算：** **$\mathbf{-0.00226}$**
* **$\frac{\partial E}{\partial b_2}$** ( **$b_2$** 的梯度):
  * **公式：** **$\delta_{h2}$**
  * **计算：** **$\mathbf{-0.00260}$**

---

### 4. 第 5 步：更新参数

目标： 使用梯度下降法更新所有权重和偏置。

公式： $w_{\text{new}} = w_{\text{old}} - \eta \cdot \frac{\partial E}{\partial w}$

学习率 $\eta = 0.5$

**更新输出层：**

* **$v_1^{\text{new}} = v_1 - \eta \cdot \frac{\partial E}{\partial v_1} = 0.6 - (0.5 \cdot -0.00873) = 0.6 + 0.004365 = \mathbf{0.604365}$**
* **$v_2^{\text{new}} = v_2 - \eta \cdot \frac{\partial E}{\partial v_2} = 0.7 - (0.5 \cdot -0.00918) = 0.7 + 0.00459 = \mathbf{0.70459}$**
* **$c_1^{\text{new}} = c_1 - \eta \cdot \frac{\partial E}{\partial c_1} = 0.2 - (0.5 \cdot -0.0154) = 0.2 + 0.0077 = \mathbf{0.2077}$**

**更新隐藏层：**

* **$w_1^{\text{new}} = w_1 - \eta \cdot \frac{\partial E}{\partial w_1} = 0.2 - (0.5 \cdot -0.000226) = 0.2 + 0.000113 = \mathbf{0.200113}$**
* **$w_2^{\text{new}} = w_2 - \eta \cdot \frac{\partial E}{\partial w_2} = 0.3 - (0.5 \cdot -0.00113) = 0.3 + 0.000565 = \mathbf{0.300565}$**
* **$w_3^{\text{new}} = w_3 - \eta \cdot \frac{\partial E}{\partial w_3} = 0.4 - (0.5 \cdot -0.000260) = 0.4 + 0.00013 = \mathbf{0.40013}$**
* **$w_4^{\text{new}} = w_4 - \eta \cdot \frac{\partial E}{\partial w_4} = 0.5 - (0.5 \cdot -0.00130) = 0.5 + 0.00065 = \mathbf{0.50065}$**
* **$b_1^{\text{new}} = b_1 - \eta \cdot \frac{\partial E}{\partial b_1} = 0.1 - (0.5 \cdot -0.00226) = 0.1 + 0.00113 = \mathbf{0.10113}$**
* **$b_2^{\text{new}} = b_2 - \eta \cdot \frac{\partial E}{\partial b_2} = 0.1 - (0.5 \cdot -0.00260) = 0.1 + 0.0013 = \mathbf{0.1013}$**

**推导完成！**

我们已经计算了**所有**参数的梯度，并完成了**一次**参数更新。

如果我们现在把**相同的输入** **$[0.1, 0.5]$** 再次送入 **更新后的网络** （使用 **$w_1^{\text{new}}, v_1^{\text{new}} \dots$**），新的预测值 **$\hat{y}$** 将会比 0.723 更接近 0.8，总损失 **$E$** 将会小于 0.00296。重复这个过程成千上万次，网络就会被训练好。
