### 1. 目标和设定

**我们的目标是什么？**
我们的目标是**更新**网络中的所有**权重（W）**和**偏置（b）**，以**最小化**一个**损失函数（E）**。

**如何更新？**
我们使用**梯度下降法**。以一个权重 $w$ 为例，更新规则是：

$$
w_{\text{new}} = w_{\text{old}} - \eta \cdot \frac{\partial E}{\partial w_{\text{old}}}
$$

* $w_{\text{new}}$：更新后的权重。
* $w_{\text{old}}$：更新前的权重。
* $\eta$（eta）：学习率，控制我们“走”多快。
* $\frac{\partial E}{\partial w_{\text{old}}}$：**核心中的核心**。这是**损失函数 $E$** 对**权重 $w$** 的**偏导数**，也叫**梯度**。它告诉我们：“如果我把 $w$ 增加一点点，总损失 $E$ 会变化多少？”
  * 如果 $\frac{\partial E}{\partial w} > 0$，说明 $w$ 增加会导致 $E$ 增加。为了减小 $E$，我们应该**减小** $w$。
  * 如果 $\frac{\partial E}{\partial w} < 0$，说明 $w$ 增加会导致 $E$ 减小。为了减小 $E$，我们应该**增加** $w$。
  * 这就是为什么更新规则里是**减号**（$- \eta$）。

所以，**BP 算法的全部目的，就是高效地计算出 $\frac{\partial E}{\partial w}$ 和 $\frac{\partial E}{\partial b}$，对网络中的每一个 $w$ 和 $b$。**

---

### 2. 建立一个简单的网络

为了推导，我们必须有一个具体的网络。我们用一个最简单的、只有一个隐藏层的全连接网络。

[一个简单的三层（输入、隐藏、输出）神经网络结构图]

* **输入层 (i)**：$x_i$
* **隐藏层 (j)**：
  * $w_{ij}$：从输入 $i$ 到隐藏 $j$ 的权重。
  * $z_j$：隐藏神经元 $j$ 的**加权输入**（pre-activation）。
  * $a_j$：隐藏神经元 $j$ 的**激活输出**（activation）。
* **输出层 (k)**：
  * $v_{jk}$：从隐藏 $j$ 到输出 $k$ 的权重。（我们用 $v$ 来区别于 $w$）
  * $z_k$：输出神经元 $k$ 的**加权输入**。
  * $\hat{y}_k$：输出神经元 $k$ 的**激活输出**（即网络预测值）。

**符号定义：**

* $x_i$：输入 $i$
* $y_k$：真实标签 $k$
* $w_{ij}, b_j$：输入层到隐藏层的权重和偏置
* $v_{jk}, c_k$：隐藏层到输出层的权重和偏置
* $\sigma$：隐藏层的激活函数（例如 Sigmoid 或 ReLU）
* $\phi$：输出层的激活函数（例如 Softmax 或 Sigmoid）

**前向传播（Forward Pass）的计算：**

1. **隐藏层：**
   * $z_j = \sum_i (w_{ij} \cdot x_i) + b_j$  （加权求和）
   * $a_j = \sigma(z_j)$ （激活）
2. **输出层：**
   * $z_k = \sum_j (v_{jk} \cdot a_j) + c_k$ （加权求和）
   * $\hat{y}_k = \phi(z_k)$ （激活，得到预测值）
3. **损失函数：**
   * 我们使用均方误差（MSE）作为例子，因为它最简单。
   * $E = \frac{1}{2} \sum_k (y_k - \hat{y}_k)^2$ （注意：$\frac{1}{2}$ 是为了求导时和平方的 $2$ 抵消，方便计算）

---

### 3. 反向传播推导

我们要计算 $\frac{\partial E}{\partial v_{jk}}$ 和 $\frac{\partial E}{\partial w_{ij}}$。我们会从后往前推，这正是“反向传播”的含义。

#### 第 1 部分：计算输出层参数的梯度 ($\frac{\partial E}{\partial v_{jk}}$ 和 $\frac{\partial E}{\partial c_k}$)

我们要计算 $\frac{\partial E}{\partial v_{jk}}$。根据链式法则，我们找 $v_{jk}$ 影响 $E$ 的路径：
**路径：** $v_{jk} \rightarrow z_k \rightarrow \hat{y}_k \rightarrow E$

**链式法则展开：**

$$
\frac{\partial E}{\partial v_{jk}} = \frac{\partial E}{\partial \hat{y}_k} \cdot \frac{\partial \hat{y}_k}{\partial z_k} \cdot \frac{\partial z_k}{\partial v_{jk}}
$$

我们来**一步一步拆解**这三项：

1. **$\frac{\partial E}{\partial \hat{y}_k}$** （损失 $E$ 对 预测值 $\hat{y}_k$ 的导数）

   * **原因：** 这一项衡量的是“**预测值 $\hat{y}_k$ 错了多少？**”。
   * **计算：** $E = \frac{1}{2} (y_k - \hat{y}_k)^2 + \dots$ （只看和 $k$ 相关的项）
   * $\frac{\partial E}{\partial \hat{y}_k} = \frac{1}{2} \cdot 2 \cdot (y_k - \hat{y}_k) \cdot (-1) = (\hat{y}_k - y_k)$
   * **结果：** $(\hat{y}_k - y_k)$，即 **(预测值 - 真实值)**。
2. **$\frac{\partial \hat{y}_k}{\partial z_k}$** （输出激活 $\hat{y}_k$ 对 加权输入 $z_k$ 的导数）

   * **原因：** 这一项衡量的是“**输出激活函数在 $z_k$ 点的敏感度**”。
   * **计算：** $\hat{y}_k = \phi(z_k)$
   * $\frac{\partial \hat{y}_k}{\partial z_k} = \phi'(z_k)$
   * **结果：** $\phi'(z_k)$，即**输出激活函数的导数**。
3. **$\frac{\partial z_k}{\partial v_{jk}}$** （加权输入 $z_k$ 对 权重 $v_{jk}$ 的导数）

   * **原因：** 这一项衡量的是“**权重 $v_{jk}$ 对 $z_k$ 的贡献有多大？**”。
   * **计算：** $z_k = \sum_j (v_{jk} \cdot a_j) + c_k = (v_{j'k} \cdot a_{j'} + \dots + v_{jk} \cdot a_j + \dots) + c_k$
   * 当对 $v_{jk}$ 求导时，所有其他项都是常数（变为 0）。
   * $\frac{\partial z_k}{\partial v_{jk}} = a_j$
   * **结果：** $a_j$，即**从隐藏层传来的激活值**。

**把三项乘起来：**

$$
\frac{\partial E}{\partial v_{jk}} = (\hat{y}_k - y_k) \cdot \phi'(z_k) \cdot a_j
$$

**引入一个关键概念：$\delta_k$（输出层误差项）**
我们把前两项合并，定义为**输出节点 $k$ 的误差项 $\delta_k$**：

$$
\delta_k \equiv \frac{\partial E}{\partial z_k} = \frac{\partial E}{\partial \hat{y}_k} \cdot \frac{\partial \hat{y}_k}{\partial z_k} = (\hat{y}_k - y_k) \cdot \phi'(z_k)
$$

* **原因：** 这个 $\delta_k$ 很有意义，它代表了**总损失 $E$ 对输出层加权输入 $z_k$ 的敏感度**。它融合了“预测错了多少”（$\frac{\partial E}{\partial \hat{y}_k}$）和“激活函数有多敏感”（$\frac{\partial \hat{y}_k}{\partial z_k}$）。

**重写梯度：**

$$
\frac{\partial E}{\partial v_{jk}} = \delta_k \cdot a_j
$$

* **直观理解：** 这个公式非常优雅。它说明 $v_{jk}$ 的梯度 =（它指向的**目标节点 $k$ 的误差 $\delta_k$**） $\times$ （它来自的**源节点 $j$ 的激活 $a_j$**）。
* **对于偏置 $c_k$：** * $\frac{\partial E}{\partial c_k} = \frac{\partial E}{\partial z_k} \cdot \frac{\partial z_k}{\partial c_k} = \delta_k \cdot 1 = \delta_k$
  * （因为 $\frac{\partial z_k}{\partial c_k} = 1$）。偏置的梯度就是该节点的误差项。

---

#### 第 2 部分：计算隐藏层参数的梯度 ($\frac{\partial E}{\partial w_{ij}}$ 和 $\frac{\partial E}{\partial b_j}$)

这是 BP 最精妙的部分。我们要计算 $\frac{\partial E}{\partial w_{ij}}$。
**路径：** $w_{ij} \rightarrow z_j \rightarrow a_j \rightarrow (\text{所有 } z_k) \rightarrow (\text{所有 } \hat{y}_k) \rightarrow E$

**注意！** $a_j$ 会影响**所有**的输出节点 $z_k$（$k=1, 2, \dots$），而**所有** $z_k$ 都会影响最终的总损失 $E$。
所以，当应用链式法则时，我们必须把 $a_j$ 对 $E$ 的所有贡献**加起来**。

**链式法则展开：**

$$
\frac{\partial E}{\partial w_{ij}} = \frac{\partial E}{\partial z_j} \cdot \frac{\partial z_j}{\partial w_{ij}}
$$

我们先来拆解这两项：

1. **$\frac{\partial z_j}{\partial w_{ij}}$** （加权输入 $z_j$ 对 权重 $w_{ij}$ 的导数）

   * **原因：** 和第 1 部分的 $\frac{\partial z_k}{\partial v_{jk}}$ 完全一样。
   * **计算：** $z_j = \sum_i (w_{ij} \cdot x_i) + b_j$
   * $\frac{\partial z_j}{\partial w_{ij}} = x_i$
   * **结果：** $x_i$，即**从输入层传来的激活值（即输入本身）**。
2. **$\frac{\partial E}{\partial z_j}$** （总损失 $E$ 对 隐藏层加权输入 $z_j$ 的导数）

   * **原因：** 这是最难的一项。我们需要再次使用链式法则。
   * **路径：** $z_j \rightarrow a_j \rightarrow (\text{所有 } z_k) \rightarrow E$
   * $\frac{\partial E}{\partial z_j} = \frac{\partial E}{\partial a_j} \cdot \frac{\partial a_j}{\partial z_j}$
   * 我们再拆解这两小项：
     * **$\frac{\partial a_j}{\partial z_j}$**：（简单）$a_j = \sigma(z_j)$，所以 $\frac{\partial a_j}{\partial z_j} = \sigma'(z_j)$。这是**隐藏层激活函数的导数**。
     * **$\frac{\partial E}{\partial a_j}$**：（复杂）$a_j$ 通过**所有**的 $v_{jk}$ 影响**所有**的 $z_k$，进而影响 $E$。
       * $\frac{\partial E}{\partial a_j} = \sum_k \left( \frac{\partial E}{\partial z_k} \cdot \frac{\partial z_k}{\partial a_j} \right)$
       * **原因：** 这是多元链式法则。$E$ 的变化来自 $a_j$ 对 *每个* $z_k$ 造成的“扰动”的总和。
       * 我们来解这个求和：
         * **$\frac{\partial E}{\partial z_k}$**：我们**已经定义过了**！它就是输出层误差项 $\delta_k$！
         * **$\frac{\partial z_k}{\partial a_j}$**：$z_k = \sum_j (v_{jk} \cdot a_j) + c_k$。对 $a_j$ 求导，只有一项 $v_{jk} \cdot a_j$ 不是常数。所以 $\frac{\partial z_k}{\partial a_j} = v_{jk}$。这是**连接 $j$ 和 $k$ 的权重**。
       * **代入回去：**
         $$
         rac{\partial E}{\partial a_j} = \sum_k (\delta_k \cdot v_{jk})
         $$
   * **合并 $\frac{\partial E}{\partial z_j}$：**
     * $\frac{\partial E}{\partial z_j} = \frac{\partial E}{\partial a_j} \cdot \frac{\partial a_j}{\partial z_j} = \left( \sum_k \delta_k v_{jk} \right) \cdot \sigma'(z_j)$

**引入隐藏层误差项：$\delta_j$**
我们把 $\frac{\partial E}{\partial z_j}$ 定义为**隐藏节点 $j$ 的误差项 $\delta_j$**：

$$
\delta_j \equiv \frac{\partial E}{\partial z_j} = \left( \sum_k \delta_k v_{jk} \right) \cdot \sigma'(z_j)
$$

* **原因：** 这就是**“反向传播”**这个名字的由来！
* **直观理解：** 隐藏节点 $j$ 的误差 $\delta_j$ =（它后面**所有**连接的节点 $k$ 的误差 $\delta_k$） $\times$ （连接权重 $v_{jk}$） $\times$ （它自己的激活函数导数 $\sigma'(z_j)$）。
* 你看，**输出层的误差 $\delta_k$**，被权重 $v_{jk}$ **加权**后，**反向传播**回来，构成了**隐藏层的误差 $\delta_j$**。

**重写隐藏层梯度：**
现在我们可以回到最初的 $\frac{\partial E}{\partial w_{ij}} = \frac{\partial E}{\partial z_j} \cdot \frac{\partial z_j}{\partial w_{ij}}$

$$
\frac{\partial E}{\partial w_{ij}} = \delta_j \cdot x_i
$$

* **直观理解：** 再次的，这个公式非常优雅。 $w_{ij}$ 的梯度 =（它指向的**目标节点 $j$ 的误差 $\delta_j$**） $\times$ （它来自的**源节点 $i$ 的激活 $x_i$**）。
* **对于偏置 $b_j$：**
  * $\frac{\partial E}{\partial b_j} = \frac{\partial E}{\partial z_j} \cdot \frac{\partial z_j}{\partial b_j} = \delta_j \cdot 1 = \delta_j$

---

### 4. 总结：BP 算法的四个核心步骤

现在，我们把数学推导变成一个可执行的算法。

**前提：** 已经进行了一次**前向传播（Step 0）**，计算并**存储**了所有的 $x_i, z_j, a_j, z_k, \hat{y}_k$。

**反向传播开始：**

**Step 1：计算输出层误差 $\delta_k$**

* **公式：** $\delta_k = \frac{\partial E}{\partial \hat{y}_k} \cdot \phi'(z_k)$
  * (对于我们的 MSE 例子：$\delta_k = (\hat{y}_k - y_k) \cdot \phi'(z_k)$)
* **原因：** 计算出网络“最后一站”的误差。这是所有反向传播的**起点**。

**Step 2：计算隐藏层误差 $\delta_j$**

* **公式：** $\delta_j = \left( \sum_k \delta_k v_{jk} \right) \cdot \sigma'(z_j)$
* **原因：** 将**输出层误差 $\delta_k$**，通过权重 $v_{jk}$ **反向传播**，并乘以隐藏层激活函数的导数，得到隐藏层的误差 $\delta_j$。
* (如果还有更多隐藏层，就重复这个过程：$\delta_i = (\sum_j \delta_j w_{ij}) \cdot \sigma'(z_i)$，一层一层往回传。)

**Step 3：计算参数梯度**

* **输出层梯度：**
  * $\frac{\partial E}{\partial v_{jk}} = \delta_k \cdot a_j$
  * $\frac{\partial E}{\partial c_k} = \delta_k$
* **隐藏层梯度：**
  * $\frac{\partial E}{\partial w_{ij}} = \delta_j \cdot x_i$
  * $\frac{\partial E}{\partial b_j} = \delta_j$
* **原因：** 应用我们推导出的“**梯度 = 目标节点误差 $\times$ 源节点激活**”的通用规则，计算出**所有**参数的梯度。

**Step 4：更新参数**

* **公式：**
  * $v_{jk} = v_{jk} - \eta \cdot \frac{\partial E}{\partial v_{jk}}$
  * $w_{ij} = w_{ij} - \eta \cdot \frac{\partial E}{\partial w_{ij}}$
  * (以及所有偏置 $c_k$ 和 $b_j$)
* **原因：** 利用梯度下降法，**实际执行**参数的更新，让网络在下一次前向传播时，损失 $E$ 会更小。

这就是反向传播的完整推导过程。它的核心就是**链式法则**，以及通过定义 $\delta$（误差项）来**高效地、逐层地**计算和传递这个链式法则的结果。

### 最后

你刚刚推导的那个 2-2-1 网络的 BP 算法，**在原理上，与驱动 ChatGPT、Stable Diffusion 和特斯拉自动驾驶的算法是 100% 相同的！**

**核心思想：** 现代 AI 的训练**就是**反向传播。它不是“一个应用”，它就是“那个引擎”。

但它在“现代”的应用中有两个巨大的进化：

1. **自动化 (Autograd):** 你不再需要像我们刚才那样，手动去推导和编写 **$\delta_k$** 和 **$\delta_j$**。
2. **规模化 (Scale):** 我们把 BP 应用在了由 **数千亿个参数** （Parameters）和 **新型计算“块”** （如“注意力机制”）组成的巨型网络上。
