"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
import numpy as np
import matplotlib.pyplot as plt


# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    """
    绘制 2D 决策边界和实际数据点
    - region: 模型对网格数据的预测类别 (shape: len(yy) x len(xx))
    - X: 真实数据的特征 (花瓣长度, 花瓣宽度)
    - y: 真实数据的标签
    """
    # 使用 plt.get_cmap 替代报错的 plt.cm.get_cmap，适配新版本 matplotlib
    cmap = plt.get_cmap('viridis', 3)

    # 使用 contourf 绘制预测的类别区域
    # 透明度设为 0.4 以便看清数据点
    ax.contourf(xx, yy, region, alpha=0.4, cmap=cmap)

    # 使用 scatter 绘制真实的观测数据点
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap=cmap, edgecolor='k', s=50, linewidths=0.5)

    # 设置坐标轴标签（单位和特征名）
    ax.set_xlabel("Petal length (cm)")
    ax.set_ylabel("Petal width (cm)")
    ax.set_title("Decision Regions")


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """
    绘制每个类别的概率热力图
    - probabilities: 模型输出的概率 (shape: len(yy) x len(xx) x n_classes)
    - class_names: 类别名称列表 (如 ['setosa', 'versicolor', 'virginica'])
    """
    for i, class_name in enumerate(class_names):
        # 绘制第 i 个类别的概率图
        # levels 固定为 0 到 1 之间，确保所有子图共享相同的颜色标尺
        im = axes[i].contourf(xx, yy, probabilities[:, :, i],
                              levels=np.linspace(0, 1, 11),
                              cmap='plasma', vmin=0, vmax=1)

        axes[i].set_title(class_name)
        axes[i].set_xlabel("Petal length (cm)")
        axes[i].set_ylabel("Petal width (cm)")

        # 添加颜色条并设置标签
        cbar = plt.colorbar(im, ax=axes[i])
        cbar.set_label("Probability")


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    """
    绘制 3D 空间中的二分类决策平面 (P=0.5)
    - X: 特征数据 (花萼宽度, 花瓣长度, 花瓣宽度)
    - y: 标签
    """
    # 绘制真实的 3D 数据点
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=y, cmap='coolwarm', edgecolor='k', s=40, label='Data')

    # 获取逻辑回归模型的权重和偏置
    # 决策平面方程: w0*x0 + w1*x1 + w2*x2 + b = 0
    w = model.coef_[0]
    b = model.intercept_[0]

    # 创建网格以绘制平面 (以 x0 和 x1 为基准)
    x0_min, x0_max = X[:, 0].min(), X[:, 0].max()
    x1_min, x1_max = X[:, 1].min(), X[:, 1].max()
    x0_mesh, x1_mesh = np.meshgrid(np.linspace(x0_min, x0_max, 10),
                                   np.linspace(x1_min, x1_max, 10))

    # 根据方程计算 x2 的值: x2 = (-b - w0*x0 - w1*x1) / w2
    x2_mesh = (-b - w[0] * x0_mesh - w[1] * x1_mesh) / w[2]

    # 绘制决策平面
    ax.plot_surface(x0_mesh, x1_mesh, x2_mesh, alpha=0.5, color='gray')

    # 设置 3D 坐标轴标签
    ax.set_xlabel("Sepal width (cm)")
    ax.set_ylabel("Petal length (cm)")
    ax.set_zlabel("Petal width (cm)")
    ax.set_title("3D Decision Boundary")


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    """
    在 3D 空间中通过散点颜色展示概率分布
    """
    # 创建 3D 探测网格 (Probe grid)
    x0_min, x0_max = X[:, 0].min(), X[:, 0].max()
    x1_min, x1_max = X[:, 1].min(), X[:, 1].max()
    x2_min, x2_max = X[:, 2].min(), X[:, 2].max()

    x0, x1, x2 = np.meshgrid(np.linspace(x0_min, x0_max, 10),
                             np.linspace(x1_min, x1_max, 10),
                             np.linspace(x2_min, x2_max, 10))

    # 展平网格以供预测
    grid_points = np.c_[x0.ravel(), x1.ravel(), x2.ravel()]
    probs = model.predict_proba(grid_points)

    # 根据 README，二分类模型的 classes_ 是 [1, 2] (versicolor, virginica)
    # 提取 virginica (索引 1) 的概率
    p_virginica = probs[:, 1]

    # 绘制 3D 探测点，颜色映射为概率值 (固定 0-1 范围)
    sc = ax.scatter(x0.ravel(), x1.ravel(), x2.ravel(),
                    c=p_virginica, cmap='viridis', alpha=0.15, vmin=0, vmax=1)

    # 叠加绘制真实的数据点以便对比
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=y, cmap='coolwarm', edgecolor='k', s=40, label='Data')

    # 设置坐标轴和标题
    ax.set_xlabel("Sepal width (cm)")
    ax.set_ylabel("Petal length (cm)")
    ax.set_zlabel("Petal width (cm)")
    ax.set_title("Probability Volume (Virginica)")


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    """
    (可选) 任务 4 的扩展：使用保存的权重和偏置状态动态绘制动画帧。
    此处提供一个基础框架示例。
    """
    # 解包权重和偏置
    weights, biases = state

    # 计算决策边界或概率
    logits = np.dot(grid, weights) + biases

    # 此处仅为示例占位，具体取决于你的扩展实现逻辑
    pass