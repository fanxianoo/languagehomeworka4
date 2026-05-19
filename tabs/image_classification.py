import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import torch
import torchvision
import torchvision.transforms as transforms
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
import plotly.graph_objects as go
import time
from pathlib import Path

# CIFAR-10 classes
classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / ".cache" / "datasets"
DATA_DIR.mkdir(parents=True, exist_ok=True)

@st.cache_data
def load_cifar_subset(num_samples=1000):
    """
    Load a small subset of CIFAR-10 for demonstration.
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    try:
        trainset = torchvision.datasets.CIFAR10(
            root=str(DATA_DIR),
            train=True,
            download=True,
            transform=transform,
        )
        indices = list(range(num_samples))
        subset = torch.utils.data.Subset(trainset, indices)
        loader = torch.utils.data.DataLoader(subset, batch_size=num_samples, shuffle=False)
        dataiter = iter(loader)
        images, labels = next(dataiter)
        return images.numpy(), labels.numpy()
    except Exception as e:
        # st.error(f"无法加载 CIFAR-10 数据集 (正在下载或网络受限): {e}")
        # Return mock data if dataset loading fails or is too slow
        # We'll create some 'representative' mock data for CIFAR
        np.random.seed(42)
        mock_images = np.random.randn(num_samples, 3, 32, 32)
        # Let's add some structure to mock images for each class
        for i in range(10):
            mask = np.random.randint(0, 10, size=num_samples) == i
            if np.any(mask):
                mock_images[mask] += np.random.normal(i/10, 0.1, size=mock_images[mask].shape)
        mock_labels = np.random.randint(0, 10, size=num_samples)
        return mock_images, mock_labels

def visualize_linear_templates():
    st.subheader("1. 基于 CIFAR 的线性分类器模板可视化 (Linear Classifier Templates)")
    st.write("线性分类器可以看作是学习每个类别的'平均模板'。")
    
    # For demonstration, we'll generate 'mock' templates (or simplified ones)
    # A real linear classifier (W * x + b) would have W of size (10, 3072)
    # Each row of W can be reshaped to (32, 32, 3) to see what the classifier 'looks' for.
    
    # Let's create some 'representative' images as templates for visualization
    images, labels = load_cifar_subset(1000)
    
    templates = []
    for i in range(10):
        class_images = images[labels == i]
        if len(class_images) > 0:
            template = np.mean(class_images, axis=0)
            # Rescale for visualization [0, 1]
            template = (template - template.min()) / (template.max() - template.min())
            templates.append(template.transpose(1, 2, 0))
        else:
            templates.append(np.zeros((32, 32, 3)))
            
    cols = st.columns(5)
    for idx, (template, class_name) in enumerate(zip(templates, classes)):
        with cols[idx % 5]:
            st.image(template, caption=class_name, use_container_width=True)
    st.info("上面的图像是每个类别的像素平均值，代表了线性分类器学习到的权重的直观可视化（模板）。")

def visualize_knn_comparison():
    st.subheader("2. 不同 K 值的 KNN 可视化对比")
    
    images, labels = load_cifar_subset(200)
    # Flatten images for KNN
    X = images.reshape(images.shape[0], -1)
    
    # Use PCA to project to 2D for visualization
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    
    k_values = st.multiselect("选择 K 值进行对比", [1, 3, 5, 10, 20], default=[1, 5])
    
    if not k_values:
        st.warning("请至少选择一个 K 值。")
        return

    # Create meshgrid for decision boundaries
    h = .2  # step size in the mesh
    x_min, x_max = X_pca[:, 0].min() - 1, X_pca[:, 0].max() + 1
    y_min, y_max = X_pca[:, 1].min() - 1, X_pca[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

    fig, axes = plt.subplots(1, len(k_values), figsize=(5 * len(k_values), 4))
    if len(k_values) == 1:
        axes = [axes]
        
    for i, k in enumerate(k_values):
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_pca, labels)
        
        Z = knn.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)
        
        axes[i].contourf(xx, yy, Z, alpha=0.3, cmap='tab10')
        scatter = axes[i].scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='tab10', edgecolor='k', s=20)
        axes[i].set_title(f"K = {k}")
        axes[i].set_xticks([])
        axes[i].set_yticks([])

    st.pyplot(fig)
    st.caption("注：这里使用 PCA 将 3072 维的 CIFAR 图像投影到了 2D 平面，以展示不同 K 值下决策边界的平滑程度。")

def visualize_gradient_descent():
    st.subheader("3. SGD 与 动量更新 (Momentum) 的梯度下降可视化")
    st.write("比较随机梯度下降 (SGD) 与带动量的 SGD 在优化过程中的路径。")
    
    # Simple toy function: f(x, y) = x^2 + 10y^2 (Elliptical bowl)
    def func(x, y):
        return x**2 + 10*y**2
    
    def grad(x, y):
        return 2*x, 20*y

    # Sidebar parameters for GD
    lr = st.slider("学习率 (Learning Rate)", 0.01, 0.2, 0.1, 0.01)
    momentum = st.slider("动量因子 (Momentum)", 0.0, 0.99, 0.9, 0.05)
    steps = st.slider("迭代步数", 10, 100, 50)

    # Optimization path
    def run_opt(method='sgd'):
        x, y = -8.0, 4.0
        path = [(x, y)]
        vx, vy = 0.0, 0.0
        for _ in range(steps):
            gx, gy = grad(x, y)
            if method == 'sgd':
                x -= lr * gx
                y -= lr * gy
            else: # momentum
                vx = momentum * vx - lr * gx
                vy = momentum * vy - lr * gy
                x += vx
                y += vy
            path.append((x, y))
        return np.array(path)

    path_sgd = run_opt('sgd')
    path_momentum = run_opt('momentum')

    # Plotting
    x_range = np.linspace(-10, 10, 100)
    y_range = np.linspace(-10, 10, 100)
    X, Y = np.meshgrid(x_range, y_range)
    Z = func(X, Y)

    fig = go.Figure(data=[
        go.Contour(x=x_range, y=y_range, z=Z, colorscale='Viridis', opacity=0.5, name='损失平面'),
        go.Scatter(x=path_sgd[:, 0], y=path_sgd[:, 1], mode='lines+markers', name='SGD', line=dict(color='red')),
        go.Scatter(x=path_momentum[:, 0], y=path_momentum[:, 1], mode='lines+markers', name='Momentum', line=dict(color='cyan'))
    ])
    
    fig.update_layout(title="优化算法路径对比", xaxis_title="w1", yaxis_title="w2")
    st.plotly_chart(fig, use_container_width=True)
    st.info("可以看到 Momentum 在纵向（梯度变化剧烈方向）的震荡更小，横向（目标方向）的进展更快。")

def visualize_loss_calculation():
    st.subheader("4. 不同 Loss 损失的计算过程演示")
    
    st.write("假设我们要分类 3 个类别，当前得分为：")
    scores = np.array([3.2, 5.1, -1.7])
    target_idx = 0 # Correct class is the first one
    
    col1, col2 = st.columns(2)
    with col1:
        st.write("**得分 (Scores):**")
        for i, s in enumerate(scores):
            label = f"Class {i}" + (" (Correct)" if i == target_idx else "")
            st.write(f"- {label}: `{s}`")
            
    loss_type = st.radio("选择损失函数类型", ["Hinge Loss (SVM)", "Cross-Entropy (Softmax)"])
    
    if loss_type == "Hinge Loss (SVM)":
        st.latex(r"L_i = \sum_{j \neq y_i} \max(0, s_j - s_{y_i} + \Delta)")
        delta = 1.0
        losses = []
        for j in range(len(scores)):
            if j == target_idx: continue
            loss_j = max(0, scores[j] - scores[target_idx] + delta)
            losses.append(loss_j)
            st.write(f"与 Class {j} 的间隔损失: `max(0, {scores[j]} - {scores[target_idx]} + {delta}) = {loss_j:.2f}`")
        
        total_loss = sum(losses)
        st.success(f"总 Hinge Loss: `{total_loss:.2f}`")
        
    else: # Softmax
        st.latex(r"P(Y=k|X=x_i) = \frac{e^{s_k}}{\sum_j e^{s_j}}")
        st.latex(r"L_i = -\log(P(Y=y_i|X=x_i))")
        
        exp_scores = np.exp(scores)
        sum_exp = np.sum(exp_scores)
        probs = exp_scores / sum_exp
        
        st.write("**Softmax 概率分布:**")
        for i, p in enumerate(probs):
            st.write(f"- Class {i}: `{p:.4f}`")
            
        ce_loss = -np.log(probs[target_idx])
        st.success(f"总 Cross-Entropy Loss: `-log({probs[target_idx]:.4f}) = {ce_loss:.2f}`")

def render_image_classification():
    st.header("KNN / 线性分类器 深度解析")
    
    tabs = st.tabs(["模板可视化", "KNN 对比", "梯度下降对比", "Loss 计算演示"])
    
    with tabs[0]:
        visualize_linear_templates()
    with tabs[1]:
        visualize_knn_comparison()
    with tabs[2]:
        visualize_gradient_descent()
    with tabs[3]:
        visualize_loss_calculation()
