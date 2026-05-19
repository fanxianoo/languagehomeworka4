import streamlit as st
import numpy as np
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression

def render_linear_regression():
    st.header("Least Squares Linear Regression (最小二乘线性回归)")
    st.write("线性回归通过寻找一条直线，使得所有数据点到该直线的残差平方和最小。")

    # Sidebar controls
    st.sidebar.subheader("线性回归参数配置")
    n_points = st.sidebar.slider("数据点数量", 10, 200, 50)
    noise_level = st.sidebar.slider("噪声水平", 0.0, 5.0, 1.0, 0.1)
    true_slope = st.sidebar.slider("真实斜率 (w)", -5.0, 5.0, 2.0, 0.1)
    true_intercept = st.sidebar.slider("真实截距 (b)", -10.0, 10.0, 0.0, 0.5)

    # Generate synthetic data
    np.random.seed(42)
    X = np.linspace(0, 10, n_points).reshape(-1, 1)
    y_true = true_slope * X + true_intercept
    y = y_true + np.random.normal(0, noise_level, size=X.shape)

    # Fit OLS
    model = LinearRegression()
    model.fit(X, y)
    y_pred = model.predict(X)

    # Metrics
    mse = np.mean((y - y_pred)**2)
    r2 = model.score(X, y)

    col1, col2, col3 = st.columns(3)
    col1.metric("拟合斜率 (w')", f"{model.coef_[0][0]:.3f}")
    col2.metric("拟合截距 (b')", f"{model.intercept_[0]:.3f}")
    col3.metric("R² 分数", f"{r2:.3f}")

    # Plotting with Plotly
    fig = go.Figure()

    # Data points
    fig.add_trace(go.Scatter(
        x=X.flatten(), y=y.flatten(),
        mode='markers',
        name='观测数据 (Data Points)',
        marker=dict(color='blue', opacity=0.6)
    ))

    # Regression line
    fig.add_trace(go.Scatter(
        x=X.flatten(), y=y_pred.flatten(),
        mode='lines',
        name='拟合直线 (OLS Line)',
        line=dict(color='red', width=3)
    ))

    # True line (optional)
    fig.add_trace(go.Scatter(
        x=X.flatten(), y=y_true.flatten(),
        mode='lines',
        name='真实函数 (Ground Truth)',
        line=dict(color='green', width=1, dash='dash')
    ))

    fig.update_layout(
        title="线性回归拟合结果可视化",
        xaxis_title="特征 X",
        yaxis_title="目标值 y",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
    )

    st.plotly_chart(fig, use_container_width=True)

    # Math section
    with st.expander("查看数学原理 (Math Principles)"):
        st.latex(r"y = wx + b")
        st.write("最小二乘法的目标是最小化损失函数 (Loss Function):")
        st.latex(r"L(w, b) = \sum_{i=1}^{n} (y_i - (wx_i + b))^2")
        st.write("解析解 (Analytical Solution):")
        st.latex(r"w = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sum (x_i - \bar{x})^2}")
        st.latex(r"b = \bar{y} - w\bar{x}")
