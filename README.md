# NLP 实验演示系统（Streamlit）

包含多个 NLP 教学实验模块（WSD 词义消歧、BERT 上下文向量对比、启发式 SRL 抽取与依存可视化等）。

## 在线使用（Streamlit Community Cloud）

1. 将本目录作为一个独立仓库推到 GitHub（仓库根目录包含 `app.py`）。
2. 打开 https://streamlit.io/cloud ，选择该仓库并部署。
3. 部署成功后会得到一个公开链接，其他人无需你本机开机即可直接访问。

## 本地运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 模型与数据下载（首次运行自动完成）

- spaCy 模型 `en_core_web_sm`：首次运行自动下载并缓存。
- NLTK 资源（WordNet/Punkt 等）：首次运行自动下载到本项目 `.cache/nltk_data/`。
- Hugging Face 模型（BERT 等）：首次运行自动下载到本项目 `.cache/hf/`。
