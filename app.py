import streamlit as st
import os

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache"
HF_HOME = CACHE_DIR / "hf"
NLTK_DATA_DIR = CACHE_DIR / "nltk_data"
HF_HOME.mkdir(parents=True, exist_ok=True)
NLTK_DATA_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("HF_HOME", str(HF_HOME))
if os.getenv("USE_HF_MIRROR", "").strip().lower() in {"1", "true", "yes", "on"}:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import nltk
from nltk.wsd import lesk
from nltk.corpus import wordnet as wn
import spacy
from spacy import displacy
import torch
from transformers import BertTokenizer, BertModel
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import numpy as np

# --- 资源初始化与缓存 ---
@st.cache_resource
def load_nltk_resources():
    if str(NLTK_DATA_DIR) not in nltk.data.path:
        nltk.data.path.append(str(NLTK_DATA_DIR))

    resources = [
        ("corpora/wordnet", "wordnet"),
        ("tokenizers/punkt", "punkt"),
        ("corpora/omw-1.4", "omw-1.4"),
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
    ]
    for finder, pkg in resources:
        try:
            nltk.data.find(finder)
        except LookupError:
            nltk.download(pkg, download_dir=str(NLTK_DATA_DIR))

@st.cache_resource
def load_spacy_model():
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        st.warning("正在下载 spaCy 模型 en_core_web_sm...")
        spacy.cli.download("en_core_web_sm")
        return spacy.load("en_core_web_sm")

@st.cache_resource
def load_bert_model():
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    model = BertModel.from_pretrained('bert-base-uncased')
    return tokenizer, model

# 加载资源
load_nltk_resources()
nlp = load_spacy_model()
tokenizer, bert_model = load_bert_model()

# --- 页面配置 ---
st.set_page_config(page_title="NLP 实验演示系统", layout="wide")
st.title("🎓 自然语言处理 (NLP) 实验演示系统")
st.markdown("---")

# 创建多标签页
tab1, tab2 = st.tabs(["🔍 模块1: 词义消歧 (WSD) 对比测试", "🏗️ 模块2: 语义角色标注 (SRL) 提取与可视化"])

# --- 模块1: 词义消歧 (WSD) ---
with tab1:
    st.header("词义消歧 (WSD) 实验")
    st.info("词义消歧旨在确定一个词在特定上下文中的具体含义。我们将对比传统 Lesk 算法与 BERT 上下文向量的表现。")

    col1, col2 = st.columns(2)
    
    with col1:
        sentence1 = st.text_input("请输入包含多义词的句子 1:", "I went to the bank to deposit my money.")
        target_word = st.text_input("指定目标多义词:", "bank")
    
    with col2:
        sentence2 = st.text_input("请输入包含多义词的句子 2 (用于对比):", "I sat by the river bank.")

    if st.button("运行 WSD 对比"):
        # 1. 传统 Lesk 算法
        st.subheader("1. 传统方法: Lesk 算法 (基于 WordNet)")
        tokens = nltk.word_tokenize(sentence1)
        synset = lesk(tokens, target_word)
        
        if synset:
            st.success(f"**预测词义 (Synset):** `{synset.name()}`")
            st.write(f"**定义 (Definition):** {synset.definition()}")
        else:
            st.error("Lesk 算法未能找到匹配词义。")

        # 2. BERT 上下文向量提取
        st.subheader("2. 上下文向量表示 (基于 BERT)")
        
        def get_bert_embedding(text, target):
            inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
            with torch.no_grad():
                outputs = bert_model(**inputs)
            
            # 获取最后一层隐藏状态
            last_hidden_states = outputs.last_hidden_state
            
            # 找到目标词在 tokenizer 后的位置
            tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
            try:
                # 注意：BERT 会对词进行 WordPiece 切分，这里简单取第一个匹配的 subword
                target_idx = -1
                for i, t in enumerate(tokens):
                    if t.lower() == target.lower() or target.lower() in t.lower():
                        target_idx = i
                        break
                
                if target_idx != -1:
                    embedding = last_hidden_states[0][target_idx].numpy()
                    return embedding, tokens
                else:
                    return None, tokens
            except Exception as e:
                return None, str(e)

        emb1, tokens1 = get_bert_embedding(sentence1, target_word)
        emb2, tokens2 = get_bert_embedding(sentence2, target_word)

        if emb1 is not None and emb2 is not None:
            st.write(f"已成功提取 `{target_word}` 在两句话中的 768 维 BERT 向量。")
            
            # 计算余弦相似度
            similarity = cosine_similarity(emb1.reshape(1, -1), emb2.reshape(1, -1))[0][0]
            
            st.metric("BERT 向量余弦相似度", f"{similarity:.4f}")
            
            if similarity > 0.8:
                st.write("💡 **结论:** 两个词向量非常相似，BERT 可能认为它们的语义相近。")
            else:
                st.write("💡 **结论:** 两个词向量差异较大，BERT 捕捉到了它们在不同上下文中的语义差异。")
        else:
            st.error(f"无法在句子中定位目标词 `{target_word}`。请确保拼写一致。")

# --- 模块2: 语义角色标注 (SRL) ---
with tab2:
    st.header("语义角色标注 (SRL) 提取与可视化")
    st.info("SRL 旨在识别句子中‘谁’对‘谁’做了‘什么’。由于完整模型较大，我们使用 spaCy 的依存句法进行启发式规则提取。")

    input_text = st.text_input("请输入句子:", "Apple is manufacturing new smartphones in China this year.")
    
    if st.button("开始标注与分析"):
        doc = nlp(input_text)
        
        # 启发式提取规则
        srl_results = []
        
        # 寻找谓词 (主要动词)
        for token in doc:
            if token.pos_ == "VERB" or token.dep_ == "ROOT":
                predicate = token.text
                a0 = "" # Agent (nsubj)
                a1 = "" # Patient (dobj)
                am_loc = "" # Location (prep with GPE/LOC)
                am_tmp = "" # Time (DATE/TIME entities)
                
                # 遍历子节点寻找论元
                for child in token.children:
                    if child.dep_ == "nsubj":
                        a0 = child.text
                    elif child.dep_ == "dobj":
                        a1 = "".join([w.text_with_ws for w in child.subtree]).strip()
                
                # 遍历全句寻找修饰语 (简单起见，这里查找实体和介词短语)
                for ent in doc.ents:
                    if ent.label_ in ["GPE", "LOC"]:
                        am_loc = ent.text
                    if ent.label_ in ["DATE", "TIME"]:
                        am_tmp = ent.text
                
                # 如果 A0 没找到，尝试找整个子树
                if not a0:
                    for child in token.children:
                        if "subj" in child.dep_:
                            a0 = "".join([w.text_with_ws for w in child.subtree]).strip()

                srl_results.append({
                    "Agent (A0)": a0,
                    "Predicate (谓词)": predicate,
                    "Patient (A1)": a1,
                    "AM-LOC (地点)": am_loc,
                    "AM-TMP (时间)": am_tmp
                })

        # 1. 结构化展示
        st.subheader("1. SRL 结构化提取结果")
        if srl_results:
            df = pd.DataFrame(srl_results)
            st.table(df)
        else:
            st.warning("未能提取到明显的谓词-论元结构。")

        # 2. 依存图可视化
        st.subheader("2. 依存句法分析图 (DisplaCy)")
        # 使用 displacy 渲染 SVG
        svg = displacy.render(doc, style="dep", options={"distance": 120})
        # 更加稳健的渲染方式：直接使用 Markdown 渲染 SVG，避免 st.components.v1.html 可能导致的 JS 加载问题
        st.markdown(f'<div style="max-width: 100%; overflow-x: auto; border: 1px solid #ddd; padding: 10px; border-radius: 5px;">{svg}</div>', unsafe_allow_html=True)

# --- 侧边栏说明 ---
st.sidebar.title("📚 学习笔记")
st.sidebar.markdown("""
### 什么是 WSD?
Word Sense Disambiguation。同一个词在不同语境有不同意思，比如 bank (银行/河岸)。

### 什么是 BERT?
BERT 利用双向 Transformer 结构，能根据上下文生成动态的词向量。

### 什么是 SRL?
Semantic Role Labeling。分析谓词与论元的关系，常用的标签有 A0 (施事者)、A1 (受事者) 等。
""")
