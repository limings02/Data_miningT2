# service.py
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
import numpy as np
import joblib


class SentimentModel:
    def __init__(self, encoder: SentenceTransformer, clf: LogisticRegression):
        self.encoder = encoder
        self.clf = clf

    def encode(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        embeddings = self.encoder.encode(
            texts,
            batch_size=64,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return embeddings

    def predict(self, texts):
        X_vec = self.encode(texts)
        return self.clf.predict(X_vec)

    def predict_proba(self, texts):
        X_vec = self.encode(texts)
        return self.clf.predict_proba(X_vec)

    def predict_with_score(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        proba = self.predict_proba(texts)
        labels = self.clf.classes_[np.argmax(proba, axis=1)]
        scores = np.max(proba, axis=1)
        return list(zip(labels, scores))


class TopicModel:
    def __init__(self, encoder: SentenceTransformer, clf: LogisticRegression):
        self.encoder = encoder
        self.clf = clf

    def encode(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        embeddings = self.encoder.encode(
            texts,
            batch_size=64,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return embeddings

    def predict(self, texts):
        X_vec = self.encode(texts)
        return self.clf.predict(X_vec)

    def predict_proba(self, texts):
        X_vec = self.encode(texts)
        return self.clf.predict_proba(X_vec)

    def predict_with_score(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        proba = self.predict_proba(texts)
        class_indices = np.argmax(proba, axis=1)
        labels = self.clf.classes_[class_indices]  # 中文 topic 名称
        scores = np.max(proba, axis=1)
        return list(zip(labels, scores))


class NewsService:
    """
    统一对外接口：提供情感和主题预测。
    持有一个共享的 encoder + 两个分类器。
    """
    def __init__(self,
                 encoder_dir: str,
                 sentiment_clf_path: str,
                 topic_clf_path: str):
        # 加载共享 encoder
        self.encoder = SentenceTransformer(encoder_dir,trust_remote_code=True)

        # 加载两个分类器
        sentiment_clf = joblib.load(sentiment_clf_path)
        topic_clf = joblib.load(topic_clf_path)

        # 封装成两个子模型
        self.sentiment_model = SentimentModel(self.encoder, sentiment_clf)
        self.topic_model = TopicModel(self.encoder, topic_clf)

    def predict_sentiment(self, text: str):
        """
        返回 (label, score)，label 是 -1 / 1，score 是对应概率。
        """
        (label, score), = self.sentiment_model.predict_with_score(text)
        # 转成普通 int/float，避免 np.int64/np.float64 带来 JSON 序列化问题
        return int(label), float(score)

    def predict_topic(self, text: str):
        """
        返回 (topic_name, score)，topic_name 是中文类别名。
        """
        (topic, score), = self.topic_model.predict_with_score(text)
        return str(topic), float(score)
