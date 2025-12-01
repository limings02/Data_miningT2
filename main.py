# main.py
from fastapi import FastAPI
from pydantic import BaseModel
from service import NewsService

app = FastAPI()

# ---------- 数据模型 ----------

class SentimentRequest(BaseModel):
    text: str

class SentimentResponse(BaseModel):
    sentiment: int      # -1 / 1
    score: float        # 置信度

class TopicRequest(BaseModel):
    text: str

class TopicResponse(BaseModel):
    topic: str          # 中文主题名称
    score: float

# ---------- 启动时加载模型 ----------

news_service = NewsService(
    encoder_dir="models/gte-sentiment-encoder",
    sentiment_clf_path="models/sentiment_lr_gte.joblib",
    topic_clf_path="models/topic_lr_gte.joblib",
)

# ---------- 路由 ----------

@app.post("/predict_sentiment", response_model=SentimentResponse)
def predict_sentiment(req: SentimentRequest):
    label, score = news_service.predict_sentiment(req.text)
    return SentimentResponse(sentiment=label, score=score)


@app.post("/predict_topic", response_model=TopicResponse)
def predict_topic(req: TopicRequest):
    topic, score = news_service.predict_topic(req.text)
    return TopicResponse(topic=topic, score=score)


@app.get("/health")
def health_check():
    return {"status": "ok"}
