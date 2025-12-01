FROM python:3.10-slim

WORKDIR /app

# 给 pip 多一点时间，避免读超时
ENV PIP_DEFAULT_TIMEOUT=1000

# 1. 先装基础依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2. 安装 CPU 版 PyTorch（不会带 nvidia-cuda-* 那些 GPU 包）
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.3.1

# 3. 让 sentence-transformers 自动安装自己的依赖（transformers、huggingface_hub、tqdm 等）
#    这里去掉了原来的 --no-deps 和手动 transformers/hf-hub 那行
RUN pip install --no-cache-dir sentence-transformers==2.7.0

# 4. 拷贝项目代码和模型
COPY . .

EXPOSE 5724

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "5724"]
