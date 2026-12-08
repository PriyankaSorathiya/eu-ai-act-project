# Step 10: the Docker image for the chat page (small: only Streamlit + requests)
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements-ui.txt .
RUN pip install -r requirements-ui.txt
COPY ui ./ui
EXPOSE 8501
CMD ["streamlit", "run", "ui/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--browser.gatherUsageStats=false"]
