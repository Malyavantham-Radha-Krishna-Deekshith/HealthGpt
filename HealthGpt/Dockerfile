FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . /app
COPY .env .env

EXPOSE 8600

CMD ["streamlit", "run", "medibot.py", "--server.port=8600", "--server.address=0.0.0.0", "--server.runOnSave=false"]