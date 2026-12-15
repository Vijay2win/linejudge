FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY imaging.py tennis_coach.py app.py ./

CMD ["python", "-u", "app.py"]
