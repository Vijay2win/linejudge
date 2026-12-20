FROM python:3.12-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY imaging.py stream_resolver.py video_stream.py tennis_coach.py app.py ./

CMD ["python", "-u", "app.py"]
