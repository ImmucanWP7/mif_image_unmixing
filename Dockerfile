FROM python:3.12-slim

WORKDIR /work

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY unmix_ometiff.py .

ENTRYPOINT ["python3", "/work/unmix_ometiff.py"]
CMD ["--help"]
