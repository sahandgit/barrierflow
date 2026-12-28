FROM python:3.12-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir . && python -m unittest discover -s tests -v
ENTRYPOINT ["barrierflow"]
CMD ["benchmark", "--out", "/app/results"]
