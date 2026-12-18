# Spark job image: official Apache Spark 3.5.3 with Java 17 and Python 3 (Ubuntu).
# The project folder is mounted at /app at run time, so code changes need no rebuild.
FROM apache/spark:3.5.3-scala2.12-java17-python3-ubuntu
USER root
# pip picks the newest versions that still support the image's Python (3.10)
RUN pip3 install --no-cache-dir pandas numpy scikit-learn joblib lightgbm mmh3 redis psycopg2-binary
ENV PYTHONPATH=/app PYSPARK_PYTHON=python3
WORKDIR /app
