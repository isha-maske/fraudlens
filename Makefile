# FraudLens - common commands. On Windows without make, copy the command after each target.
PY ?= python
SPARK_PKG = org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.3

.PHONY: install test data train eval offline infra infra-llm down scorer stream graph simulate investigate

install:            ## install Python dependencies
	$(PY) -m pip install -r requirements.txt

test:               ## unit tests (no Docker needed)
	$(PY) -m pytest -q tests
	cd ingest && go test ./...

data:               ## simulated train/test data in TalkingData format
	$(PY) -m simulator.generate_traffic --out data/raw/sim_train.csv --hours 3 --seed 1
	$(PY) -m simulator.generate_traffic --out data/raw/sim_test.csv --hours 2 --seed 7

train:              ## click model (TalkingData if present, else simulated) + Isolation Forest
	$(PY) -m ml.train_click_model
	$(PY) -m ml.train_iforest --data data/raw/sim_train.csv

eval:               ## offline end-to-end evaluation vs ground truth
	$(PY) -m ml.evaluate_offline --data data/raw/sim_test.csv

offline: data train eval   ## everything that runs without Docker

infra:              ## Kafka, Redis, Postgres, Prometheus, Grafana, Go ingest
	docker compose -f infra/docker-compose.yml up -d --build

infra-llm:          ## same + Ollama
	docker compose -f infra/docker-compose.yml --profile llm up -d --build
	docker exec fl-ollama ollama pull llama3.1

down:
	docker compose -f infra/docker-compose.yml --profile llm down

scorer:             ## real-time scorer (terminal 1)
	$(PY) -m services.scorer

stream:             ## Spark streaming job in Docker (logs: docker logs -f fl-spark)
	docker compose -f infra/docker-compose.yml --profile spark up -d --build spark

stream-local:       ## Spark job without Docker (needs Java 17, Python <= 3.11)
	spark-submit --packages $(SPARK_PKG) streaming/spark_stream.py

graph:              ## graph job (terminal 3)
	$(PY) -m graph_job.graph_job

simulate:           ## live traffic (terminal 4)
	$(PY) -m simulator.generate_traffic --stream http://localhost:8082/events --hours 1

investigate:        ## LLM report on the newest flagged cluster
	$(PY) -m agent.investigator --latest-flagged
