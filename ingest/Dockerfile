FROM golang:1.23-alpine AS build
WORKDIR /src
COPY go.mod ./
COPY *.go ./
RUN go mod tidy && go test ./... && CGO_ENABLED=0 go build -ldflags="-s -w" -o /ingest .

FROM alpine:3.20
COPY --from=build /ingest /ingest
EXPOSE 8080
ENTRYPOINT ["/ingest"]
