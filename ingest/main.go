// FraudLens ingest service.
//
// POST /events  - JSON array of click events
//  1. validate
//  2. drop events whose IP is in the blocklist (Bloom filter, O(k) per lookup)
//  3. add event_id (for idempotency downstream) and ingest_ts (for latency metrics)
//  4. write to Kafka topic "clicks", keyed by IP -> all clicks of one IP go to the same
//     partition, so one scorer instance owns that IP's state and order is preserved.
//
// GET /healthz, GET /metrics (Prometheus)
package main

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"log"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/redis/go-redis/v9"
	"github.com/segmentio/kafka-go"
)

type Event struct {
	IP        int64  `json:"ip"`
	App       int    `json:"app"`
	Device    int    `json:"device"`
	OS        int    `json:"os"`
	Channel   int    `json:"channel"`
	ClickTime string `json:"click_time"`
	UserAgent string `json:"user_agent"`
	EventID   string `json:"event_id"`
	IngestTS  int64  `json:"ingest_ts"`
}

var (
	accepted      = &Counter{name: "fraudlens_ingest_accepted_total", help: "events written to Kafka"}
	dropped       = &Counter{name: "fraudlens_ingest_blocked_total", help: "events dropped by the blocklist"}
	invalid       = &Counter{name: "fraudlens_ingest_invalid_total", help: "malformed events"}
	blocklistSize = &Gauge{name: "fraudlens_blocklist_size", help: "IPs in blocklist"}
	latency       = NewHistogram("fraudlens_ingest_request_seconds", "POST /events latency",
		[]float64{0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1})
)

type Server struct {
	writer *kafka.Writer
	bloom  atomic.Pointer[BloomFilter] // swapped atomically on refresh: lock-free reads
}

func newEventID() string {
	b := make([]byte, 12)
	_, _ = rand.Read(b)
	return hex.EncodeToString(b)
}

func (s *Server) handleEvents(w http.ResponseWriter, r *http.Request) {
	start := time.Now()
	defer func() { latency.Observe(time.Since(start).Seconds()) }()
	if r.Method != http.MethodPost {
		http.Error(w, "POST only", http.StatusMethodNotAllowed)
		return
	}
	var events []Event
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 10<<20)).Decode(&events); err != nil {
		http.Error(w, "invalid JSON array: "+err.Error(), http.StatusBadRequest)
		return
	}
	bloom := s.bloom.Load()
	now := time.Now().UnixMilli()
	msgs := make([]kafka.Message, 0, len(events))
	nBlocked, nInvalid := 0, 0
	for _, e := range events {
		if e.IP == 0 || e.ClickTime == "" {
			nInvalid++
			continue
		}
		key := strconv.FormatInt(e.IP, 10)
		if bloom != nil && bloom.Contains(key) {
			nBlocked++
			continue
		}
		if e.EventID == "" {
			e.EventID = newEventID()
		}
		e.IngestTS = now
		val, _ := json.Marshal(e)
		msgs = append(msgs, kafka.Message{Key: []byte(key), Value: val})
	}
	if len(msgs) > 0 {
		ctx, cancel := context.WithTimeout(r.Context(), 5*time.Second)
		defer cancel()
		if err := s.writer.WriteMessages(ctx, msgs...); err != nil {
			http.Error(w, "kafka write failed: "+err.Error(), http.StatusServiceUnavailable)
			return
		}
	}
	accepted.Add(float64(len(msgs)))
	dropped.Add(float64(nBlocked))
	invalid.Add(float64(nInvalid))
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]int{"accepted": len(msgs), "blocked": nBlocked, "invalid": nInvalid})
}

// refreshBlocklist rebuilds the Bloom filter from the Redis set every interval.
func (s *Server) refreshBlocklist(ctx context.Context, rdb *redis.Client, key string, every time.Duration) {
	t := time.NewTicker(every)
	defer t.Stop()
	for {
		ips, err := rdb.SMembers(ctx, key).Result()
		if err != nil {
			log.Printf("blocklist refresh failed (keeping old filter): %v", err)
		} else {
			bf := NewBloomFilter(max(1000, 2*len(ips)), 0.001)
			for _, ip := range ips {
				bf.Add(ip)
			}
			s.bloom.Store(bf)
			blocklistSize.Set(float64(len(ips)))
		}
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
	}
}

func env(k, def string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return def
}

func main() {
	brokers := env("KAFKA_BROKERS", "localhost:9092")
	topic := env("TOPIC_CLICKS", "clicks")
	port := env("PORT", "8080")
	redisAddr := env("REDIS_ADDR", "localhost:6379")
	blKey := env("BLOCKLIST_KEY", "blocklist:ip")

	writer := &kafka.Writer{
		Addr:                   kafka.TCP(brokers),
		Topic:                  topic,
		Balancer:               &kafka.Hash{}, // partition = hash(key) -> same IP, same partition
		BatchTimeout:           5 * time.Millisecond,
		RequiredAcks:           kafka.RequireOne,
		AllowAutoTopicCreation: true,
	}
	defer writer.Close()

	s := &Server{writer: writer}
	s.bloom.Store(NewBloomFilter(1000, 0.001))
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	rdb := redis.NewClient(&redis.Options{Addr: redisAddr})
	go s.refreshBlocklist(ctx, rdb, blKey, 10*time.Second)

	mux := http.NewServeMux()
	mux.HandleFunc("/events", s.handleEvents)
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, _ *http.Request) { w.Write([]byte("ok")) })
	mux.HandleFunc("/metrics", metricsHandler(accepted, dropped, invalid, blocklistSize, latency))
	srv := &http.Server{Addr: ":" + port, Handler: mux, ReadHeaderTimeout: 5 * time.Second}

	go func() {
		log.Printf("ingest listening on :%s -> kafka %s/%s", port, brokers, topic)
		if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			log.Fatal(err)
		}
	}()
	<-ctx.Done()
	shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_ = srv.Shutdown(shutdownCtx) // graceful: finish in-flight requests
}
