package main

// Minimal Prometheus text-format metrics with no external dependency.
// Counters and gauges use atomics; the histogram uses a mutex because it updates
// several buckets together.
import (
	"fmt"
	"math"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
)

type Metric interface{ write(sb *strings.Builder) }

type Counter struct {
	name, help string
	v          atomic.Uint64 // stores float64 bits
}

func (c *Counter) Add(d float64) {
	for {
		old := c.v.Load()
		if c.v.CompareAndSwap(old, math.Float64bits(math.Float64frombits(old)+d)) {
			return
		}
	}
}
func (c *Counter) write(sb *strings.Builder) {
	fmt.Fprintf(sb, "# HELP %s %s\n# TYPE %s counter\n%s %g\n", c.name, c.help, c.name, c.name,
		math.Float64frombits(c.v.Load()))
}

type Gauge struct {
	name, help string
	v          atomic.Uint64
}

func (g *Gauge) Set(x float64) { g.v.Store(math.Float64bits(x)) }
func (g *Gauge) write(sb *strings.Builder) {
	fmt.Fprintf(sb, "# HELP %s %s\n# TYPE %s gauge\n%s %g\n", g.name, g.help, g.name, g.name,
		math.Float64frombits(g.v.Load()))
}

type Histogram struct {
	name, help string
	bounds     []float64
	mu         sync.Mutex
	counts     []uint64
	sum        float64
	total      uint64
}

func NewHistogram(name, help string, bounds []float64) *Histogram {
	return &Histogram{name: name, help: help, bounds: bounds, counts: make([]uint64, len(bounds))}
}

func (h *Histogram) Observe(x float64) {
	h.mu.Lock()
	defer h.mu.Unlock()
	for i, b := range h.bounds {
		if x <= b {
			h.counts[i]++
		}
	}
	h.sum += x
	h.total++
}

func (h *Histogram) write(sb *strings.Builder) {
	h.mu.Lock()
	defer h.mu.Unlock()
	fmt.Fprintf(sb, "# HELP %s %s\n# TYPE %s histogram\n", h.name, h.help, h.name)
	for i, b := range h.bounds {
		fmt.Fprintf(sb, "%s_bucket{le=\"%g\"} %d\n", h.name, b, h.counts[i])
	}
	fmt.Fprintf(sb, "%s_bucket{le=\"+Inf\"} %d\n%s_sum %g\n%s_count %d\n",
		h.name, h.total, h.name, h.sum, h.name, h.total)
}

func metricsHandler(ms ...Metric) http.HandlerFunc {
	return func(w http.ResponseWriter, _ *http.Request) {
		var sb strings.Builder
		for _, m := range ms {
			m.write(&sb)
		}
		w.Header().Set("Content-Type", "text/plain; version=0.0.4")
		_, _ = w.Write([]byte(sb.String()))
	}
}
