package main

import (
	"fmt"
	"testing"
)

func TestBloomNoFalseNegatives(t *testing.T) {
	b := NewBloomFilter(10000, 0.001)
	for i := 0; i < 10000; i++ {
		b.Add(fmt.Sprint(i))
	}
	for i := 0; i < 10000; i++ {
		if !b.Contains(fmt.Sprint(i)) {
			t.Fatalf("false negative for %d", i)
		}
	}
}

func TestBloomFalsePositiveRate(t *testing.T) {
	b := NewBloomFilter(10000, 0.01)
	for i := 0; i < 10000; i++ {
		b.Add(fmt.Sprint(i))
	}
	fp := 0
	for i := 1_000_000; i < 1_020_000; i++ {
		if b.Contains(fmt.Sprint(i)) {
			fp++
		}
	}
	if rate := float64(fp) / 20000; rate > 0.03 {
		t.Fatalf("false-positive rate too high: %.4f", rate)
	}
}

func BenchmarkBloomContains(b *testing.B) {
	f := NewBloomFilter(100000, 0.001)
	for i := 0; i < 100000; i++ {
		f.Add(fmt.Sprint(i))
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		f.Contains("123456")
	}
}
