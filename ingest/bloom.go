package main

import (
	"hash/fnv"
	"math"
)

// BloomFilter is a from-scratch Bloom filter used to drop clicks from blocklisted IPs
// before they reach Kafka. False positives are possible, false negatives are not.
//
//	m = -n*ln(p) / (ln 2)^2   bits
//	k = (m/n) * ln 2          hash functions
//
// Positions come from double hashing (Kirsch-Mitzenmacher): h1 + i*h2, so we only
// compute one 64-bit FNV-1a hash per lookup and split it into two 32-bit halves.
// Bloom filters cannot delete items, so the service REBUILDS the filter from the
// Redis blocklist on every refresh and swaps it in atomically.
type BloomFilter struct {
	bits []uint64
	m    uint64
	k    uint64
}

func NewBloomFilter(n int, p float64) *BloomFilter {
	if n < 1 {
		n = 1
	}
	m := uint64(math.Ceil(-float64(n) * math.Log(p) / (math.Ln2 * math.Ln2)))
	k := uint64(math.Max(1, math.Round(float64(m)/float64(n)*math.Ln2)))
	return &BloomFilter{bits: make([]uint64, (m+63)/64), m: m, k: k}
}

func (b *BloomFilter) hashes(item string) (uint64, uint64) {
	h := fnv.New64a()
	h.Write([]byte(item))
	sum := h.Sum64()
	h1 := sum & 0xffffffff
	h2 := (sum >> 32) | 1 // odd, so it never collapses to a single position
	return h1, h2
}

func (b *BloomFilter) Add(item string) {
	h1, h2 := b.hashes(item)
	for i := uint64(0); i < b.k; i++ {
		pos := (h1 + i*h2) % b.m
		b.bits[pos/64] |= 1 << (pos % 64)
	}
}

func (b *BloomFilter) Contains(item string) bool {
	h1, h2 := b.hashes(item)
	for i := uint64(0); i < b.k; i++ {
		pos := (h1 + i*h2) % b.m
		if b.bits[pos/64]&(1<<(pos%64)) == 0 {
			return false
		}
	}
	return true
}
