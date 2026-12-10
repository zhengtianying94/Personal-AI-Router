// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package decode_test

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	"nvpair-latency-prediction/latency-prediction/decode"
	"nvpair-latency-prediction/latency-prediction/waiting"
)

// blockingRates holds a rate lookup open for the hosts it names, so a test can
// force an interleaving without blocking unrelated lookups.
type blockingRates struct {
	enter   chan struct{} // signalled when a blocked TPOT is entered
	hold    chan struct{} // closed by the test to release blocked lookups
	blockOn map[string]bool
	rates   map[string]time.Duration
}

func (b *blockingRates) TPOT(_ context.Context, hostUUID string) (time.Duration, error) {
	if b.blockOn[hostUUID] {
		b.enter <- struct{}{}
		<-b.hold
	}
	tpot, ok := b.rates[hostUUID]
	if !ok {
		return 0, errors.New("no rate for host")
	}
	return tpot, nil
}

func newBlockingProvider(t *testing.T, rates *blockingRates, now func() time.Time) *decode.Provider {
	t.Helper()
	provider, err := decode.NewProvider(fixedPredictor{bucket: 4}, rates, decode.Config{
		Centers: centers,
		TTL:     time.Minute,
		Clock:   now,
	})
	if err != nil {
		t.Fatalf("NewProvider: %v", err)
	}
	return provider
}

// A running decode whose predicted duration exceeds the TTL must survive
// eviction: clearing it would make the node look unavailable mid-request.
func TestProvider_EvictStaleKeepsRunningLongTask(t *testing.T) {
	start := time.Unix(1_700_000_000, 0)
	now := start
	provider, err := decode.NewProvider(fixedPredictor{bucket: 4},
		fixedRates{"host-a": 100 * time.Millisecond}, decode.Config{
			Centers: centers,
			TTL:     time.Minute,
			Clock:   func() time.Time { return now },
		})
	if err != nil {
		t.Fatalf("NewProvider: %v", err)
	}
	ctx := context.Background()
	key := testKey()

	// Center 1601 at 100ms/token is a 160.1s decode — far longer than the TTL.
	if _, err := provider.EstimateAndStoreDecode(ctx, key, "host-a", "prompt"); err != nil {
		t.Fatalf("EstimateAndStoreDecode: %v", err)
	}
	if err := provider.RecordStart(ctx, key, "host-a"); err != nil {
		t.Fatalf("RecordStart: %v", err)
	}

	now = start.Add(61 * time.Second)
	if evicted := provider.EvictStale(); evicted != 0 {
		t.Fatalf("EvictStale dropped %d running records past the TTL, want 0", evicted)
	}
	if _, err := provider.LookupFullDecode(ctx, key, "host-a"); err != nil {
		t.Fatalf("running long task lost its prediction: %v", err)
	}

	// Prediction ends at 160.1s; the fixed grace is 5 minutes on top of that.
	now = start.Add(160*time.Second + decode.StaleGrace + time.Second)
	if evicted := provider.EvictStale(); evicted != 1 {
		t.Fatalf("EvictStale kept %d expired records, want the running one dropped", evicted)
	}
}

func TestProvider_EvictStaleDropsUnstartedAfterTTL(t *testing.T) {
	start := time.Unix(1_700_000_000, 0)
	now := start
	provider := newTestProvider(t, 1, fixedRates{"host-a": time.Millisecond},
		func() time.Time { return now })
	ctx := context.Background()
	key := testKey()

	if _, err := provider.EstimateAndStoreDecode(ctx, key, "host-a", "prompt"); err != nil {
		t.Fatalf("EstimateAndStoreDecode: %v", err)
	}
	now = start.Add(2 * time.Minute)
	if evicted := provider.EvictStale(); evicted != 1 {
		t.Fatalf("EvictStale kept %d never-started records past the TTL", evicted)
	}
}

// Two concurrent failovers must not leave the same prediction on two nodes.
func TestProvider_FailoverSerializesConcurrentMoves(t *testing.T) {
	start := time.Unix(1_700_000_000, 0)
	rates := &blockingRates{
		enter:   make(chan struct{}, 2),
		hold:    make(chan struct{}),
		blockOn: map[string]bool{"host-b": true, "host-c": true},
		rates: map[string]time.Duration{
			"host-a": time.Millisecond,
			"host-b": 2 * time.Millisecond,
			"host-c": 3 * time.Millisecond,
		},
	}
	provider := newBlockingProvider(t, rates, func() time.Time { return start })
	ctx := context.Background()
	key := testKey()

	if _, err := provider.EstimateAndStoreDecode(ctx, key, "host-a", "prompt"); err != nil {
		t.Fatalf("EstimateAndStoreDecode: %v", err)
	}

	var wg sync.WaitGroup
	errs := make([]error, 2)
	for i, target := range []string{"host-b", "host-c"} {
		wg.Add(1)
		go func(slot int, host string) {
			defer wg.Done()
			errs[slot] = provider.Failover(ctx, key, "host-a", host)
		}(i, target)
	}

	<-rates.enter
	<-rates.enter
	close(rates.hold)
	wg.Wait()

	succeeded := 0
	for _, err := range errs {
		if err == nil {
			succeeded++
		}
	}
	if succeeded != 1 {
		t.Fatalf("%d of 2 concurrent failovers succeeded, want exactly 1", succeeded)
	}
	present := 0
	for _, host := range []string{"host-a", "host-b", "host-c"} {
		if _, err := provider.LookupFullDecode(ctx, key, host); err == nil {
			present++
		}
	}
	if present != 1 {
		t.Fatalf("prediction exists on %d nodes after the race, want 1", present)
	}
}

// A prediction stored while an older one was being moved must not be deleted.
func TestProvider_FailoverRejectsStaleSourceRecord(t *testing.T) {
	start := time.Unix(1_700_000_000, 0)
	now := start
	rates := &blockingRates{
		enter:   make(chan struct{}, 1),
		hold:    make(chan struct{}),
		blockOn: map[string]bool{"host-b": true},
		rates:   map[string]time.Duration{"host-a": 100 * time.Millisecond, "host-b": 200 * time.Millisecond},
	}
	provider := newBlockingProvider(t, rates, func() time.Time { return now })
	ctx := context.Background()
	key := testKey()

	if _, err := provider.EstimateAndStoreDecode(ctx, key, "host-a", "prompt"); err != nil {
		t.Fatalf("EstimateAndStoreDecode: %v", err)
	}

	moved := make(chan error, 1)
	go func() { moved <- provider.Failover(ctx, key, "host-a", "host-b") }()
	<-rates.enter

	// A newer prediction lands while the failover is still resolving its rate.
	if _, err := provider.EstimateAndStoreDecode(ctx, key, "host-a", "prompt"); err != nil {
		t.Fatalf("second EstimateAndStoreDecode: %v", err)
	}
	close(rates.hold)

	if err := <-moved; err == nil {
		t.Fatal("Failover replaced a newer record with the one it had read")
	}
	if _, err := provider.LookupFullDecode(ctx, key, "host-a"); err != nil {
		t.Fatalf("the newer prediction was deleted: %v", err)
	}
}

// A prediction that finishes after the request completed must not resurrect it.
func TestProvider_StoreAfterCompleteIsRejected(t *testing.T) {
	start := time.Unix(1_700_000_000, 0)
	rates := &blockingRates{
		enter:   make(chan struct{}, 1),
		hold:    make(chan struct{}),
		blockOn: map[string]bool{"host-a": true},
		rates:   map[string]time.Duration{"host-a": time.Millisecond},
	}
	provider := newBlockingProvider(t, rates, func() time.Time { return start })
	ctx := context.Background()
	key := testKey()

	stored := make(chan error, 1)
	go func() {
		_, err := provider.EstimateAndStoreDecode(ctx, key, "host-a", "prompt")
		stored <- err
	}()
	<-rates.enter
	provider.Complete(key)
	close(rates.hold)

	if err := <-stored; !errors.Is(err, waiting.ErrWaitingUnavailable) {
		t.Fatalf("store after Complete = %v, want ErrWaitingUnavailable", err)
	}
	if _, err := provider.LookupFullDecode(ctx, key, "host-a"); !errors.Is(err, waiting.ErrWaitingUnavailable) {
		t.Fatalf("completed task was resurrected: %v", err)
	}
}

// One BERT forward per request must be reusable across candidate nodes.
func TestProvider_PredictTokensReusedAcrossHosts(t *testing.T) {
	start := time.Unix(1_700_000_000, 0)
	counting := &countingPredictor{bucket: 2}
	provider, err := decode.NewProvider(counting,
		fixedRates{"host-a": 10 * time.Millisecond, "host-b": 20 * time.Millisecond},
		decode.Config{Centers: centers, TTL: time.Minute, Clock: func() time.Time { return start }})
	if err != nil {
		t.Fatalf("NewProvider: %v", err)
	}
	ctx := context.Background()
	key := testKey()

	tokens, err := provider.PredictTokens(ctx, "prompt")
	if err != nil {
		t.Fatalf("PredictTokens: %v", err)
	}
	if counting.calls != 1 {
		t.Fatalf("PredictBucket called %d times for one prediction, want 1", counting.calls)
	}
	for _, host := range []string{"host-a", "host-b"} {
		if err := provider.StoreTokens(ctx, key, host, tokens); err != nil {
			t.Fatalf("StoreTokens(%s): %v", host, err)
		}
	}
	if counting.calls != 1 {
		t.Fatalf("storing on two hosts re-ran the model: %d calls", counting.calls)
	}
	if full, err := provider.LookupFullDecode(ctx, key, "host-b"); err != nil || full != 878*20*time.Millisecond {
		t.Fatalf("host-b full decode = %v, %v; want %v", full, err, 878*20*time.Millisecond)
	}
}

type countingPredictor struct {
	bucket int
	calls  int
}

func (c *countingPredictor) PredictBucket(_ context.Context, _ string) (int, error) {
	c.calls++
	return c.bucket, nil
}

func TestProvider_LookupHistoricalRemainingDecrementsAndClamps(t *testing.T) {
	start := time.Unix(1_700_000_000, 0)
	now := start
	provider, err := decode.NewProvider(fixedPredictor{bucket: 0},
		fixedRates{"host-a": 100 * time.Millisecond}, decode.Config{
			Centers: centers,
			TTL:     time.Minute,
			Clock:   func() time.Time { return now },
		})
	if err != nil {
		t.Fatalf("NewProvider: %v", err)
	}
	ctx := context.Background()
	key := testKey()

	if _, err := provider.EstimateAndStoreDecode(ctx, key, "host-a", "prompt"); err != nil {
		t.Fatalf("EstimateAndStoreDecode: %v", err)
	}
	full, err := provider.LookupFullDecode(ctx, key, "host-a")
	if err != nil {
		t.Fatalf("LookupFullDecode: %v", err)
	}
	if full != 300*100*time.Millisecond {
		t.Fatalf("full = %v, want 30s", full)
	}

	remaining, err := provider.LookupHistoricalRemaining(ctx, key, "host-a")
	if err != nil {
		t.Fatalf("LookupHistoricalRemaining before start: %v", err)
	}
	if remaining != full {
		t.Fatalf("remaining before start = %v, want the full %v", remaining, full)
	}

	if err := provider.RecordStart(ctx, key, "host-a"); err != nil {
		t.Fatalf("RecordStart: %v", err)
	}
	now = start.Add(10 * time.Second)
	remaining, err = provider.LookupHistoricalRemaining(ctx, key, "host-a")
	if err != nil {
		t.Fatalf("LookupHistoricalRemaining mid-flight: %v", err)
	}
	if want := full - 10*time.Second; remaining != want {
		t.Fatalf("remaining after 10s = %v, want %v", remaining, want)
	}

	now = start.Add(time.Hour)
	remaining, err = provider.LookupHistoricalRemaining(ctx, key, "host-a")
	if err != nil {
		t.Fatalf("LookupHistoricalRemaining past the end: %v", err)
	}
	if remaining != 0 {
		t.Fatalf("remaining past the end = %v, want 0 (clamped)", remaining)
	}
}
