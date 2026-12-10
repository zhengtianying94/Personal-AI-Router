// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package decode_test

import (
	"context"
	"errors"
	"testing"
	"time"

	"nvpair-latency-prediction/latency-prediction/decode"
	"nvpair-latency-prediction/latency-prediction/waiting"
)

// fixedPredictor always reports the same bucket.
type fixedPredictor struct{ bucket int }

func (f fixedPredictor) PredictBucket(_ context.Context, _ string) (int, error) {
	return f.bucket, nil
}

// fixedRates reports one TPOT per host and fails for unknown hosts.
type fixedRates map[string]time.Duration

func (r fixedRates) TPOT(_ context.Context, hostUUID string) (time.Duration, error) {
	tpot, ok := r[hostUUID]
	if !ok {
		return 0, errors.New("no rate for host")
	}
	return tpot, nil
}

var centers = []int{300, 597, 878, 1118, 1601}

func newTestProvider(t *testing.T, bucket int, rates fixedRates, now func() time.Time) *decode.Provider {
	t.Helper()
	provider, err := decode.NewProvider(fixedPredictor{bucket: bucket}, rates, decode.Config{
		Centers: centers,
		TTL:     time.Minute,
		Clock:   now,
	})
	if err != nil {
		t.Fatalf("NewProvider: %v", err)
	}
	return provider
}

func testKey() waiting.TaskKey {
	return waiting.TaskKey{OriginatedFrom: "client", Engine: "ollama", RunID: "run-1", ID: "42"}
}

func TestProvider_EstimateAndStoreUsesBucketCenter(t *testing.T) {
	now := time.Now()
	provider := newTestProvider(t, 2, fixedRates{"host-a": 100 * time.Millisecond},
		func() time.Time { return now })
	ctx := context.Background()

	tokens, err := provider.EstimateAndStoreDecode(ctx, testKey(), "host-a", "some prompt")
	if err != nil {
		t.Fatalf("EstimateAndStoreDecode: %v", err)
	}
	if tokens != 878 {
		t.Fatalf("expectedTokens = %v, want 878 (center of bucket 2)", tokens)
	}

	full, err := provider.LookupFullDecode(ctx, testKey(), "host-a")
	if err != nil {
		t.Fatalf("LookupFullDecode: %v", err)
	}
	if want := time.Duration(878 * int64(100*time.Millisecond)); full != want {
		t.Fatalf("full decode = %v, want %v", full, want)
	}

	gotTokens, gotTPOT, err := provider.LookupDecodeProgressEstimate(ctx, testKey(), "host-a")
	if err != nil {
		t.Fatalf("LookupDecodeProgressEstimate: %v", err)
	}
	if gotTokens != 878 || gotTPOT != 100*time.Millisecond {
		t.Fatalf("progress estimate = (%v, %v), want (878, 100ms)", gotTokens, gotTPOT)
	}
}

func TestProvider_FailoverRecomputesWithNewHostRate(t *testing.T) {
	start := time.Unix(1_700_000_000, 0)
	now := start
	provider := newTestProvider(t, 2,
		fixedRates{"host-a": 100 * time.Millisecond, "host-b": 200 * time.Millisecond},
		func() time.Time { return now })
	ctx := context.Background()
	key := testKey()

	if _, err := provider.EstimateAndStoreDecode(ctx, key, "host-a", "prompt"); err != nil {
		t.Fatalf("EstimateAndStoreDecode: %v", err)
	}
	if err := provider.RecordStart(ctx, key, "host-a"); err != nil {
		t.Fatalf("RecordStart: %v", err)
	}

	now = start.Add(5 * time.Second)
	if err := provider.Failover(ctx, key, "host-a", "host-b"); err != nil {
		t.Fatalf("Failover: %v", err)
	}

	full, err := provider.LookupFullDecode(ctx, key, "host-b")
	if err != nil {
		t.Fatalf("LookupFullDecode(host-b): %v", err)
	}
	if want := time.Duration(878 * int64(200*time.Millisecond)); full != want {
		t.Fatalf("full decode on host-b = %v, want %v", full, want)
	}

	if _, err := provider.LookupFullDecode(ctx, key, "host-a"); !errors.Is(err, waiting.ErrWaitingUnavailable) {
		t.Fatalf("host-a lookup after failover: %v, want ErrWaitingUnavailable", err)
	}

	remaining, err := provider.LookupHistoricalRemaining(ctx, key, "host-b")
	if err != nil {
		t.Fatalf("LookupHistoricalRemaining: %v", err)
	}
	if remaining != full {
		t.Fatalf("remaining after failover = %v, want the full %v (start reset)", remaining, full)
	}
}

func TestProvider_EvictStaleDropsOnlyOldRecords(t *testing.T) {
	start := time.Unix(1_700_000_000, 0)
	now := start
	provider := newTestProvider(t, 1, fixedRates{"host-a": 10 * time.Millisecond},
		func() time.Time { return now })
	ctx := context.Background()
	key := testKey()

	if _, err := provider.EstimateAndStoreDecode(ctx, key, "host-a", "prompt"); err != nil {
		t.Fatalf("EstimateAndStoreDecode: %v", err)
	}

	now = start.Add(30 * time.Second)
	if evicted := provider.EvictStale(); evicted != 0 {
		t.Fatalf("EvictStale before TTL evicted %d records, want 0", evicted)
	}
	if _, err := provider.LookupFullDecode(ctx, key, "host-a"); err != nil {
		t.Fatalf("record evicted too early: %v", err)
	}

	now = start.Add(2 * time.Minute)
	if evicted := provider.EvictStale(); evicted != 1 {
		t.Fatalf("EvictStale after TTL evicted %d records, want 1", evicted)
	}
	if _, err := provider.LookupFullDecode(ctx, key, "host-a"); !errors.Is(err, waiting.ErrWaitingUnavailable) {
		t.Fatalf("lookup after eviction: %v, want ErrWaitingUnavailable", err)
	}
}

func TestProvider_CompleteRemovesTheRecord(t *testing.T) {
	now := time.Now()
	provider := newTestProvider(t, 1, fixedRates{"host-a": time.Millisecond},
		func() time.Time { return now })
	ctx := context.Background()
	key := testKey()

	if _, err := provider.EstimateAndStoreDecode(ctx, key, "host-a", "prompt"); err != nil {
		t.Fatalf("EstimateAndStoreDecode: %v", err)
	}
	provider.Complete(key)
	if _, err := provider.LookupFullDecode(ctx, key, "host-a"); !errors.Is(err, waiting.ErrWaitingUnavailable) {
		t.Fatalf("lookup after Complete: %v, want ErrWaitingUnavailable", err)
	}
}

func TestProvider_UnknownKeyAndCanceledContext(t *testing.T) {
	now := time.Now()
	provider := newTestProvider(t, 1, fixedRates{"host-a": time.Millisecond},
		func() time.Time { return now })
	ctx := context.Background()

	if _, err := provider.LookupFullDecode(ctx, testKey(), "host-a"); !errors.Is(err, waiting.ErrWaitingUnavailable) {
		t.Fatalf("unknown key: %v, want ErrWaitingUnavailable", err)
	}

	canceled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := provider.EstimateAndStoreDecode(canceled, testKey(), "host-a", "prompt"); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled estimate: %v, want context.Canceled", err)
	}
}

func TestProvider_RejectsBucketOutsideCenters(t *testing.T) {
	now := time.Now()
	provider := newTestProvider(t, 9, fixedRates{"host-a": time.Millisecond},
		func() time.Time { return now })

	if _, err := provider.EstimateAndStoreDecode(context.Background(), testKey(), "host-a", "prompt"); err == nil {
		t.Fatal("EstimateAndStoreDecode accepted bucket 9 with 5 centers")
	}
}

func TestProvider_ReportsUnavailableWhenRateIsUnknown(t *testing.T) {
	now := time.Now()
	provider := newTestProvider(t, 1, fixedRates{}, func() time.Time { return now })

	if _, err := provider.EstimateAndStoreDecode(context.Background(), testKey(), "host-a", "prompt"); !errors.Is(err, waiting.ErrWaitingUnavailable) {
		t.Fatalf("unknown host rate: %v, want ErrWaitingUnavailable", err)
	}
}
