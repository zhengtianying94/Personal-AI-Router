// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package placement_test

import (
	"testing"
	"time"

	"nvpair-latency-prediction/latency-prediction/placement"
)

var t0 = time.Unix(1_700_000_000, 0)

func fixedClock(t time.Time) func() time.Time { return func() time.Time { return t } }

func TestLedger_AvailableCountsInFlightDecode(t *testing.T) {
	ledger := placement.NewLedger(func() time.Time { return t0 })
	id := ledger.Start("node-a", 10*time.Second)

	if got := ledger.Available("node-a", t0); got != 10*time.Second {
		t.Fatalf("available at start = %v, want 10s", got)
	}
	if got := ledger.Available("node-a", t0.Add(4*time.Second)); got != 6*time.Second {
		t.Fatalf("available after 4s = %v, want 6s", got)
	}
	if got := ledger.Available("node-a", t0.Add(20*time.Second)); got != 0 {
		t.Fatalf("available after the decode finished = %v, want 0 (clamped)", got)
	}

	ledger.Finish("node-a", id)
	if got := ledger.Available("node-a", t0); got != 0 {
		t.Fatalf("available after Finish = %v, want 0", got)
	}
}

func TestLedger_AccumulatesOverlappingWork(t *testing.T) {
	ledger := placement.NewLedger(func() time.Time { return t0 })
	ledger.Start("node-a", 3*time.Second)
	ledger.Start("node-a", 4*time.Second)

	if got := ledger.Available("node-a", t0); got != 7*time.Second {
		t.Fatalf("available with two queued decodes = %v, want 7s", got)
	}
}

func TestLedger_UnknownNodeIsFree(t *testing.T) {
	ledger := placement.NewLedger(func() time.Time { return t0 })
	if got := ledger.Available("never-seen", t0); got != 0 {
		t.Fatalf("unknown node available = %v, want 0", got)
	}
}

func TestSelector_OrdersByFinishTime(t *testing.T) {
	ledger := placement.NewLedger(func() time.Time { return t0 })
	// node-slow is idle but spends 100ms per token; node-fast has 10s of queue
	// but spends 5ms per token. 500 tokens: slow = 50s, fast = 10s + 2.5s.
	selector := placement.NewSelector(map[string]placement.Profile{
		"node-slow": {TPOT: 100 * time.Millisecond},
		"node-fast": {TPOT: 5 * time.Millisecond},
	}, ledger)
	ledger.Start("node-fast", 10*time.Second)

	order, err := selector.Order([]string{"node-slow", "node-fast"}, 500, t0)
	if err != nil {
		t.Fatalf("Order: %v", err)
	}
	if len(order) != 2 || order[0] != "node-fast" {
		t.Fatalf("order = %v, want node-fast first", order)
	}
}

func TestSelector_SkipsNodesWithoutProfile(t *testing.T) {
	ledger := placement.NewLedger(func() time.Time { return t0 })
	selector := placement.NewSelector(map[string]placement.Profile{
		"known": {TPOT: 10 * time.Millisecond},
	}, ledger)

	order, err := selector.Order([]string{"unknown", "known"}, 100, t0)
	if err != nil {
		t.Fatalf("Order: %v", err)
	}
	if len(order) != 1 || order[0] != "known" {
		t.Fatalf("order = %v, want only the profiled node", order)
	}
}

func TestSelector_ReturnsErrorWhenNothingIsUsable(t *testing.T) {
	ledger := placement.NewLedger(func() time.Time { return t0 })
	selector := placement.NewSelector(map[string]placement.Profile{}, ledger)

	if _, err := selector.Order([]string{"a", "b"}, 100, t0); err == nil {
		t.Fatal("Order succeeded with no profiled candidate")
	}
}

func TestSelector_IncludesLoadingAndPrefill(t *testing.T) {
	ledger := placement.NewLedger(func() time.Time { return t0 })
	// Loading dominates: a node that must load weights loses to an idle one.
	selector := placement.NewSelector(map[string]placement.Profile{
		"needs-load": {TPOT: time.Millisecond, Loading: 30 * time.Second},
		"warm":       {TPOT: 2 * time.Millisecond},
	}, ledger)

	order, err := selector.Order([]string{"needs-load", "warm"}, 100, t0)
	if err != nil {
		t.Fatalf("Order: %v", err)
	}
	if order[0] != "warm" {
		t.Fatalf("order = %v, want warm first (loading dominates)", order)
	}
}

func TestSelector_ConcurrentStartsAreAccounted(t *testing.T) {
	ledger := placement.NewLedger(func() time.Time { return t0 })
	selector := placement.NewSelector(map[string]placement.Profile{
		"node-a": {TPOT: 10 * time.Millisecond},
	}, ledger)

	done := make(chan struct{})
	for i := 0; i < 8; i++ {
		go func() {
			ledger.Start("node-a", 5*time.Second)
			done <- struct{}{}
		}()
	}
	for i := 0; i < 8; i++ {
		<-done
	}
	if got := ledger.Available("node-a", t0); got != 40*time.Second {
		t.Fatalf("available after 8 concurrent starts = %v, want 40s", got)
	}
	if _, err := selector.Order([]string{"node-a"}, 100, t0); err != nil {
		t.Fatalf("Order: %v", err)
	}
}
