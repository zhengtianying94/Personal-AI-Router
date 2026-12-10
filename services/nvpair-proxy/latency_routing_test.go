// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"nvpair-latency-prediction/latency-prediction/placement"
	"nvpair-shared/schedulerwire"
)

// stubPredictor returns a fixed bucket, or an error when err is set.
type stubPredictor struct {
	bucket int
	err    error
	calls  int
}

func (s *stubPredictor) PredictBucket(context.Context, string) (int, error) {
	s.calls++
	if s.err != nil {
		return 0, s.err
	}
	return s.bucket, nil
}

func candidatesFor(ids ...string) []candidate {
	out := make([]candidate, len(ids))
	for i, id := range ids {
		out[i] = candidate{id: id}
	}
	return out
}

func newRouterForTest(t *testing.T, predictor *stubPredictor, centers []int,
	profiles map[string]placement.Profile) *latencyRouter {
	t.Helper()
	router, err := newLatencyRouter(predictor, centers, profiles)
	require.NoError(t, err)
	router.clock = func() time.Time { return time.Unix(1_700_000_000, 0) }
	return router
}

func TestLatencyRouter_ReordersByFinishTime(t *testing.T) {
	predictor := &stubPredictor{bucket: 2}
	router := newRouterForTest(t, predictor, []int{300, 597, 878, 1118, 1601},
		map[string]placement.Profile{
			"slow": {TPOT: 100 * time.Millisecond},
			"fast": {TPOT: 5 * time.Millisecond},
		})

	got, changed := router.reorder(context.Background(), candidatesFor("slow", "fast"), "hello")
	require.True(t, changed, "reorder should have moved the faster node first")
	require.Equal(t, "fast", got[0].id)
	require.Equal(t, "slow", got[1].id)
}

func TestLatencyRouter_KeepsUnprofiledCandidatesBehindRankedOnes(t *testing.T) {
	predictor := &stubPredictor{bucket: 0}
	router := newRouterForTest(t, predictor, []int{300, 597, 878, 1118, 1601},
		map[string]placement.Profile{"fast": {TPOT: 5 * time.Millisecond}})

	got, changed := router.reorder(context.Background(),
		candidatesFor("unprofiled", "fast"), "hello")
	require.True(t, changed)
	require.Equal(t, "fast", got[0].id, "ranked node first")
	require.Equal(t, "unprofiled", got[1].id, "unranked node is kept, not dropped")
	require.Len(t, got, 2)
}

func TestLatencyRouter_FallsBackOnPredictorError(t *testing.T) {
	predictor := &stubPredictor{err: errors.New("model unavailable")}
	router := newRouterForTest(t, predictor, []int{300, 597, 878, 1118, 1601},
		map[string]placement.Profile{"a": {TPOT: time.Millisecond}})

	original := candidatesFor("a", "b")
	got, changed := router.reorder(context.Background(), original, "hello")
	require.False(t, changed, "a failed prediction must leave the order alone")
	require.Equal(t, original, got)
}

func TestLatencyRouter_SkipsEmptyPromptAndShortLists(t *testing.T) {
	predictor := &stubPredictor{bucket: 1}
	router := newRouterForTest(t, predictor, []int{300, 597, 878, 1118, 1601},
		map[string]placement.Profile{"a": {TPOT: time.Millisecond}})

	if _, changed := router.reorder(context.Background(), candidatesFor("a", "b"), ""); changed {
		t.Fatal("reorder changed the order for an empty prompt")
	}
	if _, changed := router.reorder(context.Background(), candidatesFor("a"), "hello"); changed {
		t.Fatal("reorder changed a single-candidate list")
	}
	require.Zero(t, predictor.calls, "no prediction should run for these requests")
}

func TestLatencyRouter_RejectsBucketOutsideCenters(t *testing.T) {
	predictor := &stubPredictor{bucket: 9}
	router := newRouterForTest(t, predictor, []int{300, 597, 878, 1118, 1601},
		map[string]placement.Profile{"a": {TPOT: time.Millisecond}, "b": {TPOT: 2 * time.Millisecond}})

	original := candidatesFor("a", "b")
	got, changed := router.reorder(context.Background(), original, "hello")
	require.False(t, changed)
	require.Equal(t, original, got)
}

func TestLatencyRouter_LedgerMakesBusyNodeLessAttractive(t *testing.T) {
	predictor := &stubPredictor{bucket: 4}
	router := newRouterForTest(t, predictor, []int{300, 597, 878, 1118, 1601},
		map[string]placement.Profile{
			"a": {TPOT: 10 * time.Millisecond},
			"b": {TPOT: 11 * time.Millisecond},
		})

	// Without queued work, a wins on its slightly faster rate.
	got, _ := router.reorder(context.Background(), candidatesFor("a", "b"), "hello")
	require.Equal(t, "a", got[0].id)

	// Recording a long decode on a flips the order, because avail_n now counts
	// that work as time rather than as a task.
	id := router.start("a", 1601)
	require.NotZero(t, id)
	got, _ = router.reorder(context.Background(), candidatesFor("a", "b"), "hello")
	require.Equal(t, "b", got[0].id)

	router.finish("a", id)
	got, _ = router.reorder(context.Background(), candidatesFor("a", "b"), "hello")
	require.Equal(t, "a", got[0].id, "releasing the decode restores the original order")
}

func TestLoadLatencyProfiles(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "profiles.json")
	require.NoError(t, os.WriteFile(path, []byte(`{
		"node-a": {"tpot_ms": 5.5, "loading_ms": 1200},
		"node-b": {"tpot_ms": 9}
	}`), 0o600))

	profiles, err := loadLatencyProfiles(path)
	require.NoError(t, err)
	require.Len(t, profiles, 2)
	require.Equal(t, 5500*time.Microsecond, profiles["node-a"].TPOT)
	require.Equal(t, 1200*time.Millisecond, profiles["node-a"].Loading)
}

func TestLoadLatencyProfiles_RejectsBadInput(t *testing.T) {
	dir := t.TempDir()
	missingRate := filepath.Join(dir, "bad.json")
	require.NoError(t, os.WriteFile(missingRate, []byte(`{"node-a": {}}`), 0o600))

	if _, err := loadLatencyProfiles(missingRate); err == nil {
		t.Fatal("accepted a profile without tpot_ms")
	}
	if _, err := loadLatencyProfiles(filepath.Join(dir, "absent.json")); err == nil {
		t.Fatal("accepted a missing profiles file")
	}
}

func TestPromptOf(t *testing.T) {
	cases := map[string]string{
		`{"prompt":"hello"}`: "hello",
		`{"messages":[{"role":"user","content":"hi there"}]}`:        "hi there\n",
		`{"messages":[{"content":[{"type":"text","text":"part"}]}]}`: "part\n",
		`{}`:       "",
		`not json`: "",
	}
	for body, want := range cases {
		require.Equal(t, want, promptOf([]byte(body)), "body %s", body)
	}
}

func TestReserveHead_TakesTheGivenOrderDespiteLoad(t *testing.T) {
	proxy := prProxy(t)
	f := proxy.soleFacade()
	applySnapshot(proxy, schedulerwire.Priority{
		Nodes: []string{"busy-but-fast", "idle-but-slow"},
		Ranks: []schedulerwire.NodeRank{
			{ID: "busy-but-fast", Pending: 9, GPUPressure: 3},
			{ID: "idle-but-slow", Pending: 0, GPUPressure: 0, Rank: 1},
		},
	})
	candidates := candidatesFor("busy-but-fast", "idle-but-slow")

	got, held := proxy.reserveHead(f, candidates)
	require.Equal(t, "busy-but-fast", got[0].id, "the latency order must survive load comparison")
	require.True(t, held.held)
	require.Equal(t, 1, reservationCount(proxy, "busy-but-fast"))
	require.Equal(t, 0, reservationCount(proxy, "idle-but-slow"))
}
