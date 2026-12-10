// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"nvpair-latency-prediction/latency-prediction/decode"
	"nvpair-latency-prediction/latency-prediction/placement"
)

// latencyRouter reorders one request's candidates by expected finish time. A nil
// router means the feature is off and the proxy's existing order stands.
type latencyRouter struct {
	predictor decode.Predictor
	centers   []int
	selector  *placement.Selector
	ledger    *placement.Ledger
	clock     func() time.Time
}

// latencyProfileJSON is the on-disk shape of one node's entry in
// --latency-profiles.
type latencyProfileJSON struct {
	TPOTMs    float64 `json:"tpot_ms"`
	LoadingMs float64 `json:"loading_ms"`
	PrefillMs float64 `json:"prefill_ms"`
}

// newLatencyRouter wires a predictor to the exported bucket centers and the
// per-node profiles. Centers come from the model metadata: the predictor returns
// a bucket index, and the center is the token count to feed placement.
func newLatencyRouter(predictor decode.Predictor, centers []int,
	profiles map[string]placement.Profile) (*latencyRouter, error) {
	if predictor == nil {
		return nil, errors.New("latency routing needs a decode predictor")
	}
	if len(centers) == 0 {
		return nil, errors.New("latency routing needs the exported bucket centers")
	}
	if len(profiles) == 0 {
		return nil, errors.New("latency routing needs at least one node profile")
	}
	ledger := placement.NewLedger(nil)
	return &latencyRouter{
		predictor: predictor,
		centers:   append([]int(nil), centers...),
		selector:  placement.NewSelector(profiles, ledger),
		ledger:    ledger,
		clock:     time.Now,
	}, nil
}

// loadLatencyProfiles reads {"<nodeId>": {"tpot_ms": 5.5, "loading_ms": 0}}.
func loadLatencyProfiles(path string) (map[string]placement.Profile, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read latency profiles: %w", err)
	}
	var raw map[string]latencyProfileJSON
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("parse latency profiles: %w", err)
	}
	profiles := make(map[string]placement.Profile, len(raw))
	for node, entry := range raw {
		if entry.TPOTMs <= 0 {
			return nil, fmt.Errorf("latency profile for %q needs a positive tpot_ms", node)
		}
		profiles[node] = placement.Profile{
			TPOT:    time.Duration(entry.TPOTMs * float64(time.Millisecond)),
			Loading: time.Duration(entry.LoadingMs * float64(time.Millisecond)),
			Prefill: time.Duration(entry.PrefillMs * float64(time.Millisecond)),
		}
	}
	if len(profiles) == 0 {
		return nil, errors.New("latency profiles file is empty")
	}
	return profiles, nil
}

// latencyDecision is the outcome of one latency-routed request.
type latencyDecision struct {
	candidates []candidate
	node       string
	ledgerID   uint64
	changed    bool
}

// decide predicts the request's decode length, reorders the candidates, and
// records the head candidate as busy for the predicted duration. The caller
// finishes that record when the request ends.
func (lr *latencyRouter) decide(ctx context.Context, candidates []candidate, prompt string) latencyDecision {
	decision := latencyDecision{candidates: candidates}
	if lr == nil || len(candidates) < 2 || prompt == "" {
		return decision
	}
	bucket, err := lr.predictor.PredictBucket(ctx, prompt)
	if err != nil || bucket < 0 || bucket >= len(lr.centers) {
		return decision
	}
	tokens := float64(lr.centers[bucket])
	reordered, changed := lr.reorderWithTokens(candidates, tokens)
	decision.candidates = reordered
	decision.changed = changed
	if changed && len(reordered) > 0 {
		decision.node = reordered[0].id
		decision.ledgerID = lr.start(decision.node, tokens)
	}
	return decision
}

// reserveHead claims capacity on head without re-picking by load.
//
// reserveCandidate chooses the least-loaded node, which would discard a latency
// ordering that deliberately put a busier-but-faster node first. When latency
// routing has already decided, the head is the choice; this only keeps the burst
// accounting (and the generation that makes release safe) intact.
func (p *Proxy) reserveHead(f *facade, candidates []candidate) ([]candidate, reservation) {
	if len(candidates) == 0 {
		return candidates, reservation{}
	}
	if selectedID := f.SelectedID(); selectedID != "" {
		for _, cand := range candidates {
			if cand.id == selectedID {
				return candidates, reservation{}
			}
		}
	}

	p.priorityMu.Lock()
	defer p.priorityMu.Unlock()
	if p.priorityReservations == nil {
		p.priorityReservations = make(map[string]int)
	}
	head := candidates[0]
	p.priorityReservations[head.id]++
	return candidates, reservation{
		nodeID:     head.id,
		generation: p.appliedPriorityGeneration,
		held:       true,
	}
}

// SetLatencyRouter installs the optional finish-time router. It must be called
// before any facade serves; a nil router disables the feature.
func (p *Proxy) SetLatencyRouter(router *latencyRouter) {
	p.latency = router
}

// latencyCentersFor reads the bucket centers from the metadata exported beside
// the model, and validates that the metadata matches what this proxy implements.
func latencyCentersFor(modelPath string) ([]int, error) {
	if modelPath == "" {
		return nil, errors.New("--latency-model is required")
	}
	meta, err := decode.LoadMetadata(filepath.Join(filepath.Dir(modelPath), "metadata.json"))
	if err != nil {
		return nil, err
	}
	if err := meta.Validate(); err != nil {
		return nil, err
	}
	return meta.Centers, nil
}

// latencyPredictorFactory builds a decode predictor for the given model
// artifacts. It is only non-nil in a build that includes the ONNX adapter, so a
// plain build reports that latency routing is unavailable instead of failing.
var latencyPredictorFactory func(modelPath, vocabPath, libraryPath string, buckets int) (decode.Predictor, error)

// newLatencyRouterFromConfig wires the three model paths and a profiles file.
func newLatencyRouterFromConfig(modelPath, vocabPath, libraryPath, profilesPath string,
	centers []int) (*latencyRouter, error) {
	if latencyPredictorFactory == nil {
		return nil, errors.New("this build has no ONNX decode predictor; rebuild with -tags onnxrt")
	}
	profiles, err := loadLatencyProfiles(profilesPath)
	if err != nil {
		return nil, err
	}
	predictor, err := latencyPredictorFactory(modelPath, vocabPath, libraryPath, len(centers))
	if err != nil {
		return nil, err
	}
	return newLatencyRouter(predictor, centers, profiles)
}

// reorder predicts the request's decode length and moves the candidates it can
// rank to the front, in predicted finish order. Candidates without a profile
// keep their existing relative order behind the ranked ones, so the proxy's
// failover can still walk every node.
func (lr *latencyRouter) reorder(ctx context.Context, candidates []candidate, prompt string) ([]candidate, bool) {
	if lr == nil || len(candidates) < 2 || prompt == "" {
		return candidates, false
	}
	bucket, err := lr.predictor.PredictBucket(ctx, prompt)
	if err != nil {
		return candidates, false
	}
	if bucket < 0 || bucket >= len(lr.centers) {
		return candidates, false
	}
	return lr.reorderWithTokens(candidates, float64(lr.centers[bucket]))
}

// reorderWithTokens applies a known token count. Split out so tests can drive
// the ranking without a model.
func (lr *latencyRouter) reorderWithTokens(candidates []candidate, decodeTokens float64) ([]candidate, bool) {
	if lr == nil || len(candidates) < 2 {
		return candidates, false
	}
	ids := make([]string, len(candidates))
	for i, cand := range candidates {
		ids[i] = cand.id
	}
	order, err := lr.selector.Order(ids, decodeTokens, lr.clock())
	if err != nil {
		return candidates, false
	}

	byID := make(map[string]candidate, len(candidates))
	for _, cand := range candidates {
		byID[cand.id] = cand
	}
	out := make([]candidate, 0, len(candidates))
	seen := make(map[string]bool, len(candidates))
	for _, id := range order {
		if cand, ok := byID[id]; ok && !seen[id] {
			out = append(out, cand)
			seen[id] = true
		}
	}
	for _, cand := range candidates {
		if !seen[cand.id] {
			out = append(out, cand)
		}
	}

	changed := false
	for i := range out {
		if out[i].id != candidates[i].id {
			changed = true
			break
		}
	}
	return out, changed
}

// start records that a decode of decodeTokens began on node now, so a later
// request sees that node as busy for the predicted duration.
func (lr *latencyRouter) start(node string, decodeTokens float64) uint64 {
	if lr == nil || node == "" || decodeTokens <= 0 {
		return 0
	}
	profile := lr.profileOf(node)
	if profile.TPOT <= 0 {
		return 0
	}
	return lr.ledger.Start(node, time.Duration(float64(profile.TPOT)*decodeTokens))
}

// finish drops a recorded decode once its request ends.
func (lr *latencyRouter) finish(node string, id uint64) {
	if lr == nil || id == 0 {
		return
	}
	lr.ledger.Finish(node, id)
}

func (lr *latencyRouter) profileOf(node string) placement.Profile {
	return lr.selector.Profile(node)
}

// promptOf extracts the text a request will be decoded from, so the predictor
// sees roughly what the engine will. It understands the two shapes the proxies
// forward: a chat "messages" array and a bare "prompt" string.
//
// It returns "" when the body has neither, and callers then skip latency
// routing for that request rather than predicting from nothing.
func promptOf(body []byte) string {
	if len(body) == 0 {
		return ""
	}
	var payload struct {
		Prompt   string `json:"prompt"`
		Messages []struct {
			Content json.RawMessage `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(body, &payload); err != nil {
		return ""
	}
	if payload.Prompt != "" {
		return payload.Prompt
	}
	var builder []byte
	for _, message := range payload.Messages {
		builder = append(builder, contentText(message.Content)...)
		builder = append(builder, '\n')
	}
	return string(builder)
}

// contentText accepts both content shapes: a plain string, or an array of parts
// with a "text" field.
func contentText(raw json.RawMessage) []byte {
	if len(raw) == 0 {
		return nil
	}
	var text string
	if err := json.Unmarshal(raw, &text); err == nil {
		return []byte(text)
	}
	var parts []struct {
		Text string `json:"text"`
	}
	if err := json.Unmarshal(raw, &parts); err != nil {
		return nil
	}
	var out []byte
	for _, part := range parts {
		out = append(out, part.Text...)
	}
	return out
}
