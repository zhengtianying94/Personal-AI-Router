// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package decode

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sync"
	"time"

	"nvpair-latency-prediction/latency-prediction/waiting"
)

// StaleGrace is how long a running decode outlives its own prediction before the
// record is considered abandoned. Predictions can under-estimate a long
// generation, so the record must not be cleared the moment the estimate expires.
const StaleGrace = 5 * time.Minute

// Predictor turns a prompt into a length bucket. The ONNX adapter implements it.
type Predictor interface {
	PredictBucket(ctx context.Context, prompt string) (int, error)
}

// RateTable supplies the per-token decode time of a node.
type RateTable interface {
	TPOT(ctx context.Context, hostUUID string) (time.Duration, error)
}

// Config wires a Provider to one exported model.
type Config struct {
	Centers []int         // bucket index -> predicted token count
	TTL     time.Duration // how long an unstarted prediction stays usable
	Clock   func() time.Time
}

// Provider stores one prediction per (workload, node) and answers the waiting
// contract from it.
type Provider struct {
	predictor Predictor
	rates     RateTable
	centers   []int
	ttl       time.Duration
	clock     func() time.Time

	mu      sync.RWMutex
	records map[recordKey]record
	// epoch invalidates a prediction that was computed before its task finished,
	// so a slow store cannot resurrect a completed task.
	epoch   map[waiting.TaskKey]uint64
	nextSeq uint64
}

type recordKey struct {
	task waiting.TaskKey
	host string
}

type record struct {
	expectedTokens float64
	tpot           time.Duration
	startedAt      time.Time
	storedAt       time.Time
	// seq identifies this write, so a move or mutation can detect that the
	// record it read is no longer the current one.
	seq uint64
}

var _ waiting.DecodeProvider = (*Provider)(nil)
var _ waiting.HistoryProvider = (*Provider)(nil)

// NewProvider validates the configuration and returns an empty provider.
func NewProvider(predictor Predictor, rates RateTable, cfg Config) (*Provider, error) {
	if predictor == nil || rates == nil {
		return nil, errors.New("predictor and rate table are required")
	}
	if len(cfg.Centers) == 0 {
		return nil, errors.New("at least one bucket center is required")
	}
	if cfg.TTL <= 0 {
		return nil, errors.New("positive TTL required")
	}
	centers := append([]int(nil), cfg.Centers...)
	clock := cfg.Clock
	if clock == nil {
		clock = time.Now
	}
	return &Provider{
		predictor: predictor,
		rates:     rates,
		centers:   centers,
		ttl:       cfg.TTL,
		clock:     clock,
		records:   make(map[recordKey]record),
		epoch:     make(map[waiting.TaskKey]uint64),
	}, nil
}

// PredictTokens runs the model once for a prompt and maps the bucket to a token
// count. One request predicts once and stores the result on every candidate.
func (p *Provider) PredictTokens(ctx context.Context, prompt string) (float64, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	bucket, err := p.predictor.PredictBucket(ctx, prompt)
	if err != nil {
		return 0, fmt.Errorf("predict decode bucket: %w", err)
	}
	if bucket < 0 || bucket >= len(p.centers) {
		return 0, fmt.Errorf("%w: bucket %d outside the %d configured centers",
			waiting.ErrWaitingUnavailable, bucket, len(p.centers))
	}
	return float64(p.centers[bucket]), nil
}

// StoreTokens records a known token count for one node, using that node's rate.
func (p *Provider) StoreTokens(ctx context.Context, key waiting.TaskKey, hostUUID string, tokens float64) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if tokens <= 0 || math.IsNaN(tokens) || math.IsInf(tokens, 0) {
		return fmt.Errorf("%w: non-positive token count %v", waiting.ErrWaitingUnavailable, tokens)
	}

	// Read the epoch before the rate lookup: if the task finishes while we are
	// waiting, the write below must not resurrect it.
	p.mu.RLock()
	epoch := p.epoch[key]
	p.mu.RUnlock()

	tpot, err := p.rates.TPOT(ctx, hostUUID)
	if err != nil {
		return fmt.Errorf("%w: rate for host %q: %w", waiting.ErrWaitingUnavailable, hostUUID, err)
	}
	if tpot <= 0 {
		return fmt.Errorf("%w: non-positive tpot for host %q", waiting.ErrWaitingUnavailable, hostUUID)
	}
	if err := ctx.Err(); err != nil {
		return err
	}

	now := p.clock()
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.epoch[key] != epoch {
		return fmt.Errorf("%w: task %+v completed while its prediction was being stored",
			waiting.ErrWaitingUnavailable, key)
	}
	p.nextSeq++
	p.records[recordKey{task: key, host: hostUUID}] = record{
		expectedTokens: tokens,
		tpot:           tpot,
		storedAt:       now,
		seq:            p.nextSeq,
	}
	return nil
}

// EstimateAndStoreDecode predicts and stores in one call. Callers routing to
// several candidate nodes should call PredictTokens once and StoreTokens per
// node instead, so the model runs once per request.
func (p *Provider) EstimateAndStoreDecode(ctx context.Context, key waiting.TaskKey, hostUUID, prompt string) (float64, error) {
	tokens, err := p.PredictTokens(ctx, prompt)
	if err != nil {
		return 0, err
	}
	if err := p.StoreTokens(ctx, key, hostUUID, tokens); err != nil {
		return 0, err
	}
	return tokens, nil
}

// RecordStart marks the moment the request began decoding on hostUUID.
func (p *Provider) RecordStart(ctx context.Context, key waiting.TaskKey, hostUUID string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	rk := recordKey{task: key, host: hostUUID}
	entry, ok := p.records[rk]
	if !ok {
		return fmt.Errorf("%w: no prediction for %+v on %q", waiting.ErrWaitingUnavailable, key, hostUUID)
	}
	entry.startedAt = p.clock()
	p.records[rk] = entry
	return nil
}

// Complete forgets every stored prediction for the workload and invalidates any
// prediction still being computed for it.
func (p *Provider) Complete(key waiting.TaskKey) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.epoch[key]++
	for rk := range p.records {
		if rk.task == key {
			delete(p.records, rk)
		}
	}
}

// Failover moves a stored prediction to another node, keeping the predicted
// length but re-deriving the duration from the new node's rate and restarting
// the decode clock. It fails when the source record changed underneath it, so a
// concurrent move or refresh cannot be silently overwritten.
func (p *Provider) Failover(ctx context.Context, key waiting.TaskKey, fromHost, toHost string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	fromKey := recordKey{task: key, host: fromHost}
	p.mu.RLock()
	source, ok := p.records[fromKey]
	p.mu.RUnlock()
	if !ok {
		return fmt.Errorf("%w: no prediction to move from %q", waiting.ErrWaitingUnavailable, fromHost)
	}

	tpot, err := p.rates.TPOT(ctx, toHost)
	if err != nil {
		return fmt.Errorf("%w: rate for host %q: %w", waiting.ErrWaitingUnavailable, toHost, err)
	}
	if tpot <= 0 {
		return fmt.Errorf("%w: non-positive tpot for host %q", waiting.ErrWaitingUnavailable, toHost)
	}
	if err := ctx.Err(); err != nil {
		return err
	}

	now := p.clock()
	p.mu.Lock()
	defer p.mu.Unlock()

	current, ok := p.records[fromKey]
	if !ok || current.seq != source.seq {
		return fmt.Errorf("%w: prediction for %+v on %q changed during failover",
			waiting.ErrWaitingUnavailable, key, fromHost)
	}
	toKey := recordKey{task: key, host: toHost}
	if _, exists := p.records[toKey]; exists {
		return fmt.Errorf("%w: prediction for %+v already exists on %q",
			waiting.ErrWaitingUnavailable, key, toHost)
	}

	p.nextSeq++
	delete(p.records, fromKey)
	p.records[toKey] = record{
		expectedTokens: current.expectedTokens,
		tpot:           tpot,
		startedAt:      now,
		storedAt:       now,
		seq:            p.nextSeq,
	}
	return nil
}

// EvictStale drops abandoned records and reports how many went. An unstarted
// prediction expires after the TTL; a running one is kept until its own
// predicted end plus StaleGrace, because under-estimating a long generation must
// not make a busy node look unavailable.
func (p *Provider) EvictStale() int {
	now := p.clock()
	p.mu.Lock()
	defer p.mu.Unlock()
	evicted := 0
	for rk, entry := range p.records {
		var expiresAt time.Time
		if entry.startedAt.IsZero() {
			expiresAt = entry.storedAt.Add(p.ttl)
		} else {
			expiresAt = entry.startedAt.Add(entry.fullDuration()).Add(StaleGrace)
		}
		if now.After(expiresAt) {
			delete(p.records, rk)
			evicted++
		}
	}
	return evicted
}

func (p *Provider) lookup(ctx context.Context, key waiting.TaskKey, hostUUID string) (record, error) {
	if err := ctx.Err(); err != nil {
		return record{}, err
	}
	p.mu.RLock()
	entry, ok := p.records[recordKey{task: key, host: hostUUID}]
	p.mu.RUnlock()
	if !ok {
		return record{}, fmt.Errorf("%w: no decode prediction for %+v on %q",
			waiting.ErrWaitingUnavailable, key, hostUUID)
	}
	return entry, nil
}

// fullDuration is the whole decode time at the stored rate, rounded like the
// waiting package rounds its own progress arithmetic.
func (r record) fullDuration() time.Duration {
	return time.Duration(math.Round(r.expectedTokens * float64(r.tpot)))
}

// LookupFullDecode returns the complete decode duration for the stored prediction.
func (p *Provider) LookupFullDecode(ctx context.Context, key waiting.TaskKey, hostUUID string) (time.Duration, error) {
	entry, err := p.lookup(ctx, key, hostUUID)
	if err != nil {
		return 0, err
	}
	return entry.fullDuration(), nil
}

// LookupDecodeProgressEstimate returns the expected token count and per-token time.
func (p *Provider) LookupDecodeProgressEstimate(ctx context.Context, key waiting.TaskKey, hostUUID string) (float64, time.Duration, error) {
	entry, err := p.lookup(ctx, key, hostUUID)
	if err != nil {
		return 0, 0, err
	}
	return entry.expectedTokens, entry.tpot, nil
}

// LookupHistoricalRemaining returns how much of the full decode is still ahead.
func (p *Provider) LookupHistoricalRemaining(ctx context.Context, key waiting.TaskKey, hostUUID string) (time.Duration, error) {
	entry, err := p.lookup(ctx, key, hostUUID)
	if err != nil {
		return 0, err
	}
	if entry.startedAt.IsZero() {
		return entry.fullDuration(), nil
	}
	remaining := entry.fullDuration() - p.clock().Sub(entry.startedAt)
	if remaining < 0 {
		return 0, nil
	}
	return remaining, nil
}
