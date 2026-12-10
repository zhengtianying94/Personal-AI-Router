// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Package placement orders candidate nodes by expected finish time.
//
// It is pure arithmetic over three inputs: a per-node profile (how slow that
// node decodes, how long its weights take to load), a ledger of the decodes
// this proxy has already dispatched, and the request's predicted output length.
// The formula is the one the design fixes:
//
//	finish_n = avail_n + loading_n + prefill_n + decode_n
//
// Callers own the clock: every duration is computed against the time they pass
// in, so tests are deterministic and the request path never reads wall time
// twice.
package placement

import (
	"errors"
	"fmt"
	"sort"
	"sync"
	"time"
)

// ErrNoUsableCandidate reports that no candidate had a profile, so no finish
// time could be estimated for any of them.
var ErrNoUsableCandidate = errors.New("placement: no candidate has a decoding profile")

// Profile describes one node's speed for the model in question.
type Profile struct {
	// TPOT is the time to produce one output token.
	TPOT time.Duration
	// Loading is how long the weights take to become resident, zero when warm.
	Loading time.Duration
	// Prefill is the prefill time predicted for this request's own input. Zero
	// is valid when the caller does not model prefill.
	Prefill time.Duration
}

// Ledger tracks decodes this proxy has dispatched and not yet finished, so a
// node's queue depth can be read as time rather than as a task count.
type Ledger struct {
	mu      sync.Mutex
	clock   func() time.Time
	next    uint64
	entries map[string]map[uint64]entry
}

type entry struct {
	startedAt time.Time
	decode    time.Duration
}

// NewLedger returns an empty ledger that stamps entries with clock.
func NewLedger(clock func() time.Time) *Ledger {
	if clock == nil {
		clock = time.Now
	}
	return &Ledger{clock: clock, entries: make(map[string]map[uint64]entry)}
}

// Start records a decode of the given duration beginning now and returns the
// handle Finish needs.
func (l *Ledger) Start(node string, decode time.Duration) uint64 {
	if l == nil || node == "" || decode < 0 {
		return 0
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	l.next++
	id := l.next
	if l.entries[node] == nil {
		l.entries[node] = make(map[uint64]entry)
	}
	l.entries[node][id] = entry{startedAt: l.clock(), decode: decode}
	return id
}

// Finish drops a previously started decode. Finishing an unknown handle is a
// no-op so a failure path can call it unconditionally.
func (l *Ledger) Finish(node string, id uint64) {
	if l == nil || id == 0 {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	byNode, ok := l.entries[node]
	if !ok {
		return
	}
	delete(byNode, id)
	if len(byNode) == 0 {
		delete(l.entries, node)
	}
}

// Available is how much work is already queued ahead of a new request on node,
// measured in time. A decode that has already run longer than predicted
// contributes nothing rather than a negative delay.
func (l *Ledger) Available(node string, now time.Time) time.Duration {
	if l == nil {
		return 0
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	var total time.Duration
	for _, e := range l.entries[node] {
		elapsed := now.Sub(e.startedAt)
		if remaining := e.decode - elapsed; remaining > 0 {
			total += remaining
		}
	}
	return total
}

// Selector ranks candidates for one request.
type Selector struct {
	profiles map[string]Profile
	ledger   *Ledger
}

// Estimate is one candidate's predicted finish time.
type Estimate struct {
	Node   string
	Finish time.Duration
}

// NewSelector ranks candidates using profiles. Nodes absent from profiles are
// never selected: their finish time is unknown, and treating an unknown node as
// instantaneous would send work to whichever node happens to be unconfigured.
func NewSelector(profiles map[string]Profile, ledger *Ledger) *Selector {
	copied := make(map[string]Profile, len(profiles))
	for node, profile := range profiles {
		copied[node] = profile
	}
	if ledger == nil {
		ledger = NewLedger(nil)
	}
	return &Selector{profiles: copied, ledger: ledger}
}

// Order returns the usable candidates, soonest finish time first, along with the
// finish time it predicted for each. Candidates without a profile are dropped.
func (s *Selector) Order(candidates []string, decodeTokens float64, now time.Time) ([]string, error) {
	estimates, err := s.Estimates(candidates, decodeTokens, now)
	if err != nil {
		return nil, err
	}
	order := make([]string, len(estimates))
	for i, e := range estimates {
		order[i] = e.Node
	}
	return order, nil
}

// Profile returns the profile registered for node, and whether there is one.
func (s *Selector) Profile(node string) Profile {
	if s == nil {
		return Profile{}
	}
	profile, ok := s.profiles[node]
	if !ok {
		return Profile{}
	}
	return profile
}

// Estimates returns the same order as Order together with the predicted finish
// time of each candidate, which the caller records to reserve capacity.
func (s *Selector) Estimates(candidates []string, decodeTokens float64, now time.Time) ([]Estimate, error) {
	if decodeTokens < 0 {
		return nil, fmt.Errorf("placement: negative token count %v", decodeTokens)
	}

	ranked := make([]Estimate, 0, len(candidates))
	for _, node := range candidates {
		profile, ok := s.profiles[node]
		if !ok {
			continue
		}
		finish := s.ledger.Available(node, now) +
			profile.Loading +
			profile.Prefill +
			time.Duration(float64(profile.TPOT)*decodeTokens)
		ranked = append(ranked, Estimate{Node: node, Finish: finish})
	}
	if len(ranked) == 0 {
		return nil, ErrNoUsableCandidate
	}

	sort.SliceStable(ranked, func(i, j int) bool {
		if ranked[i].Finish != ranked[j].Finish {
			return ranked[i].Finish < ranked[j].Finish
		}
		return ranked[i].Node < ranked[j].Node
	})
	return ranked, nil
}
