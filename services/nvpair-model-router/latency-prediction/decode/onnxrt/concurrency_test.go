// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//go:build onnxrt

package onnxrt_test

import (
	"context"
	"errors"
	"strings"
	"sync"
	"testing"
)

// A pooled session must never serve two goroutines at once, so concurrent
// predictions have to agree with the single-threaded answer.
func TestClassifier_ConcurrentPredictionsAgree(t *testing.T) {
	classifier := newTestClassifier(t)
	defer classifier.Close()

	ctx := context.Background()
	prompts := []string{
		"",
		"你好，世界。这是一个中文测试。",
		strings.Repeat("word ", 600),
	}

	want := make([]int, len(prompts))
	for i, prompt := range prompts {
		bucket, err := classifier.PredictBucket(ctx, prompt)
		if err != nil {
			t.Fatalf("baseline PredictBucket(%q): %v", prompt, err)
		}
		want[i] = bucket
	}

	const goroutines = 8
	const rounds = 3
	var wg sync.WaitGroup
	errs := make(chan error, goroutines*rounds*len(prompts))
	for g := 0; g < goroutines; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for r := 0; r < rounds; r++ {
				for i, prompt := range prompts {
					got, err := classifier.PredictBucket(ctx, prompt)
					if err != nil {
						errs <- err
						return
					}
					if got != want[i] {
						errs <- errors.New("bucket disagreed under concurrency for a prompt")
						return
					}
				}
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatalf("concurrent prediction: %v", err)
	}
}

func TestClassifier_HonoursCancellation(t *testing.T) {
	classifier := newTestClassifier(t)
	defer classifier.Close()

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := classifier.PredictBucket(ctx, "hello"); !errors.Is(err, context.Canceled) {
		t.Fatalf("PredictBucket on a canceled context = %v, want context.Canceled", err)
	}
}

func TestClassifier_HandlesLongAndEmptyPrompts(t *testing.T) {
	classifier := newTestClassifier(t)
	defer classifier.Close()

	ctx := context.Background()
	cases := map[string]string{
		"empty":     "",
		"whitespace": "   \t\n ",
		"truncated": strings.Repeat("word ", 5000),
	}
	for name, prompt := range cases {
		bucket, err := classifier.PredictBucket(ctx, prompt)
		if err != nil {
			t.Fatalf("%s prompt: %v", name, err)
		}
		if bucket < 0 || bucket >= 5 {
			t.Fatalf("%s prompt: bucket %d out of range", name, bucket)
		}
	}
}

func TestClassifier_CloseIsIdempotent(t *testing.T) {
	classifier := newTestClassifier(t)
	if err := classifier.Close(); err != nil {
		t.Fatalf("first Close: %v", err)
	}
	if err := classifier.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
}