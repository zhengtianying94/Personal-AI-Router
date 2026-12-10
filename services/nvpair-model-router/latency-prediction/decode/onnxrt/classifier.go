// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//go:build onnxrt

package onnxrt

import (
	"context"
	"fmt"
	"os"
	"sync"

	ort "github.com/yalue/onnxruntime_go"

	"nvpair-latency-prediction/latency-prediction/decode"
)

// tensor names must match the exported graph.
const (
	inputIDsName  = "input_ids"
	attentionName = "attention_mask"
	logitsName    = "logits"
)

// nBuckets mirrors the exported 5-bucket head. decode.Metadata.Validate is what
// rejects an export whose bucket count disagrees with the metadata.
const nBuckets = 5

// environment is process-global in ONNX Runtime, so it is initialised once and
// never torn down while any classifier could still run.
var (
	environmentOnce sync.Once
	environmentErr  error
)

// Classifier tokenises a prompt and runs the exported model to pick a length
// bucket. It implements decode.Predictor.
type Classifier struct {
	modelPath string
	tokenizer *decode.Tokenizer
}

var _ decode.Predictor = (*Classifier)(nil)

// NewClassifier validates the paths, initialises ONNX Runtime and loads the
// vocabulary. Every path is required and checked, so a misconfiguration fails
// here rather than at the first request.
func NewClassifier(cfg Config) (*Classifier, error) {
	if cfg.ModelPath == "" || cfg.VocabularyPath == "" || cfg.LibraryPath == "" {
		return nil, fmt.Errorf("onnxrt: model, vocabulary and library paths are all required (got %+v)", cfg)
	}
	if _, err := os.Stat(cfg.LibraryPath); err != nil {
		return nil, fmt.Errorf("onnxrt: onnxruntime library %q: %w", cfg.LibraryPath, err)
	}
	if _, err := os.Stat(cfg.ModelPath); err != nil {
		return nil, fmt.Errorf("onnxrt: model %q: %w", cfg.ModelPath, err)
	}

	tokenizer, err := decode.NewTokenizer(cfg.VocabularyPath)
	if err != nil {
		return nil, fmt.Errorf("onnxrt: vocabulary %q: %w", cfg.VocabularyPath, err)
	}

	environmentOnce.Do(func() {
		ort.SetSharedLibraryPath(cfg.LibraryPath)
		environmentErr = ort.InitializeEnvironment()
	})
	if environmentErr != nil {
		return nil, fmt.Errorf("onnxrt: initialise onnxruntime from %q: %w", cfg.LibraryPath, environmentErr)
	}

	return &Classifier{modelPath: cfg.ModelPath, tokenizer: tokenizer}, nil
}

// PredictBucket tokenises prompt, runs the model once and returns the most
// likely bucket index.
//
// Each call creates and destroys its own session: the binding's session value is
// not safe to share across concurrent calls, and a wrong answer here would
// mis-route a request. Replacing this with a session pool is a separate change,
// gated on the measured cost staying inside the decode latency budget.
func (c *Classifier) PredictBucket(ctx context.Context, prompt string) (int, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	ids, err := c.tokenizer.Encode(ctx, prompt)
	if err != nil {
		return 0, fmt.Errorf("encode prompt: %w", err)
	}

	ids64 := make([]int64, len(ids))
	mask64 := make([]int64, len(ids))
	for i, id := range ids {
		ids64[i] = int64(id)
		mask64[i] = 1
	}

	shape := ort.NewShape(1, int64(len(ids)))
	inputTensor, err := ort.NewTensor(shape, ids64)
	if err != nil {
		return 0, fmt.Errorf("input_ids tensor: %w", err)
	}
	defer inputTensor.Destroy()

	maskTensor, err := ort.NewTensor(shape, mask64)
	if err != nil {
		return 0, fmt.Errorf("attention_mask tensor: %w", err)
	}
	defer maskTensor.Destroy()

	outputTensor, err := ort.NewEmptyTensor[float32](ort.NewShape(1, nBuckets))
	if err != nil {
		return 0, fmt.Errorf("logits tensor: %w", err)
	}
	defer outputTensor.Destroy()

	session, err := ort.NewAdvancedSession(c.modelPath,
		[]string{inputIDsName, attentionName}, []string{logitsName},
		[]ort.Value{inputTensor, maskTensor}, []ort.Value{outputTensor}, nil)
	if err != nil {
		return 0, fmt.Errorf("create session for %q: %w", c.modelPath, err)
	}
	defer session.Destroy()

	if err := session.Run(); err != nil {
		return 0, fmt.Errorf("run model: %w", err)
	}

	logits := outputTensor.GetData()
	if len(logits) == 0 {
		return 0, fmt.Errorf("model returned no logits")
	}
	best := 0
	for i := 1; i < len(logits); i++ {
		if logits[i] > logits[best] {
			best = i
		}
	}
	return best, nil
}

// Close releases classifier state. The ONNX Runtime environment is process-wide
// and intentionally left initialised.
func (c *Classifier) Close() error { return nil }
