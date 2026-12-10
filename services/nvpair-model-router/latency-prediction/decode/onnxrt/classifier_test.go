// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//go:build onnxrt

package onnxrt_test

import (
	"context"
	"os"
	"strings"
	"testing"

	"nvpair-latency-prediction/latency-prediction/decode"
	"nvpair-latency-prediction/latency-prediction/decode/onnxrt"
)

// exportDir holds the artifacts produced by the export sub-plan on this machine.
const (
	exportDir   = "/Users/admin/pair-gaia/out/export"
	testdataDir = "../testdata"
)

func requireExport(t *testing.T) (modelPath, vocabPath, libPath string) {
	t.Helper()
	modelPath = os.Getenv("DECODE_ONNX_MODEL")
	if modelPath == "" {
		modelPath = exportDir + "/decode_len.onnx"
	}
	libPath = os.Getenv("ONNXRUNTIME_LIB")
	if libPath == "" {
		libPath = os.Getenv("HOME") + "/.local/onnxruntime/lib/libonnxruntime.dylib"
	}
	vocabPath = testdataDir + "/vocab.txt"

	for _, path := range []string{modelPath, vocabPath, libPath} {
		if _, err := os.Stat(path); err != nil {
			t.Skipf("export artifacts unavailable: %v", err)
		}
	}
	return modelPath, vocabPath, libPath
}

func newTestClassifier(t *testing.T) *onnxrt.Classifier {
	t.Helper()
	modelPath, vocabPath, libPath := requireExport(t)
	classifier, err := onnxrt.NewClassifier(onnxrt.Config{
		ModelPath:      modelPath,
		VocabularyPath: vocabPath,
		LibraryPath:    libPath,
	})
	if err != nil {
		t.Fatalf("NewClassifier: %v", err)
	}
	return classifier
}

func TestClassifier_PredictsKnownBuckets(t *testing.T) {
	classifier := newTestClassifier(t)
	defer classifier.Close()

	// Reference buckets from the Python side for the same export.
	cases := []struct {
		prompt string
		bucket int
	}{
		{"", 0},
		{"你好，世界。这是一个中文测试。", 0},
	}
	for _, tc := range cases {
		got, err := classifier.PredictBucket(context.Background(), tc.prompt)
		if err != nil {
			t.Fatalf("PredictBucket(%q): %v", tc.prompt, err)
		}
		if got != tc.bucket {
			t.Fatalf("prompt %q: bucket %d, want %d", tc.prompt, got, tc.bucket)
		}
	}

	// A prompt long enough to be truncated must still predict; its exact bucket
	// is pinned by the parity test, not guessed here.
	if _, err := classifier.PredictBucket(context.Background(), strings.Repeat("word ", 4000)); err != nil {
		t.Fatalf("long prompt: %v", err)
	}
}

func TestClassifier_ReportsMissingLibrary(t *testing.T) {
	_, vocabPath, _ := requireExport(t)
	_, err := onnxrt.NewClassifier(onnxrt.Config{
		ModelPath:      exportDir + "/decode_len.onnx",
		VocabularyPath: vocabPath,
		LibraryPath:    "/nonexistent/libonnxruntime.dylib",
	})
	if err == nil {
		t.Fatal("NewClassifier accepted a missing library")
	}
	if !strings.Contains(strings.ToLower(err.Error()), "onnxruntime") {
		t.Fatalf("error does not name onnxruntime: %v", err)
	}
}

func TestClassifier_ReportsMissingModel(t *testing.T) {
	_, vocabPath, libPath := requireExport(t)
	_, err := onnxrt.NewClassifier(onnxrt.Config{
		ModelPath:      "/nonexistent/decode_len.onnx",
		VocabularyPath: vocabPath,
		LibraryPath:    libPath,
	})
	if err == nil {
		t.Fatal("NewClassifier accepted a missing model")
	}
	if !strings.Contains(err.Error(), "decode_len.onnx") {
		t.Fatalf("error does not name the model path: %v", err)
	}
}

func TestClassifier_ImplementsPredictor(t *testing.T) {
	var predictor decode.Predictor = newTestClassifier(t)
	defer predictor.(*onnxrt.Classifier).Close()

	if _, err := predictor.PredictBucket(context.Background(), "hello"); err != nil {
		t.Fatalf("PredictBucket through the interface: %v", err)
	}
}
