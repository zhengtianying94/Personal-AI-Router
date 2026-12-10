// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//go:build onnxrt

package main

import (
	"nvpair-latency-prediction/latency-prediction/decode"
	"nvpair-latency-prediction/latency-prediction/decode/onnxrt"
)

// This file is the only place the proxy depends on the ONNX adapter, and only in
// an -tags onnxrt build. A plain build leaves latencyPredictorFactory nil, so the
// feature reports itself unavailable instead of pulling cgo into every build.
func init() {
	latencyPredictorFactory = func(modelPath, vocabPath, libraryPath string, buckets int) (decode.Predictor, error) {
		return onnxrt.NewClassifier(onnxrt.Config{
			ModelPath:      modelPath,
			VocabularyPath: vocabPath,
			LibraryPath:    libraryPath,
			NBuckets:       buckets,
		})
	}
}
