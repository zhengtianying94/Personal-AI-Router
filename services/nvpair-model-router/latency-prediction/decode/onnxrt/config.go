// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package onnxrt

// Config locates everything the classifier needs. Every path is explicit: a
// missing library must surface as a configuration error naming the path, not as
// a lookup that silently finds nothing.
type Config struct {
	ModelPath      string // exported decode_len.onnx
	VocabularyPath string // the vocab.txt the model was exported with
	LibraryPath    string // libonnxruntime shared library
}
