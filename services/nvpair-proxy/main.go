// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"log"
	"log/slog"
	"os"
	"os/signal"
	"syscall"

	"nvpair-shared/applog"
	"nvpair-shared/clustertrust"
	"nvpair-shared/engines"
)

func main() {
	ipcPath := flag.String("ipc", "", "IPC endpoint: Unix domain socket path or Windows named pipe (default: stdin/stdout)")
	clusterDir := flag.String("cluster-dir", "", "cluster trust directory (node.crt/key + trusted pins); enables the LAN mTLS inference ingress when this node is clustered")
	latencyProfiles := flag.String("latency-profiles", "", "JSON file of per-node decode profiles; enables finish-time routing (needs an -tags onnxrt build)")
	latencyModel := flag.String("latency-model", "", "path to the exported decode_len.onnx used for finish-time routing")
	latencyVocab := flag.String("latency-vocab", "", "path to the vocab.txt the decode model was exported with")
	latencyLib := flag.String("latency-lib", "", "path to the ONNX Runtime shared library")
	showVersion := flag.Bool("version", false, "print version and exit")
	resolveLevel := applog.RegisterFlag(nil, slog.LevelInfo)
	flag.Parse()

	if *showVersion {
		fmt.Println(Version)
		os.Exit(0)
	}

	// The process starts with no engine facade and no listener. Which engines
	// it fronts, on which ports, and with which alias addresses all arrive over
	// facade/enable, because the broker computes a different port plan per
	// engine and a flag cannot express more than one of them.
	//
	// The log component is therefore the process, not an engine: there is no
	// profile to name here. Facade-scoped records carry an engine field so a
	// line is still attributable once several facades share this sink.
	applog.Init(engines.ProxyComponent, resolveLevel())

	var transport io.ReadWriteCloser
	if *ipcPath != "" {
		conn, err := dialIPC(*ipcPath)
		if err != nil {
			log.Fatalf("failed to connect to IPC endpoint %q: %v", *ipcPath, err)
		}
		transport = conn
		log.Printf("using IPC transport: %s", *ipcPath)
	} else {
		transport = newStdioTransport()
		log.Print("using stdio transport")
	}
	defer transport.Close()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
	go func() {
		select {
		case sig := <-sigCh:
			log.Printf("received %s, shutting down", sig)
			cancel()
		case <-ctx.Done():
		}
	}()

	codec := NewCodec(transport)
	proxy := NewProxy(codec)
	// Finish-time routing is opt-in. Each of the three model paths and the
	// profiles file has to be supplied; when any is missing the proxy logs why and
	// keeps the scheduler-priority ordering, so a misconfiguration degrades rather
	// than fails the data plane.
	if *latencyProfiles != "" {
		centers, centersErr := latencyCentersFor(*latencyModel)
		switch {
		case centersErr != nil:
			slog.Warn("latency routing disabled: cannot read bucket centers",
				"model", *latencyModel, "err", centersErr)
		case *latencyVocab == "" || *latencyLib == "":
			slog.Warn("latency routing disabled: --latency-vocab and --latency-lib are required",
				"vocab", *latencyVocab, "lib", *latencyLib)
		default:
			router, err := newLatencyRouterFromConfig(*latencyModel, *latencyVocab,
				*latencyLib, *latencyProfiles, centers)
			if err != nil {
				slog.Warn("latency routing disabled", "err", err)
				break
			}
			proxy.SetLatencyRouter(router)
			slog.Info("finish-time routing enabled", "profiles", *latencyProfiles,
				"buckets", len(centers))
		}
	}
	// Open a live view of this node's cluster mTLS trust fabric. While unclustered
	// the proxy serves only the loopback plaintext personality; once this node is
	// a member the same listener also serves the pin-gated LAN mTLS ingress, and
	// peers become routable candidates. The proxy needs no restart to notice
	// either transition — it re-derives membership per request and on a watch.
	//
	// Membership is gated on an active admission or a pin, never on keypair
	// presence: a left/removed node keeps its keypair by design, and would
	// otherwise keep logging cluster_ingress with no cluster peers to serve.
	proxy.mesh = clustertrust.Open(*clusterDir)

	go proxy.mesh.Watch(ctx, func(clustered bool) {
		slog.Info("cluster inference ingress switched personality", "cluster_ingress", clustered)
		proxy.dropUnpinnedPeerTransports()
	})

	if err := proxy.Run(ctx); err != nil && ctx.Err() == nil {
		log.Fatalf("proxy error: %v", err)
	}
	log.Print("shutdown complete")
}
