//go:build !linux

package oci

import "os"

func flushRange(*os.File, int64, int64) {}

func isNetworkFS(string) bool { return false }

func useDirectIO(string) bool { return false }

func openDirect(string) *os.File { return nil }

func mayStayDirty() int64 { return 0 }
