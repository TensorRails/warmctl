//go:build !linux

package oci

import "os"

func flushRange(*os.File, int64, int64) {}

func isNetworkFS(string) bool { return false }
