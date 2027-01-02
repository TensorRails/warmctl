//go:build !unix

package store

import "os"

// syncFS has no way to flush a filesystem here.
func syncFS(string) error { return nil }

func flushFile(*os.File) {}
