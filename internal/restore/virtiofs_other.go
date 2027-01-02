//go:build !linux

package restore

import "github.com/TensorRails/warmctl/v2/internal/manifest"

// directVirtiofs is false where restores do not run.
func directVirtiofs(string, []manifest.File) bool { return false }

// Mount is the kind and the source of path's file system; unknown here.
func Mount(string) (kind, source string) { return "", "" }
