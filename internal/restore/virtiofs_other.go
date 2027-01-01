//go:build !linux

package restore

import "github.com/TensorRails/warmctl/v2/internal/manifest"

// directVirtiofs is false where restores do not run.
func directVirtiofs(string, []manifest.File) bool { return false }
