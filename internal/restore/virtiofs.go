package restore

import (
	"fmt"
	"strings"

	"github.com/TensorRails/warmctl/v2/internal/manifest"
)

// virtiofsMount is whether mountinfo, the text of /proc/self/mountinfo, says
// that device major:minor is a virtiofs share. Its statfs type is FUSE's. The
// device finds it behind symlinks and bind mounts, in a container too.
func virtiofsMount(mountinfo string, major, minor uint32) bool {
	dev := fmt.Sprintf("%d:%d", major, minor)
	for line := range strings.Lines(mountinfo) {
		mount, source, ok := strings.Cut(line, " - ")
		if !ok {
			continue
		}
		f, s := strings.Fields(mount), strings.Fields(source)
		if len(f) > 2 && f[2] == dev && len(s) > 0 {
			return s[0] == "virtiofs"
		}
	}
	return false
}

// largest is the biggest of files.
func largest(files []manifest.File) manifest.File {
	var out manifest.File
	for _, f := range files {
		if f.Size > out.Size {
			out = f
		}
	}
	return out
}
