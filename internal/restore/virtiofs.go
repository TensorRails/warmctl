package restore

import (
	"fmt"
	"strings"

	"github.com/TensorRails/warmctl/v2/internal/manifest"
)

// virtiofsMount is whether mountinfo says that device major:minor is a
// virtiofs share. Its statfs type is FUSE's.
func virtiofsMount(mountinfo string, major, minor uint32) bool {
	kind, _ := mountOf(mountinfo, major, minor)
	return kind == "virtiofs"
}

// mountOf is the file system that mountinfo, the text of
// /proc/self/mountinfo, has on device major:minor, and its source: a share's
// name. The device finds it behind symlinks and bind mounts, in a container
// too.
func mountOf(mountinfo string, major, minor uint32) (kind, source string) {
	dev := fmt.Sprintf("%d:%d", major, minor)
	for line := range strings.Lines(mountinfo) {
		mount, fs, ok := strings.Cut(line, " - ")
		if !ok {
			continue
		}
		f, s := strings.Fields(mount), strings.Fields(fs)
		if len(f) > 2 && f[2] == dev && len(s) > 1 {
			return s[0], s[1]
		}
	}
	return "", ""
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
