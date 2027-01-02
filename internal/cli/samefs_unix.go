//go:build unix

package cli

import (
	"errors"
	"path/filepath"

	"golang.org/x/sys/unix"
)

// sameFS reports whether paths a and b live on the same mounted file system,
// walking up to the nearest existing ancestor when either does not exist yet.
func sameFS(a, b string) bool {
	da, okA := deviceID(a)
	db, okB := deviceID(b)
	if !okA || !okB {
		return true
	}
	return da == db
}

func deviceID(p string) (uint64, bool) {
	p, err := filepath.Abs(p)
	if err != nil {
		return 0, false
	}
	for {
		var st unix.Stat_t
		err := unix.Stat(p, &st)
		if err == nil {
			return uint64(st.Dev), true //nolint:unconvert // field type differs by OS
		}
		if !errors.Is(err, unix.ENOENT) && !errors.Is(err, unix.ENOTDIR) {
			return 0, false
		}
		parent := filepath.Dir(p)
		if parent == p {
			return 0, false
		}
		p = parent
	}
}
