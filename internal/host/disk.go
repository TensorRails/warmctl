package host

import (
	"os"
	"path/filepath"

	"golang.org/x/sys/unix"
)

// Disk is the space an unprivileged writer has left on the file system of
// dir, and its size. A directory that is not there yet counts as its nearest
// parent that is.
func Disk(dir string) (free, total int64, err error) {
	for {
		if _, err := os.Stat(dir); err == nil || dir == filepath.Dir(dir) {
			break
		}
		dir = filepath.Dir(dir)
	}
	var st unix.Statfs_t
	if err := unix.Statfs(dir, &st); err != nil {
		return 0, 0, err
	}
	size := int64(st.Bsize) //nolint:unconvert // field types differ by OS
	return int64(st.Bavail) * size, int64(st.Blocks) * size, nil
}
