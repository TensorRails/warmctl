package restore

import (
	"testing"

	"golang.org/x/sys/unix"
)

// Few prefetch readers are for disks: a network, FUSE or unknown file system
// keeps the many it needs.
func TestDiskFS(t *testing.T) {
	for magic, want := range map[int64]bool{
		unix.EXT4_SUPER_MAGIC: true, unix.XFS_SUPER_MAGIC: true, unix.OVERLAYFS_SUPER_MAGIC: true, zfsSuperMagic: true,
		unix.NFS_SUPER_MAGIC: false, fuseSuperMagic: false, unix.CEPH_SUPER_MAGIC: false, 0x0bd00bd0: false, // Lustre
	} {
		if got := diskFS(magic); got != want {
			t.Errorf("diskFS(%#x) = %t, want %t", magic, got, want)
		}
	}
}
