package restore

import "golang.org/x/sys/unix"

// fuseSuperMagic is a FUSE file system's statfs type.
const fuseSuperMagic = 0x65735546

// zfsSuperMagic is ZFS's.
const zfsSuperMagic = 0x2fc12fc1

// onFUSE is whether path is on a FUSE file system.
func onFUSE(path string) bool {
	var st unix.Statfs_t
	return unix.Statfs(path, &st) == nil && st.Type == fuseSuperMagic
}

// onLocalDisk is whether path is on a file system over a block device. One it
// does not know counts as remote: few prefetch readers cost a network file
// system its bandwidth.
func onLocalDisk(path string) bool {
	var st unix.Statfs_t
	return unix.Statfs(path, &st) == nil && diskFS(int64(st.Type))
}

// diskFS is whether a statfs type is a disk's file system, or a container's
// layers, which are on one.
func diskFS(magic int64) bool {
	switch magic {
	case unix.EXT4_SUPER_MAGIC, unix.XFS_SUPER_MAGIC, unix.BTRFS_SUPER_MAGIC, unix.F2FS_SUPER_MAGIC,
		zfsSuperMagic, unix.OVERLAYFS_SUPER_MAGIC:
		return true
	}
	return false
}
