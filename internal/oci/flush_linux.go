//go:build linux

package oci

import (
	"os"

	"golang.org/x/sys/unix"
)

const (
	fuseSuperMagic   = 0x65735546
	lustreSuperMagic = 0x0bd00bd0
	smb2SuperMagic   = 0xfe534d42
)

// flushRange starts asynchronous writeback of [off, off+n) on f without waiting.
func flushRange(f *os.File, off, n int64) {
	_ = unix.SyncFileRange(int(f.Fd()), off, n, unix.SYNC_FILE_RANGE_WRITE)
}

// isNetworkFS reports whether path lives on a network or FUSE/virtiofs share,
// where per-file fsync runs in parallel without serializing a local disk's
// journal.
func isNetworkFS(path string) bool {
	var st unix.Statfs_t
	if unix.Statfs(path, &st) != nil {
		return false
	}
	switch int64(st.Type) {
	case unix.NFS_SUPER_MAGIC, fuseSuperMagic, unix.CEPH_SUPER_MAGIC,
		lustreSuperMagic, unix.CIFS_SUPER_MAGIC, smb2SuperMagic:
		return true
	}
	return false
}

// openDirect opens an existing file for parallel O_DIRECT writes on a network
// share, bypassing exclusive buffered inode locking and dirty page accumulation.
// Returns nil when the file system does not support O_DIRECT.
func openDirect(path string) *os.File {
	f, err := os.OpenFile(path, os.O_WRONLY|unix.O_DIRECT, 0)
	if err != nil {
		return nil
	}
	return f
}
