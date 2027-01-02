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

// mayStayDirty is how many bytes written to files the kernel leaves in memory
// without slowing their writer down: halfway between the two thresholds of
// balance_dirty_pages(), or 0 if it does not say.
func mayStayDirty() int64 {
	raw, err := os.ReadFile("/proc/vmstat")
	if err != nil {
		return 0
	}
	return dirtyRoom(string(raw)) * int64(os.Getpagesize())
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

// openDirect opens an existing file for parallel O_DIRECT writes on a
// FUSE/virtiofs share, bypassing exclusive buffered inode locking and dirty
// page accumulation. NFS is intentionally excluded: Linux's NFS client turns
// O_DIRECT into per-RPC FILE_SYNC writes that force an fsync per 1 MiB on sync
// exports and crawl to single-digit MB/s.
func openDirect(path string) *os.File {
	f, err := os.OpenFile(path, os.O_WRONLY|unix.O_DIRECT, 0)
	if err != nil {
		return nil
	}
	return f
}

// useDirectIO reports whether path is on a FUSE/virtiofs share where O_DIRECT
// unlocks parallel per-file writes without per-RPC server fsync stalls.
func useDirectIO(path string) bool {
	var st unix.Statfs_t
	return unix.Statfs(path, &st) == nil && int64(st.Type) == fuseSuperMagic
}
