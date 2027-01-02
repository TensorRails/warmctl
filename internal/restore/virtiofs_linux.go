package restore

import (
	"io"
	"os"
	"path/filepath"
	"unsafe"

	"golang.org/x/sys/unix"

	"github.com/TensorRails/warmctl/v2/internal/manifest"
)

// cacheProbe is how much of a file keepsPages reads.
const cacheProbe = 1 << 20

// directVirtiofs is whether the snapshot is on a virtiofs share that fills
// the page cache. The prefetch then works as on a network file system, and a
// local copy only adds the local disk's time. How a share caches is set on the
// hypervisor and shows in no mount option, so a file of the snapshot tells.
func directVirtiofs(snapshot string, files []manifest.File) bool {
	var st unix.Stat_t
	if unix.Stat(snapshot, &st) != nil {
		return false
	}
	mounts, err := os.ReadFile("/proc/self/mountinfo")
	if err != nil || !virtiofsMount(string(mounts), unix.Major(uint64(st.Dev)), unix.Minor(uint64(st.Dev))) {
		return false
	}
	f := largest(files)
	return f.Size > 0 && keepsPages(filepath.Join(snapshot, filepath.FromSlash(f.Path)))
}

// Mount is the kind and the source of the file system that holds path, "" when
// unknown.
func Mount(path string) (kind, source string) {
	var st unix.Stat_t
	mounts, err := os.ReadFile("/proc/self/mountinfo")
	if err != nil || unix.Stat(path, &st) != nil {
		return "", ""
	}
	return mountOf(string(mounts), unix.Major(uint64(st.Dev)), unix.Minor(uint64(st.Dev)))
}

// keepsPages is whether what one descriptor read of a file is in the page
// cache for the next one: a share may cache nothing, or drop a file's pages
// each time it is opened.
func keepsPages(path string) bool {
	n, err := readHead(path)
	if err != nil || n == 0 {
		return false
	}
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	defer f.Close()
	// mincore calls every page resident to one who neither owns the file nor
	// may write it.
	var st unix.Stat_t
	if unix.Fstat(int(f.Fd()), &st) != nil || os.Geteuid() != 0 && int(st.Uid) != os.Geteuid() {
		return false
	}
	mem, err := unix.Mmap(int(f.Fd()), 0, n, unix.PROT_READ, unix.MAP_SHARED)
	if err != nil {
		return false // as on a share opened for direct I/O
	}
	defer func() { _ = unix.Munmap(mem) }()
	page := os.Getpagesize()
	resident := make([]byte, (n+page-1)/page)
	if _, _, errno := unix.Syscall(unix.SYS_MINCORE, uintptr(unsafe.Pointer(&mem[0])), uintptr(n),
		uintptr(unsafe.Pointer(&resident[0]))); errno != 0 {
		return false
	}
	for _, r := range resident {
		if r&1 == 0 {
			return false
		}
	}
	return true
}

// readHead reads the first cacheProbe bytes of a file and closes it.
func readHead(path string) (int, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	n, err := io.Copy(io.Discard, io.LimitReader(f, cacheProbe))
	return int(n), err
}
