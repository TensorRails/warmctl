package run

import (
	"context"
	"errors"
	"fmt"
	"os"
	"syscall"
	"time"
)

// ContainerLock is the directory an in-place run locks: the container's
// root, which every container has, read-only or not, and no mount of a
// tree hides. The run owns the container's /tmp, /dev/shm and /workspace,
// so a container runs one in-place run at a time.
const ContainerLock = "/"

// Lock is an exclusive flock held for the life of a run.
type Lock struct{ f *os.File }

// LockContainer takes ContainerLock without waiting.
func LockContainer() (*Lock, error) { return lockDir(ContainerLock) }

// CheckContainer is whether LockContainer would find the container free. It
// writes nothing; the shared lock it asks with is dropped at once.
func CheckContainer() error { return checkDir(ContainerLock) }

func checkDir(path string) error {
	l, err := flockDir(path, syscall.LOCK_SH)
	l.Release()
	return err
}

func lockDir(path string) (*Lock, error) { return flockDir(path, syscall.LOCK_EX) }

func flockDir(path string, how int) (*Lock, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	if err := syscall.Flock(int(f.Fd()), how|syscall.LOCK_NB); err != nil {
		f.Close()
		if errors.Is(err, syscall.EWOULDBLOCK) {
			return nil, errors.New("another warmctl run is in place in this container (up, or build --in-place): " +
				"its engine has the container's /tmp, /dev/shm and /workspace, so stop it first")
		}
		return nil, fmt.Errorf("lock %s: %w", path, err)
	}
	return &Lock{f}, nil
}

// WaitLock takes an exclusive flock on the file path, made if missing, and
// waits for the process holding it until ctx ends; held says it had to.
func WaitLock(ctx context.Context, path string, held func()) (*Lock, error) {
	f, err := os.OpenFile(path, os.O_CREATE|os.O_RDONLY, 0o644)
	if err != nil {
		return nil, err
	}
	for {
		err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
		if err == nil {
			return &Lock{f}, nil
		}
		if !errors.Is(err, syscall.EWOULDBLOCK) {
			f.Close()
			return nil, fmt.Errorf("lock %s: %w", path, err)
		}
		if held != nil {
			held()
			held = nil
		}
		select {
		case <-ctx.Done():
			f.Close()
			return nil, ctx.Err()
		case <-time.After(200 * time.Millisecond):
		}
	}
}

// Release drops the lock; nil has none to drop.
func (l *Lock) Release() {
	if l == nil || l.f == nil {
		return
	}
	_ = syscall.Flock(int(l.f.Fd()), syscall.LOCK_UN)
	l.f.Close()
	l.f = nil
}
