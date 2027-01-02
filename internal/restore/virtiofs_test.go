package restore

import "testing"

// The first and third lines are a Nebius shared file system's, on the host and
// in a container.
func TestVirtiofsMount(t *testing.T) {
	const mounts = `178 30 0:48 / /mnt/snap rw,relatime shared:377 - virtiofs snap rw
42 25 0:34 / /sys/fs/fuse/connections rw,nosuid shared:18 - fusectl fusectl rw
498 489 0:49 /gemma /capture ro,relatime - virtiofs snap rw
50 30 0:50 / /mnt/a\040b rw,relatime shared:1 master:2 - fuse.geesefs bucket rw,user_id=0
51 30 0:51 / /mnt/virtiofs rw,relatime - fuse virtiofs rw
garbage
`
	for minor, want := range map[uint32]bool{48: true, 49: true, 34: false, 50: false, 51: false, 4: false, 99: false} {
		if got := virtiofsMount(mounts, 0, minor); got != want {
			t.Errorf("device 0:%d: virtiofs %t, want %t", minor, got, want)
		}
	}
	if kind, source := mountOf(mounts, 0, 50); kind != "fuse.geesefs" || source != "bucket" {
		t.Errorf("mount %q of %q", kind, source)
	}
	if virtiofsMount(mounts, 8, 48) || virtiofsMount("", 0, 48) {
		t.Error("virtiofs on another device or without mountinfo")
	}
}
