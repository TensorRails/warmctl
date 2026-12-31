package run

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// CheckClaim agrees with ClaimDir and leaves everything as it was.
func TestCheckClaim(t *testing.T) {
	root := t.TempDir()
	missing := filepath.Join(root, "a", "b")
	if err := CheckClaim(missing); err != nil {
		t.Fatalf("missing: %v", err)
	}
	if entries, _ := os.ReadDir(root); len(entries) != 0 {
		t.Fatalf("made %v", entries)
	}
	dir := t.TempDir()
	if err := CheckClaim(dir); err != nil {
		t.Fatalf("empty: %v", err)
	}
	if entries, _ := os.ReadDir(dir); len(entries) != 0 {
		t.Fatalf("an empty directory holds %v", entries)
	}
	if err := ClaimDir(dir); err != nil {
		t.Fatal(err)
	}
	log := filepath.Join(dir, "engine.log")
	os.WriteFile(log, nil, 0o644)
	if err := CheckClaim(dir); err != nil {
		t.Fatalf("an earlier run's: %v", err)
	}
	if _, err := os.Stat(log); err != nil {
		t.Fatalf("emptied: %v", err)
	}
	foreign := t.TempDir()
	os.WriteFile(filepath.Join(foreign, "data"), nil, 0o644)
	check, claim := CheckClaim(foreign), ClaimDir(foreign)
	if check == nil || claim == nil || check.Error() != claim.Error() {
		t.Fatalf("foreign: %v, ClaimDir says %v", check, claim)
	}
	if os.Getuid() != 0 {
		os.Chmod(root, 0o555)
		if err := CheckClaim(missing); err == nil || !strings.Contains(err.Error(), root+" is not writable") {
			t.Fatalf("read-only parent: %v", err)
		}
	}
}

func TestCheckDir(t *testing.T) {
	dir := t.TempDir()
	if err := checkDir(dir); err != nil {
		t.Fatal(err)
	}
	held, err := lockDir(dir)
	if err != nil {
		t.Fatalf("the check kept its lock: %v", err)
	}
	if err := checkDir(dir); err == nil {
		t.Fatal("a held lock not seen")
	}
	held.Release()
}
