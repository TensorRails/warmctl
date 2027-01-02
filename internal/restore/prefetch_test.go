package restore

import (
	"context"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"testing"
	"time"

	"github.com/TensorRails/warmctl/v2/internal/manifest"
	"github.com/TensorRails/warmctl/v2/internal/oci"
	"github.com/TensorRails/warmctl/v2/internal/progress"
)

// The CRIU images come first, then the weights one part per rank in turn;
// big files split into chunks; the budget cuts the tail.
func TestPrefetchPlan(t *testing.T) {
	criu := []manifest.File{{Path: "criu/pages-1.img", Size: 10}, {Path: "criu/core.img", Size: 3}}
	weights := []manifest.File{
		{Path: "weights/rank-000/part-00000.bin", Size: 4}, {Path: "weights/rank-000/part-00001.bin", Size: 4},
		{Path: "weights/rank-001/part-00000.bin", Size: 4}, {Path: "weights/rank-001/part-00001.bin", Size: 4},
	}
	var got []string
	for _, j := range prefetchPlan(criu, weights, 4, 0) {
		got = append(got, filepath.Base(filepath.Dir(j.path))+"/"+filepath.Base(j.path))
	}
	want := []string{"criu/pages-1.img", "criu/pages-1.img", "criu/pages-1.img", "criu/core.img",
		"rank-000/part-00000.bin", "rank-001/part-00000.bin", "rank-000/part-00001.bin", "rank-001/part-00001.bin"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("order %v, want %v", got, want)
	}
	if jobs := prefetchPlan(criu, weights, 4, 13); len(jobs) != 4 {
		t.Errorf("budget 13 keeps the CRIU images only, got %d jobs", len(jobs))
	}
	if last := prefetchPlan(criu, weights, 4, 0)[2]; last.offset != 8 || last.size != 2 {
		t.Errorf("last chunk of a 10-byte file at 8+2, got %d+%d", last.offset, last.size)
	}
}

// The files come as the restore opens them, not by path as the manifest lists
// them: the trees in the agent's order, then the CRIU images; no weights.
func TestPrefetchFirst(t *testing.T) {
	var got []string
	for _, f := range prefetchFirst(manifest.Manifest{Files: []manifest.File{
		{Path: "criu/pages-1.img", Role: manifest.RoleCRIU}, {Path: "driver/libcuda.so.1", Role: manifest.RoleDriver},
		{Path: "fs/shm.json", Role: manifest.RoleFSMeta}, {Path: "fs/shm.tar", Role: manifest.RoleRuntimeFS},
		{Path: "fs/tmp.json", Role: manifest.RoleFSMeta}, {Path: "fs/tmp.tar", Role: manifest.RoleRuntimeFS},
		{Path: "fs/workspace.json", Role: manifest.RoleFSMeta}, {Path: "fs/workspace.tar", Role: manifest.RoleRuntimeFS},
		{Path: "weights/rank-000/host.json", Role: manifest.RoleHostTable},
		{Path: "weights/rank-000/part-00000.bin", Role: manifest.RoleWeights},
	}}) {
		got = append(got, f.Path)
	}
	want := []string{"fs/workspace.json", "fs/workspace.tar", "fs/tmp.json", "fs/tmp.tar", "fs/shm.json", "fs/shm.tar",
		"criu/pages-1.img", "driver/libcuda.so.1"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("order %v, want %v", got, want)
	}
}

// A pull or a stage in progress is not read ahead; a prefetch ends with the
// restore's context, and its stats can be printed while it reads.
func TestReadAhead(t *testing.T) {
	r := &restore{o: Options{Arrival: oci.NewArrivals()}}
	r.readAhead(context.Background())
	if r.pf != nil || r.prefetch != nil {
		t.Error("prefetch started during an arrival")
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "part"), make([]byte, 1<<20), 0o644); err != nil {
		t.Fatal(err)
	}
	m := manifest.Manifest{}
	for range 10000 {
		m.Files = append(m.Files, manifest.File{Path: "part", Size: 1 << 20, Role: manifest.RoleWeights})
	}
	ctx, cancel := context.WithCancel(context.Background())
	r = &restore{snapshot: dir, m: m, p: progress.New(io.Discard, progress.Plain)}
	r.readAhead(ctx)
	_ = r.pf.String()
	cancel()
	for start := time.Now(); r.pf.done.Load() == 0; time.Sleep(time.Millisecond) {
		if time.Since(start) > 10*time.Second {
			t.Fatal("prefetch outlived its context")
		}
	}
	if n := r.pf.bytes.Load(); n >= m.Bytes() {
		t.Errorf("read all %d bytes after the context ended", n)
	}
}

// Prefetch reads every planned byte of a snapshot directory and returns.
func TestPrefetchReadsSnapshot(t *testing.T) {
	dir := t.TempDir()
	m := manifest.Manifest{Files: []manifest.File{
		{Path: "criu/pages-1.img", Size: 3 << 20, Role: manifest.RoleCRIU},
		{Path: "fs/shm.tar", Size: 2 << 20, Role: manifest.RoleRuntimeFS},
		{Path: "weights/rank-000/part-00000.bin", Size: 5 << 20, Role: manifest.RoleWeights},
	}}
	for _, f := range m.Files {
		p := filepath.Join(dir, f.Path)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, make([]byte, f.Size), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for _, order := range []string{"", "together"} {
		t.Setenv("WARMCTL_PREFETCH_WORKERS", "3")
		t.Setenv("WARMCTL_PREFETCH_ORDER", order)
		st := &prefetchStats{start: time.Now()}
		Prefetch(context.Background(), dir, m, st)
		if got := st.bytes.Load(); got != 10<<20 {
			t.Errorf("order %q: read %d bytes, want %d", order, got, 10<<20)
		}
		if st.firstDone.Load() == 0 || st.done.Load() == 0 {
			t.Errorf("order %q: stats not finished: %s", order, st)
		}
	}
}
