package oci

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"path/filepath"
	"strings"
	"testing"
	"time"

	ocispec "github.com/opencontainers/image-spec/specs-go/v1"
	"oras.land/oras-go/v2/content"
	"oras.land/oras-go/v2/content/memory"

	"github.com/TensorRails/warmctl/v2/internal/host"
	"github.com/TensorRails/warmctl/v2/internal/manifest"
)

// platformSnapshot writes a test snapshot taken on row with driver.
func platformSnapshot(t *testing.T, row, driver string) (string, manifest.Manifest) {
	t.Helper()
	dir := filepath.Join(t.TempDir(), row+"-"+driver)
	snapshotDir(t, dir, "weights-of-"+row)
	m, err := manifest.Read(filepath.Join(dir, "manifest.json"))
	if err != nil {
		t.Fatal(err)
	}
	m.Hardware.Row.ID, m.Hardware.Driver = row, driver
	if err := m.Write(filepath.Join(dir, "manifest.json")); err != nil {
		t.Fatal(err)
	}
	return dir, m
}

func pushIndexed(t *testing.T, reg *memory.Store, dir string, m manifest.Manifest) int {
	t.Helper()
	ctx := context.Background()
	desc, err := Push(ctx, reg, dir, PlatformTag(m), Options{})
	if err != nil {
		t.Fatal(err)
	}
	n, err := AddToIndex(ctx, reg, desc, m, PlatformTag(m))
	if err != nil {
		t.Fatal(err)
	}
	return n
}

// The index keeps one entry per platform and driver, and Choose takes the
// entry the host check accepts or says why none fits.
func TestIndexChoose(t *testing.T) {
	ctx := context.Background()
	reg := memory.New()
	h100, mh := platformSnapshot(t, "h100-80gb-sxm", "580.95.05")
	b200, mb := platformSnapshot(t, "b200-180gb", "580.95.05")
	if n := pushIndexed(t, reg, h100, mh); n != 1 {
		t.Fatalf("%d entries", n)
	}
	if n := pushIndexed(t, reg, b200, mb); n != 2 {
		t.Fatalf("%d entries", n)
	}
	if n := pushIndexed(t, reg, b200, mb); n != 2 {
		t.Fatalf("a re-push added an entry: %d", n)
	}
	onlyB200 := func(m manifest.Manifest) error {
		if m.Hardware.Row.ID != "b200-180gb" {
			return errors.New("GPU is not a B200")
		}
		return nil
	}
	tag, err := Choose(ctx, reg, IndexTag, onlyB200)
	if err != nil || tag != "1xb200-180gb-580.95.05" {
		t.Fatalf("chose %q, %v", tag, err)
	}
	none := func(manifest.Manifest) error { return errors.New("driver differs") }
	_, err = Choose(ctx, reg, IndexTag, none)
	if err == nil || !strings.Contains(err.Error(), "1xh100-80gb-sxm-580.95.05: driver differs") ||
		!strings.Contains(err.Error(), "1xb200-180gb-580.95.05: driver differs") {
		t.Fatalf("refusal does not list the platforms: %v", err)
	}
	// A snapshot that only waits for its GPU is the whole answer.
	gpu := []host.GPU{{UUID: "GPU-aaaa", Name: "NVIDIA B200"}}
	_, err = Choose(ctx, reg, IndexTag, func(m manifest.Manifest) error {
		if err := onlyB200(m); err != nil {
			return err
		}
		_, err := host.Pick(gpu, 1, "NVIDIA B200", map[string]int{"GPU-aaaa": 1}, t.TempDir())
		return err
	})
	if err == nil || !strings.HasPrefix(err.Error(), "the GPUs are busy: needs 1 free NVIDIA B200") ||
		strings.Contains(err.Error(), "not a B200") {
		t.Fatalf("a busy GPU is not named as the reason: %v", err)
	}
	if tag, err := Choose(ctx, reg, "1xh100-80gb-sxm-580.95.05", none); err != nil || tag != "1xh100-80gb-sxm-580.95.05" {
		t.Fatalf("a snapshot tag must pass through: %q %v", tag, err)
	}
}

// A CRIU and a DMTCP snapshot of one platform and driver are two entries,
// the CRIU one under the tag CRIU snapshots always had; a host that cannot
// run CRIU passes it over for the DMTCP one.
func TestIndexBackends(t *testing.T) {
	ctx := context.Background()
	reg := memory.New()
	criuDir, mc := platformSnapshot(t, "a40-48gb", "595.91.07")
	dmtcpDir, md := platformSnapshot(t, "a40-48gb", "595.91.07")
	md.Process.Backend = manifest.BackendDMTCP
	if err := md.Write(filepath.Join(dmtcpDir, "manifest.json")); err != nil {
		t.Fatal(err)
	}
	if PlatformTag(mc) != "1xa40-48gb-595.91.07" || PlatformTag(md) != "1xa40-48gb-595.91.07-dmtcp" {
		t.Fatalf("tags %q %q", PlatformTag(mc), PlatformTag(md))
	}
	// The DMTCP snapshot pushed first: a host that runs both still takes CRIU's.
	pushIndexed(t, reg, dmtcpDir, md)
	if n := pushIndexed(t, reg, criuDir, mc); n != 2 {
		t.Fatalf("the CRIU snapshot replaced the DMTCP one: %d entries", n)
	}
	if tag, err := Choose(ctx, reg, IndexTag, nil); err != nil || tag != PlatformTag(mc) {
		t.Fatalf("a host that runs both chose %q, %v", tag, err)
	}
	unprivileged := func(m manifest.Manifest) error {
		if m.Process.BackendName() != manifest.BackendDMTCP {
			return errors.New("this container cannot run CRIU")
		}
		return nil
	}
	if tag, err := Choose(ctx, reg, IndexTag, unprivileged); err != nil || tag != PlatformTag(md) {
		t.Fatalf("a container without CRIU chose %q, %v", tag, err)
	}
}

func TestCatalog(t *testing.T) {
	ctx := context.Background()
	reg := memory.New()
	if _, err := FetchCatalog(ctx, reg); err == nil {
		t.Fatal("a missing catalog was read")
	}
	want := Catalog{Models: []Model{{Name: "glm53-flash", Title: "GLM-5.3-Flash", License: "MIT"},
		{Name: "llama31-8b", License: "Llama 3.1 Community License", Gated: true}}}
	if _, err := PushCatalog(ctx, reg, want); err != nil {
		t.Fatal(err)
	}
	got, err := FetchCatalog(ctx, reg)
	if err != nil || len(got.Models) != 2 || got.Models[1] != want.Models[1] {
		t.Fatalf("%+v %v", got, err)
	}
	if m, ok := got.Find("llama31-8b"); !ok || !m.Gated {
		t.Fatal("Find")
	}
}

// A directory build --compress wrote holds encoded files, which push would
// name by the digests of the files' own bytes: it refuses.
func TestPushRefusesEncoded(t *testing.T) {
	dir, m := platformSnapshot(t, "l40s-48gb", "595.91.07")
	m.Files[0].Encoding, m.Files[0].Frames = manifest.EncodingZframes, []int64{m.Files[0].Size / 2}
	if err := m.Write(filepath.Join(dir, "manifest.json")); err != nil {
		t.Fatal(err)
	}
	if _, err := Push(context.Background(), memory.New(), dir, "x", Options{}); err == nil ||
		!strings.Contains(err.Error(), "--compress") {
		t.Fatalf("pushed an encoded directory: %v", err)
	}
}

// Snapshots of one platform and driver for two engine images stand side by
// side; pushing one again replaces only its own entry.
func TestIndexByEngineImage(t *testing.T) {
	ctx := context.Background()
	reg := memory.New()
	oldImage := "vllm/vllm-openai:old@sha256:" + strings.Repeat("a", 64)
	newImage := "registry.warmctl.io/warmctl/vllm-openai:new@sha256:" + strings.Repeat("b", 64)
	dirOld, old := platformSnapshot(t, "h100-80gb-sxm", "580.95.05")
	old.Launch.Image, old.Hardware.VLLM, old.CreatedAt = oldImage, "0.30.1", time.Unix(1000, 0)
	dirNew, fresh := platformSnapshot(t, "h100-80gb-sxm", "580.95.05")
	fresh.Launch.Image, fresh.Hardware.VLLM, fresh.CreatedAt = newImage, "0.36.0", time.Unix(2000, 0)
	for dir, m := range map[string]manifest.Manifest{dirOld: old, dirNew: fresh} {
		if err := m.Write(filepath.Join(dir, "manifest.json")); err != nil {
			t.Fatal(err)
		}
	}
	push := func(dir string, m manifest.Manifest, tag string) int {
		desc, err := Push(ctx, reg, dir, tag, Options{})
		if err != nil {
			t.Fatal(err)
		}
		n, err := AddToIndex(ctx, reg, desc, m, tag)
		if err != nil {
			t.Fatal(err)
		}
		return n
	}
	// As warmctl before AnnotationImage left it: no image, the short tag.
	legacy := "1xh100-80gb-sxm-580.95.05"
	push(dirOld, old, legacy)
	idx, err := readIndex(ctx, reg)
	if err != nil {
		t.Fatal(err)
	}
	delete(idx.Manifests[0].Annotations, AnnotationImage)
	raw, _ := json.Marshal(idx)
	d := content.NewDescriptorFromBytes(ocispec.MediaTypeImageIndex, raw)
	if err := reg.Push(ctx, d, bytes.NewReader(raw)); err != nil {
		t.Fatal(err)
	}
	if err := reg.Tag(ctx, d, IndexTag); err != nil {
		t.Fatal(err)
	}

	if tag := PlatformTag(fresh); tag != legacy+"-bbbbbbbb" {
		t.Fatalf("tag %q", tag)
	}
	for range 2 {
		if n := push(dirNew, fresh, PlatformTag(fresh)); n != 2 {
			t.Fatalf("%d entries, want 2", n)
		}
	}
	idx, err = readIndex(ctx, reg)
	if err != nil || idx.Manifests[0].Annotations[ocispec.AnnotationRefName] != legacy {
		t.Fatalf("the legacy entry is not first: %v %v", idx.Manifests, err)
	}
	only := func(image string) func(manifest.Manifest) error {
		return func(m manifest.Manifest) error {
			if m.Launch.Image != image {
				return errors.New("another image")
			}
			return nil
		}
	}
	for _, c := range []struct {
		check func(manifest.Manifest) error
		want  string
	}{{only(oldImage), legacy}, {only(newImage), PlatformTag(fresh)}, {nil, PlatformTag(fresh)}} {
		if tag, err := Choose(ctx, reg, IndexTag, c.check); err != nil || tag != c.want {
			t.Fatalf("chose %q %v, want %q", tag, err, c.want)
		}
	}
	// Baked again in the old image, it takes the legacy entry's place.
	if n := push(dirOld, old, PlatformTag(old)); n != 2 {
		t.Fatalf("%d entries, want 2", n)
	}
}
