package oci

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sort"
	"strconv"
	"strings"
	"time"

	specs "github.com/opencontainers/image-spec/specs-go"
	ocispec "github.com/opencontainers/image-spec/specs-go/v1"
	"oras.land/oras-go/v2"
	"oras.land/oras-go/v2/content"
	"oras.land/oras-go/v2/errdef"

	"github.com/TensorRails/warmctl/v2/internal/host"
	"github.com/TensorRails/warmctl/v2/internal/manifest"
)

// A model's snapshots for several platforms share one repository, each
// under its platform tag (8xh100-80gb-sxm-580.95.05). The repository's
// IndexTag is an OCI image index listing them, so that, as with a
// multi-arch image, `up NAME` takes the one this host can restore.
const (
	IndexTag          = "latest"
	IndexArtifactType = "application/vnd.warmctl.snapshot.index.v2"
	// AnnotationPlatform is the GPU count and hardware row: 8xh100-80gb-sxm.
	AnnotationPlatform = "io.warmctl.platform"
	// AnnotationGPU is the GPU model as nvidia-smi names it, AnnotationGPUs
	// how many: enough for a host to rule an entry out without its manifest.
	AnnotationGPU     = "io.warmctl.gpu"
	AnnotationGPUs    = "io.warmctl.gpus"
	AnnotationDriver  = "io.warmctl.driver"
	AnnotationProfile = "io.warmctl.profile"
	AnnotationVLLM    = "io.warmctl.vllm"
	AnnotationSize    = "io.warmctl.size"
	// AnnotationBackend is how the process tree was dumped: criu, or dmtcp
	// for a container without the privileges CRIU needs.
	AnnotationBackend = "io.warmctl.backend"
	// AnnotationImage is the digest of the image the engine ran in. A runtime
	// image restores only the snapshots taken in its base.
	AnnotationImage = "io.warmctl.image"
)

func platform(m manifest.Manifest) string {
	return fmt.Sprintf("%dx%s", m.Launch.Ranks, m.Hardware.Row.ID)
}

func gpuName(m manifest.Manifest) string {
	if len(m.Hardware.GPUs) == 0 {
		return ""
	}
	return m.Hardware.GPUs[0].Name
}

// imageDigest is the digest of the image m's engine ran in, or "".
func imageDigest(m manifest.Manifest) string {
	if _, d, ok := strings.Cut(m.Launch.Image, "@sha256:"); ok {
		return "sha256:" + d
	}
	return ""
}

// PlatformTag is the tag a snapshot is pushed under next to the index: its
// platform and driver, since a snapshot restores only on the same driver,
// its backend when that is not CRIU (CRIU's tags predate backends), and the
// first digits of its engine image's digest, so that snapshots for two
// engine images stand side by side.
func PlatformTag(m manifest.Manifest) string {
	tag := platform(m) + "-" + m.Hardware.Driver
	if b := m.Process.BackendName(); b != manifest.BackendCRIU {
		tag += "-" + b
	}
	if d := strings.TrimPrefix(imageDigest(m), "sha256:"); len(d) >= 8 {
		tag += "-" + d[:8]
	}
	return tag
}

// entryBackend is an index entry's backend; entries older than the
// annotation are CRIU's.
func entryBackend(e ocispec.Descriptor) string {
	if b := e.Annotations[AnnotationBackend]; b != "" {
		return b
	}
	return manifest.BackendCRIU
}

// replaces says whether m takes the place of the index entry e: the same
// platform, driver, backend and engine image. Entries from before
// AnnotationImage are told apart by their vLLM.
func replaces(m manifest.Manifest, e ocispec.Descriptor) bool {
	a := e.Annotations
	if a[AnnotationPlatform] != platform(m) || a[AnnotationDriver] != m.Hardware.Driver ||
		entryBackend(e) != m.Process.BackendName() {
		return false
	}
	if image := a[AnnotationImage]; image != "" {
		return image == imageDigest(m)
	}
	return a[AnnotationVLLM] == m.Hardware.VLLM
}

// AddToIndex records the snapshot m, pushed as desc under tag, in the
// repository's index, in place of an entry of the same platform, driver,
// backend and engine image, and returns how many entries the index lists. Two pushes racing
// on one repository may lose an entry; the last write wins.
func AddToIndex(ctx context.Context, target oras.Target, desc ocispec.Descriptor, m manifest.Manifest,
	tag string) (int, error) {
	idx, err := readIndex(ctx, target)
	if err != nil {
		return 0, err
	}
	entry := ocispec.Descriptor{MediaType: desc.MediaType, Digest: desc.Digest, Size: desc.Size,
		ArtifactType: ArtifactType, Annotations: map[string]string{
			ocispec.AnnotationRefName: tag, AnnotationPlatform: platform(m), AnnotationDriver: m.Hardware.Driver,
			AnnotationGPU: gpuName(m), AnnotationGPUs: strconv.Itoa(m.Launch.Ranks),
			AnnotationProfile: m.Profile.ID, AnnotationVLLM: m.Hardware.VLLM,
			AnnotationSize: strconv.FormatInt(m.Bytes(), 10), ocispec.AnnotationCreated: m.CreatedAt.UTC().Format(time.RFC3339),
			AnnotationBackend: m.Process.BackendName(),
		}}
	if d := imageDigest(m); d != "" {
		entry.Annotations[AnnotationImage] = d
	}
	kept := []ocispec.Descriptor{entry}
	for _, e := range idx.Manifests {
		if !replaces(m, e) {
			kept = append(kept, e)
		}
	}
	// Entries from before AnnotationImage stay first: warmctl to
	// v2.0.0-beta.24 takes the first that fits the GPUs, whatever its image.
	sort.Slice(kept, func(i, j int) bool {
		if a, b := kept[i].Annotations[AnnotationImage] == "", kept[j].Annotations[AnnotationImage] == ""; a != b {
			return a
		}
		return kept[i].Annotations[ocispec.AnnotationRefName] < kept[j].Annotations[ocispec.AnnotationRefName]
	})
	idx.Manifests = kept
	raw, err := json.Marshal(idx)
	if err != nil {
		return 0, err
	}
	d := content.NewDescriptorFromBytes(ocispec.MediaTypeImageIndex, raw)
	if err := target.Push(ctx, d, bytes.NewReader(raw)); err != nil && !errors.Is(err, errdef.ErrAlreadyExists) {
		return 0, err
	}
	return len(kept), target.Tag(ctx, d, IndexTag)
}

// readIndex fetches the repository's index, or an empty one.
func readIndex(ctx context.Context, target oras.ReadOnlyTarget) (ocispec.Index, error) {
	idx := ocispec.Index{Versioned: specs.Versioned{SchemaVersion: 2}, MediaType: ocispec.MediaTypeImageIndex,
		ArtifactType: IndexArtifactType}
	desc, err := target.Resolve(ctx, IndexTag)
	if errors.Is(err, errdef.ErrNotFound) {
		return idx, nil
	}
	if err != nil {
		return idx, err
	}
	if desc.MediaType != ocispec.MediaTypeImageIndex {
		return idx, fmt.Errorf("oci: %s is a %s, not a warmctl index", IndexTag, desc.MediaType)
	}
	raw, err := content.FetchAll(ctx, target, desc)
	if err != nil {
		return idx, err
	}
	return idx, json.Unmarshal(raw, &idx)
}

// Preferred says whether Choose takes the index entry e over other when the
// host can restore both: CRIU's before DMTCP's, then the newer.
func Preferred(e, other ocispec.Descriptor) bool {
	if b, o := entryBackend(e), entryBackend(other); b != o {
		return b == manifest.BackendCRIU
	}
	// RFC 3339 in UTC sorts as text.
	return e.Annotations[ocispec.AnnotationCreated] > other.Annotations[ocispec.AnnotationCreated]
}

// Choose returns the tag of the snapshot ref stands for: ref itself when it
// names a snapshot, or, when it names an index, an entry whose manifest.json
// check accepts (nil accepts any): CRIU's where the host takes both, and of
// those the newest. Otherwise the error lists every platform and why it does not
// fit, or says that the one that does waits for its GPUs.
func Choose(ctx context.Context, target oras.ReadOnlyTarget, ref string, check func(manifest.Manifest) error) (
	string, error) {
	desc, err := target.Resolve(ctx, ref)
	if err != nil {
		return "", fmt.Errorf("oci: resolve %s: %w", ref, err)
	}
	if desc.MediaType != ocispec.MediaTypeImageIndex {
		return ref, nil
	}
	raw, err := content.FetchAll(ctx, target, desc)
	if err != nil {
		return "", err
	}
	var idx ocispec.Index
	if err := json.Unmarshal(raw, &idx); err != nil {
		return "", err
	}
	var why []string
	var busy *host.BusyError
	var chosen *ocispec.Descriptor
	for _, e := range idx.Manifests {
		tag := e.Annotations[ocispec.AnnotationRefName]
		_, _, m, _, err := resolve(ctx, target, tag)
		if err == nil && check != nil {
			err = check(m)
		}
		if err != nil {
			errors.As(err, &busy)
			why = append(why, fmt.Sprintf("%s: %v", tag, err))
			continue
		}
		if chosen == nil || Preferred(e, *chosen) {
			chosen = &e
		}
	}
	if chosen != nil {
		return chosen.Annotations[ocispec.AnnotationRefName], nil
	}
	if len(why) == 0 {
		return "", fmt.Errorf("oci: %s lists no snapshots", ref)
	}
	if busy != nil {
		return "", fmt.Errorf("the GPUs are busy: %w", busy)
	}
	return "", fmt.Errorf("no snapshot under %s restores on this host:\n  %s", ref, strings.Join(why, "\n  "))
}
