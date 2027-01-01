package cli

import (
	"bytes"
	"strings"
	"testing"

	ocispec "github.com/opencontainers/image-spec/specs-go/v1"

	"github.com/TensorRails/warmctl/v2/internal/oci"
)

func catalogEntry(platform, tag, created, backend string) ocispec.Descriptor {
	return ocispec.Descriptor{Annotations: map[string]string{
		oci.AnnotationPlatform: platform, ocispec.AnnotationRefName: tag, ocispec.AnnotationCreated: created,
		oci.AnnotationBackend: backend, oci.AnnotationSize: "1073741824"}}
}

// The catalog shows the snapshot up takes of each platform. The index lists
// the older one first.
func TestCatalogOneRowPerPlatform(t *testing.T) {
	entries := []ocispec.Descriptor{
		catalogEntry("1xrtx", "1xrtx-580-old", "2026-12-01T00:00:00Z", ""),
		catalogEntry("1xh100", "1xh100-580", "2026-12-02T00:00:00Z", "criu"),
		catalogEntry("8xrtx", "8xrtx-580", "2026-12-02T00:00:00Z", "criu"),
		catalogEntry("1xrtx", "1xrtx-580-dmtcp", "2027-01-02T00:00:00Z", "dmtcp"),
		catalogEntry("1xrtx", "1xrtx-580-new", "2027-01-01T00:00:00Z", "criu"),
	}
	for name, c := range map[string]struct {
		refuse []string
		want   []string
	}{
		"the newest CRIU one":         {[]string{"1xh100-580"}, []string{"1xrtx-580-new", "8xrtx-580"}},
		"the one this image takes":    {[]string{"1xh100-580", "1xrtx-580-new"}, []string{"1xrtx-580-old", "8xrtx-580"}},
		"a container without CRIU":    {[]string{"1xh100-580", "8xrtx-580", "1xrtx-580-new", "1xrtx-580-old"}, []string{"1xrtx-580-dmtcp"}},
		"nothing fits, nothing shown": {[]string{"1xh100-580", "8xrtx-580", "1xrtx-580-new", "1xrtx-580-old", "1xrtx-580-dmtcp"}, nil},
	} {
		rows := entryRows(oci.Model{Name: "q"}, entries, func(e ocispec.Descriptor) (string, bool) {
			for _, r := range c.refuse {
				if r == e.Annotations[ocispec.AnnotationRefName] {
					return "refused", false
				}
			}
			return "ready", true
		})
		got := map[string]bool{}
		for _, r := range rows {
			if r.fits {
				got[r.Tag] = true
			}
		}
		if len(got) != len(c.want) {
			t.Errorf("%s: shows %v, want %v", name, got, c.want)
		}
		for _, w := range c.want {
			if !got[w] {
				t.Errorf("%s: %s is missing from %v", name, w, got)
			}
		}
		if name != "the newest CRIU one" {
			continue
		}
		var short, all bytes.Buffer
		if err := printCatalog(&short, rows, false, false); err != nil {
			t.Fatal(err)
		}
		if err := printCatalog(&all, rows, true, false); err != nil {
			t.Fatal(err)
		}
		if strings.Count(short.String(), "1xrtx") != 1 || !strings.Contains(short.String(), "PLATFORM") {
			t.Errorf("the short list:\n%s", short.String())
		}
		if strings.Count(all.String(), "up takes 1xrtx-580-new") != 2 || !strings.Contains(all.String(), "1xh100-580") {
			t.Errorf("--all:\n%s", all.String())
		}
	}
}
