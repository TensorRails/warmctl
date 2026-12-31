package docker

import (
	"encoding/json"
	"testing"
)

func TestPull(t *testing.T) {
	var p Pull
	for _, c := range []struct{ event, phase, text string }{
		{`{}`, "downloading", "engine image: waiting for the registry"},
		{`{"status":"Pulling from vllm/vllm-openai","id":"sha256:abc"}`, "downloading",
			"engine image: waiting for the registry"},
		{`{"status":"Already exists","id":"l0"}`, "downloading",
			"engine image: 1 layers are already on this host"},
		{`{"status":"Pulling fs layer","id":"l1"}`, "", ""},
		{`{"status":"Pulling fs layer","id":"l2"}`, "downloading", "engine image: downloaded 0 MiB, 0 of 2 layers"},
		{`{"status":"Downloading","id":"l1","progressDetail":{"current":1073741824,"total":4294967296}}`,
			"downloading", "engine image: downloaded 1.0 GiB, 0 of 2 layers"},
		{`{"status":"Downloading","id":"l2","progressDetail":{"current":1073741824,"total":2147483648}}`,
			"downloading", "engine image: downloaded 2.0 GiB of 6.0 GiB, 0 of 2 layers"},
		{`{"status":"Verifying Checksum","id":"l1"}`, "downloading",
			"engine image: downloaded 5.0 GiB of 6.0 GiB, 1 of 2 layers"},
		{`{"status":"Extracting","id":"l1","progressDetail":{"current":1073741824,"total":4294967296}}`,
			"downloading", "engine image: downloaded 5.0 GiB of 6.0 GiB, 1 of 2 layers"},
		{`{"status":"Download complete","id":"l2"}`, "unpacking", "engine image: unpacked 1.0 GiB of 6.0 GiB, 0 of 2 layers"},
		{`{"status":"Pull complete","id":"l1"}`, "unpacking", "engine image: unpacked 4.0 GiB of 6.0 GiB, 1 of 2 layers"},
		{`{"status":"Extracting","id":"l2","progressDetail":{"current":3,"units":"s"}}`, "unpacking",
			"engine image: unpacked 4.0 GiB of 6.0 GiB, 1 of 2 layers"},
		{`{"status":"Pull complete","id":"l2"}`, "unpacking", "engine image: unpacked 6.0 GiB of 6.0 GiB, 2 of 2 layers"},
		{`{"status":"Digest: sha256:abc"}`, "unpacking", "engine image: unpacked 6.0 GiB of 6.0 GiB, 2 of 2 layers"},
	} {
		var e PullEvent
		if err := json.Unmarshal([]byte(c.event), &e); err != nil {
			t.Fatal(err)
		}
		p.Observe(e)
		if s := p.Status(); c.text != "" && (s.Text != c.text || s.Phase != c.phase) {
			t.Errorf("after %s: %+v, want %s: %s", c.event, s, c.phase, c.text)
		}
	}
}

// On a slow disk the daemon reports a layer complete long after its bytes
// came, and unpacks the others meanwhile.
func TestPullLastLayerLingers(t *testing.T) {
	var p Pull
	for _, e := range []PullEvent{
		{ID: "l1", Status: "Downloading", Detail: PullDetail{Current: 99 << 30, Total: 99 << 30}},
		{ID: "l2", Status: "Downloading", Detail: PullDetail{Current: 1<<30 - 1<<20, Total: 1 << 30}},
		{ID: "l1", Status: "Download complete"},
		{ID: "l1", Status: "Extracting", Detail: PullDetail{Current: 50 << 30, Total: 99 << 30}},
	} {
		p.Observe(e)
	}
	if s := p.Status(); s.Phase != "unpacking" || s.Text != "engine image: unpacked 50.0 GiB of 100.0 GiB, 0 of 2 layers" {
		t.Fatalf("status %+v", s)
	}
}
