package hf

import (
	"context"
	"crypto/sha1" //nolint:gosec // git's blob ids are SHA-1
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"hash"
	"io"
	"net/http"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// markerName is the file in a model's directory that says what the files in
// it are. The engine's model digest skips dot files.
const markerName = ".warmctl-hf.json"

// Marker records a download. Files has the digest of each file that is whole;
// Complete is set once all are.
type Marker struct {
	Repo     string            `json:"repo"`
	Commit   string            `json:"commit"`
	Complete bool              `json:"complete"`
	Files    map[string]string `json:"files"`
}

// ReadMarker reads the record of the download in dir.
func ReadMarker(dir string) (Marker, error) {
	var m Marker
	raw, err := os.ReadFile(filepath.Join(dir, markerName))
	if err != nil {
		return m, err
	}
	return m, json.Unmarshal(raw, &m)
}

func (m Marker) write(dir string) error {
	raw, err := json.Marshal(m)
	if err != nil {
		return err
	}
	tmp := filepath.Join(dir, markerName+".new")
	if err := os.WriteFile(tmp, raw, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, filepath.Join(dir, markerName))
}

// Needed are the files an engine loads: of a repository with safetensors not
// the same weights in other formats, nor Meta's and Mistral's own copies.
func Needed(files []File) []File {
	tensors, sharded := false, false
	for _, f := range files {
		tensors = tensors || strings.HasSuffix(f.Path, ".safetensors")
		sharded = sharded || f.Path == "model.safetensors.index.json" || f.Path == "model.safetensors"
	}
	var out []File
	for _, f := range files {
		base := path.Base(f.Path)
		skip := base == ".gitattributes" || base == markerName
		if tensors {
			skip = skip || slices.Contains([]string{".bin", ".pt", ".pth", ".gguf", ".h5", ".msgpack", ".onnx"},
				path.Ext(base)) || strings.HasPrefix(f.Path, "original/") || strings.HasPrefix(f.Path, "metal/")
		}
		if sharded && strings.HasPrefix(base, "consolidated") {
			skip = true
		}
		if !skip {
			out = append(out, f)
		}
	}
	return out
}

// Size is the bytes of files.
func Size(files []File) int64 {
	var n int64
	for _, f := range files {
		n += f.Size
	}
	return n
}

// Options of a download.
type Options struct {
	// Workers is how many files are fetched at once; 0: 8.
	Workers int
	// Done counts the bytes that are on disk, those of an earlier download
	// included.
	Done *atomic.Int64
	Log  func(format string, args ...any)
}

// Download fetches the files of m that dir lacks. What an interrupted
// download left is continued, and a file is given its name only once its
// bytes hash to what the Hub records.
func (c *Client) Download(ctx context.Context, m Model, files []File, dir string, o Options) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	mark, err := ReadMarker(dir)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	d := &download{c: c, m: m, dir: dir, o: o, mark: Marker{Repo: m.Repo, Commit: m.Commit, Files: map[string]string{}}}
	if d.o.Done == nil {
		d.o.Done = new(atomic.Int64)
	}
	var missing []File
	for _, f := range files {
		info, err := os.Stat(filepath.Join(dir, filepath.FromSlash(f.Path)))
		if err == nil && info.Size() == f.Size && mark.Files[f.Path] == f.id() {
			d.mark.Files[f.Path] = f.id()
			d.o.Done.Add(f.Size)
			continue
		}
		missing = append(missing, f)
	}
	if err := d.mark.write(dir); err != nil {
		return err
	}
	if err := d.all(ctx, missing); err != nil {
		return err
	}
	d.mark.Complete = true
	return d.mark.write(dir)
}

type download struct {
	c    *Client
	m    Model
	dir  string
	o    Options
	mu   sync.Mutex
	mark Marker
}

// all fetches files, several at once, and stops at the first that fails.
func (d *download) all(ctx context.Context, files []File) error {
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	workers := d.o.Workers
	if workers <= 0 {
		workers = 8
	}
	queue := make(chan File)
	var wg sync.WaitGroup
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for f := range queue {
				if err := d.file(ctx, f); err != nil {
					cancel(fmt.Errorf("%s: %w", f.Path, err))
				}
			}
		}()
	}
	for _, f := range files {
		select {
		case queue <- f:
		case <-ctx.Done():
		}
	}
	close(queue)
	wg.Wait()
	return context.Cause(ctx)
}

// attempts is how often a file is asked for without a byte of it arriving.
const attempts = 5

// file fetches one file, going on from where a broken connection left it.
func (d *download) file(ctx context.Context, f File) error {
	name := filepath.Join(d.dir, filepath.FromSlash(f.Path))
	if err := os.MkdirAll(filepath.Dir(name), 0o755); err != nil {
		return err
	}
	// The digest in the name: a part of another revision is not continued.
	part := name + "." + f.id()[:min(len(f.id()), 12)] + ".part"
	out, err := os.OpenFile(part, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return err
	}
	defer out.Close()
	h := f.hash()
	have, err := io.Copy(h, out)
	if err != nil {
		return err
	}
	d.o.Done.Add(have)
	for failed := 0; have < f.Size; {
		n, err := d.stream(ctx, f, have, io.MultiWriter(out, h))
		if have += n; have >= f.Size {
			break
		}
		if failed++; n > 0 {
			failed = 1
		}
		if err == nil {
			err = io.ErrUnexpectedEOF
		}
		if ctx.Err() != nil || permanent(err) || failed >= attempts {
			return err
		}
		d.logf("%s: %v; asking again from %d of %d bytes", f.Path, err, have, f.Size)
		select {
		case <-time.After(time.Duration(failed) * 2 * time.Second):
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	return d.finish(f, out, h, part, name, have)
}

// finish checks the bytes of a whole part and gives it the file's name.
func (d *download) finish(f File, out *os.File, h hash.Hash, part, name string, have int64) error {
	if got := hex.EncodeToString(h.Sum(nil)); have != f.Size || got != f.id() {
		os.Remove(part)
		d.o.Done.Add(-have)
		return fmt.Errorf("the download hashes to %s, Hugging Face records %s", got, f.id())
	}
	if err := out.Sync(); err != nil {
		return err
	}
	if err := os.Rename(part, name); err != nil {
		return err
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	d.mark.Files[f.Path] = f.id()
	return d.mark.write(d.dir)
}

// stream appends the file's bytes from from on to w.
func (d *download) stream(ctx context.Context, f File, from int64, w io.Writer) (int64, error) {
	var parts []string
	for _, p := range strings.Split(f.Path, "/") {
		parts = append(parts, url.PathEscape(p))
	}
	resp, err := d.c.get(ctx, d.m.Repo, "/"+d.m.Repo+"/resolve/"+d.m.Commit+"/"+strings.Join(parts, "/"), from)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	if from > 0 && resp.StatusCode != http.StatusPartialContent {
		// The whole file again: pass over what is there.
		if _, err := io.CopyN(io.Discard, resp.Body, from); err != nil {
			return 0, err
		}
	}
	return io.Copy(w, io.TeeReader(io.LimitReader(resp.Body, f.Size-from), counter{d.o.Done}))
}

func (d *download) logf(format string, args ...any) {
	if d.o.Log != nil {
		d.o.Log(format, args...)
	}
}

type counter struct{ n *atomic.Int64 }

func (c counter) Write(p []byte) (int, error) {
	c.n.Add(int64(len(p)))
	return len(p), nil
}

// hash is what the file's id was made with.
func (f File) hash() hash.Hash {
	if f.SHA256 != "" {
		return sha256.New()
	}
	h := sha1.New() //nolint:gosec // git's blob ids are SHA-1
	fmt.Fprintf(h, "blob %d\x00", f.Size)
	return h
}
