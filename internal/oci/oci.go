// Package oci moves snapshots through an OCI registry. A file of a snapshot
// is one blob whose digest is the SHA-256 the manifest already records, or,
// above the piece size, consecutive piece blobs (pieces.go). Blobs two
// snapshots share are stored and transferred once, and a pull checks every
// blob as it streams in. manifest.json is the artifact's config.
package oci

import (
	"bytes"
	"context"
	"crypto/tls"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/signal"
	"path"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/opencontainers/go-digest"
	ocispec "github.com/opencontainers/image-spec/specs-go/v1"
	"oras.land/oras-go/v2"
	"oras.land/oras-go/v2/content"
	"oras.land/oras-go/v2/errdef"
	"oras.land/oras-go/v2/registry/remote"
	"oras.land/oras-go/v2/registry/remote/auth"
	"oras.land/oras-go/v2/registry/remote/credentials"
	"oras.land/oras-go/v2/registry/remote/retry"

	"github.com/TensorRails/warmctl/v2/internal/manifest"
	"github.com/TensorRails/warmctl/v2/internal/progress"
	"github.com/TensorRails/warmctl/v2/internal/store"
)

// Media types of a warmctl snapshot artifact.
const (
	ArtifactType = "application/vnd.warmctl.snapshot.v2"
	ConfigType   = "application/vnd.warmctl.snapshot.manifest.v2+json"
	PartType     = "application/vnd.warmctl.weights.part"
	FileType     = "application/vnd.warmctl.file"
	// Scheme prefixes a registry reference on the command line.
	Scheme = "oci://"
)

// Options of a transfer.
type Options struct {
	PlainHTTP   bool
	Concurrency int
	// ChunkSize uploads blobs larger than it in chunks of that size. Zero
	// sends every blob whole, and DefaultChunkSize chunks once a registry
	// refuses a whole blob as too large.
	ChunkSize int64
	// PieceSize splits files larger than it into pieces of that size; zero
	// means DefaultPieceSize.
	PieceSize int64
	// Check, when set, vets the snapshot's manifest after a pull resolves
	// it and before any blob is downloaded: a host that cannot restore it
	// should not fetch hundreds of GiB first.
	Check func(manifest.Manifest) error
	// Arrivals, when set, makes a pull write the output directory in place,
	// file by file, so that a restore can start before the pull ends.
	Arrivals *Arrivals
	Log      func(format string, args ...any)
	// Track, when set, shows a transfer until stop is called.
	Track func(status func() progress.Status) (stop func())
}

func (o Options) track(status func() progress.Status) (stop func()) {
	if o.Track == nil {
		return func() {}
	}
	return o.Track(status)
}

func (o Options) logf(format string, args ...any) {
	if o.Log != nil {
		o.Log(format, args...)
	}
}

func (o Options) workers() int {
	if o.Concurrency > 0 {
		return o.Concurrency
	}
	return 64
}

// pullWorkers defaults higher than push/mirror because object-store registries
// (such as Cloudflare R2 behind registry.warmctl.io) cap per-connection
// download speed well below a GPU node's link.
func (o Options) pullWorkers() int {
	if o.Concurrency > 0 {
		return o.Concurrency
	}
	return 128
}

// sharedTransport is the one transport of the process, so that connections
// to a registry are reused across its repositories.
var sharedTransport = sync.OnceValue(transport)

// transport is tuned for bulk blob transfer. HTTP/1.1, not HTTP/2: HTTP/2
// multiplexes every parallel stream to a host over one TCP connection,
// which caps a transfer at one connection's throughput. Connections stay
// pooled between blobs, so TLS is set up once per worker, and 1 MiB socket
// buffers keep a few large writes per request.
func transport() http.RoundTripper {
	t := http.DefaultTransport.(*http.Transport).Clone()
	t.ForceAttemptHTTP2 = false
	t.TLSNextProto = map[string]func(string, *tls.Conn) http.RoundTripper{}
	// Offer only HTTP/1.1 in ALPN, or an HTTP/2 server answers in frames.
	if t.TLSClientConfig == nil {
		t.TLSClientConfig = &tls.Config{}
	} else {
		t.TLSClientConfig = t.TLSClientConfig.Clone()
	}
	t.TLSClientConfig.NextProtos = []string{"http/1.1"}
	t.MaxIdleConns, t.MaxIdleConnsPerHost = 1024, 1024
	t.ReadBufferSize, t.WriteBufferSize = 1<<20, 1<<20
	t.DisableCompression = true
	return retry.NewTransport(t)
}

// IsRef reports an oci:// reference.
func IsRef(s string) bool { return strings.HasPrefix(s, Scheme) }

// Repository opens the repository of an oci:// reference with the Docker
// credentials of this user, and returns the tag or digest it names.
func Repository(ref string, o Options) (*remote.Repository, string, error) {
	name := strings.TrimPrefix(ref, Scheme)
	repo, err := remote.NewRepository(name)
	if err != nil {
		return nil, "", fmt.Errorf("oci: %w", err)
	}
	repo.PlainHTTP = o.PlainHTTP
	client := &auth.Client{Client: &http.Client{Transport: sharedTransport()}, Cache: auth.NewCache()}
	if creds, err := credentials.NewStoreFromDocker(credentials.StoreOptions{}); err == nil {
		client.Credential = credentials.Credential(creds)
	}
	repo.Client = client
	return repo, repo.Reference.Reference, nil
}

// Push uploads the snapshot in dir and tags it.
func Push(ctx context.Context, target oras.Target, dir, tag string, o Options) (ocispec.Descriptor, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "manifest.json"))
	if err != nil {
		return ocispec.Descriptor{}, err
	}
	m, err := manifest.Read(filepath.Join(dir, "manifest.json"))
	if err != nil {
		return ocispec.Descriptor{}, err
	}
	if m.Encoded() {
		// Blobs are the files' own bytes, named by their digests: an encoded
		// directory would push other bytes under them.
		return ocispec.Descriptor{}, fmt.Errorf("%s stores files encoded (build --compress), for network storage: "+
			"push a snapshot built without --compress", dir)
	}
	src := newSources(dir, m.Files)
	layers, err := describe(ctx, src, o)
	if err != nil {
		return ocispec.Descriptor{}, err
	}
	p := newPusher(target, o)
	sent, err := upload(ctx, p, src, layers, o)
	if err != nil {
		return ocispec.Descriptor{}, err
	}
	config := content.NewDescriptorFromBytes(ConfigType, raw)
	open := func() (io.ReadCloser, error) { return io.NopCloser(bytes.NewReader(raw)), nil }
	if _, err := pushIfMissing(ctx, p, config, open); err != nil {
		return ocispec.Descriptor{}, err
	}
	desc, err := oras.PackManifest(ctx, target, oras.PackManifestVersion1_1, ArtifactType, oras.PackManifestOptions{
		Layers: layers, ConfigDescriptor: &config,
		ManifestAnnotations: map[string]string{ocispec.AnnotationCreated: m.CreatedAt.UTC().Format(time.RFC3339)},
	})
	if err != nil {
		return ocispec.Descriptor{}, err
	}
	if tag != "" {
		if err := target.Tag(ctx, desc, tag); err != nil {
			return ocispec.Descriptor{}, err
		}
	}
	o.logf("pushed %s: %d files in %d blobs, %d uploaded, %.2f GiB sent", desc.Digest, len(m.Files),
		len(distinct(layers)), sent.blobs,
		float64(sent.bytes)/(1<<30))
	return desc, nil
}

func layer(f manifest.File) ocispec.Descriptor {
	media := FileType
	if f.Role == manifest.RoleWeights {
		media = PartType
	}
	return ocispec.Descriptor{
		MediaType: media, Digest: digest.Digest("sha256:" + f.SHA256), Size: f.Size,
		Annotations: map[string]string{ocispec.AnnotationTitle: f.Path},
	}
}

type tally struct {
	mu           sync.Mutex
	blobs, bytes int64
}

func (t *tally) add(n int64) {
	t.mu.Lock()
	t.blobs++
	t.bytes += n
	t.mu.Unlock()
}

func upload(ctx context.Context, p *pusher, src sources, layers []ocispec.Descriptor,
	o Options) (*tally, error) {
	sent, checked := &tally{}, &tally{}
	unique := distinct(layers)
	var total int64
	for _, d := range unique {
		total += d.Size
	}
	defer meter(o, "pushed", total, checked)()
	err := parallel(ctx, len(unique), o.workers(), func(i int) error {
		d := unique[i]
		uploaded, err := pushIfMissing(ctx, p, d, src.open(d))
		if uploaded {
			sent.add(d.Size)
		}
		if err == nil {
			checked.add(d.Size)
		}
		return err
	})
	return sent, err
}

// distinct keeps the first layer of every digest: two ranks can export
// byte-identical parts, and one transfer serves both.
func distinct(layers []ocispec.Descriptor) []ocispec.Descriptor {
	seen := map[digest.Digest]bool{}
	var out []ocispec.Descriptor
	for _, d := range layers {
		if !seen[d.Digest] {
			seen[d.Digest] = true
			out = append(out, d)
		}
	}
	return out
}

// pushIfMissing uploads a blob unless the target has it.
func pushIfMissing(ctx context.Context, p *pusher, d ocispec.Descriptor,
	open func() (io.ReadCloser, error)) (bool, error) {
	if ok, err := p.target.Exists(ctx, d); err != nil || ok {
		return false, err
	}
	err := p.push(ctx, d, open)
	if errors.Is(err, errdef.ErrAlreadyExists) {
		return false, nil
	}
	return err == nil, err
}

// Pull fetches the snapshot ref names into the store and links it into
// output, which must not exist. When s.Root is empty, Pull writes directly
// into a resumable staging directory beside output without a blob store.
// It returns the snapshot's manifest.
func Pull(ctx context.Context, target oras.Target, ref, output string, s store.Store,
	o Options) (m manifest.Manifest, err error) {
	defer func() { o.Arrivals.End(err) }()
	desc, am, m, config, err := resolve(ctx, target, ref)
	if err != nil {
		return m, err
	}
	files, err := plan(m, am.Layers)
	if err != nil {
		return m, err
	}
	if o.Check != nil {
		if err := o.Check(m); err != nil {
			return m, err
		}
	}
	st, err := initPullState(s, output, m.Files)
	if err != nil {
		return m, err
	}
	release, err := claimOutput(output)
	if err != nil {
		return m, err
	}
	defer release()
	dir, err := pullDir(ctx, output, desc.Digest.String(), m.Files, o, &st)
	if err != nil {
		return m, err
	}
	pulled := false
	defer func() {
		if !pulled && !st.direct {
			os.RemoveAll(dir)
		}
	}()
	o.Arrivals.Begin(output, m, config)
	got := &tally{}
	dl := newDownloader(ctx, target, s, dir, o, got, st)
	if err := dl.run(m, arrivalOrder(m, files), o); err != nil {
		return m, err
	}
	saveDigests(dir, m.Files, am.Layers)
	if err := complete(dir, output, config); err != nil {
		return m, err
	}
	if st.direct {
		// Only now: a pull that could not move dir into place resumes from it.
		os.Remove(filepath.Join(output, directRefFile))
	}
	pulled = true
	o.logf("pulled %s into %s: %d files in %d blobs, %d downloaded, %.2f GiB", desc.Digest, output,
		len(m.Files), len(distinct(am.Layers)), got.blobs, float64(got.bytes)/(1<<30))
	return m, nil
}

type pullState struct {
	direct   bool
	present  map[string]bool
	existing map[string]string
	partial  map[string]bool
	resumed  int64
}

func initPullState(s store.Store, output string, files []manifest.File) (pullState, error) {
	st := pullState{direct: s.Root == ""}
	if !st.direct {
		st.present, st.partial = scanStore(s)
		if err := roomFor(s.Blobs(), s.Root, files, st.present, 0); err != nil {
			return st, err
		}
	}
	return st, os.MkdirAll(filepath.Dir(output), 0o755)
}

// pullDir prepares the directory a pull fills: a temporary one for a store
// pull, output itself when Arrivals streams into a restore, or a resumable
// staging directory beside output for a direct pull.
func pullDir(ctx context.Context, output, digestStr string, files []manifest.File, o Options,
	st *pullState) (string, error) {
	if st.direct {
		parent := filepath.Dir(output)
		dir, p, ex, part, res, onDisk, err := prepareDirect(ctx, output, digestStr, files, o.pullWorkers())
		if err != nil {
			return "", err
		}
		if err := roomFor(parent, parent, files, p, onDisk); err != nil {
			if res == 0 && onDisk == 0 {
				os.RemoveAll(dir)
			}
			return "", err
		}
		st.present, st.existing, st.partial, st.resumed = p, ex, part, res
		return dir, nil
	}
	if o.Arrivals == nil {
		return os.MkdirTemp(filepath.Dir(output), ".pull-")
	}
	return output, os.Mkdir(output, 0o755)
}

func newDownloader(ctx context.Context, target oras.Target, s store.Store, dir string, o Options, got *tally,
	st pullState) *downloader {
	fsPath := dir
	if !st.direct {
		fsPath = s.Blobs()
	}
	return &downloader{
		ctx:       ctx,
		target:    stallGuard{target, stallAfter},
		s:         s,
		direct:    st.direct,
		networkFS: isNetworkFS(fsPath),
		directIO:  useDirectIO(fsPath) && o.Arrivals == nil,
		dir:       dir,
		arrivals:  o.Arrivals,
		got:       got,
		present:   st.present,
		existing:  st.existing,
		partial:   st.partial,
		resumed:   st.resumed,
		dirs:      &dirCache{},
		seen:      map[string]bool{},
		waiting:   map[string][]manifest.File{},
		written:   map[string]string{},
	}
}

// run brings every file the destination lacks into it: whole-file blobs stream
// in, bundles split concurrently, and pieces are interleaved across active
// files so workers do not contend on one file's inode lock.
func (dl *downloader) run(m manifest.Manifest, files []fileLayers, o Options) error {
	defer dl.abort(o)
	workers := o.pullWorkers()
	dl.restoreFirst(files)
	jobs, launch, err := dl.buildJobs(m, files, workers)
	if err != nil {
		return err
	}
	if dl.resumed > 0 {
		o.logf("resuming: %.2f GiB of pieces are left from an earlier pull", gib(dl.resumed))
	}
	if len(dl.already) > 0 {
		if err := parallel(dl.ctx, len(dl.already), workers, func(i int) error {
			return dl.placePresent(dl.already[i])
		}); err != nil {
			return err
		}
	}
	stop := meter(o, "pulled", dl.total, dl.got)
	err = dl.transfer(jobs, launch, workers)
	stop()
	if err != nil {
		return err
	}
	if dl.s.Lazy {
		dl.arrivals.engine.wait(dl.ctx, engineWait)
	}
	// What an earlier pull left may not be on disk either.
	size, start := gib(dl.got.bytes+dl.resumed), time.Now()
	stop = o.track(func() progress.Status {
		return progress.Status{Text: fmt.Sprintf("syncing %.1f GiB to disk", size)}
	})
	err = dl.commit(workers)
	stop()
	if err != nil {
		return err
	}
	o.logf("synced %.2f GiB to disk in %.1fs", size, time.Since(start).Seconds())
	return nil
}

// restoreFirst decides whether the disk is the restore's until the engine is
// awake. Writing the snapshot back meanwhile makes Docker, which syncs to start
// the receiver, and CRIU, which reads the engine image, wait for most of the
// download. So the files stay in memory, which the restore reads them from
// anyway, if the kernel lets that many wait; of a larger snapshot it writes
// back all along, and then the sooner the better.
func (dl *downloader) restoreFirst(files []fileLayers) {
	if dl.arrivals == nil || dl.networkFS {
		return
	}
	var bytes int64
	for _, fl := range files {
		for _, l := range fl.layers {
			bytes += l.Size
		}
	}
	dl.s.Lazy = bytes <= dirtyLimit()
}

// transfer runs the jobs. When the restore goes first, it runs the first
// launch of them by themselves, for the receiver to start on an idle disk.
func (dl *downloader) transfer(jobs []func() error, launch, workers int) error {
	if dl.s.Lazy && launch < len(jobs) {
		if err := parallel(dl.ctx, launch, workers, func(i int) error { return jobs[i]() }); err != nil {
			return err
		}
		dl.arrivals.receiver.wait(dl.ctx, receiverWait)
		jobs = jobs[launch:]
	}
	return parallel(dl.ctx, len(jobs), workers, func(i int) error { return jobs[i]() })
}

type pendingPiece struct {
	asm    *assembly
	layers []ocispec.Descriptor
}

// buildJobs schedules transfers in tier order (preserving launch/first/weights
// when Arrivals is set, or one tier otherwise), interleaving pieces across
// distinct files and resuming any partial assemblies in parallel. The first
// launch jobs bring the launch tier.
func (dl *downloader) buildJobs(m manifest.Manifest, files []fileLayers, workers int) (
	jobs []func() error, launch int, err error) {
	var tiers map[string]int
	if dl.arrivals != nil {
		tiers = fileTiers(m)
	}
	var nonPiece [3][]func() error
	var pieceLists [3][]pendingPiece
	var toResume []pendingPiece
	for _, fl := range files {
		tier := 0
		if tiers != nil {
			tier = layerTier(tiers, fl)
		}
		if fl.layers[0].MediaType != PieceType {
			if job := dl.nonPieceJob(fl); job != nil {
				nonPiece[tier] = append(nonPiece[tier], job)
			}
			continue
		}
		a, ok, err := dl.prepareAssembly(fl.files[0])
		if err != nil || !ok {
			if err != nil {
				return nil, 0, err
			}
			continue
		}
		p := pendingPiece{asm: a, layers: fl.layers}
		pieceLists[tier] = append(pieceLists[tier], p)
		if dl.partial[fl.files[0].SHA256] {
			toResume = append(toResume, p)
		}
	}
	if err := dl.resumeAssemblies(toResume, workers); err != nil {
		return nil, 0, err
	}
	return dl.assembleJobList(nonPiece, pieceLists, workers)
}

func (dl *downloader) resumeAssemblies(toResume []pendingPiece, workers int) error {
	if len(toResume) == 0 {
		return nil
	}
	sub := max(workers/len(toResume), 1)
	return parallel(dl.ctx, len(toResume), workers, func(i int) error {
		if err := toResume[i].asm.ensureOpen(); err != nil {
			return err
		}
		toResume[i].asm.resume(dl.ctx, toResume[i].layers, sub)
		return nil
	})
}

func (dl *downloader) assembleJobList(nonPiece [3][]func() error, pieceLists [3][]pendingPiece,
	workers int) (jobs []func() error, launch int, err error) {
	for tier := range nonPiece {
		jobs = append(jobs, nonPiece[tier]...)
		queues := make([][]func() error, 0, len(pieceLists[tier]))
		for _, p := range pieceLists[tier] {
			q, err := dl.pieceJobs(p.asm, p.layers)
			if err != nil {
				return nil, 0, err
			}
			if len(q) > 0 {
				queues = append(queues, q)
			}
		}
		jobs = append(jobs, interleave(queues, workers, dl.arrivals == nil)...)
		if tier == 0 {
			launch = len(jobs)
		}
	}
	return jobs, launch, nil
}

// complete writes manifest.json, which makes dir a snapshot, and moves a
// temporary dir into place as output.
func complete(dir, output string, config []byte) error {
	if err := os.WriteFile(filepath.Join(dir, "manifest.json"), config, 0o644); err != nil {
		return err
	}
	if dir == output {
		return nil
	}
	if err := os.Chmod(dir, 0o755); err != nil {
		return err
	}
	return os.Rename(dir, output)
}

type downloader struct {
	ctx       context.Context
	target    oras.ReadOnlyTarget
	s         store.Store
	direct    bool
	networkFS bool
	directIO  bool
	dir       string
	arrivals  *Arrivals
	got       *tally
	present   map[string]bool
	existing  map[string]string // direct resume: sha -> path already verified in dir
	partial   map[string]bool   // assemblies with prior state on disk
	dirs      *dirCache
	seen      map[string]bool
	already   []manifest.File // files already present to link in parallel
	asms      []*assembly
	total     int64
	resumed   int64
	mu        sync.Mutex
	waiting   map[string][]manifest.File // by SHA-256: files to link once their bytes are checked
	written   map[string]string          // by SHA-256: files written and checked, for the store to claim
	finished  []*assembly                // assembled and checked, for the store to claim
}

// A pull syncs nothing until every blob is written, then the filesystem
// once: a sync per blob would make each wait for the writeback of all the
// others (ext4 commits in order), and with them any other process's, such
// as `docker create` for a receiver that starts during the pull. The store
// claims a blob only after that sync, so it never holds a blob that is not
// on disk.

// write streams a blob's bytes into the store (or directly into dir in direct
// mode), checked, and links the files waiting for them. A second copy, from a
// retried bundle, is dropped.
func (dl *downloader) write(sha string, r io.Reader, size int64) error {
	if dl.direct {
		return dl.writeDirect(sha, r, size)
	}
	name, err := dl.s.Write(dl.ctx, r, sha, size)
	if err != nil {
		return err
	}
	dl.mu.Lock()
	_, dup := dl.written[sha]
	if !dup {
		dl.written[sha] = name
	}
	dl.mu.Unlock()
	if dup {
		return os.Remove(name)
	}
	return dl.checked(sha, name)
}

func (dl *downloader) writeDirect(sha string, r io.Reader, size int64) error {
	dl.mu.Lock()
	if _, dup := dl.written[sha]; dup {
		dl.mu.Unlock()
		return nil
	}
	files := dl.waiting[sha]
	dl.mu.Unlock()
	if len(files) == 0 {
		return nil
	}
	dst, err := under(dl.dir, files[0].Path)
	if err != nil {
		return err
	}
	if err := mkdirCached(dl.dirs, filepath.Dir(dst)); err != nil {
		return err
	}
	if err := store.WriteFile(dl.ctx, dst, r, sha, size); err != nil {
		return err
	}
	dl.mu.Lock()
	dl.written[sha] = dst
	files = dl.waiting[sha]
	delete(dl.waiting, sha)
	dl.mu.Unlock()
	return dl.linkDirect(dst, files)
}

func (dl *downloader) linkDirect(src string, files []manifest.File) error {
	for _, f := range files {
		dst, err := under(dl.dir, f.Path)
		if err != nil {
			return err
		}
		if dst != src {
			if err := mkdirCached(dl.dirs, filepath.Dir(dst)); err != nil {
				return err
			}
			if err := linkReplace(dl.ctx, src, dst, f.SHA256); err != nil {
				return err
			}
		}
		dl.arrivals.Arrived(f.Path)
	}
	return nil
}

// hardLink is os.Link; a test makes it fail as a share without hard links does.
var hardLink = os.Link

// linkReplace makes dst a hard link to src, whose bytes hash to sha, or a
// copy of it on a share that has no hard links or allows no more of them.
func linkReplace(ctx context.Context, src, dst, sha string) error {
	err := hardLink(src, dst)
	if err == nil {
		return nil
	}
	if rmErr := os.Remove(dst); rmErr != nil && !errors.Is(rmErr, os.ErrNotExist) {
		return rmErr
	}
	if errors.Is(err, os.ErrExist) && hardLink(src, dst) == nil {
		return nil
	}
	return store.CopyAs(ctx, src, sha, dst)
}

// has reports a blob this pull wrote or already has.
func (dl *downloader) has(sha string) bool {
	dl.mu.Lock()
	_, ok := dl.written[sha]
	dl.mu.Unlock()
	return ok || dl.present[sha]
}

// commit syncs what the pull wrote, makes it blobs of the store in parallel,
// and links any files that waited for the store.
func (dl *downloader) commit(workers int) error {
	if dl.direct {
		for sha, fs := range dl.waiting {
			return fmt.Errorf("oci: %s (%s) was never stored", fs[0].Path, sha)
		}
		if err := store.SyncDir(dl.ctx, dl.dir); err != nil {
			return err
		}
		os.RemoveAll(filepath.Join(dl.dir, directPiecesDir))
		return nil
	}
	if err := dl.s.Sync(dl.ctx); err != nil {
		return err
	}
	type pair struct{ sha, name string }
	claims := make([]pair, 0, len(dl.written))
	for sha, name := range dl.written {
		claims = append(claims, pair{sha, name})
	}
	if err := parallel(dl.ctx, len(claims), workers, func(i int) error {
		if err := dl.s.Claim(claims[i].name, claims[i].sha); err != nil {
			return err
		}
		dl.mu.Lock()
		delete(dl.written, claims[i].sha)
		dl.mu.Unlock()
		return nil
	}); err != nil {
		return err
	}
	asms := dl.finished
	if err := parallel(dl.ctx, len(asms), workers, func(i int) error {
		return asms[i].finish(dl.ctx, dl.s)
	}); err != nil {
		return err
	}
	dl.finished = nil
	wait := make([]string, 0, len(dl.waiting))
	for sha := range dl.waiting {
		wait = append(wait, sha)
	}
	if err := parallel(dl.ctx, len(wait), workers, func(i int) error {
		return dl.stored(wait[i])
	}); err != nil {
		return err
	}
	for sha, fs := range dl.waiting {
		return fmt.Errorf("oci: %s (%s) was never stored", fs[0].Path, sha)
	}
	return nil
}

// need claims a file the destination lacks, once per SHA-256. A file already
// present is queued to link in parallel; any other waits for its blob.
func (dl *downloader) need(f manifest.File) bool {
	if !dl.seen[f.SHA256] && dl.present[f.SHA256] {
		dl.already = append(dl.already, f)
		return false
	}
	dl.waiting[f.SHA256] = append(dl.waiting[f.SHA256], f)
	if dl.seen[f.SHA256] {
		return false
	}
	dl.seen[f.SHA256] = true
	return true
}

func (dl *downloader) placePresent(f manifest.File) error {
	if dl.direct {
		src := dl.existing[f.SHA256]
		return dl.linkDirect(src, []manifest.File{f})
	}
	return dl.place(f)
}

// checked links the files waiting for sha to name, which holds their bytes,
// checked, before the pull syncs them and the store claims them: a restore
// that follows the pull reads them from memory while the disk catches up. A
// file it cannot link there, on another filesystem, waits for the blob
// (stored).
func (dl *downloader) checked(sha, name string) error {
	dl.mu.Lock()
	files := dl.waiting[sha]
	delete(dl.waiting, sha)
	dl.mu.Unlock()
	var left []manifest.File
	for _, f := range files {
		dst, err := under(dl.dir, f.Path)
		if err != nil {
			return err
		}
		if err := mkdirCached(dl.dirs, filepath.Dir(dst)); err != nil {
			return err
		}
		if os.Link(name, dst) != nil {
			left = append(left, f)
			continue
		}
		dl.arrivals.Arrived(f.Path)
	}
	if len(left) > 0 {
		dl.mu.Lock()
		dl.waiting[sha] = append(dl.waiting[sha], left...)
		dl.mu.Unlock()
	}
	return nil
}

// stored links the files still waiting for the blob of sha, once it is one.
func (dl *downloader) stored(sha string) error {
	dl.mu.Lock()
	files := dl.waiting[sha]
	delete(dl.waiting, sha)
	dl.mu.Unlock()
	for _, f := range files {
		if err := dl.place(f); err != nil {
			return err
		}
	}
	return nil
}

// place links a stored file into the snapshot directory.
func (dl *downloader) place(f manifest.File) error {
	dst, err := under(dl.dir, f.Path)
	if err != nil {
		return err
	}
	if err := mkdirCached(dl.dirs, filepath.Dir(dst)); err != nil {
		return err
	}
	if err := dl.s.Link(dl.ctx, f.SHA256, dst); err != nil {
		return err
	}
	dl.arrivals.Arrived(f.Path)
	return nil
}

// makeJob builds a retried transfer job counted once done, followed by then.
func (dl *downloader) makeJob(size int64, fn, then func() error) func() error {
	dl.total += size
	return func() error {
		err := retryBlob(dl.ctx, fn)
		if err == nil {
			dl.got.add(size)
			err = then()
		}
		return err
	}
}

// retryBlob runs a blob's transfer again after a transient failure: a 5xx,
// a reset or stalled connection, a body cut short. Each attempt starts the
// blob over; a piece is rewritten in place, a bundle skips the files it
// stored.
func retryBlob(ctx context.Context, fn func() error) error {
	for failures := 0; ; {
		err := fn()
		if err == nil || ctx.Err() != nil || !retryable(err) {
			return err
		}
		if failures++; failures > chunkRetries {
			return err
		}
		if err := sleep(ctx, chunkBackoff<<(failures-1)); err != nil {
			return err
		}
	}
}

func (dl *downloader) nonPieceJob(fl fileLayers) func() error {
	if fl.layers[0].MediaType == BundleType {
		return dl.bundleJob(fl)
	}
	d, f := fl.layers[0], fl.files[0]
	if !dl.need(f) {
		return nil
	}
	return dl.makeJob(d.Size, func() error { return fetch(dl.ctx, dl.target, d, dl.write) }, func() error { return nil })
}

func (dl *downloader) bundleJob(fl fileLayers) func() error {
	want := map[string]bool{}
	for _, f := range fl.files {
		if dl.need(f) {
			want[f.SHA256] = true
		}
	}
	if len(want) == 0 {
		return nil
	}
	d := fl.layers[0]
	return dl.makeJob(d.Size, func() error {
		return fetchBundle(dl.ctx, dl.target, d, fl.files, want, dl.has, dl.write)
	}, func() error { return nil })
}

func (dl *downloader) prepareAssembly(f manifest.File) (*assembly, bool, error) {
	if !dl.need(f) {
		return nil, false, nil
	}
	var dst, journal string
	if dl.direct {
		var err error
		if dst, err = under(dl.dir, f.Path); err != nil {
			return nil, false, err
		}
		journal = filepath.Join(dl.dir, directPiecesDir, f.SHA256)
	} else {
		dst = filepath.Join(dl.s.Blobs(), ".assemble-"+f.SHA256)
		journal = dst + ".pieces"
	}
	a := newLazyAssembly(dst, journal, !dl.direct, dl.directIO, dl.dirs, f)
	a.lazy = dl.s.Lazy
	dl.asms = append(dl.asms, a)
	return a, true, nil
}

func (dl *downloader) pieceJobs(a *assembly, layers []ocispec.Descriptor) ([]func() error, error) {
	f := a.file
	finish := func() error {
		if a.left.Add(-1) > 0 {
			return nil
		}
		if err := a.markComplete(dl.direct, dl.networkFS && !dl.direct); err != nil {
			return err
		}
		if dl.direct {
			os.Remove(a.journalPath)
			dl.mu.Lock()
			dl.written[f.SHA256] = a.path
			files := dl.waiting[f.SHA256]
			delete(dl.waiting, f.SHA256)
			dl.mu.Unlock()
			return dl.linkDirect(a.path, files)
		}
		dl.mu.Lock()
		dl.finished = append(dl.finished, a)
		dl.mu.Unlock()
		return dl.checked(f.SHA256, a.path)
	}
	a.left.Store(1)
	var jobs []func() error
	for _, d := range layers {
		if a.done[pieceOffset(d)] {
			dl.resumed += d.Size
			continue
		}
		a.left.Add(1)
		jobs = append(jobs, dl.makeJob(d.Size, func() error { return a.fetchPiece(dl.ctx, dl.target, d) }, finish))
	}
	return jobs, finish()
}

// abort keeps what a failed pull got for the next one: the blobs written,
// once synced, become the store's, and each assembly stays to resume.
// After an interrupt that sync still runs, until another one: then the blobs
// are given up. The caller cleans up either way.
func (dl *downloader) abort(o Options) {
	if !dl.direct {
		synced := false
		if len(dl.written) > 0 {
			ctx, stop := signal.NotifyContext(context.WithoutCancel(dl.ctx), os.Interrupt, syscall.SIGTERM)
			defer stop()
			if dl.ctx.Err() != nil {
				o.logf("interrupted: syncing what was pulled for the next pull to resume; interrupt again to drop it and quit")
			}
			synced = dl.s.Sync(ctx) == nil
		}
		for sha, name := range dl.written {
			if !synced || dl.s.Claim(name, sha) != nil {
				os.Remove(name)
			}
		}
	}
	for _, a := range dl.asms {
		a.abort()
	}
}

// resolve fetches and checks the artifact manifest and its config, the
// snapshot's manifest.json.
func resolve(ctx context.Context, target oras.ReadOnlyTarget, ref string) (ocispec.Descriptor, ocispec.Manifest,
	manifest.Manifest, []byte, error) {
	var am ocispec.Manifest
	var m manifest.Manifest
	desc, err := target.Resolve(ctx, ref)
	if err != nil {
		return desc, am, m, nil, fmt.Errorf("oci: resolve %s: %w", ref, err)
	}
	raw, err := content.FetchAll(ctx, target, desc)
	if err != nil {
		return desc, am, m, nil, err
	}
	if err := json.Unmarshal(raw, &am); err != nil {
		return desc, am, m, nil, err
	}
	if am.ArtifactType != ArtifactType || am.Config.MediaType != ConfigType {
		return desc, am, m, nil, fmt.Errorf("oci: %s is a %q, not a warmctl snapshot", ref, am.ArtifactType)
	}
	config, err := content.FetchAll(ctx, target, am.Config)
	if err != nil {
		return desc, am, m, nil, err
	}
	if err := json.Unmarshal(config, &m); err != nil {
		return desc, am, m, nil, err
	}
	if err := m.Validate(); err != nil {
		return desc, am, m, nil, err
	}
	_, err = plan(m, am.Layers)
	return desc, am, m, config, err
}

// fetch hands a whole-file blob to write.
func fetch(ctx context.Context, target oras.ReadOnlyTarget, d ocispec.Descriptor,
	write func(sha string, r io.Reader, size int64) error) error {
	rc, err := target.Fetch(ctx, d)
	if err != nil {
		return err
	}
	defer rc.Close()
	return write(d.Digest.Encoded(), rc, d.Size)
}

// under is where a snapshot file of path p lives in dir.
func under(dir, p string) (string, error) {
	if p == "" || path.IsAbs(p) || path.Clean(p) != p || strings.HasPrefix(p, "../") {
		return "", fmt.Errorf("oci: file path %q", p)
	}
	return filepath.Join(dir, filepath.FromSlash(p)), nil
}

// Tags lists a repository's tags.
func Tags(ctx context.Context, repo *remote.Repository) ([]string, error) {
	var out []string
	err := repo.Tags(ctx, "", func(tags []string) error {
		out = append(out, tags...)
		return nil
	})
	return out, err
}

func parallel(ctx context.Context, n, workers int, fn func(int) error) error {
	jobs := make(chan int)
	errs := make([]error, n)
	var wg sync.WaitGroup
	for w := 0; w < min(workers, max(n, 1)); w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range jobs {
				errs[i] = fn(i)
			}
		}()
	}
	for i := 0; i < n && ctx.Err() == nil; i++ {
		jobs <- i
	}
	close(jobs)
	wg.Wait()
	if err := ctx.Err(); err != nil {
		return err
	}
	return errors.Join(errs...)
}
