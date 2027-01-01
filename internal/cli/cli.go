// Package cli is the warmctl command line.
package cli

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"

	"github.com/TensorRails/warmctl/v2"
	"github.com/TensorRails/warmctl/v2/internal/agent"
	"github.com/TensorRails/warmctl/v2/internal/host"
	"github.com/TensorRails/warmctl/v2/internal/profile"
)

const usage = `usage: warmctl <command> [flags]

  build         snapshot a warmed engine (aliases: snapshot, bake)
  up            serve a snapshot: a directory, a NAME[:TAG] of the registry or
                oci://REGISTRY/REPO[:TAG], pulled first when needed (alias: restore)
  ps            list the instances serving on this host
  down          stop an instance (alias: stop)
  images        list the snapshots on this host, or a model's tags in the
                registry: images NAME (alias: ls)
  catalog       list the registry's models this host can restore
  push|pull     move snapshots through an OCI registry or a directory (dir:PATH)
  mirror        copy models into another registry or a directory (a shared cache)
  verify        check a snapshot directory against its manifest
  compress      copy a snapshot directory with its images and weights stored as
                zstd frames, for network storage (as build --compress)
  gc            remove blobs no recorded snapshot uses
  doctor        check this host
  ui            serve the web console: all of the above in a browser
  hardware      list the GPU models snapshots support and mark this host's
  profile       inspect profiles: list, check, show ID, argv ID
  agent         container side of build and up (internal)
  version       print warmctl's version

warmctl help COMMAND shows a command's arguments, flags and examples.
`

// aliases are the old and the short names of commands.
var aliases = map[string]string{
	"snapshot": "build", "bake": "build", "restore": "up", "stop": "down", "ls": "images",
}

// canonical is the name a command goes by in its help.
func canonical(name string) string {
	if of, ok := aliases[name]; ok {
		return of
	}
	return name
}

// commandNames are the names a user may type, aliases left out.
func commandNames() []string {
	names := []string{"build", "profile", "ui", "version", "help"}
	for name := range commands {
		if aliases[name] == "" {
			names = append(names, name)
		}
	}
	slices.Sort(names)
	return names
}

// commands are the commands that take the context, their arguments and both
// streams, by name and alias.
var commands = map[string]func(context.Context, []string, io.Writer, io.Writer) error{
	"up":       runUp,
	"restore":  runUp,
	"down":     runDown,
	"stop":     runDown,
	"ps":       runPs,
	"verify":   runVerify,
	"compress": runCompress,
	"gc":       runGC,
	"push":     runPush,
	"pull":     runPull,
	"mirror":   runMirror,
	"catalog":  runCatalog,
	"images":   runImages,
	"ls":       runImages,
	"doctor":   runDoctor,
	"hardware": runHardware,
}

// Run executes args and returns the process exit code.
func Run(ctx context.Context, args []string, stdout, stderr io.Writer, version string) int {
	if len(args) == 0 {
		fmt.Fprint(stderr, usage)
		return 2
	}
	var err error
	switch args[0] {
	case "version", "--version":
		fmt.Fprintln(stdout, "warmctl", version)
	case "profile":
		err = runProfile(args[1:], stdout)
	case "agent":
		err = runAgent(ctx, args[1:], stderr)
	case host.PeerProbeCommand:
		// The child of host.ProbePeers (internal).
		err = host.RunPeerProbe(args[1:], stdout)
	case "build", "snapshot", "bake":
		err = runBuild(ctx, args[1:], stdout, version)
	case "ui":
		err = runUI(ctx, args[1:], stdout, version)
	case "help", "-h", "--help":
		if len(args) > 1 && args[1] != "help" && !strings.HasPrefix(args[1], "-") {
			return Run(ctx, []string{args[1], "--help"}, stdout, stderr, version)
		}
		fmt.Fprint(stdout, usage)
	default:
		cmd, ok := commands[args[0]]
		if !ok {
			fmt.Fprintf(stderr, "error: unknown command %q", args[0])
			if near := nearest(args[0]); near != "" {
				fmt.Fprintf(stderr, "; did you mean %q?", near)
			}
			fmt.Fprintln(stderr, "\n`warmctl help` lists the commands")
			return 2
		}
		err = cmd(ctx, args[1:], stdout, stderr)
	}
	return report(err, canonical(args[0]), stdout, stderr)
}

// report prints how the command ended, and its help if it was asked for,
// and returns the exit code: 2 for a command line warmctl cannot take, 1
// for a command that failed.
func report(err error, command string, stdout, stderr io.Writer) int {
	var help helpError
	var use usageError
	switch {
	case err == nil:
		return 0
	case errors.As(err, &help):
		printHelp(stdout, help.fs)
		return 0
	case errors.As(err, &use):
		fmt.Fprintf(stderr, "error: %v\n`warmctl %s --help` shows its arguments and flags\n", err, command)
		return 2
	}
	fmt.Fprintln(stderr, "error:", err)
	return 1
}

func runProfile(args []string, stdout io.Writer) error {
	fs := newFlags("profile")
	dir := fs.String("dir", "", "extra directory of profile YAML files")
	rest, err := profileArgs(positionals(fs, args))
	if err != nil {
		return err
	}
	var dirs []string
	if *dir != "" {
		if _, err := os.Stat(*dir); err != nil {
			return fmt.Errorf("--dir: %w", err)
		}
		dirs = []string{*dir}
	}
	loader := profileLoader(dirs)
	defaults, err := loader.Defaults()
	if err != nil {
		return err
	}
	switch rest[0] {
	case "list":
		ids, err := loader.IDs()
		if err != nil {
			return err
		}
		for _, id := range ids {
			fmt.Fprintln(stdout, id)
		}
		return nil
	case "check":
		return checkProfiles(loader, defaults, stdout)
	case "show", "argv":
		p, err := loader.Load(rest[1])
		if err != nil {
			return err
		}
		if defaults, err = loader.DefaultsFor(p); err != nil {
			return err
		}
		launch, err := profile.Resolve(defaults, p)
		if err != nil {
			return err
		}
		if rest[0] == "argv" {
			fmt.Fprintln(stdout, strings.Join(launch.Argv, " "))
			return nil
		}
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(struct {
			profile.Launch
			Warmup []profile.WarmupCase `json:"warmup_cases"`
		}{launch, launch.WarmupCases()})
	}
	return nil
}

// profileArgs checks profile's arguments: a command, and an id for those
// that take one.
func profileArgs(args []string, err error) ([]string, error) {
	if err != nil {
		return nil, err
	}
	if len(args) == 0 {
		return nil, usagef("profile needs list, check, show ID or argv ID")
	}
	switch args[0] {
	case "list", "check":
		if len(args) > 1 {
			return nil, unexpected(args[1])
		}
	case "show", "argv":
		if len(args) != 2 {
			return nil, usagef("profile %s needs one profile id or YAML path", args[0])
		}
	default:
		return nil, usagef("unknown profile command %q", args[0])
	}
	return args, nil
}

func checkProfiles(loader profile.Loader, defaults profile.Profile, stdout io.Writer) error {
	table, err := loader.Hardware()
	if err != nil {
		return err
	}
	ids, err := loader.IDs()
	if err != nil {
		return err
	}
	for _, id := range ids {
		p, err := loader.Load(id)
		if err != nil {
			return err
		}
		base := defaults
		if table.VendorOf(p) != "" {
			if base, err = loader.DefaultsFor(p); err != nil {
				return err
			}
		}
		launch, err := profile.Resolve(base, p)
		if err != nil {
			return err
		}
		for _, hw := range launch.Profile.Hardware {
			if _, ok := table.ByID(hw); !ok {
				return fmt.Errorf("profile %s: unknown hardware %q", id, hw)
			}
		}
		fmt.Fprintf(stdout, "ok %-32s ranks=%-2d graphs=%-3d warmup=%-3d argv=%d\n", id,
			launch.Profile.Parallel.Ranks(), len(launch.CaptureSizes), len(launch.WarmupCases()), len(launch.Argv))
	}
	return nil
}

func runAgent(ctx context.Context, args []string, stderr io.Writer) error {
	fs := newFlags("agent")
	config := fs.String("config", "", "agent config written by the host")
	if err := flagsOnly(fs, args); err != nil {
		return err
	}
	if *config == "" {
		return usagef("agent needs --config")
	}
	return agent.Run(ctx, *config, stderr)
}

func profileLoader(dirs []string) profile.Loader {
	return profile.Loader{Assets: warmctl.Assets, Dirs: dirs}
}
