package run

import (
	"fmt"
	"io/fs"
	"path/filepath"
	"strings"
)

// CheckLinks refuses a model directory whose files link outside it, as those
// of the Hugging Face cache do: only the directory itself is mounted into a
// container, where such links lead nowhere.
func CheckLinks(dir string) error {
	root, err := filepath.EvalSymlinks(dir)
	if err != nil {
		return err
	}
	return filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.Type()&fs.ModeSymlink == 0 {
			return err
		}
		target, err := filepath.EvalSymlinks(p)
		if err != nil {
			return err
		}
		if rel, err := filepath.Rel(root, target); err != nil || rel == ".." ||
			strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
			return fmt.Errorf("%s links to %s, outside the model directory, which a container does not see. "+
				"Get the files themselves: hf download MODEL --local-dir DIR, or cp -rL", p, target)
		}
		return nil
	})
}
