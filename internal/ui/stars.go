package ui

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"time"
)

// repoAPI is what GitHub says about warmctl's repository.
var repoAPI = "https://api.github.com/repos/TensorRails/warmctl"

// starCount is the repository's stars, as GitHub last said.
type starCount struct{ cached[int] }

// answer answers with the stars of the repository for the badge of the
// page, which may ask no other host itself. A host without the internet has
// none to show; it is not asked again for an hour either.
func (s *starCount) answer(w http.ResponseWriter, r *http.Request) error {
	n, _ := s.get(false, time.Hour, func() (int, error) {
		if n, err := askStars(context.WithoutCancel(r.Context())); err == nil {
			return n, nil
		}
		return s.value, nil
	})
	return writeJSON(w, map[string]int{"stars": n})
}

func askStars(ctx context.Context) (int, error) {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, repoAPI, nil)
	if err != nil {
		return 0, err
	}
	req.Header.Set("User-Agent", "warmctl")
	res, err := http.DefaultClient.Do(req)
	if err != nil {
		return 0, err
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		return 0, errors.New(res.Status)
	}
	var repo struct {
		Stars int `json:"stargazers_count"`
	}
	err = json.NewDecoder(res.Body).Decode(&repo)
	return repo.Stars, err
}
