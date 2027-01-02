package ui

import (
	"crypto/subtle"
	"errors"
	"net"
	"net/http"
	"strings"
)

// door lets in who has the token: in a header, or in the cookie that a browser
// gets for it.
type door struct {
	token  string // "": open
	cookie string
}

// name is the cookie's. Browsers keep one jar for all ports of a host, and
// each port may have a page of its own.
func (d door) name(r *http.Request) string {
	if _, port, err := net.SplitHostPort(r.Host); err == nil {
		return d.cookie + "_" + port
	}
	return d.cookie
}

func (d door) signedIn(r *http.Request) bool {
	got, bearer := strings.CutPrefix(r.Header.Get("Authorization"), "Bearer ")
	if c, err := r.Cookie(d.name(r)); err == nil && !bearer {
		got = c.Value
	}
	return d.fits(got)
}

func (d door) fits(got string) bool {
	return subtle.ConstantTimeCompare([]byte(got), []byte(d.token)) == 1
}

func (d door) login(w http.ResponseWriter, r *http.Request) {
	var in struct {
		Token string `json:"token"`
	}
	if err := readJSON(r, &in); err != nil || !d.fits(strings.TrimSpace(in.Token)) {
		writeError(w, http.StatusUnauthorized, errors.New("this is not the token"))
		return
	}
	http.SetCookie(w, &http.Cookie{Name: d.name(r), Value: d.token, Path: "/", HttpOnly: true, Secure: r.TLS != nil,
		SameSite: http.SameSiteStrictMode, MaxAge: 30 * 24 * 3600})
	_ = writeJSON(w, map[string]bool{"ok": true})
}

// behind is fn for those who signed in.
func (d door) behind(fn func(http.ResponseWriter, *http.Request) error) http.HandlerFunc {
	return answer(func(w http.ResponseWriter, r *http.Request) error {
		if d.token != "" && !d.signedIn(r) {
			return refuse(http.StatusUnauthorized, "sign in with the token")
		}
		return fn(w, r)
	})
}
