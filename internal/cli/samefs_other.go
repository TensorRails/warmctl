//go:build !unix

package cli

func sameFS(string, string) bool { return true }
