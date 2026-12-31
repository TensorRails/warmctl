package snapshot

import (
	"fmt"
	"testing"

	"github.com/TensorRails/warmctl/v2/internal/host"
	"github.com/TensorRails/warmctl/v2/internal/profile"
)

// A build without --gpus takes free GPUs of a model its profile lists, and
// of any one model when the host has none of those.
func TestPickGPUs(t *testing.T) {
	table := profile.HardwareTable{Rows: []profile.Hardware{
		{ID: "h100", NvidiaSMIName: "H100"}, {ID: "l40s", NvidiaSMIName: "L40S"}}}
	var all []host.GPU
	for i, name := range []string{"L40S", "H100", "H100", "H100"} {
		all = append(all, host.GPU{Index: i, UUID: fmt.Sprint("GPU-", i), Name: name, PCIBusID: fmt.Sprint(i)})
	}
	for _, c := range []struct {
		lists []string
		tp    int
		busy  map[string]int
		want  string
	}{
		{[]string{"h100"}, 1, nil, "[1]"},
		{[]string{"h100"}, 2, map[string]int{"GPU-1": 1}, "[2 3]"},
		{[]string{"h100"}, 3, map[string]int{"GPU-1": 1}, "[]"}, // no fallback to the L40S
		{[]string{"l40s", "h100"}, 1, map[string]int{"GPU-0": 1}, "[1]"},
		{[]string{"b200"}, 2, nil, "[1 2]"},
	} {
		p := profile.Profile{Hardware: c.lists}
		p.Parallel.TP = c.tp
		gpus, err := pickGPUs(all, table, p, c.busy, "")
		got := []int{}
		for _, g := range gpus {
			got = append(got, g.Index)
		}
		if fmt.Sprint(got) != c.want || (err != nil) != (c.want == "[]") {
			t.Errorf("%v ×%d, busy %v: %v, %v; want %s", c.lists, c.tp, c.busy, got, err, c.want)
		}
	}
}
