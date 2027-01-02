# The web console

`warmctl ui` serves a console of one host: serve snapshots and try them, build a
Hugging Face model into a snapshot, manage the disk, check the host.

```sh
sudo warmctl ui
```

It prints an address and a token, and listens on `127.0.0.1:8088`. From another
machine, open a tunnel and go to http://127.0.0.1:8088:

```sh
ssh -N -L 8088:127.0.0.1:8088 root@gpu-host
```

## What its buttons do

Every button runs a `warmctl` command of the same binary; **Copy command** gives
it to you. The jobs are processes of their own, with their logs in
`<state>/ui/jobs`: restart the console and it finds them again, and an engine it
started keeps serving without it.

| Section | Commands |
|---|---|
| Serve | `up`, `down`; a prompt with its time to first token and tokens per second; the engine's metrics, log and snippets for clients |
| Build | `build hf://ORG/MODEL` or `build DIR`, with `--push`; before it starts, whether the model fits, on how many GPUs, and whether the snapshot would restore on other hosts |
| Storage | `pull`, `push`, `mirror`, `verify`, `compress`, `gc`, and deleting snapshots and models |
| Host | `doctor` with one command for all its fixes, the GPUs, the registry |

The charts are samples taken every 5 s and kept for 6 h in the console's memory:
they start when the console does.

The star count in the corner comes from GitHub, asked once an hour; a host without
the internet shows the link alone.

The catalog in Build starts with the models that the registry has a snapshot of for
this GPU, which need no build, and searches all of Hugging Face. It lists the models
that generate text from safetensors; **All types** adds the rest, **Fits** leaves
only those that fit this host. The size and the green dot of a row are estimates
from the number of parameters: open the model for the size of its files. That a
model fits does not mean that vLLM supports it.

When no GPU is free, Serve and Build ask whether to take the place of the model
that runs. It goes on serving while the new one downloads, and stops after that.

A model that Hugging Face gates needs a token: `HF_TOKEN` or the host's `hf`
login, or one typed into the console, which keeps it in memory alone.

## Access

Whoever has the token runs containers as root on this host. It is in
`<state>/ui/token`, readable by root; delete the file and restart the console for
a new one. Scripts send it as `Authorization: Bearer TOKEN`, and `X-Warmctl: 1`
with every `POST`.

To open the console to a network, give it a certificate. Without one the token
crosses the network in the clear:

```sh
sudo warmctl ui --listen 0.0.0.0:8088 --tls-cert cert.pem --tls-key key.pem
```

The token guards the console, not the engines. An engine served on `0.0.0.0`
answers whoever reaches its port.

## The page of one `up`

`warmctl up --web-ui` serves a page of its own, without the console:

```sh
warmctl up /mnt/snap/glm53-flash --web-ui :8080
```

It opens before the snapshot is read and shows the command, the stages and the
log. Once the engine serves, it has:

| Section | What |
|---|---|
| Chat | a conversation, with the time to the first token and the tokens per second of each answer |
| Benchmark | 1, 4, 16 and 64 users at once, two requests each (one user: three): tokens per second in all and per user, time to the first token, time between tokens |
| Metrics | the engine's charts |
| Host | the GPUs, `doctor`'s checks, the snapshot, the log |

The prompts of the benchmark are random tokens, so the prefix cache does not
help, and every answer has the length asked for. It takes the engine from its
other users while it runs. A model with speculative decoding is slower here than
on real text.

`127.0.0.1:8080` is this host alone and has no sign-in. Any other address, such
as `:8080`, asks for a token, which is new for every `up`. It is printed once, to
stderr, so that a log made of stdout does not have it:

```
web ui: http://HOST:8080/#token=CXQ…
token:  CXQ…
```

The link signs in at once; the page also takes the token, or the whole link, by
hand. Where nobody sees the terminal, as at the boot of a VM, send stderr to the
serial console, which clouds show:

```sh
warmctl up /mnt/snap/glm53-flash --web-ui :8080 2>/dev/console
```

Whoever can read that console can then use the page. Without `--tls-cert` and
`--tls-key` the token crosses the network in the clear, so open the port only to
your own address. The page cannot stop the engine or change the host.

Until the engine serves, the page does not look at the GPUs, which would slow
the restore down. When a start fails, the pages that are open keep the error and
the checks; the process exits as without the page.

## As a service

`KillMode=process` is what lets the engines and the jobs outlive a restart of the
console; without it systemd kills them too.

```ini
# /etc/systemd/system/warmctl-ui.service
[Unit]
After=docker.service

[Service]
ExecStart=/usr/local/bin/warmctl ui
Restart=on-failure
KillMode=process

[Install]
WantedBy=multi-user.target
```
