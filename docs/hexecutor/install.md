# Installing Hexecutor on a Steam Frame

Hexecutor runs as a small background service, `hexecutord`, that supported apps send their DSP work to. Installing it does not add any models or change existing apps.

Check [Releases](https://github.com/Futuremappermydud/hexecutor-frame/releases) for a compatible guest build first. If only prereleases are available, follow [Test releases](#test-releases).

## Install

To install the stable release, run this in a terminal on the Frame as the regular `steamos` user.

```sh
curl -fsSL https://raw.githubusercontent.com/Futuremappermydud/hexecutor-frame/monorepo/hexecutor/install.sh | bash
```

The installer downloads the newest stable release, checks it, and asks for your sudo password. If you have never set one, run `passwd` first. It installs [guest mode](broker.md#guest-mode), which adds no kernel module, does not require a kernel-specific build, and shares the DSP with eye tracking. The installer checks the installed SteamVR DSP firmware before making changes.

If the new version does not start, the installer puts the previous one back.

## Update, check, or uninstall

```sh
/opt/hexecutor/install.sh update
/opt/hexecutor/install.sh status
/opt/hexecutor/install.sh uninstall
```

Close apps that use Hexecutor before updating because the service restarts. If the installer asks you to restart the headset, do that before opening those apps again.

Uninstalling removes the service and the files the installer added.

## Test releases

Versions with a suffix, such as `v0.2.0-beta.1`, are test releases. The normal install command ignores them. To get the newest release of any kind, or a specific one:

```sh
curl -fsSL https://raw.githubusercontent.com/Futuremappermydud/hexecutor-frame/monorepo/hexecutor/install.sh | bash -s -- --prerelease
curl -fsSL https://raw.githubusercontent.com/Futuremappermydud/hexecutor-frame/monorepo/hexecutor/install.sh | bash -s -- --version v0.2.0-beta.1
```

`update` keeps offering test releases while one is installed.

## If something goes wrong

| Message or symptom | What to do |
| --- | --- |
| `there is no stable release yet` | Only test releases exist so far. Add `--prerelease` to try one. |
| `does not support this SteamVR version's DSP firmware` | SteamVR has different DSP firmware from the one this release was tested with. Wait for a newer Hexecutor release. Nothing was changed. |
| `the system partition may be read-only` | The installer writes to `/opt` and `/etc`. Make them writable, then try again. |
| The service is stopped | Run `journalctl -u hexecutord.service -b` to see why. |
| The guest daemon crashed | The service restarts automatically and [checks for an abandoned session](operations.md#guest-session-recovery). Reopen the app. If recovery keeps failing, restart the headset. |
| The DSP has run another version’s loader, or the firmware is stuck | Restart the headset. A service restart cannot clear the DSP instruction cache or reset stuck firmware. |
| Hexecutor is missing after a system update | Run the install command again. |

## For app developers

Apps running as `steamos` reach the service at `/run/hexecutor/hexecutord.sock`; set `HEXECUTORD_SOCKET` to use another path. The socket is the same in both modes, but guest mode has smaller [limits](broker.md#guest-mode) and runs only HXFG graphs.

ExecuTorch apps must link the Hexecutor delegate library (`HexecutorBackend`) and supply their own `.pte` model. When the socket is present, the delegate registers the model's graph with the service. `HEXECUTOR_ET_REFERENCE=1` selects the CPU reference, and direct sessions still work with explicit `HEXECUTOR_*` artifact paths when there is no socket.

The guest service checks for a previous session at startup. It starts with no graphs and opens an inference session when an app submits work. Up to eight graphs share one session. Identical graphs are stored once, and unused graphs can be evicted after an app disconnects. See the [HXB1 wire protocol](broker.md#wire-protocol-hxb1) for clients that connect directly.

## Kernel-module version

The kernel-module version has larger limits. It takes the whole DSP while it works, pauses eye tracking, and needs a bundle built for the exact kernel that `uname -r` prints. The release workflow does not publish these bundles, so a maintainer has to upload one first. Then:

```sh
curl -fsSL https://raw.githubusercontent.com/Futuremappermydud/hexecutor-frame/monorepo/hexecutor/hexecutor/packaging/get.sh | bash
```

It installs the `cdsp_mem` module with its source, and `/etc/udev/rules.d/99-cdsp-mem.rules`, which restricts `/dev/cdsp_mem` to `root:steamos` (`0660`). The service runs without `CAP_SYS_ADMIN`. Both versions use the same service name, so installing one replaces the other. `uninstall` leaves the module and its udev rule in place.

`get.sh --guest` still installs the newest stable guest bundle.

## Publishing a release

The [workflow](../../.github/workflows/hexecutor.yml) builds and tests every push and pull request on Linux ARM64. Pushing a `vX.Y.Z` tag also publishes a release. A tag with a suffix, such as `v0.2.0-beta.1`, becomes a prerelease, which GitHub never offers as the latest release.

GitHub cannot build the DSP images, because they need the Hexagon SDK. A maintainer builds them, and Git stores only their checksum:

1. Commit the DSP sources, then build the images with [build_guest.sh](../../hexecutor/build-scripts/build_guest.sh). Test them on a Frame with the validated `qd_loader.elf`.
2. Confirm that you may redistribute the loader and the Hexagon runtime libraries linked into the images ([license notes](../../hexecutor/LICENSE.md#dsp-programs)). Save the terms for each as a text file. The scripts check only that these files exist.
3. Pack the images:

   ```sh
   bash hexecutor/packaging/pack_guest_dsp.sh dist /path/to/verified/qd_loader.elf \
     hexecutor/native/build/guest/engine_guest.elf hexecutor/native/build/guest/bootstrap_guest.elf \
     /path/to/loader-license.txt /path/to/hexagon-runtime-license.txt
   ```

4. Run the `gh release create ... --draft` command it prints. Keep the release inputs in the draft. Never publish the draft.
5. Set the version in [version.h](../../hexecutor/include/hexecutor/version.h), commit it with `hexecutor/packaging/guest-dsp.lock`, then push the matching tag. Version `0.1.0` covers `v0.1.0` and `v0.1.0-beta.1`.

Publishing stops if the tag does not match the version, the lock or draft is missing, a checksum differs, an ELF header has the wrong architecture, or the DSP sources changed after the images were packed. The workflow uploads the release assets to a separate draft before publishing. If that step fails, inspect the draft before retrying. Existing drafts and published versions are never overwritten. To approve each release by hand, add required reviewers to the `release` environment in the repository settings.

Each release has the versioned bundle that `install.sh` downloads, the same bundle under the fixed name that `get.sh --guest` uses, their `.sha256` files, and `install.sh`.

### Building bundles by hand

[build_guest_bundle.sh](../../hexecutor/packaging/build_guest_bundle.sh) builds a guest bundle from explicit files. For the kernel-module version, supply a module built for the target kernel and the images from [build_tensor.sh](../../hexecutor/build-scripts/build_tensor.sh) ([SDK settings](tensor-backend.md)):

```sh
hexecutor/packaging/build_bundle.sh \
  "dist/hexecutord-linux-aarch64-$(uname -r).tar.gz" \
  /path/to/arm64/hexecutord /path/to/verified/qd_loader.elf \
  /path/to/engine.elf /path/to/bootstrap.elf /path/to/chunk_probe.elf \
  /path/to/kernel-matched/cdsp_mem.ko /path/to/loader-license.txt
```

Test the complete bundle on the target kernel, then upload the tarball and its `.sha256` file to the newest stable release. Do not put model weights or captured arrays in a release.

### Testing the installer

`test_release.sh` runs without a container and changes nothing outside a temporary directory. `test_guest_install.sh` writes to `/opt` and `/etc`, so it runs only in a disposable container:

```sh
bash hexecutor/packaging/test_release.sh
docker run --rm -v "$PWD:/repo:ro" debian:12 bash /repo/hexecutor/packaging/test_guest_install.sh
```
