# Building Prism5 and contributing

Use Ubuntu 24.04 with Git, GCC, G++, Python 3, Node.js and the packages below. Run from the repository root. See the [CI workflow](.github/workflows/build.yml) for the complete sequence.

```bash
sudo apt-get install clang-18 lld-18 llvm-18 glslang-tools spirv-tools libvulkan-dev zlib1g-dev binutils file curl unzip python3 make gcc g++ nodejs
export LLVM_CONFIG=/usr/lib/llvm-18/bin/llvm-config
export PATH="/usr/lib/llvm-18/bin:$PATH"
export PS5_PAYLOAD_SDK="$PWD/.toolchain/ps5-payload-sdk"
export GPU_DEPS_DIR="$PWD/.toolchain/gpu-deps"
bash scripts/setup_ps5_sdk.sh
CXX=clang++-18 bash scripts/fetch_gpu_deps.sh
bash scripts/build_shaders.sh
make embed
make check-embed
make test
node tests/webui/test_requests.js
make ps5
```

The output is `dist/prism5.elf`. The public snapshot has its own Git history. When rebuilding the unmodified source for build 8368aac, export `GIT_SHA=8368aac` before building to match the distributed version label. Keep your own revision for modified builds.

## Pull requests

Use a topic branch and target main. Describe the affected title, build and console, the original symptom, your change and results before and after. Include a regression test and identify any tests that need hardware. Keep unrelated game profiles unchanged. Preserve license headers and credit upstream changes.

Remove personal information, network addresses and tokens from reports. Do not submit game files, proprietary binaries, model packs or weights.
