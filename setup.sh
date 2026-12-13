#!/bin/bash
# Set Citron up on this machine, page by page: choose a model, a context
# size and image support, time the drafters, map the experts, and write a
# run script (run_<model>.sh). See README, "Setup".
cd "$(dirname "$0")" || exit 1

command -v ruby >/dev/null 2>&1 || {
    echo 'setup: Ruby is missing. Install the packages that the README lists under "Build".' >&2
    exit 1
}

# The native extension and the compiled shaders come from "rake".
if [ ! -f build/citron-native/citron_native.so ] || [ ! -f build/decode_qwen4.spv ] || [ ! -f build/iq-tables.bin ]; then
    echo 'Citron is not built yet. Building takes several minutes and needs the tools that'
    echo 'the README lists under "Build" (CMake, compilers, Vulkan headers, glslc).'
    read -r -p 'Build it now? (y/n) [y]: ' answer || exit 1
    case "$answer" in
    '' | y | Y | yes) rake || { echo 'setup: the build failed; see the messages above.' >&2; exit 1; } ;;
    *) echo 'setup: run "rake" and then ./setup.sh again.' >&2; exit 1 ;;
    esac
fi

# The server is a WEBrick application.
if ! ruby -e 'require "webrick"; require "erb"' 2>/dev/null; then
    echo 'The server needs the Ruby gems webrick and erb.'
    read -r -p 'Install them for your user now? (y/n) [y]: ' answer || exit 1
    case "$answer" in
    '' | y | Y | yes) gem install --user-install webrick erb || exit 1 ;;
    *) echo 'setup: install webrick and erb, then run ./setup.sh again.' >&2; exit 1 ;;
    esac
fi

exec ruby lib/citron/setup.rb "$@"
