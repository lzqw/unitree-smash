#!/bin/bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "$(realpath -- "$0")")"
if [[ $# -gt 1 || ( $# -eq 0 && -t 0 ) ]]; then
    echo '用法: ask_codex_expert.sh "问题" 或从标准输入读取问题' >&2
    exit 64
fi
export http_proxy=http://127.0.0.1:7897 https_proxy=http://127.0.0.1:7897
export HTTP_PROXY="$http_proxy" HTTPS_PROXY="$https_proxy" no_proxy=localhost,127.0.0.1,::1
export NO_PROXY="$no_proxy"
# Lock the private directory itself. Never truncate a caller-supplied file.
exec 9<advisor
/usr/bin/flock -n 9 || { echo '已有咨询在进行，请稍后再询。' >&2; exit 75; }
if (( $# == 1 )); then
    exec /usr/bin/node advisor/ask.js <<<"$1"
else
    exec /usr/bin/node advisor/ask.js
fi
