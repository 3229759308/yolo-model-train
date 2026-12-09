#!/bin/zsh

# VS Code can pass a UTF-8 locale unavailable in the container, breaking prompt widths.
if [[ -o interactive && ${${LANG:-}:l} == *.(utf-8|utf8) &&
      -z "${LC_ALL:-}${LC_CTYPE:-}" && "$(locale charmap 2>/dev/null)" != UTF-8 ]]; then
    export LANG=C.UTF-8
fi

: "${YOLO_PATH:=/workspace}"
export YOLO_PATH

typeset -U path fpath
path+=("${YOLO_PATH}/.script")

if [[ -o interactive && -r "${YOLO_PATH}/.script/complete/_video-player" ]]; then
    if (( ! $+functions[compdef] )); then
        autoload -Uz compinit
        compinit
    fi

    fpath=("${YOLO_PATH}/.script/complete" "${fpath[@]}")
    # Oh My Zsh can initialize completion before this file is sourced.
    autoload -Uz _video-player
    compdef _video-player video-player
fi
