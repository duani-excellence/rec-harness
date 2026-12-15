#!/bin/sh
set -eu

stage=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
sources="$stage/sources"
python="$stage/.venv/bin/python"

checkout_source() {
    name=$1
    remote=$2
    commit=$3
    subtree=$4
    repository="$sources/$name"

    if test -e "$repository"; then
        test -d "$repository/.git"
        test "$(git -C "$repository" remote get-url origin)" = "$remote"
        if git -C "$repository" rev-parse --verify HEAD >/dev/null 2>&1; then
            test "$(git -C "$repository" rev-parse HEAD)" = "$commit"
            git -C "$repository" diff --quiet HEAD --
            return
        fi
    else
        git init --quiet "$repository"
        git -C "$repository" remote add origin "$remote"
    fi

    git -C "$repository" -c protocol.version=2 fetch --depth=1 --filter=blob:none origin "$commit"
    git -C "$repository" sparse-checkout set --cone "$subtree"
    git -C "$repository" checkout --detach --quiet "$commit"
    test "$(git -C "$repository" rev-parse HEAD)" = "$commit"
}

case "${1-}" in
    prepare)
        test "$(uname -s)" = Darwin
        test "$(uname -m)" = arm64
        mkdir -p "$sources"
        checkout_source pyroki https://github.com/chungmin99/pyroki.git \
            95afccc22658c461ab1042a048ae4e9c24bc2a47 src/pyroki
        checkout_source jaxls https://github.com/brentyi/jaxls.git \
            6fe7cf9d56223736b2c0272d080ec7346203c648 src/jaxls
        checkout_source example-robot-data https://github.com/Gepetto/example-robot-data.git \
            d0d9098d752014aec3725b07766962acf06c5418 robots/panda_description
        if ! test -x "$python"; then
            uv --cache-dir "$stage/cache" venv --python 3.12.13 "$stage/.venv"
        fi
        uv --cache-dir "$stage/cache" pip install --python "$python" \
            --index-url https://pypi.org/simple --only-binary ':all:' --require-hashes --no-deps \
            -r "$stage/requirements-macos-arm64.txt"
        uv --cache-dir "$stage/cache" pip install --python "$python" \
            --index-url https://pypi.org/simple --no-deps \
            --build-constraint "$stage/build-constraints.txt" "$sources/pyroki" "$sources/jaxls"
        uv --cache-dir "$stage/cache" pip check --python "$python"
        ;;
    serve|solve|plan)
        archive=${CAPX_ARCHIVE_SOURCE:-"$stage/../vendor-nov06"}
        urdf="$sources/example-robot-data/robots/panda_description/urdf/panda.urdf"
        test -x "$python"
        test -f "$archive/capx/serving/launch_pyroki_server.py"
        test -f "$urdf"
        export JAX_PLATFORMS=cpu
        export JAX_COMPILATION_CACHE_DIR="$stage/jax-cache"
        export ROBOT_DESCRIPTIONS_CACHE="$sources"
        export CAPX_PANDA_URDF_PATH="$urdf"
        export MPLCONFIGDIR="$stage/matplotlib-cache"
        export PYTHONDONTWRITEBYTECODE=1
        export PYTHONPATH="$archive"
        case "$1" in
            serve) exec "$python" -m capx.serving.launch_pyroki_server ;;
            solve) exec "$python" "$stage/validate_cpu.py" ;;
            plan) exec "$python" "$stage/validate_plan.py" ;;
        esac
        ;;
    *)
        printf '%s\n' "Usage: sh $0 {prepare|serve|solve|plan}" >&2
        exit 2
        ;;
esac
