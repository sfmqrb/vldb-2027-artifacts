#!/bin/bash
# Reproduces the figures and tables of the paper.
#
#   bash run_all.sh redraw     draws them from the measurements in results/
#
# The three execution levels measure first and then draw the corresponding figures:
#
#   bash run_all.sh quick      GloVe and Rand64 up to 150K points with 1,000 queries
#   bash run_all.sh tour       all datasets up to 500K, 1M, 2.7M or 10M points with two indexes per size
#   bash run_all.sh full       everything
#
#   bash run_all.sh setup      only installs the Python packages and the patched libraries
#
# tour builds one HNSW and one Vamana index per size. It goes up to about 10M points for SIFT, DEEP and SpaceV, up to
# 2.7M for Wiki, up to 500K for OpenAI, and up to 1M for the other datasets. Its figures draw the first four datasets
# from about 100K points on, and those of the paper from about 1M.
# quick and tour take our queries and the points that they measure from the release of this repository. Of OpenAI,
# which has 20,000 queries, they take 10,000, chosen at random.
# full downloads every dataset from its source, and it alone measures Figure 4.
#
# Options:
#   --docker            run in a container, so that this computer needs only Docker
#   --datasets A B ...  only these datasets: sift deep wiki spacev glove gist openai rand64
#   --figures N ...     only what these figures need, out of 2 3 4 6 7
#   --max-size SIZE     only sizes up to SIZE, for example 1M
#   --queries N         only the first N queries of every dataset
#   --threads N         default: all cores
#   --storage DIR       folder for the downloads, the datasets and the indexes (default: this one)
#   --keep-indexes      keep every index (default: delete an index after its searches)
#   --hnsw-only         only the HNSW indexes: DiskANN is not built, and Figure 4 is left out
#   --all-indexes       all eight indexes of Figure 3 per size, which tour does not build otherwise
#   --with-paper        with redraw or full: also compile the paper in paper/ with the new figures, into my_paper/
#   --force             go on although memory, disk or a checksum does not fit
#
# The results go to my_results/, the figures to my_figures/, all output to run_all.log.
# DOCKER_ARGS holds more options for docker run, for example DOCKER_ARGS="--memory 64g --cpus 16".
# A stopped run can be started again: it skips what is done.

# bash reads a script while it runs it. Within braces it reads all of it first, so that a change of this file during a
# run, by git pull for example, cannot disturb the run.
{
set -eEuo pipefail
called_from=$PWD
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$here"

HNSWLIB=d9b3608c83d83b46c96e25088cb1d729b29dcfe9
DISKANN=f198a8a56fa793c8a7fba11a0db1e41227d7096f
BUILD_TOOLS="numpy==1.26.4 pybind11==2.13.6 cmake==4.5.1 ninja==1.13.2 setuptools==79.0.1 wheel==0.48.0"
UV=0.14.0  # gets Python 3.12 where the system has neither 3.11 nor 3.12
COMPILER_GIB=2  # free memory that every compiler of the build may take
UV_SHA256_x86_64=5ef099434875a9c9178db4c6d058b829f9b0619aaf9258ee38dec848acc216b9
UV_SHA256_aarch64=8c02faed8eca1fba99194a9ee56c4795ff78d894bb28559cc2898257d7a88fef
UV_SHA256_macos_arm64=9f29a3f22aff771cb5695eb5e3f77e359177e6d09ea0278b0aa3928ec6b63fb1
UV_SHA256_macos_x86_64=07fdb9ee2c47f75a690aa112499a47795d16f4d4c6003e1fb039d129a7f75f45
ALL="sift deep wiki spacev glove gist openai rand64"

usage() { sed -n '2,/^$/s/^# \{0,1\}//p' "$here/run_all.sh"; }
absolute() { case $1 in /*) echo "$1" ;; *) echo "$called_from/$1" ;; esac; }  # a path as the caller means it
die() { echo "run_all.sh: $*" >&2; exit 1; }

level="" docker="" datasets="" figures="" max_size="" queries="" threads="" storage=$here keep="" paper="" force=""
hnsw="" all_indexes=""
while [ $# -gt 0 ]; do
    case $1 in
    redraw | quick | tour | full | setup)
        [ -z "$level" ] || die "one execution level at a time: $level or $1"
        level=$1
        ;;
    --docker) docker=1 ;;
    --keep-indexes) keep=1 ;;
    --hnsw-only) hnsw=1 ;;
    --all-indexes) all_indexes=1 ;;
    --with-paper) paper=$here/paper ;;
    --force) force=1 ;;
    --datasets)
        while [ $# -gt 1 ] && [[ " $ALL " == *" $2 "* ]]; do
            datasets="$datasets $2"
            shift
        done
        [ -n "$datasets" ] || die "--datasets needs names out of: $ALL"
        ;;
    --figures)
        while [ $# -gt 1 ] && [[ $2 =~ ^[0-9]+$ ]]; do
            figures="$figures $2"
            shift
        done
        [ -n "$figures" ] || die "--figures needs numbers, for example --figures 4 7"
        ;;
    --max-size | --queries | --threads | --storage)
        [ $# -gt 1 ] || die "$1 needs a value"
        case $1 in
        --max-size) max_size=$2 ;;
        --queries) queries=$2 ;;
        --threads) threads=$2 ;;
        --storage)
            [ -n "$2" ] || die "--storage needs a folder"
            storage=$(absolute "$2")
            ;;
        esac
        shift
        ;;
    -h | --help)
        usage
        exit
        ;;
    *) die "unknown argument: $1 (bash run_all.sh --help lists them)" ;;
    esac
    shift
done
if [ -z "$level" ]; then
    usage
    exit 1
fi
if [ -n "$paper" ]; then
    # the paper is compiled from all of its measurements or not at all: ours, or those of a run of everything
    case $level in
    redraw | full) ;;
    *) die "--with-paper goes only with redraw and full, which draw every figure of the paper from all measurements" ;;
    esac
    [ -z "$datasets$figures$max_size$queries$hnsw$force" ] || die "--with-paper needs all measurements of the paper:" \
        "leave out --datasets, --figures, --max-size, --queries, --hnsw-only and --force"
    [ -f "$paper/main.tex" ] || die "paper/main.tex is missing"
fi
case $level in
quick) : "${datasets:=glove rand64}" "${max_size:=150K}" "${queries:=1000}" ;;
tour | full) : "${datasets:=$ALL}" ;;
*) [ -z "$datasets$figures$max_size$queries" ] || die "$level takes none of --datasets, --figures, --max-size, --queries" ;;
esac
datasets=$(echo $datasets)
figures=$(echo $figures)
[[ -z $max_size || $max_size =~ ^[0-9]+(\.[0-9]+)?[KMB]$ ]] || die "--max-size is a size such as 500K, 10M or 1B"
[[ -z $threads || $threads =~ ^[1-9][0-9]*$ ]] || die "--threads is a number"
[[ -z $queries || $queries =~ ^[1-9][0-9]*$ ]] || die "--queries is a number"
measures="" ours="" few=""
case $level in quick | tour | full) measures=1 ;; esac
case $level in quick | tour) ours=1 ;; esac  # the sizes of tour, with our points from the release
# quick and tour search other queries of a dataset than full where it has many, and --queries fewer of them
kind="full, ${queries:-all} queries"
[ -z "$ours" ] || kind="quick and tour, ${queries:-all} queries"
# tour builds one HNSW and one Vamana index per size
if [ "$level" = tour ] && [ -z "$all_indexes" ]; then few=1; fi

# ---------------------------------------------------------------------------------------------------------------------
# in a container

if [ -n "$docker" ]; then
    command -v docker > /dev/null || die "docker is not installed"
    [ -z "${ARTIFACT_IMAGE:-}" ] || die "this is already the container"
    tag=scalability-artifacts
    build=()
    if [ -n "$paper" ]; then
        tag=$tag:tex
        build=(--build-arg TEX=yes)
    fi
    docker build -t $tag ${build[@]+"${build[@]}"} "$here"
    run=(docker run --rm --init --user "$(id -u):$(id -g)" -v "$here:/work" ${DOCKER_ARGS:-})
    args=("$level")
    # the place of the release files, or the token for them while the repository is private, if the caller set one
    for name in PREPARED_URL GH_TOKEN GITHUB_TOKEN; do
        [ -z "${!name:-}" ] || run+=(-e "$name")
    done
    if [ -t 0 ] && [ -t 1 ]; then run+=(-it); fi
    # the times of this computer; on other systems than Linux, Docker does not share that file
    if [ "$(uname -s)" = Linux ] && [ -e /etc/localtime ]; then run+=(-v /etc/localtime:/etc/localtime:ro); fi
    [ -z "$measures" ] || args+=(--datasets $datasets)
    [ -z "$figures" ] || args+=(--figures $figures)
    [ -z "$max_size" ] || args+=(--max-size "$max_size")
    [ -z "$queries" ] || args+=(--queries "$queries")
    [ -z "$threads" ] || args+=(--threads "$threads")
    [ -z "$keep" ] || args+=(--keep-indexes)
    [ -z "$hnsw" ] || args+=(--hnsw-only)
    [ -z "$all_indexes" ] || args+=(--all-indexes)
    [ -z "$force" ] || args+=(--force)
    if [ "$storage" != "$here" ]; then
        mkdir -p "$storage"
        run+=(-v "$(cd "$storage" && pwd):/storage")
        args+=(--storage /storage)
    fi
    [ -z "$paper" ] || args+=(--with-paper)
    exec "${run[@]}" $tag "${args[@]}"
fi
[ -z "$paper" ] || command -v pdflatex > /dev/null ||
    die "--with-paper needs pdflatex: install TeX Live and start again, or use --docker"

# ---------------------------------------------------------------------------------------------------------------------
# stages: a failure names the stage it happened in

log=$here/run_all.log
exec > >(tee -a "$log") 2>&1
tee_pid=${!:-}

stage="" stage_start=$SECONDS times=()
took() { printf '%dh%02dm%02ds' $(($1 / 3600)) $(($1 % 3600 / 60)) $(($1 % 60)); }
note() { echo "    $*"; }
end_stage() {
    [ -z "$stage" ] || times+=("$(printf '%-34s %s' "$stage" "$(took $((SECONDS - stage_start)))")")
    stage=""
}
begin() {
    end_stage
    stage=$1
    stage_start=$SECONDS
    printf '\n[%s] %s\n' "$(date +%H:%M:%S)" "$1"
}
on_exit() {
    local code=$?
    if [ $code -ne 0 ]; then
        printf '\nFAILED in the stage "%s" after %s, with exit code %s.\n' "${stage:-start}" \
            "$(took $((SECONDS - stage_start)))" $code
        [ $code -ne 137 ] || echo "Exit code 137 means that the system stopped the program, usually for lack of memory."
        echo "The cause is in the lines above, which are also in $log."
        echo "The same command starts again and skips what is done."
    fi
    exec >&- 2>&-
    [ -z "$tee_pid" ] || wait "$tee_pid" 2> /dev/null || true
}
trap on_exit EXIT
trap 'echo "    line $LINENO failed: $BASH_COMMAND"' ERR

stamp() {  # puts the time in front of every line, so that the log shows how long each step takes
    local line
    while IFS= read -r line; do printf '    %(%H:%M:%S)T  %s\n' -1 "$line"; done
}

quiet() {  # runs a command, shows its output only if it fails
    if ! "$@" >> "$here/build.log" 2>&1; then
        tail -n 40 "$here/build.log"
        note "failed: $*"
        note "all of its output is in $here/build.log"
        return 1
    fi
}

printf '\n==== %s  bash run_all.sh %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" \
    "$level${datasets:+ --datasets $datasets}${figures:+ --figures $figures}${max_size:+ --max-size $max_size}${queries:+ --queries $queries}${hnsw:+ --hnsw-only}${all_indexes:+ --all-indexes}"

# ---------------------------------------------------------------------------------------------------------------------
# Python 3.11 or 3.12 with the packages of requirements.txt

image=${ARTIFACT_IMAGE:-}  # set in the Docker image: the folder with its Python and libraries
venv=${image:-$here}/venv
py=$venv/bin/python
export PATH=$venv/bin:$PATH  # cmake and ninja of the venv, for the build of DiskANN
x86=""
if [ "$(uname -m)" = x86_64 ] && grep -qw avx2 /proc/cpuinfo 2> /dev/null; then x86=1; fi

fits_python() { "$1" -c 'import sys; sys.exit(not (3, 11) <= sys.version_info[:2] <= (3, 12))' 2> /dev/null; }

find_python() {
    local p
    for p in ${PYTHON:-} python3.12 python3.11 python3; do
        if command -v "$p" > /dev/null && fits_python "$p"; then
            echo "$p"
            return
        fi
    done
    return 1
}

download() {  # download FILE URL
    if command -v wget > /dev/null; then
        wget -q -O "$1" "$2"
    elif command -v curl > /dev/null; then
        curl -fsSL -o "$1" "$2"
    else
        die "wget or curl is needed: install one of them and start again"
    fi
}

sha256() {  # of a file; macOS has shasum in place of sha256sum
    if command -v sha256sum > /dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1
}

uv_python() {
    local name sum tools=$here/.tools
    case "$(uname -s) $(uname -m)" in
    "Linux x86_64") name=x86_64-unknown-linux-gnu sum=$UV_SHA256_x86_64 ;;
    "Linux aarch64") name=aarch64-unknown-linux-gnu sum=$UV_SHA256_aarch64 ;;
    "Darwin arm64") name=aarch64-apple-darwin sum=$UV_SHA256_macos_arm64 ;;
    "Darwin x86_64") name=x86_64-apple-darwin sum=$UV_SHA256_macos_x86_64 ;;
    *) die "Python 3.11 or 3.12 is needed, with its venv module: install it and start again, or use --docker" ;;
    esac
    note "the system has no Python 3.11 or 3.12 with venv: getting Python 3.12 with uv $UV, into .tools/"
    mkdir -p "$tools"
    if [ ! -x "$tools/uv" ]; then
        download "$tools/uv.tar.gz" "https://github.com/astral-sh/uv/releases/download/$UV/uv-$name.tar.gz"
        [ "$(sha256 "$tools/uv.tar.gz")" = "$sum" ] || die "the download of uv does not match its checksum"
        tar -xzf "$tools/uv.tar.gz" -C "$tools" --strip-components=1
        rm "$tools/uv.tar.gz"
    fi
    UV_PYTHON_INSTALL_DIR=$tools/python UV_CACHE_DIR=$tools/cache quiet "$tools/uv" venv --seed --python 3.12 "$venv"
}

python_packages() {
    begin "Python packages"
    local system wanted=$here/requirements.txt sum
    if [ -n "$image" ]; then
        note "$("$py" -V) of the Docker image"
        return
    fi
    if [ -x "$py" ]; then
        fits_python "$py" || die "$venv has $("$py" -V): delete the folder and start again"
    elif ! { system=$(find_python) && "$system" -m venv "$venv" > /dev/null 2>&1; }; then
        rm -rf "$venv"
        uv_python
    fi
    # faiss is needed only to prepare the datasets
    if [ -z "$measures" ] && [ "$level" != setup ]; then
        wanted=$venv/requirements-plots.txt
        grep -v '^faiss' requirements.txt > "$wanted"
    fi
    sum=$(cksum < "$wanted")
    if [ "$(cat "$venv/.packages" 2> /dev/null)" != "$sum" ]; then
        quiet "$py" -m pip install --disable-pip-version-check -r "$wanted"
        echo "$sum" > "$venv/.packages"
    fi
    note "$("$py" -V) in $venv"
}

# ---------------------------------------------------------------------------------------------------------------------
# checks: processor, memory, disk

memory_gib() {  # what is free for this run: of the machine, and within the limit of the container or cgroup
    local kb limit used dir
    kb=$(awk '/^MemAvailable:/ { print $2 }' /proc/meminfo)
    dir=/sys/fs/cgroup$(awk -F: '$1 == 0 { print $3 }' /proc/self/cgroup 2> /dev/null)
    while [ -d "$dir" ] && [ "${dir#/sys/fs/cgroup}" != "$dir" ]; do
        if [ -r "$dir/memory.max" ] && [ "$(cat "$dir/memory.max")" != max ]; then
            limit=$(($(cat "$dir/memory.max") / 1024))
            used=$(awk '$1 == "anon" || $1 == "kernel" { s += $2 } END { printf "%d", s / 1024 }' "$dir/memory.stat")
            if [ $((limit - used)) -lt "$kb" ]; then kb=$((limit - used)); fi
        fi
        dir=${dir%/*}
    done
    if [ -r /sys/fs/cgroup/memory/memory.limit_in_bytes ]; then  # cgroup v1
        limit=$(awk '{ printf "%d", $1 / 1024 }' /sys/fs/cgroup/memory/memory.limit_in_bytes)
        if [ "$limit" -lt "$kb" ]; then kb=$limit; fi
    fi
    echo $(((kb + 524288) / 1048576))
}

cores() {
    local n quota period
    n=$(nproc 2> /dev/null || getconf _NPROCESSORS_ONLN)
    if [ -r /sys/fs/cgroup/cpu.max ]; then
        read -r quota period < /sys/fs/cgroup/cpu.max
        if [ "$quota" != max ] && [ $(((quota + period - 1) / period)) -lt "$n" ]; then n=$(((quota + period - 1) / period)); fi
    fi
    echo "$n"
}

checks() {
    begin "checks"
    local had need need_download need_disk need_memory have_disk have_memory used ok=1
    if [ -z "$x86" ] && [ -z "$hnsw" ]; then
        die "DiskANN needs Linux on an x86-64 processor with AVX2: --hnsw-only measures without it, redraw works everywhere"
    fi
    : "${threads:=$(cores)}"
    # what the run needs, and the datasets and experiments of the chosen figures
    need=$("$py" src/needs.py --datasets $datasets ${figures:+--figures $figures} ${max_size:+--max-size $max_size} \
        ${queries:+--queries $queries} ${keep:+--keep-indexes} ${ours:+--small --prepared} ${few:+--tour-indexes} \
        ${hnsw:+--hnsw-only} --threads "$threads" --shell)
    { read -r need_download need_disk need_memory && read -r datasets && read -r experiments; } <<< "$need"
    # one kind of run per results folder
    had=$(cat "$here/my_results/kind" 2> /dev/null || true)
    if [ -z "$had" ] && ls "$here"/my_results/*.csv > /dev/null 2>&1; then had="full, all queries"; fi
    if [ -n "$had" ] && [ "$had" != "$kind" ] && [ -z "$force" ]; then
        die "my_results/ holds measurements of $had, and this run is $kind: move my_results/ away"
    fi
    mkdir -p "$storage"
    have_disk=$(df -Pk "$storage" | awk 'NR == 2 { printf "%d", $4 / 1048576 }')
    used=$({ du -sk "$storage/raw" "$storage/data" "$storage/indexes" 2> /dev/null || true; } |
        awk '{ s += $1 } END { printf "%d", s / 1048576 }')
    have_memory=$(memory_gib)
    note "datasets   $datasets${max_size:+, up to $max_size points}${queries:+, $queries queries}"
    [ -z "$figures" ] || note "figures    $figures (experiments: $experiments)"
    note "threads    $threads"
    note "download   $need_download GiB"
    note "memory     $need_memory GiB needed, $have_memory GiB free"
    note "disk       $need_disk GiB needed in $storage, $have_disk GiB free, $used GiB used by earlier runs"
    if [ "$need_memory" -gt "$have_memory" ]; then
        ok=""
        note "NOT ENOUGH MEMORY. --datasets and --max-size select less, python src/needs.py shows what each dataset needs."
    fi
    if [ "$need_disk" -gt $((have_disk + used)) ]; then
        ok=""
        note "NOT ENOUGH DISK. --storage DIR puts the large files on another disk."
    fi
    [ -n "$ok" ] || [ -n "$force" ] || exit 1
}

# ---------------------------------------------------------------------------------------------------------------------
# hnswlib and DiskANN with the distance counters, built once

system_packages() {
    local p missing="" wanted="aria2 curl git wget unzip g++ fonts-texgyre" needs="git and a C++ compiler"
    if [ -z "$hnsw" ]; then
        wanted="$wanted libaio-dev libboost-program-options-dev libmkl-full-dev libomp-dev"
        needs="git, wget, unzip, g++, libaio, Boost program_options, Intel MKL and LLVM's OpenMP"
    fi
    if ! "$py" -c 'import os, sysconfig, sys; sys.exit(not os.path.exists(sysconfig.get_path("include") + "/Python.h"))'; then
        wanted="$wanted $("$py" -c 'import sys; print("python%d.%d-dev" % sys.version_info[:2])')"
    fi
    if ! command -v dpkg-query > /dev/null; then
        note "not Ubuntu: the build needs $needs"
        return
    fi
    for p in $wanted; do
        [[ $(dpkg-query -W -f '${Status}' "$p" 2> /dev/null) == *"ok installed"* ]] || missing="$missing $p"
    done
    [ -n "$missing" ] || return 0
    note "installing the packages$missing"
    if [ "$(id -u)" = 0 ]; then
        quiet apt-get update
        DEBIAN_FRONTEND=noninteractive quiet apt-get install -y $missing
    elif command -v sudo > /dev/null; then
        sudo apt-get update > /dev/null
        sudo DEBIAN_FRONTEND=noninteractive apt-get install -y $missing
    else
        die "install these packages and start again:$missing"
    fi
}

libraries() {
    local built jobs both=" and DiskANN" marker=$venv/.libraries
    [ -z "$hnsw" ] || both=""
    begin "patched hnswlib$both"
    built="$HNSWLIB $DISKANN $BUILD_TOOLS $("$py" -V) $(cat requirements.txt distance_counter/*.patch | cksum)"
    # with --hnsw-only, a build of hnswlib alone suffices, and one of both libraries does too
    [ -z "$hnsw" ] || [ "$(cat "$marker" 2> /dev/null)" = "$built" ] || marker=$venv/.hnswlib
    if [ "$(cat "$marker" 2> /dev/null)" = "$built" ]; then
        note "already built"
        return
    fi
    [ -z "$image" ] || die "the Docker image has other libraries than this folder asks for: build the image again"
    system_packages
    # no more compilers at a time than the free memory holds
    jobs=$(($(memory_gib) / COMPILER_GIB))
    if [ "$jobs" -gt "$(cores)" ]; then jobs=$(cores); fi
    if [ "$jobs" -lt 1 ]; then jobs=1; fi
    export CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-$jobs}
    rm -rf hnswlib "$venv/.libraries" "$venv/.hnswlib"
    note "building hnswlib"
    quiet git clone https://github.com/nmslib/hnswlib
    git -C hnswlib checkout -q $HNSWLIB
    git -C hnswlib apply ../distance_counter/hnswlib.patch
    quiet "$py" -m pip install --disable-pip-version-check $BUILD_TOOLS
    quiet "$py" -m pip install --disable-pip-version-check --no-build-isolation ./hnswlib
    if [ -z "$hnsw" ]; then
        note "building DiskANN, which takes some minutes"
        rm -rf DiskANN
        quiet git clone https://github.com/microsoft/DiskANN
        git -C DiskANN checkout -q $DISKANN
        git -C DiskANN apply ../distance_counter/diskann.patch
        quiet "$py" -m pip install --disable-pip-version-check --no-build-isolation --no-deps ./DiskANN
    fi
    "$py" tests/check_counters.py | sed 's/^/    /'
    echo "$built" > "$marker"
}

# ---------------------------------------------------------------------------------------------------------------------
# datasets, experiments, figures

number() { awk -v s="$1" 'BEGIN { m["K"] = 1e3; m["M"] = 1e6; m["B"] = 1e9; printf "%d", substr(s, 1, length(s) - 1) * m[substr(s, length(s))] }'; }

prepared() {  # a dataset that was prepared up to $1 has the sizes up to $2; tour: its sizes at quick and tour
    case $1 in
    all) return 0 ;;
    tour) [ -n "$ours" ] ;;
    *) [ "$2" != all ] && [ "$2" != tour ] && [ "$(number "$1")" -ge "$(number "$2")" ] ;;
    esac
}

prepare() {
    local d=$1 folder=$storage/data/$1 had have from="" origin=source upto=${max_size:-${ours:+tour}}
    begin "dataset $d"
    # our points from the release where it has the dataset, and the dataset from its source otherwise
    if [ -n "$ours" ] && grep -q " $d/" datasets/prepared.sha256; then from=--prepared origin=release; fi
    # a folder holds a dataset from one of the two origins: the files of the other one are not mixed into it
    had=$(cat "$folder/origin" 2> /dev/null || true)
    if [ -z "$had" ] && [ -d "$folder" ]; then
        had=source
        [ ! -e "$folder/downloaded" ] || had=release
    fi
    if [ -n "$had" ] && [ "$had" != "$origin" ]; then
        if [ "$had" = source ]; then
            die "$folder holds $d as prepared from its source, and quick and tour take it from our release: move the folder away, or name another one with --storage"
        fi
        note "the points of our release in $folder are replaced by the dataset from its source"
        rm -rf "${storage:?}/data/${d:?}"
    fi
    have=$(cat "$folder/ready" 2> /dev/null || true)
    if [ -n "$have" ] && prepared "$have" "${upto:-all}"; then
        note "already prepared"
        return
    fi
    mkdir -p "$folder"
    rm -f "$folder/ready"
    echo "$origin" > "$folder/origin"
    if [ -n "$from" ]; then
        IGNORE_CHECKSUMS=$force bash datasets/download.sh --prepared "$d" "$storage/data"
    elif [ "$d" != rand64 ]; then
        IGNORE_CHECKSUMS=$force bash datasets/download.sh "$d" "$storage/raw"
    fi
    "$py" src/prepare.py "$d" $from --raw "$storage/raw" --data "$storage/data" --threads "$threads" \
        ${ours:+--small} ${max_size:+--max-size $max_size} ${force:+--ignore-checksums} 2>&1 | stamp
    rm -rf "$storage/raw/$d"
    echo "${upto:-all}" > "$folder/ready"
}

experiments() {
    begin "experiments"
    local delete="--delete-indexes"
    [ -z "$keep" ] || delete=""
    mkdir -p "$here/my_results"
    echo "$kind" > "$here/my_results/kind"
    "$py" src/main.py --datasets $datasets --threads "$threads" --data "$storage/data" --indexes "$storage/indexes" \
        --results "$here/my_results" --experiments $experiments ${ours:+--small} ${max_size:+--max-size $max_size} \
        ${queries:+--queries $queries} ${few:+--tour-indexes} ${hnsw:+--hnsw-only} $delete 2>&1 | stamp
}

figures() {
    begin "figures and tables"
    local extended results=$here/my_results
    [ -n "$measures" ] || results=$here/results
    # redraw and full also draw Figures 2 and 6 with all datasets
    case $level in redraw | full) extended=--extended ;; *) extended="" ;; esac
    "$py" plots/redraw.py --results "$results" --out "$here/my_figures" $extended
}

compile_paper() {
    begin "paper"
    local fig target out=$here/my_paper
    # an earlier copy goes first, so that a run that ends here leaves no paper behind
    rm -rf "$out"
    if [ -n "$measures" ]; then
        "$py" plots/complete.py --results "$here/my_results" ||
            die "the paper is compiled only from complete measurements"
    fi
    # a copy of the paper with the new figures, compiled where it is, without its old PDF
    cp -r "$paper" "$out"
    rm -f "$out/main.pdf"
    while read -r fig target; do
        case $fig in "" | "#"*) continue ;; esac
        [ -e "$here/my_figures/$fig" ] || die "my_figures/$fig was not drawn"
        [ -e "$out/$target" ] || die "paper/$target is missing"
        cp "$here/my_figures/$fig" "$out/$target"
        note "$target  <-  my_figures/$fig"
    done < plots/paper.txt
    cd "$out"
    if command -v latexmk > /dev/null; then
        quiet latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
    else
        quiet pdflatex -interaction=nonstopmode -halt-on-error main.tex
        quiet bibtex main || true
        quiet pdflatex -interaction=nonstopmode -halt-on-error main.tex
        quiet pdflatex -interaction=nonstopmode -halt-on-error main.tex
    fi
    [ -s main.pdf ] || die "LaTeX wrote no main.pdf"
    cd "$here"
    note "my_paper/main.pdf"
}

# ---------------------------------------------------------------------------------------------------------------------

python_packages
if [ -n "$measures" ]; then
    checks
    libraries
    for d in $datasets; do prepare "$d"; done
    experiments
elif [ "$level" = setup ]; then
    # DiskANN needs an x86-64 processor with AVX2: elsewhere hnswlib alone is built, for --hnsw-only
    [ -n "$x86" ] || hnsw=1
    libraries
fi
[ "$level" = setup ] || figures
[ -z "$paper" ] || compile_paper
end_stage

printf '\n[%s] done in %s\n' "$(date +%H:%M:%S)" "$(took $SECONDS)"
printf '    %s\n' "${times[@]}"
if [ "$level" != setup ]; then
    made="figures: my_figures/    printed numbers: my_figures/numbers.txt${measures:+    measurements: my_results/}"
    note "$made${paper:+    paper: my_paper/main.pdf}"
fi
exit
}
