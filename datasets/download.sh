#!/bin/bash
# Downloads a dataset and compares it with its SHA-256. A stopped download can be started again.
# aria2c, where it is installed, makes the large downloads several times faster.
#
#   bash datasets/download.sh DATASET [raw]              the dataset from its source, checked with raw.sha256
#   bash datasets/download.sh --prepared DATASET [data]  our subset of the dataset (500K to 10M points), our queries
#                                                        and their exact neighbors, from the release of this
#                                                        repository, checked with prepared.sha256
set -euo pipefail

REPOSITORY=sfmqrb/vldb-2027-artifacts
RELEASE=v1
# PREPARED_URL takes the files of the release from another place, for example a copy of them.
# GH_TOKEN or GITHUB_TOKEN gives access to the release while the repository is private.
token=${GH_TOKEN:-${GITHUB_TOKEN:-}}

prepared=""
if [ "${1:-}" = --prepared ]; then
    prepared=1
    shift
fi
dataset=${1:?usage: bash datasets/download.sh [--prepared] sift|deep|wiki|spacev|glove|gist|openai [folder]}
here=$(cd "$(dirname "$0")" && pwd)
if [ -n "$prepared" ]; then
    sums=$here/prepared.sha256
    mkdir -p "${2:-data}/$dataset"
    cd "${2:-data}/$dataset"
else
    sums=$here/raw.sha256
    mkdir -p "${2:-raw}/$dataset"
    cd "${2:-raw}/$dataset"
fi
[ ! -e downloaded ] || exit 0

fetch() {  # with aria2c over several connections, as some of the servers limit the speed of each connection
    local progress=bar readout=true connections=16
    if [ ! -t 2 ]; then progress=dot:giga readout=false; fi
    case $1 in ftp:*) connections=4 ;; esac  # the FTP server of GIST refuses more
    if command -v aria2c > /dev/null; then
        aria2c -c -x $connections -s $connections --file-allocation=none --max-tries=0 --retry-wait=10 \
            --summary-interval=60 --show-console-readout=$readout --console-log-level=warn --download-result=hide \
            "$1" >&2
    else
        wget -c --progress=$progress "$1" || curl -fL -C - --retry 5 -O "$1"
    fi
}

check() {
    local file ours sum
    for file in "$@"; do
        echo "checking $file" >&2
        ours=$(awk -v f="$dataset/$file" '$2 == f { print $1 }' "$sums")
        sum=$(sha256sum < "$file" | cut -d ' ' -f 1)
        if [ "$sum" != "$ours" ]; then
            echo "$PWD/$file has the SHA-256 $sum," >&2
            echo "and datasets/$(basename "$sums") has ${ours:-none for it}: delete the file and start again" >&2
            [ -n "${IGNORE_CHECKSUMS:-}" ] || exit 1
        fi
    done
}

authorization() { printf 'Authorization: Bearer %s\n' "$token"; }  # for curl -H @FILE: not on a command line

release_file() {  # a file of the release, into this folder
    local id api=https://api.github.com/repos/$REPOSITORY/releases
    local pick='import json, sys; print(next(a["id"] for a in json.load(sys.stdin)["assets"] if a["name"] == sys.argv[1]))'
    # with a token, which a private repository needs, a file is asked for by its number in the list of the release
    if [ -n "$token" ] && [ -z "${PREPARED_URL:-}" ]; then
        if id=$(curl -fsSL -H @<(authorization) "$api/tags/$RELEASE" | python3 -c "$pick" "$1") &&
            curl -fL -C - --retry 5 -H @<(authorization) -H "Accept: application/octet-stream" -o "$1" "$api/assets/$id"; then
            return
        fi
        echo "the token did not give $1 of the release: trying without it" >&2
    fi
    if ! fetch "${PREPARED_URL:-https://github.com/$REPOSITORY/releases/download/$RELEASE}/$1"; then
        echo "$1 of the release could not be downloaded." >&2
        echo "A private repository needs a token: start again with GH_TOKEN in front of the command, as in" >&2
        echo "    GH_TOKEN=\$(gh auth token) bash run_all.sh ..." >&2
        exit 1
    fi
}

if [ -n "$prepared" ]; then
    # the files of the dataset in the release: the queries, their exact neighbors at every size, and the points,
    # which are cut into numbered parts where a file would be too large for a release
    files=$(awk -v d="$dataset/" 'index($2, d) == 1 { print substr($2, length(d) + 1) }' "$sums")
    [ -n "$files" ] || { echo "the release has no files of $dataset" >&2; exit 1; }
    for file in $files; do
        if [ ! -e "$file" ]; then
            release_file "$dataset.$file"
            mv "$dataset.$file" "$file"
        fi
    done
    check $files
    # the parts are joined one by one, so that the disk never holds a file twice
    for file in $files; do
        case $file in
        *.00) mv "$file" "${file%.00}.joining" ;;
        *.[0-9][0-9])
            cat "$file" >> "${file%.[0-9][0-9]}.joining"
            rm "$file"
            ;;
        esac
    done
    for file in $files; do
        case $file in *.00) mv "${file%.00}.joining" "${file%.00}" ;; esac
    done
    touch downloaded
    exit 0
fi

case $dataset in
sift)
    fetch https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/bigann/base.1B.u8bin
    fetch https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/bigann/query.public.10K.u8bin
    check base.1B.u8bin query.public.10K.u8bin
    ;;
deep)
    fetch https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/base.1B.fbin
    fetch https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/query.public.10K.fbin
    check base.1B.fbin query.public.10K.fbin
    ;;
wiki)
    # an interrupted download starts again from the first part
    for i in {00..09}; do
        fetch "https://data.rapids.ai/raft/datasets/wiki_all/wiki_all.tar.$i" >&2
        cat "wiki_all.tar.$i"
        rm "wiki_all.tar.$i"
    done | tar -x
    check base.88M.fbin queries.fbin
    ;;
spacev)
    fetch https://comp21storage.z5.web.core.windows.net/comp21/spacev1b/spacev1b_base.i8bin
    check spacev1b_base.i8bin
    ;;
glove)
    fetch https://downloads.cs.stanford.edu/nlp/data/wordvecs/glove.2024.wikigiga.100d.zip
    check glove.2024.wikigiga.100d.zip
    unzip -p glove.2024.wikigiga.100d.zip > glove.2024.wikigiga.100d.txt
    rm glove.2024.wikigiga.100d.zip
    ;;
gist)
    fetch ftp://ftp.irisa.fr/local/texmex/corpus/gist.tar.gz
    check gist.tar.gz
    tar -xzf gist.tar.gz --strip-components=1 gist/gist_base.fvecs gist/gist_query.fvecs
    rm gist.tar.gz
    ;;
openai)
    fetch https://comp21storage.z5.web.core.windows.net/arxiv-openaiv2-2M/openai_base.bin
    fetch https://comp21storage.z5.web.core.windows.net/arxiv-openaiv2-2M/openai_query.bin
    check openai_base.bin openai_query.bin
    ;;
*)
    echo "no download for $dataset" >&2
    exit 1
    ;;
esac
touch downloaded
