#!/usr/bin/env bash
# Remove stale LABS Tilt-built images (<repo>:tilt-<hash>) from the local Docker daemon
#
# Per repository it keeps:
#   - the image that <repo>:latest points to
#   - the KEEP newest tilt-* images (default 1)
#   - any image used by a container (docker refuses to remove those)
#
# Usage: scripts/docker-clean-tilt.sh [-n|--dry-run] [-k N|--keep N] [-r PREFIX|--registry PREFIX]
set -euo pipefail

DRY_RUN=0
KEEP=1
REGISTRY="registry.localhost/labs/"

while [ $# -gt 0 ]; do
    case "$1" in
        -n | --dry-run) DRY_RUN=1 ;;
        -k | --keep)
            KEEP="$2"
            shift
            ;;
        -r | --registry)
            REGISTRY="$2"
            shift
            ;;
        -h | --help)
            sed -n '2,9p' "$0" | sed 's/^# \?//'
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
    shift
done

# a non-number would make the -lt test below false, so nothing would be kept
if ! [[ "$KEEP" =~ ^[0-9]+$ ]]; then
    echo "--keep needs a whole number >= 0, got '$KEEP'" >&2
    exit 1
fi

# Total disk used by images, in bytes (docker prints SI units, e.g. "2.71GB", "12.3kB"; numfmt wants K)
images_bytes() {
    local size
    size=$(docker system df --format '{{.Type}} {{.Size}}' | awk '$1 == "Images" {print $2}')
    size=${size%B}
    numfmt --from=si "${size/k/K}"
}

before=$(images_bytes)

# Images that back any container (running or stopped) are never touched
in_use=$(docker ps -a --format '{{.Image}}' | sort -u)

# repo, tag, image id, created (newest first)
mapfile -t rows < <(docker images --no-trunc --format '{{.Repository}} {{.Tag}} {{.ID}} {{.CreatedAt}}' |
    awk -v p="$REGISTRY" 'index($1, p) == 1 {print}' | sort -k4,5r)

declare -A latest_id kept
for r in "${rows[@]}"; do
    read -r repo tag id _ <<<"$r"
    [ "$tag" = "latest" ] && latest_id[$repo]=$id
done

removed=0
skipped=0
for r in "${rows[@]}"; do
    read -r repo tag id _ <<<"$r"
    [[ "$tag" == tilt-* ]] || continue
    [ "${latest_id[$repo]:-}" = "$id" ] && continue
    if grep -qFx "$repo:$tag" <<<"$in_use"; then continue; fi
    if [ "${kept[$repo]:-0}" -lt "$KEEP" ]; then
        kept[$repo]=$((${kept[$repo]:-0} + 1))
        continue
    fi
    if [ "$DRY_RUN" = 1 ]; then
        echo "would remove $repo:$tag"
        removed=$((removed + 1))
    elif docker rmi "$repo:$tag" >/dev/null 2>&1; then
        echo "removed $repo:$tag"
        removed=$((removed + 1))
    else
        echo "skipped $repo:$tag (in use)"
        skipped=$((skipped + 1))
    fi
done

echo "$removed image tag(s) $([ "$DRY_RUN" = 1 ] && echo 'would be ')removed, $skipped skipped"
if [ "$DRY_RUN" != 1 ]; then
    after=$(images_bytes)
    echo "Freed $(numfmt --to=si --suffix=B --format='%.2f' "$((before - after))") of disk space"
fi
