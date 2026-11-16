#!/usr/bin/env bash
set -euo pipefail

# Verifies the llama.cpp fork submodule: initialized, clean, at the commit
# pinned by this repository, on the expected fork remote, and descending from
# the upstream base declared in crates/retrograd-ffi/runtime/llama.cpp.lock.
#
# It also verifies that every patch family in [upstream_status] declares where
# it is going: the goal is not "no patch left", which would aim wrong, but no
# family without a written disposition, and that the fork history is a linear
# series with exactly one `retro(<family>)` commit per declared family.
#
# With --upstream-status it additionally runs each family's `probe` against the
# upstream base: a symbol the fork introduces and upstream now has too is a
# family that has become redundant, and a patch that duplicates upstream is
# free to delete. That check belongs to a rebase, so scripts/update-llama-cpp.sh
# runs it there; it is off by default because it greps the whole tree twice per
# family.
#
# With --series-only it checks the lockfile and the commit series of whatever
# the fork checkout is at, and nothing about the pin, the origin or the working
# tree: the cheap half that a fast lane runs on every commit, and that
# scripts/push-llama-cpp-fork.sh runs before publishing a series the pin does
# not name yet. A shallow checkout (CI clones submodules at depth 1) is
# deepened until the upstream base is reachable, since the series is what lies
# between the two.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
SUBMODULE_NAME="runtime/vendor/llama.cpp"
SUBMODULE_PATH="crates/retrograd-ffi/runtime/vendor/llama.cpp"
SOURCE_DIR="${LLAMA_CPP_DIR:-${ROOT_DIR}/${SUBMODULE_PATH}}"
LOCKFILE="${LLAMA_CPP_LOCKFILE:-${ROOT_DIR}/crates/retrograd-ffi/runtime/llama.cpp.lock}"

RUN_PROBES=0
SERIES_ONLY=0
for arg in "$@"; do
  case "${arg}" in
    --upstream-status) RUN_PROBES=1 ;;
    --series-only) SERIES_ONLY=1 ;;
    *) echo "unknown argument: ${arg}" >&2; exit 2;;
  esac
done

lock_value() {
  local key="$1"
  sed -nE "s/^${key}[[:space:]]*=[[:space:]]*\"?([^\"#[:space:]]+).*/\1/p" "${LOCKFILE}" | head -n 1
}

# The [upstream_status] section: one inline table per family, on one line.
status_entries() {
  sed -nE '/^\[upstream_status\]/,/^\[/p' "${LOCKFILE}" | grep -E '^[a-z0-9_]+ = \{'
}

# Reads one key out of an inline table. Returns empty when the key is absent,
# which is what the format check below distinguishes from an empty value.
entry_field() {
  local line="$1" key="$2"
  printf '%s' "${line}" | sed -nE "s/.*[{,][[:space:]]*${key} = \"([^\"]*)\".*/\1/p"
}

entry_has() {
  local line="$1" key="$2"
  printf '%s' "${line}" | grep -qE "[{,][[:space:]]*${key} = \""
}

check_upstream_status() {
  local failed=0 n=0
  while IFS= read -r line; do
    [[ -n "${line}" ]] || continue
    n=$((n + 1))
    local family status
    family="${line%% =*}"
    status="$(entry_field "${line}" status)"
    case "${status}" in
      upstream)
        entry_has "${line}" pr || {
          echo "upstream_status: ${family} is upstream but names no PR" >&2
          failed=1
        }
        ;;
      proposable)
        case "$(entry_field "${line}" odds)" in
          high|medium|low) ;;
          *)
            echo "upstream_status: ${family} is proposable without odds = high|medium|low" >&2
            failed=1
            ;;
        esac
        ;;
      retrograd) ;;
      *)
        echo "upstream_status: ${family} has no status = upstream|proposable|retrograd" >&2
        failed=1
        ;;
    esac
    # `probe` may be empty - a family that fixes behaviour in existing code
    # introduces no symbol - but it may not be missing: absent and empty are
    # different claims, and only one of them has been thought about.
    entry_has "${line}" probe || {
      echo "upstream_status: ${family} declares no probe (use probe = \"\" when it has no symbol)" >&2
      failed=1
    }
    [[ -n "$(entry_field "${line}" why)" ]] || {
      echo "upstream_status: ${family} has no reason written" >&2
      failed=1
    }

    if [[ "${RUN_PROBES}" == "1" ]]; then
      local probe
      probe="$(entry_field "${line}" probe)"
      [[ -n "${probe}" ]] || continue
      git -C "${SOURCE_DIR}" grep -q "${probe}" HEAD -- ggml src include || {
        echo "upstream_status: ${family} probe '${probe}' is not in the fork any more" >&2
        failed=1
        continue
      }
      if git -C "${SOURCE_DIR}" grep -q "${probe}" "${upstream_commit}" -- ggml src include; then
        echo "upstream_status: ${family} probe '${probe}' now exists upstream - the family may be redundant, delete the patch rather than rebasing it" >&2
        failed=1
      fi
    fi
  done < <(status_entries)

  [[ "${n}" -gt 0 ]] || {
    echo "invalid lockfile ${LOCKFILE}: no [upstream_status] entry" >&2
    return 1
  }
  return "${failed}"
}

git -C "${SOURCE_DIR}" rev-parse HEAD >/dev/null 2>&1 || {
  echo "llama.cpp submodule not initialized at ${SOURCE_DIR}; run scripts/setup-llama-cpp.sh" >&2
  exit 1
}

upstream_commit="$(lock_value upstream_commit)"
[[ -n "${upstream_commit}" ]] || {
  echo "invalid lockfile ${LOCKFILE}: missing upstream_commit" >&2
  exit 1
}

# A shallow checkout has the pinned commit but not the series under it. The
# series is a few dozen commits, so deepening in steps reaches the upstream base
# without fetching the history of llama.cpp.
deepen_to_upstream() {
  local step
  [[ "$(git -C "${SOURCE_DIR}" rev-parse --is-shallow-repository)" == "true" ]] || return 0
  for step in 64 128 256 512 1024; do
    if git -C "${SOURCE_DIR}" merge-base --is-ancestor "${upstream_commit}" HEAD 2>/dev/null; then
      return 0
    fi
    git -C "${SOURCE_DIR}" fetch --quiet --deepen="${step}" origin "$(git -C "${SOURCE_DIR}" rev-parse HEAD)" ||
      git -C "${SOURCE_DIR}" fetch --quiet --deepen="${step}" origin || return 0
  done
}

# The same repository reached over SSH or HTTPS: a push-capable checkout
# (git@host:owner/repo) is the fork as much as the read-only URL .gitmodules
# records.
repo_identity() {
  printf '%s' "$1" | sed -E -e 's#^(ssh://)?git@([^:/]+)[:/]#https://\2/#' -e 's#\.git/?$##' -e 's#/$##'
}

actual="$(git -C "${SOURCE_DIR}" rev-parse HEAD)"

check_checkout() {
  local fork_url origin pinned
  fork_url="$(git -C "${ROOT_DIR}" config -f .gitmodules "submodule.${SUBMODULE_NAME}.url")"
  origin="$(git -C "${SOURCE_DIR}" remote get-url origin)"
  pinned="$(git -C "${ROOT_DIR}" ls-files -s -- "${SUBMODULE_PATH}" | awk '$1 == "160000" { print $2 }')"

  [[ -n "${pinned}" ]] || {
    echo "no submodule gitlink for ${SUBMODULE_PATH} in the index" >&2
    exit 1
  }
  [[ "${actual}" == "${pinned}" ]] || {
    echo "llama.cpp is at ${actual}, expected pinned submodule commit ${pinned}" >&2
    echo "commit the submodule bump in retrograd, or run scripts/setup-llama-cpp.sh --pin" >&2
    exit 1
  }
  [[ "$(repo_identity "${origin}")" == "$(repo_identity "${fork_url}")" ]] || {
    echo "llama.cpp origin is ${origin}, expected ${fork_url}" >&2
    exit 1
  }
  [[ -z "$(git -C "${SOURCE_DIR}" status --porcelain --untracked-files=no)" ]] || {
    echo "llama.cpp submodule has local modifications" >&2
    exit 1
  }
}

if [[ "${SERIES_ONLY}" == "0" ]]; then
  check_checkout
fi
deepen_to_upstream
git -C "${SOURCE_DIR}" merge-base --is-ancestor "${upstream_commit}" HEAD || {
  echo "fork commit does not descend from declared upstream commit ${upstream_commit}" >&2
  exit 1
}

check_upstream_status || {
  echo "every patch family must declare where it is going" >&2
  exit 1
}

# The series and the lockfile name the same families: a linear history on top
# of upstream_commit, one `retro(<family>): <what>` commit per family, and one
# [upstream_status] entry per commit. `fixup! retro(<family>): ...` commits are
# allowed between two syncs; the next rebase folds them with --autosquash.
check_series() {
  local failed=0 subject family families="" dups
  if [[ -n "$(git -C "${SOURCE_DIR}" rev-list --merges "${upstream_commit}..HEAD")" ]]; then
    echo "series: merge commits on top of ${upstream_commit}; the fork is rebased, never merged" >&2
    failed=1
  fi
  local fixups=""
  while IFS= read -r subject; do
    # a fixup of a family waits for the next sync, where --autosquash folds it
    if [[ "${subject}" =~ ^(fixup|squash|amend)!\ retro\(([a-z0-9_]+)\):\  ]]; then
      fixups+="${BASH_REMATCH[2]}"$'\n'
      continue
    fi
    if [[ ! "${subject}" =~ ^retro\(([a-z0-9_]+)\):\  ]]; then
      echo "series: commit outside the naming contract: ${subject}" >&2
      failed=1
      continue
    fi
    families+="${BASH_REMATCH[1]}"$'\n'
  done < <(git -C "${SOURCE_DIR}" log --reverse --format=%s "${upstream_commit}..HEAD")
  for family in $(comm -23 <(printf '%s' "${fixups}" | sort -u) <(printf '%s' "${families}" | sort -u)); do
    echo "series: a fixup names ${family}, which has no commit to fold into" >&2
    failed=1
  done
  dups="$(printf '%s' "${families}" | sort | uniq -d)"
  for family in ${dups}; do
    echo "series: family ${family} has more than one commit; fold the fixups into it" >&2
    failed=1
  done
  local declared
  declared="$(status_entries | sed -E 's/ = .*//')"
  for family in $(comm -23 <(printf '%s\n' ${declared} | sort -u) <(printf '%s' "${families}" | sort -u)); do
    echo "series: ${family} is in the lockfile but has no commit" >&2
    failed=1
  done
  for family in $(comm -13 <(printf '%s\n' ${declared} | sort -u) <(printf '%s' "${families}" | sort -u)); do
    echo "series: ${family} has a commit but no [upstream_status] entry" >&2
    failed=1
  done
  # A probe names what its family introduces, so it is added by that family's
  # commit (or a pending fixup of it), not merely somewhere in the series:
  # otherwise the commit and the lockfile entry describe different code. An
  # added line or a new file path counts; context and removed lines do not.
  # The last grep reads to the end: `grep -q` would close the pipe early and
  # pipefail would turn git's SIGPIPE into a miss.
  local line probe
  while IFS= read -r line; do
    family="${line%% =*}"
    probe="$(entry_field "${line}" probe)"
    [[ -n "${probe}" ]] || continue
    printf '%s' "${families}" | grep -qxF "${family}" || continue
    git -C "${SOURCE_DIR}" log -E --grep="^((fixup|squash|amend)! )?retro\\(${family}\\): " \
        -p --format= "${upstream_commit}..HEAD" -- ggml src include |
      grep -E '^\+' | grep -F -- "${probe}" >/dev/null || {
      echo "series: ${family} probe '${probe}' is not added by the ${family} commit" >&2
      failed=1
    }
  done < <(status_entries)
  return "${failed}"
}

check_series || {
  echo "the fork history and ${LOCKFILE} must name the same patch families" >&2
  exit 1
}

if [[ "${SERIES_ONLY}" == "1" ]]; then
  echo "llama.cpp fork series names its families: ${actual} (upstream ${upstream_commit})"
else
  echo "llama.cpp fork submodule is clean and pinned: ${actual} (upstream ${upstream_commit})"
fi
